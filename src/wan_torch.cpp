#include "wan_torch.h"
#include "../include/aigearbox/video.h"
#include "torch_gguf.h"
#include "torch_parts.h"
#include "torch_ram.h"

#include <ATen/core/grad_mode.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

using Loader = torch::inductor::AOTIModelPackageLoader;
using at::indexing::Slice;

namespace {

constexpr int STEPS = 5, CHANNELS = 48;
constexpr double SHIFT = 5.0;
constexpr int64_t ONE_PASS = 31, HELD = 3;
constexpr int64_t DECODED = 4;
constexpr size_t GIB = static_cast<size_t>(1) << 30;

struct q8_t { at::Tensor q, scale; };

q8_t q8_made(const at::Tensor &w) {
    const at::Tensor b = w.to(at::kFloat).reshape({w.size(0), -1, 32});
    const at::Tensor s16 = (b.abs().amax(2) / 127 * 256).to(at::kHalf);
    const at::Tensor q = (b / (s16.to(at::kFloat) / 256).clamp_min(1e-12).unsqueeze(-1)).round().clamp(-127, 127).to(at::kChar);
    return {q.reshape(w.sizes()).to(at::kCPU), s16.to(at::kCPU)};
}

q8_t q8_read(const agt_gguf::tensor_t &t) {
    if (t.kind != agt_gguf::Q8_0 || t.shape.size() != 2 || t.shape[1] % 32) throw std::runtime_error("a tensor the road took at Q8_0 is not");
    const at::Tensor raw = at::from_blob(const_cast<uint8_t *>(t.data), {t.n / 32, 34}, at::TensorOptions().dtype(at::kByte));
    const at::Tensor scale = raw.slice(1, 0, 2).contiguous().view(at::kHalf).to(at::kFloat).mul(256).to(at::kHalf);
    return {raw.slice(1, 2, 34).contiguous().view(at::kChar).reshape(t.shape), scale.reshape({t.shape[0], -1})};
}

}

struct agt_wan {
    int card = 0;
    std::string code;
    files_t files;
    std::map<std::string, std::unique_ptr<agt_gguf>> ggufs;
    std::unique_ptr<Loader> words, net, decode, encode;
    at::Tensor mean, spread;
    size_t card_bytes = 0;
};

namespace {

bool ends(const std::string &s, const char *e) { return s.size() >= strlen(e) && !s.compare(s.size() - strlen(e), std::string::npos, e); }

const agt_gguf &gguf_of(agt_wan *w, const std::string &file) {
    auto &g = w->ggufs[file];
    if (!g) g = std::make_unique<agt_gguf>(w->files.companions + "/" + file.substr(file.rfind('/') + 1));
    return *g;
}

at::Tensor whole(agt_wan *w, const std::string &file, const std::string &key, const at::Device &dev) {
    if (!ends(file, ".gguf")) {
        const ag_st_file &f = w->files.get(file);
        const ag_st_tensor *t = ag_st_find(&f, key.c_str());
        if (!t) throw std::runtime_error(file + " has no " + key);
        return at::from_blob(const_cast<void *>(t->data), std::vector<int64_t>(t->shape, t->shape + t->n_dims), at::TensorOptions().dtype(kind_of(t->kind))).to(dev);
    }
    const agt_gguf::tensor_t &t = gguf_of(w, file).get(key);
    if (t.kind == agt_gguf::Q8_0) {
        const q8_t h = q8_read(t);
        return (h.q.to(dev).to(at::kFloat).reshape({t.shape[0], -1, 32}) * (h.scale.to(dev).to(at::kFloat) / 256).unsqueeze(-1)).reshape(t.shape);
    }
    if (t.kind != agt_gguf::F32 && t.kind != agt_gguf::F16) throw std::runtime_error(key + " is of a kind this module does not read");
    return at::from_blob(const_cast<uint8_t *>(t.data), t.shape, at::TensorOptions().dtype(t.kind == agt_gguf::F32 ? at::kFloat : at::kHalf)).to(dev);
}

at::Tensor asked(agt_wan *w, const weight_t &m, const at::Device &dev) {
    at::Tensor x = whole(w, m.file, m.key, dev);
    if (m.with.empty()) return x;
    const at::Tensor b = whole(w, m.with, m.with_key, dev).to(at::kFloat);
    if (b.numel() != x.numel()) throw std::runtime_error(m.with_key + " is of another shape than " + m.key);
    const char *other = getenv("AG_FILM_SHARE");
    return b.reshape(x.sizes()) + strtod(other && *other ? other : m.share.c_str(), nullptr) * (x.to(at::kFloat) - b.reshape(x.sizes()));
}

using given_t = std::unordered_map<std::string, at::Tensor>;

std::string kept_name(const agt_wan *w, const std::map<std::string, weight_t> &names, const std::string &map) {
    for (const auto &[n, m] : names) {
        if (m.with.empty()) continue;
        const std::string other = w->files.companions + "/" + m.with.substr(m.with.rfind('/') + 1);
        struct stat a {}, b {}, c {};
        if (stat(w->files.model.c_str(), &a) != 0 || stat(other.c_str(), &b) != 0 || stat(map.c_str(), &c) != 0) return "";
        const char *share = getenv("AG_FILM_SHARE");
        return w->files.companions + "/mixed-" + (share && *share ? share : m.share) + "-" + std::to_string(a.st_size) + "-" + std::to_string(b.st_size) + "-" + std::to_string(c.st_size) + ".safetensors";
    }
    return "";
}

void keep(const std::string &path, const given_t &all) {
    size_t bytes = 0;
    std::string head = "{";
    std::vector<const at::Tensor *> order;
    for (const auto &[n, x] : all) {
        const char *kind = x.scalar_type() == at::kChar ? "I8" : x.scalar_type() == at::kHalf ? "F16" : x.scalar_type() == at::kFloat ? "F32" : nullptr;
        if (!kind || x.is_cuda()) return;
        std::string shape;
        for (const int64_t d : x.sizes()) shape += (shape.empty() ? "" : ",") + std::to_string(d);
        const size_t end = bytes + x.nbytes(), next = (end + 63) / 64 * 64;
        head += (order.empty() ? "\"" : ",\"") + n + "\":{\"dtype\":\"" + kind + "\",\"shape\":[" + shape + "],\"data_offsets\":[" + std::to_string(bytes) + "," + std::to_string(end) + "]}";
        order.push_back(&x), bytes = next;
    }
    head += "}";
    head.append((64 - (head.size() + 8) % 64) % 64, ' ');
    struct statvfs v {};
    const std::string dir = path.substr(0, path.rfind('/')), part = path + "." + std::to_string(getpid()) + ".part";
    if (statvfs(dir.c_str(), &v) != 0 || static_cast<uint64_t>(v.f_bavail) * v.f_frsize < bytes + 4 * GIB) return;
    {
        std::ofstream f(part, std::ios::binary | std::ios::trunc);
        const uint64_t n = head.size();
        static const char none[64] = {0};
        f.write(reinterpret_cast<const char *>(&n), 8).write(head.data(), static_cast<std::streamsize>(head.size()));
        for (const at::Tensor *x : order) f.write(static_cast<const char *>(x->data_ptr()), static_cast<std::streamsize>(x->nbytes())).write(none, static_cast<std::streamsize>((64 - x->nbytes() % 64) % 64));
        f.close();
        if (!f) { unlink(part.c_str()); return; }
    }
    if (rename(part.c_str(), path.c_str()) != 0) unlink(part.c_str());
}

std::unique_ptr<Loader> part_open(agt_wan *w, const std::string &name, bool in_ram, const at::Device &dev) {
    const size_t free0 = card_free();
    std::unique_ptr<Loader> L;
    {
        const size_t ram0 = agt_ram_now();
        agt_ram_scope ram(in_ram);
        L = std::make_unique<Loader>(w->code + "/" + name + ".pt2");
        if (const size_t n = agt_ram_now() - ram0)
            fprintf(stderr, "aigearbox: Wan's %s holds its %.2f GiB of weights in the computer's memory, the card reading them there (ruling 31)\n", name.c_str(), static_cast<double>(n) / GIB);
    }
    const std::map<std::string, weight_t> names = map_read(w->code + "/" + name + ".json");
    const std::string mixed = kept_name(w, names, w->code + "/" + name + ".json");
    given_t given;
    ag_st_file kept{};
    char no[512];
    const bool have = !mixed.empty() && access(mixed.c_str(), R_OK) == 0 && ag_st_open(mixed.c_str(), &kept, no, sizeof(no)) == 0;
    const std::unique_ptr<ag_st_file, void (*)(ag_st_file *)> hold(have ? &kept : nullptr, ag_st_close);
    std::map<std::string, q8_t> halves;
    for (const std::string &f : L->get_constant_fqns()) {
        const auto i = names.find(f);
        if (i == names.end()) throw std::runtime_error(f + " (" + name + ") is not in its map");
        const weight_t &m = i->second;
        at::Tensor x;
        if (const ag_st_tensor *t = have ? ag_st_find(&kept, f.c_str()) : nullptr) {
            given[f] = at::from_blob(const_cast<void *>(t->data), m.shape, at::TensorOptions().dtype(kind_of(t->kind)));
            if (given[f].nbytes() != t->nbytes) throw std::runtime_error(mixed + " is not whole: remove the model and install it again");
            continue;
        }
        if (m.kind == "q8" || m.kind == "q8scale") {
            if (!halves.count(m.key)) {
                const bool as_is = m.with.empty() && ends(m.file, ".gguf");
                halves[m.key] = as_is ? q8_read(gguf_of(w, m.file).get(m.key)) : q8_made(asked(w, m, dev));
            }
            x = m.kind == "q8" ? halves[m.key].q : halves[m.key].scale;
        } else
            x = asked(w, m, at::Device(at::kCPU)).to(kind_named(m.kind));
        if (x.sizes() != at::IntArrayRef(m.shape)) throw std::runtime_error(m.key + " is of another shape than the road's");
        given[f] = x.contiguous();
    }
    L->load_constants(given, false, true);
    if (!mixed.empty() && !have) keep(mixed, given);
    given.clear(), halves.clear();
    c10::cuda::CUDACachingAllocator::emptyCache();
    const size_t now = card_free();
    if (free0 > now) w->card_bytes += free0 - now;
    return L;
}

at::Tensor numbers(const std::vector<char> &json, const char *key, const at::Device &dev) {
    const std::string s(json.begin(), json.end());
    size_t at = s.find(std::string("\"") + key + "\"");
    if (at == std::string::npos || (at = s.find('[', at)) == std::string::npos) throw std::runtime_error(std::string("latents.json has no ") + key);
    std::vector<float> v;
    const char *p = s.c_str() + at + 1;
    for (int i = 0; i < CHANNELS; i++) {
        char *e = nullptr;
        v.push_back(strtof(p, &e));
        if (e == p) throw std::runtime_error(std::string("latents.json's ") + key + " is cut short");
        p = e + strspn(e, ", \n");
    }
    return at::tensor(v).to(dev).view({1, CHANNELS, 1, 1, 1});
}

size_t memory_available() {
    std::ifstream f("/proc/meminfo");
    std::string k;
    size_t kb = 0;
    while (f >> k) {
        if (k == "MemAvailable:") return f >> kb ? kb * 1024 : 0;
        f.ignore(256, '\n');
    }
    return 0;
}

agt_wan *wan_open(const char *code_dir, const char *model, const char *companions, int card, char *why, size_t why_len) {
    try {
        c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(card));
        const at::Device dev(at::kCUDA, static_cast<c10::DeviceIndex>(card));
        at::NoGradGuard ng;
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, card) != cudaSuccess || cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, card) != cudaSuccess)
            throw std::runtime_error("the card " + std::to_string(card) + " is not there");
        const std::string arch = "sm_" + std::to_string(major) + std::to_string(minor);
        auto w = std::make_unique<agt_wan>();
        w->card = card, w->code = std::string(code_dir) + "/" + arch;
        if (!std::ifstream(w->code + "/net.pt2")) throw std::runtime_error("its code is not built for this card's architecture (" + arch + ")");
        w->files.model = model, w->files.companions = companions ? companions : "";
        const bool net_too = agt_ram_asked() > 0, short_of = net_too || card_free() < 15 * GIB;
        if (const size_t need = short_of ? (net_too ? 11 : 6) * GIB : 0, have = memory_available(); need && have && have < need + GIB) {
            snprintf(why, why_len, "Wan 2.2 keeps %s in the computer's memory, %zu GiB, and it has %.1f GiB available: close something there, or film with LTX-Video", net_too ? "its prompt reader and its network" : "its prompt reader", need / GIB,
                     static_cast<double>(have) / static_cast<double>(GIB));
            return nullptr;
        }
        w->words = part_open(w.get(), "words", short_of, dev);
        w->decode = part_open(w.get(), "decode", false, dev);
        w->encode = part_open(w.get(), "encode", false, dev);
        w->net = part_open(w.get(), "net", net_too, dev);
        const std::vector<char> l = file_bytes(w->code + "/latents.json");
        w->mean = numbers(l, "latents_mean", dev), w->spread = numbers(l, "latents_std", dev);
        w->files.open.clear(), w->ggufs.clear();
        return w.release();
    } catch (const std::exception &e) {
        snprintf(why, why_len, "Wan 2.2 could not be opened: %s", e.what());
        return nullptr;
    }
}

at::Tensor picture_latent(const agt_wan *w, const ag_film_picture &p, int width, int height, const at::Device &dev) {
    at::Tensor x = at::from_blob(const_cast<unsigned char *>(p.rgb), {p.h, p.w, 3}, at::TensorOptions().dtype(at::kByte)).to(dev).permute({2, 0, 1}).unsqueeze(0).to(at::kFloat) / 255.0;
    if (p.w != width || p.h != height) {
        const double k = std::max(static_cast<double>(width) / p.w, static_cast<double>(height) / p.h);
        const int64_t nw = std::max<int64_t>(width, std::llround(p.w * k)), nh = std::max<int64_t>(height, std::llround(p.h * k));
        x = at::_upsample_bicubic2d_aa(x, {nh, nw}, false, std::nullopt, std::nullopt).clamp(0, 1);
        x = x.slice(2, (nh - height) / 2, (nh - height) / 2 + height).slice(3, (nw - width) / 2, (nw - width) / 2 + width);
    }
    return (w->encode->run({x.to(at::kHalf).contiguous()}).at(0).to(at::kFloat) - w->mean) / w->spread;
}

at::Tensor drawn(const at::Tensor &x, const at::Tensor &to) {
    return (x - x.mean({2, 3, 4}, true)) / x.std({2, 3, 4}, true, true).clamp_min(1e-6) * to.std({2, 3, 4}, true, true) + to.mean({2, 3, 4}, true);
}

at::Tensor velocity(const agt_wan *w, const std::vector<at::Tensor> &in) {
    at::globalContext().setAllowFP16AccumulationCuBLAS(true);
    at::Tensor v = w->net->run(in).at(0);
    at::globalContext().setAllowFP16AccumulationCuBLAS(false);
    if (!at::isfinite(v).all().item<bool>()) v = w->net->run(in).at(0);
    return v.to(at::kFloat);
}

int wan_film(agt_wan *w, const int32_t *ids, int n, int width, int height, int frames, uint64_t seed, const ag_film_picture *pics, int n_pics, void (*step)(void *ctx, int done, int of),
             void (*pictures)(void *ctx, const unsigned char *rgb, int n), void *ctx, unsigned char **rgb, double *ms, char *why, size_t why_len) {
    if (rgb) *rgb = nullptr;
    try {
        if (width % 32 || height % 32 || width < 64 || height < 64 || (frames - 1) % 4 || frames < 5 || n < 1 || n > AGT_WAN_PIECES)
            throw std::runtime_error("a clip is asked in blocks of 32 pixels, 4k + 1 pictures, and 1 to 512 pieces");
        c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(w->card));
        at::NoGradGuard ng;
        const at::Device dev(at::kCUDA, static_cast<c10::DeviceIndex>(w->card));
        const auto fo = at::TensorOptions().dtype(at::kFloat).device(dev);
        auto t0 = std::chrono::steady_clock::now();
        const auto t_all = t0;
        auto lap = [&](int i) { if (ms) cudaDeviceSynchronize(), ms[i] = ms_since(t0), t0 = std::chrono::steady_clock::now(); };
        const int64_t total = (frames - 1) / 4 + 1, lh = height / 16, lw = width / 16;

        const at::Tensor id = at::tensor(std::vector<int64_t>(ids, ids + n), at::kLong).view({1, n}).to(dev);
        at::Tensor said = at::zeros({1, AGT_WAN_PIECES, 4096}, fo.dtype(at::kHalf));
        said.slice(1, 0, n).copy_(w->words->run({id}).at(0));
        lap(0);

        at::Generator gen = at::cuda::detail::createCUDAGenerator(static_cast<c10::DeviceIndex>(w->card));
        {
            std::lock_guard<std::mutex> lock(gen.mutex());
            gen.set_current_seed(seed);
        }
        std::vector<std::pair<int64_t, at::Tensor>> stand;
        at::Tensor like;
        bool starts = false;
        for (int i = 0; i < n_pics; i++) {
            const at::Tensor z = picture_latent(w, pics[i], width, height, dev);
            const int64_t where = std::min<int64_t>((pics[i].frame + 3) / 4, total - 1);
            stand.emplace_back(where, where ? z.slice(2, 1) : z.slice(2, 0, 1));
            starts = starts || !where;
        }
        const char *other = getenv("AG_FILM_STEPS");
        const int steps = other && atoi(other) > 0 ? std::min(atoi(other), 100) : STEPS;
        int64_t stretches = 1;
        while (stretches * (ONE_PASS - HELD) + HELD < total) stretches++;
        at::Tensor film;
        for (int64_t s = 0; s < stretches; s++) {
            const int64_t held = s ? HELD : 0, from = s ? film.size(2) - HELD : 0, T = (total + (stretches - 1) * HELD + s) / stretches;
            at::Tensor x = at::randn({1, CHANNELS, T, lh, lw}, gen, fo), keep = at::zeros_like(x), moves = at::ones({T}, fo);
            if (s) keep.slice(2, 0, held).copy_(film.slice(2, from)), moves.slice(0, 0, held).zero_();
            for (const auto &[at, z] : stand)
                if (at >= from + held && at < from + T) keep.slice(2, at - from, at - from + 1).copy_(z), moves[at - from] = 0.0f;
            at::Tensor m5 = moves.view({1, 1, T, 1, 1}).clone();
            const at::Tensor places = at::arange(T, fo);
            std::vector<int64_t> later;
            for (const auto &held_ : stand)
                if (held_.first >= from + std::max<int64_t>(held, 1) && held_.first < from + T) later.push_back(held_.first - from);
            for (int i = 0; i < steps; i++) {
                const auto time = [steps](int k) { const double left = 1.0 - static_cast<double>(k) / steps; return SHIFT * left / (1 + (SHIFT - 1) * left); };
                const double now = time(i), next = time(i + 1);
                x = x * m5 + keep * (1 - m5);
                if (i + 1 == steps)
                    for (const int64_t k : later) {
                        const at::Tensor z = keep.slice(2, k, k + 1);
                        x.slice(2, k, k + 1).copy_((1 - now) * z + now * at::randn(z.sizes(), gen, fo));
                        moves[k] = 1.0f, m5.slice(2, k, k + 1).fill_(1.0f);
                    }
                x = x + (next - now) * velocity(w, {x.to(at::kHalf).contiguous(), said, (moves * (now * 1000)).contiguous(), places});
                if (step) step(ctx, static_cast<int>(s) * steps + i + 1, static_cast<int>(stretches) * steps);
            }
            if (like.defined()) {
                const at::Tensor free = moves.nonzero().view({-1});
                if (free.numel()) x.index_copy_(2, free, drawn(x.index_select(2, free), like));
            }
            x = x * m5 + keep * (1 - m5);
            if (!like.defined()) like = x.slice(2, 1);
            film = s ? at::cat({film, x.slice(2, held)}, 2) : x;
        }
        lap(1);

        const at::Tensor z = (film * w->spread + w->mean)[0].transpose(0, 1).to(at::kHalf).contiguous();
        const int64_t per = static_cast<int64_t>(height) * width * 3;
        std::unique_ptr<unsigned char, void (*)(void *)> all(rgb ? static_cast<unsigned char *>(malloc(static_cast<size_t>(frames * per))) : nullptr, free);
        if (rgb && !all) throw std::runtime_error("no memory for the pictures");
        std::vector<at::Tensor> in(10);
        for (int i = 0; i < 9; i++) in[static_cast<size_t>(i) + 1] = at::zeros({1, i < 3 ? 256 : i < 6 ? 128 : 64, lh << (i / 3), lw << (i / 3)}, fo.dtype(at::kHalf));
        int64_t done = 0;
        at::Tensor gain, lift;
        for (int64_t i = 0; i < total; i += DECODED) {
            at::Tensor piece = z.slice(0, i, std::min(i + DECODED, total));
            if (const int64_t over = DECODED - piece.size(0); over > 0) piece = at::cat({piece, piece.slice(0, -1).expand({over, -1, -1, -1})});
            in[0] = piece.contiguous();
            std::vector<at::Tensor> out = w->decode->run(in);
            for (size_t k = 1; k < 10; k++) in[k] = out.at(k).contiguous();
            at::Tensor px = out[0].to(at::kFloat);
            if (!i) px = px.slice(0, 3);
            if (starts) {
                if (!i) {
                    const at::Tensor a = px.slice(0, 0, 1), b = px.slice(0, 1);
                    gain = (a.std({0, 2, 3}, true, true) / b.std({0, 2, 3}, true, true).clamp_min(1e-4)).clamp(0.75, 1.33);
                    lift = a.mean({0, 2, 3}, true) - gain * b.mean({0, 2, 3}, true);
                }
                const at::Tensor as_made = px;
                px = (px * gain + lift).clamp(0, 1);
                if (!i) px.slice(0, 0, 1).copy_(as_made.slice(0, 0, 1));
            }
            px = (px * 255).round().to(at::kByte).permute({0, 2, 3, 1});
            const int64_t k = std::min(px.size(0), frames - done);
            px = px.slice(0, 0, k).contiguous().to(at::kCPU);
            if (all) memcpy(all.get() + done * per, px.data_ptr<uint8_t>(), static_cast<size_t>(k * per));
            if (pictures) pictures(ctx, px.data_ptr<uint8_t>(), static_cast<int>(k));
            done += k;
        }
        if (done != frames) throw std::runtime_error("the decoding made another number of pictures than the clip has");
        lap(2);
        if (ms) ms[3] = ms_since(t_all);
        if (rgb) *rgb = all.release();
        c10::cuda::CUDACachingAllocator::emptyCache();
        return 0;
    } catch (const std::exception &e) {
        snprintf(why, why_len, "Wan 2.2 could not film it: %s", e.what());
        c10::cuda::CUDACachingAllocator::emptyCache();
        return -1;
    }
}

size_t wan_card_bytes(const agt_wan *w) { return w->card_bytes; }
void wan_close(agt_wan *w) { delete w; }

}

extern "C" __attribute__((visibility("default"))) const agt_wan_api *agt_wan_api_get(void) {
    static const agt_wan_api A = {wan_open, wan_film, wan_card_bytes, wan_close};
    return &A;
}
