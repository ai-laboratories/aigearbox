#include "../include/aigearbox/video.h"
#include "speak_torch.h"
#include "stfile.h"
#include "json.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include "torch_parts.h"
#include "torch_ram.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/csrc/jit/serialization/pickle.h>
#include <torch/library.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using Loader = torch::inductor::AOTIModelPackageLoader;

static at::Tensor widen_op(const at::Tensor &w) { return w.to(at::kBFloat16); }
static at::Tensor widen16_op(const at::Tensor &w) { return w.to(at::kHalf); }
TORCH_LIBRARY_FRAGMENT(aigearbox, m) {
    m.def("widen(Tensor w) -> Tensor");
    m.def("widen16(Tensor w) -> Tensor");
}
TORCH_LIBRARY_IMPL(aigearbox, CompositeExplicitAutograd, m) {
    m.impl("widen", widen_op);
    m.impl("widen16", widen16_op);
}

namespace {

constexpr float TIMESTEPS[] = {1000.0f, 993.0f, 987.0f, 981.0f, 975.0f, 909.0f, 725.0f, 0.03f};
constexpr int STEPS = 8, IDS = 256, CHANNELS = 128;
constexpr double DECODE_T = 0.05, DECODE_NOISE = 0.025;
constexpr int64_t ONE_PASS_LAT = 33, WINDOW_LAT = 32, OVERLAP_LAT = 3;
constexpr double COND_STRENGTH = 0.5, ADAIN = 1.0;

}

struct agt_ltx {
    int card = 0;
    std::string code;
    files_t files;
    std::unique_ptr<Loader> reader, transformer, decoder;
    std::unique_ptr<Loader> encoder;
    at::Tensor latents_mean, latents_std, latents_mean16, latents_std16;
    size_t card_bytes = 0, reader_bytes = 0;
    size_t ram_left = 0;
};

static std::unique_ptr<Loader> part_open(agt_ltx *l, const std::string &name, std::map<std::string, at::Tensor> *extra,
                                         size_t *bytes) {
    const size_t free0 = card_free();
    std::unique_ptr<Loader> L;
    {
        const size_t ram0 = agt_ram_now();
        agt_ram_scope ram(l->ram_left > 0);
        L = std::make_unique<Loader>(l->code + "/" + name + ".pt2");
        const size_t in_ram = agt_ram_now() - ram0;
        l->ram_left = in_ram >= l->ram_left ? 0 : l->ram_left - in_ram;
        if (in_ram)
            fprintf(stderr, "aigearbox: LTX-Video's %s holds its %.2f GiB of weights in the computer's memory, the card reading them there "
                            "(ruling 31)\n", name.c_str(), static_cast<double>(in_ram) / (1u << 30));
    }
    const std::map<std::string, weight_t> names = map_read(l->code + "/" + name + ".json");
    c10::IValue made;
    if (std::ifstream(l->code + "/" + name + ".consts.pt")) made = torch::jit::pickle_load(file_bytes(l->code + "/" + name + ".consts.pt"));
    std::unordered_map<std::string, at::Tensor> given;
    for (const std::string &f : L->get_constant_fqns()) {
        const auto i = names.find(f);
        if (i != names.end()) given[f] = weight_of(l->files, i->second);
        else if (made.isGenericDict() && made.toGenericDict().contains(f)) given[f] = made.toGenericDict().at(f).toTensor().contiguous();
        else throw std::runtime_error(f + " (" + name + ") is neither in the model's files nor made by its code");
    }
    if (const char *dump = getenv("AG_FILM_DUMP"); dump && *dump) {
        std::ofstream f(std::string(dump) + "/" + name + "_weights.txt");
        f.precision(17);
        for (const auto &w : given)
            f << w.first << " " << c10::toString(w.second.scalar_type()) << " " << w.second.to(at::kDouble).sum().item<double>() << "\n";
    }
    L->load_constants(given, false, true);
    if (extra)
        for (const auto &n : names)
            if (!given.count(n.first)) (*extra)[n.first] = weight_of(l->files, n.second);
    *bytes = free0 - card_free();
    return L;
}

static agt_ltx *ltx_open(const char *code_dir, const char *model, const char *companions, int card, char *why, size_t why_len) {
    try {
        int count = 0;
        const cudaError_t ce = cudaGetDeviceCount(&count);
        if (ce != cudaSuccess || card >= count) {
            snprintf(why, why_len, "PyTorch's CUDA finds no card %d (%d cards: %s)", card, count, cudaGetErrorString(ce));
            return nullptr;
        }
        c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(card));
        const at::Device dev(at::kCUDA, static_cast<c10::DeviceIndex>(card));
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, card) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, card) != cudaSuccess)
            throw std::runtime_error("the card " + std::to_string(card) + " is not there");
        const std::string arch = "sm_" + std::to_string(major) + std::to_string(minor);
        auto l = std::make_unique<agt_ltx>();
        l->card = card;
        l->code = std::string(code_dir) + "/" + arch;
        if (!std::ifstream(l->code + "/transformer.pt2")) {
            snprintf(why, why_len, "LTX-Video's code is not built for this card's architecture (%s): %s has no transformer.pt2", arch.c_str(),
                     l->code.c_str());
            return nullptr;
        }
        l->files.model = model, l->files.companions = companions ? companions : "";
        l->ram_left = agt_ram_asked();
        at::NoGradGuard ng;
        size_t b = 0;
        l->reader = part_open(l.get(), "reader", nullptr, &l->reader_bytes);
        std::map<std::string, at::Tensor> extra;
        l->decoder = part_open(l.get(), "decoder", &extra, &b);
        l->card_bytes += b;
        if (std::ifstream(l->code + "/encoder.pt2")) {
            l->encoder = part_open(l.get(), "encoder", nullptr, &b);
            l->card_bytes += b;
        }
        l->transformer = part_open(l.get(), "transformer", nullptr, &b);
        l->card_bytes += b + l->reader_bytes;
        if (!extra.count("latents_mean") || !extra.count("latents_std")) throw std::runtime_error("the decoder's map has no latents' mean");
        l->latents_mean = extra["latents_mean"].to(dev, at::kFloat).view({1, -1, 1, 1, 1});
        l->latents_std = extra["latents_std"].to(dev, at::kFloat).view({1, -1, 1, 1, 1});
        l->latents_mean16 = extra["latents_mean"].to(dev, at::kBFloat16).view({1, -1, 1, 1, 1});
        l->latents_std16 = extra["latents_std"].to(dev, at::kBFloat16).view({1, -1, 1, 1, 1});
        l->files.open.clear();
        return l.release();
    } catch (const std::exception &e) {
        snprintf(why, why_len, "LTX-Video could not be opened: %s", e.what());
        return nullptr;
    }
}

static at::Tensor blend(const at::Tensor &a, at::Tensor b, int64_t dim, int64_t n) {
    n = std::min({a.size(dim), b.size(dim), n});
    for (int64_t x = 0; x < n; x++) {
        at::Tensor bx = b.select(dim, x);
        bx.copy_(a.select(dim, a.size(dim) - n + x) * (1.0 - static_cast<double>(x) / n) + bx * (static_cast<double>(x) / n));
    }
    return b;
}

static at::Tensor first(const std::vector<at::Tensor> &r) { return r.at(0); }

static at::Tensor velocity(Loader &tr, const std::vector<at::Tensor> &in) {
    at::globalContext().setAllowFP16AccumulationCuBLAS(true);
    at::Tensor v = first(tr.run(in));
    if (!at::isfinite(v).all().item<bool>()) {
        if (getenv("AG_FILM_TIMES")) fprintf(stderr, "AG_FILM_TIMES a step left float16's range: made again with float32 sums\n");
        at::globalContext().setAllowFP16AccumulationCuBLAS(false);
        v = first(tr.run(in));
    }
    at::globalContext().setAllowFP16AccumulationCuBLAS(false);
    return v;
}

static at::Tensor tiles(Loader &dec, const at::Tensor &z, const at::Tensor &temb) {
    using at::indexing::Slice;
    const int64_t rows_n = z.size(3), cols_n = z.size(4);
    std::vector<std::vector<at::Tensor>> rows;
    for (int64_t i = 0; i < rows_n; i += 14) {
        std::vector<at::Tensor> row;
        for (int64_t j = 0; j < cols_n; j += 14)
            row.push_back(first(dec.run({z.index({Slice(), Slice(), Slice(), Slice(i, i + 16), Slice(j, j + 16)}).contiguous(), temb})));
        rows.push_back(std::move(row));
    }
    std::vector<at::Tensor> out;
    for (size_t i = 0; i < rows.size(); i++) {
        std::vector<at::Tensor> line;
        for (size_t j = 0; j < rows[i].size(); j++) {
            at::Tensor tile = rows[i][j];
            if (i > 0) tile = blend(rows[i - 1][j], tile, 3, 64);
            if (j > 0) tile = blend(rows[i][j - 1], tile, 4, 64);
            line.push_back(tile.index({Slice(), Slice(), Slice(), Slice(0, 448), Slice(0, 448)}));
        }
        out.push_back(at::cat(line, 4));
    }
    return at::cat(out, 3).index({Slice(), Slice(), Slice(), Slice(0, rows_n * 32), Slice(0, cols_n * 32)});
}

struct tiling_t {
    int64_t k, s;
    bool tiled;
};

struct sink_t {
    unsigned char *all = nullptr;
    void (*pictures)(void *ctx, const unsigned char *rgb, int n) = nullptr;
    void *ctx = nullptr;
};

static void decode_stream(Loader &dec, const at::Tensor &z, const at::Tensor &temb, const tiling_t &t, const sink_t &sk, int64_t total,
                          int64_t per) {
    using at::indexing::Slice;
    const int64_t nf = z.size(2);
    int64_t at = 0;
    at::Tensor prev;
    for (int64_t i = 0; i < nf && at < total; i += t.s) {
        const at::Tensor piece = z.index({Slice(), Slice(), Slice(i, i + t.k + 1)});
        at::Tensor d = t.tiled ? tiles(dec, piece, temb) : first(dec.run({piece.contiguous(), temb}));
        if (i > 0) d = d.index({Slice(), Slice(), Slice(0, -1)});
        at::Tensor keep;
        if (prev.defined()) d = blend(prev, d, 2, 8 * (t.k - t.s)), keep = d.index({Slice(), Slice(), Slice(0, 8 * t.s)});
        else keep = d.index({Slice(), Slice(), Slice(0, 8 * t.s + 1)});
        prev = d;
        const int64_t k = std::min<int64_t>(keep.size(2), total - at);
        if (k <= 0) continue;
        const at::Tensor px = ((keep.index({Slice(), Slice(), Slice(0, k)}) / 2 + 0.5).clamp(0, 1)[0].permute({1, 2, 3, 0}).to(at::kFloat) * 255)
                                  .round().to(at::kByte).to(at::kCPU).contiguous();
        if (sk.all) memcpy(sk.all + at * per, px.data_ptr<uint8_t>(), static_cast<size_t>(k * per));
        if (sk.pictures) sk.pictures(sk.ctx, px.data_ptr<uint8_t>(), static_cast<int>(k));
        at += k;
    }
    if (at != total) throw std::runtime_error("the decoding made fewer pictures than the clip has");
}

static at::Tensor pack(const at::Tensor &t) {
    return t.reshape({1, t.size(1), t.size(2), 1, t.size(3), 1, t.size(4), 1}).permute({0, 2, 4, 6, 1, 3, 5, 7}).flatten(4, 7).flatten(1, 3);
}
static at::Tensor unpack(const at::Tensor &t, int64_t f, int64_t h, int64_t w) {
    return t.reshape({1, f, h, w, t.size(2), 1, 1, 1}).permute({0, 4, 1, 5, 2, 6, 3, 7}).reshape({1, t.size(2), f, h, w});
}

static at::Tensor places(int64_t f, int64_t h, int64_t w, const at::Device &dev) {
    const auto lo = at::TensorOptions().dtype(at::kLong).device(dev);
    const std::vector<at::Tensor> grid = at::meshgrid({at::arange(f, lo), at::arange(h, lo), at::arange(w, lo)}, "ij");
    at::Tensor c = at::stack({grid[0] * 8, grid[1] * 32, grid[2] * 32}, 0).reshape({1, 3, -1});
    c.select(1, 0).copy_((c.select(1, 0) + 1 - 8).clamp_min(0));
    return c;
}

static at::Tensor place_at(int64_t lh, int64_t lw, int64_t frame, const at::Device &dev) {
    at::Tensor c = places(1, lh, lw, dev).clone();
    c.select(1, 0).add_(frame);
    return c;
}

static at::Tensor adain(const at::Tensor &cur, const at::Tensor &ref, double factor) {
    const at::Tensor eps = at::scalar_tensor(1e-6, cur.options());
    const at::Tensor mu_c = cur.mean({2, 3, 4}, true), sd_c = cur.std({2, 3, 4}, true, true);
    const at::Tensor mu_r = ref.mean({2, 3, 4}, true).to(cur.dtype()), sd_r = ref.std({2, 3, 4}, true, true).to(cur.dtype());
    const at::Tensor mu = (1.0 - factor) * mu_c + factor * mu_r;
    const at::Tensor sd = ((1.0 - factor) * sd_c + factor * sd_r).clamp_min(static_cast<double>(1e-6f));
    return (cur - mu_c) / (sd_c + eps) * sd + mu;
}

static at::Tensor encode_moments(Loader &enc, const at::Tensor &x) {
    using at::indexing::Slice;
    const int64_t H = x.size(3), W = x.size(4);
    if (H <= 512 && W <= 512) return first(enc.run({x.contiguous()}));
    constexpr int64_t TILE = 512, STRIDE = 448, LT = TILE / 32, LS = STRIDE / 32;
    std::vector<std::vector<at::Tensor>> rows;
    for (int64_t i = 0; i < H; i += STRIDE) {
        std::vector<at::Tensor> row;
        for (int64_t j = 0; j < W; j += STRIDE)
            row.push_back(first(enc.run({x.index({Slice(), Slice(), Slice(), Slice(i, i + TILE), Slice(j, j + TILE)}).contiguous()})));
        rows.push_back(std::move(row));
    }
    std::vector<at::Tensor> out;
    for (size_t i = 0; i < rows.size(); i++) {
        std::vector<at::Tensor> rr;
        for (size_t j = 0; j < rows[i].size(); j++) {
            at::Tensor t = rows[i][j];
            if (i > 0) t = blend(rows[i - 1][j], t, 3, LT - LS);
            if (j > 0) t = blend(rows[i][j - 1], t, 4, LT - LS);
            rr.push_back(t.index({Slice(), Slice(), Slice(), Slice(0, LS), Slice(0, LS)}));
        }
        out.push_back(at::cat(rr, 4));
    }
    return at::cat(out, 3).index({Slice(), Slice(), Slice(), Slice(0, H / 32), Slice(0, W / 32)});
}

static at::Tensor start_latent(agt_ltx *l, const unsigned char *rgb, int sw, int sh, int width, int height, at::Generator &gen,
                               const at::Device &dev) {
    if (!l->encoder)
        throw std::runtime_error("this device's LTX-Video has no encoder for its card, so it films from words alone: its programs are older "
                                 "than a clip started from a picture");
    float table[256];
    for (int v = 0; v < 256; v++) table[v] = 2.0f * (static_cast<float>(v) / 255.0f) - 1.0f;
    const at::Tensor lut = at::from_blob(table, {256}, at::TensorOptions().dtype(at::kFloat)).to(dev);
    const at::Tensor bytes = at::from_blob(const_cast<unsigned char *>(rgb), {sh, sw, 3}, at::TensorOptions().dtype(at::kByte)).to(dev);
    at::Tensor px = lut.index({bytes.to(at::kLong)}).permute({2, 0, 1}).unsqueeze(0);
    if (sw != width || sh != height)
        px = at::_upsample_bicubic2d_aa((px + 1.0) / 2.0, {height, width}, false, std::nullopt, std::nullopt).clamp(0, 1) * 2.0 - 1.0;
    const at::Tensor x = px.to(at::kBFloat16).unsqueeze(2).contiguous();
    const at::Tensor h = encode_moments(*l->encoder, x);
    if (const char *dump = getenv("AG_FILM_DUMP"); dump && *dump) {
        for (const auto &[t, name] : {std::pair<at::Tensor, const char *>{x, "cond_input.f32"}, {h, "cond_moments.f32"}}) {
            const at::Tensor c = t.to(at::kFloat).to(at::kCPU).contiguous();
            std::ofstream f(std::string(dump) + "/" + name, std::ios::binary);
            f.write(static_cast<const char *>(c.data_ptr()), static_cast<std::streamsize>(c.nbytes()));
        }
    }
    const std::vector<at::Tensor> mv = h.chunk(2, 1);
    const at::Tensor stdv = (0.5 * mv[1].clamp(-30.0, 20.0)).exp();
    const at::Tensor smp = at::randn(mv[0].sizes(), gen, mv[0].options());
    at::Tensor cond = ((mv[0] + stdv * smp - l->latents_mean16) * 1.0 / l->latents_std16).to(at::kFloat);
    if (const char *given = getenv("AG_FILM_COND"); given && *given) {
        const std::vector<char> b = file_bytes(given);
        if (b.size() != static_cast<size_t>(cond.numel()) * 4) throw std::runtime_error("AG_FILM_COND is not [1, 128, 1, H/32, W/32] in float32");
        cond = at::from_blob(const_cast<char *>(b.data()), cond.sizes(), at::TensorOptions().dtype(at::kFloat)).to(dev).clone();
    }
    return cond;
}

static at::Tensor overlap_fuse(const at::Tensor &prev, const at::Tensor &nw, int64_t n) {
    using at::indexing::Slice;
    if (n <= 1) return at::cat({prev, nw}, 2);
    const at::Tensor a = at::linspace(1, 0, n + 2, prev.options()).index({Slice(1, -1)}).reshape({1, 1, n, 1, 1});
    const at::Tensor blended = a * prev.index({Slice(), Slice(), Slice(-n, at::indexing::None)}) + (1 - a) * nw.index({Slice(), Slice(), Slice(0, n)});
    return at::cat({prev.index({Slice(), Slice(), Slice(0, -n)}), blended, nw.index({Slice(), Slice(), Slice(n, at::indexing::None)})}, 2);
}

static int ltx_film(agt_ltx *l, const int32_t *ids, int n, int width, int height, int frames, int fps, uint64_t seed,
                    const ag_film_picture *pics, int n_pics, void (*progress)(void *ctx, int done, int of), void (*pictures)(void *ctx, const unsigned char *rgb, int n), void *ctx,
                    unsigned char **rgb, double *ms, char *why, size_t why_len) {
    using at::indexing::Slice;
    if (rgb) *rgb = nullptr;
    try {
        if (width % 32 || height % 32 || width < 64 || height < 64 || (frames - 1) % 8 || frames < 9 || fps < 1 || n < 1 || n > IDS)
            throw std::runtime_error("a clip is asked in blocks of 32 pixels, 8k + 1 pictures, and 1 to 256 ids");
        c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(l->card));
        at::NoGradGuard no_grad;
        const at::Device dev(at::kCUDA, static_cast<c10::DeviceIndex>(l->card));
        auto sync = [&]() { c10::cuda::getCurrentCUDAStream().synchronize(); };
        const int64_t nf = (frames - 1) / 8 + 1, lh = height / 32, lw = width / 32;
        auto t0 = std::chrono::steady_clock::now(), t_all = t0;

        std::vector<int64_t> id(IDS, 0);
        for (int i = 0; i < n; i++) id[static_cast<size_t>(i)] = ids[i];
        const at::Tensor x_ids = at::tensor(id, at::kLong).view({1, IDS}).to(dev);
        const at::Tensor mask = (at::arange(IDS, at::TensorOptions().dtype(at::kLong)) < n).view({1, IDS}).to(dev);
        at::Tensor pe = first(l->reader->run({x_ids, mask}));
        const char *given_states = getenv("AG_FILM_STATES"), *dump = getenv("AG_FILM_DUMP");
        if (given_states && *given_states) {
            const std::vector<char> b = file_bytes(given_states);
            if (b.size() != static_cast<size_t>(pe.numel()) * 2) throw std::runtime_error("AG_FILM_STATES is not [1, 256, 4096] in bfloat16");
            pe = at::from_blob(const_cast<char *>(b.data()), pe.sizes(), at::TensorOptions().dtype(at::kBFloat16)).to(dev).clone();
        }
        auto dump_f32 = [&](const at::Tensor &t, const std::string &name) {
            if (!dump || !*dump) return;
            const at::Tensor c = t.to(at::kFloat).to(at::kCPU).contiguous();
            std::ofstream f(std::string(dump) + "/" + name, std::ios::binary);
            f.write(static_cast<const char *>(c.data_ptr()), static_cast<std::streamsize>(c.nbytes()));
        };
        if (ms) sync(), ms[0] = ms_since(t0), t0 = std::chrono::steady_clock::now();

        const auto fo = at::TensorOptions().dtype(at::kFloat).device(dev);
        auto generator = [&](uint64_t sd) {
            at::Generator gn = at::cuda::detail::createCUDAGenerator(static_cast<c10::DeviceIndex>(l->card));
            std::lock_guard<std::mutex> lock(gn.mutex());
            gn.set_current_seed(sd);
            return gn;
        };
        at::Generator gen = generator(seed);
        at::Tensor zl;
        if (nf <= ONE_PASS_LAT) {
            at::Tensor noise = at::randn({1, CHANNELS, nf, lh, lw}, gen, fo);
            std::vector<at::Tensor> before, at_frames;
            int64_t held_n = 0;
            for (int p = 0; p < n_pics; p++) {
                const at::Tensor cond = start_latent(l, pics[p].rgb, pics[p].w, pics[p].h, width, height, gen, dev);
                held_n += lh * lw;
                if (pics[p].frame == 0) { noise.index_put_({Slice(), Slice(), Slice(0, 1)}, cond); continue; }
                at::randn(cond.sizes(), gen, fo);
                before.push_back(pack(cond)), at_frames.push_back(place_at(lh, lw, pics[p].frame, dev));
            }
            const int64_t extra = static_cast<int64_t>(before.size()) * lh * lw;
            before.push_back(pack(noise)), at_frames.push_back(places(nf, lh, lw, dev));
            at::Tensor lat = at::cat(before, 1);
            const at::Tensor held = held_n ? lat.index({Slice(), Slice(0, held_n)}).clone() : at::Tensor();
            at::Tensor coords = at::cat(at_frames, 2).to(at::kFloat);
            coords.select(1, 0).mul_(1.0 / fps);
            const int steps = getenv("AG_FILM_ALL_STEPS") ? STEPS : STEPS - 1;
            for (int i = 0; i < steps; i++) {
                at::Tensor ts = at::full({1, lat.size(1)}, TIMESTEPS[i], fo);
                if (held_n) ts.index_put_({Slice(), Slice(0, held_n)}, 0.0f);
                const at::Tensor v = velocity(*l->transformer, {lat.to(at::kBFloat16).contiguous(), pe, mask, ts.contiguous(), coords.contiguous()});
                const float next = i + 1 < STEPS ? TIMESTEPS[i + 1] / 1000.0f : 0.0f;
                const at::Tensor dt = (ts / 1000).unsqueeze(-1) - at::scalar_tensor(next, fo);
                lat = lat + dt * v.neg();
                if (held_n) lat.index_put_({Slice(), Slice(0, held_n)}, held);
                dump_f32(lat, "step" + std::to_string(i) + ".f32");
                if (progress) progress(ctx, i + 1, steps);
            }
            zl = unpack(lat.index({Slice(), Slice(extra, at::indexing::None)}), nf, lh, lw);
        } else {
            std::vector<float> sig, tt;
            for (int i = 0; i < STEPS; i++) sig.push_back(TIMESTEPS[i] / 1000.0f), tt.push_back(sig.back() * 1000.0f);
            sig.push_back(0.0f);
            std::vector<std::pair<int64_t, int64_t>> windows;
            for (int64_t st = 0;; st += WINDOW_LAT - OVERLAP_LAT) {
                const int64_t en = std::min(st + WINDOW_LAT, nf);
                windows.emplace_back(st, en);
                if (en == nf) break;
            }
            const int of = static_cast<int>(windows.size()) * (STEPS - 1);
            int done = 0;
            at::Tensor out, first_w;
            std::vector<at::Tensor> conds;
            for (int p = 0; p < n_pics; p++) conds.push_back(start_latent(l, pics[p].rgb, pics[p].w, pics[p].h, width, height, gen, dev));
            for (size_t wi = 0; wi < windows.size(); wi++) {
                const int64_t w0 = windows[wi].first, T = windows[wi].second - w0;
                at::Tensor m5 = at::ones({1, 1, T, lh, lw}, fo), lat5 = at::zeros({1, CHANNELS, T, lh, lw}, fo);
                int64_t k = 0;
                if (wi > 0) {
                    k = std::min<int64_t>(OVERLAP_LAT, out.size(2));
                    lat5 = at::cat({lat5, out.index({Slice(), Slice(), Slice(-k, at::indexing::None)})}, 2);
                    m5 = at::cat({m5, at::full({1, 1, k, lh, lw}, 1.0 - COND_STRENGTH, fo)}, 2);
                }
                std::vector<int64_t> stands;
                for (int p = 0; p < n_pics; p++) {
                    const int64_t at = pics[p].frame - 8 * w0;
                    if (at == 0 && wi == 0) {
                        lat5.index_put_({Slice(), Slice(), Slice(0, 1)}, conds[static_cast<size_t>(p)]);
                        m5.index_put_({Slice(), Slice(), Slice(0, 1)}, 0.0f);
                    } else if (at > 0 && at <= 8 * (T - 1)) {
                        lat5 = at::cat({lat5, conds[static_cast<size_t>(p)]}, 2), m5 = at::cat({m5, at::zeros({1, 1, 1, lh, lw}, fo)}, 2);
                        stands.push_back(at);
                    }
                }
                at::Generator wg = generator(seed + static_cast<uint64_t>(w0));
                const at::Tensor rnd = at::randn(lat5.sizes(), wg, fo);
                const at::Tensor lat_p = pack(lat5), m = pack(m5);
                at::Tensor x = pack(rnd * m5 + (1 - m5) * lat5);
                std::vector<at::Tensor> where = {places(T, lh, lw, dev)};
                if (k) where.push_back(places(k, lh, lw, dev));
                for (const int64_t at : stands) where.push_back(place_at(lh, lw, at, dev));
                at::Tensor coords = at::cat(where, 2).to(at::kFloat);
                coords.select(1, 0).mul_(1.0 / fps);
                for (int i = 0; i + 1 < STEPS; i++) {
                    const at::Tensor t = at::scalar_tensor(tt[static_cast<size_t>(i)], fo);
                    const at::Tensor ts = (t.expand({1}).unsqueeze(1).unsqueeze(2) * m).reshape({1, -1});
                    const at::Tensor v = velocity(*l->transformer, {x.to(at::kBFloat16).contiguous(), pe, mask, ts.contiguous(), coords.contiguous()});
                    x = x * m + lat_p * (1.0 - m);
                    const at::Tensor dt = at::scalar_tensor(sig[static_cast<size_t>(i) + 1], fo) - at::scalar_tensor(sig[static_cast<size_t>(i)], fo);
                    x = (x.to(at::kFloat) + dt * v).to(v.scalar_type());
                    x = x * m + lat_p * (1.0 - m);
                    if (i == 0) dump_f32(x, "w" + std::to_string(wi) + "_step0.f32");
                    if (progress) progress(ctx, ++done, of);
                }
                at::Tensor wo = unpack(x, T + k + static_cast<int64_t>(stands.size()), lh, lw);
                dump_f32(wo, "w" + std::to_string(wi) + ".f32");
                wo = wo.index({Slice(), Slice(), Slice(0, T)});
                if (!out.defined()) {
                    out = first_w = wo;
                } else {
                    const char *pull = getenv("AG_FILM_ADAIN");
                    wo = adain(wo.index({Slice(), Slice(), Slice(1, at::indexing::None)}), first_w, pull && *pull ? atof(pull) : ADAIN);
                    const int64_t nw = wo.size(2);
                    const at::Tensor tail = out.index({Slice(), Slice(), Slice(-nw, at::indexing::None)});
                    out = at::cat({out.index({Slice(), Slice(), Slice(0, -nw)}), overlap_fuse(tail, wo, std::max<int64_t>(OVERLAP_LAT - 1, 1))}, 2);
                }
            }
            dump_f32(out, "long.f32");
            zl = out;
            gen = generator(seed);
        }
        if (ms) sync(), ms[1] = ms_since(t0), t0 = std::chrono::steady_clock::now();

        at::Tensor z = zl;
        z = (z * l->latents_std / 1.0 + l->latents_mean).to(at::kBFloat16);
        const at::Tensor dn = at::randn(z.sizes(), gen, at::TensorOptions().dtype(at::kBFloat16).device(dev));
        const auto bo = at::TensorOptions().dtype(at::kBFloat16).device(dev);
        const at::Tensor temb = at::full({1}, DECODE_T, bo);
        const at::Tensor sc = at::full({1}, DECODE_NOISE, bo).view({1, 1, 1, 1, 1});
        z = (1 - sc) * z + sc * dn;
        const int64_t total = (nf - 1) * 8 + 1, per = static_cast<int64_t>(height) * width * 3;
        std::unique_ptr<unsigned char, void (*)(void *)> held(rgb ? static_cast<unsigned char *>(malloc(static_cast<size_t>(total * per))) : nullptr,
                                                               free);
        if (rgb && !held) throw std::runtime_error("no memory for the pictures");
        const sink_t sk = {held.get(), pictures, ctx};
        std::vector<tiling_t> ways = {{16, 15, false}, {8, 7, false}, {4, 3, false}, {2, 1, true}};
        const char *asked = getenv("AG_FILM_TILES");
        int ak = 0, as = 0, at_ = 0;
        if (asked && sscanf(asked, "%d:%d:%d", &ak, &as, &at_) == 3 && ak >= 1 && as >= 1 && as <= ak) ways = {{ak, as, at_ != 0}};
        c10::cuda::CUDACachingAllocator::emptyCache();
        const double scale = static_cast<double>(height) * width / (512.0 * 768.0);
        size_t first_way = 0;
        for (; first_way + 1 < ways.size(); first_way++)
            if ((0.164 * static_cast<double>(ways[first_way].k) + 2.0) * scale * (1u << 30) < static_cast<double>(card_free())) break;
        for (size_t w = first_way;; w++) {
            try {
                decode_stream(*l->decoder, z, temb, ways[w], sk, total, per);
                if (getenv("AG_FILM_TIMES"))
                    fprintf(stderr, "AG_FILM_TIMES decoded in windows of %lld latent frames every %lld, %s\n", static_cast<long long>(ways[w].k + 1),
                            static_cast<long long>(ways[w].s), ways[w].tiled ? "tiled" : "whole pictures");
                break;
            } catch (const c10::OutOfMemoryError &) {
                if (w + 1 >= ways.size()) throw;
                c10::cuda::CUDACachingAllocator::emptyCache();
                if (pictures) pictures(ctx, nullptr, 0);
            }
        }
        if (ms) ms[2] = ms_since(t0), ms[3] = ms_since(t_all);
        if (rgb) *rgb = held.release();
        return 0;
    } catch (const std::exception &e) {
        snprintf(why, why_len, "LTX-Video could not film it: %s", e.what());
        return -1;
    }
}

static size_t ltx_card_bytes(const agt_ltx *l) { return l->card_bytes; }

static void ltx_close(agt_ltx *l) { delete l; }

extern "C" __attribute__((visibility("default"))) const agt_ltx_api *agt_ltx_api_get(void) {
    static const agt_ltx_api A = {ltx_open, ltx_film, ltx_card_bytes, ltx_close};
    return &A;
}
