#include "separate_torch.h"
#include "torchfile.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/csrc/jit/serialization/pickle.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using Loader = torch::inductor::AOTIModelPackageLoader;

namespace {

void say(char *why, size_t n, const std::string &s) {
    if (why && n) snprintf(why, n, "%s", s.c_str());
}

std::string file_text(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error(path + " could not be read");
    std::ostringstream s;
    s << f.rdbuf();
    return s.str();
}

long map_number(const std::string &j, const std::string &key) {
    const size_t at = j.find("\"" + key + "\":");
    if (at == std::string::npos) throw std::runtime_error("the program's map has no " + key);
    return std::strtol(j.c_str() + at + key.size() + 3, nullptr, 10);
}

std::string map_sources(const std::string &j) {
    const size_t at = j.find("\"sources\":");
    if (at == std::string::npos) throw std::runtime_error("the program's map names no parts");
    const size_t open = j.find('[', at), close = j.find(']', at);
    std::string out, in = j.substr(open + 1, close - open - 1);
    for (size_t p = 0; (p = in.find('"', p)) != std::string::npos;) {
        const size_t q = in.find('"', p + 1);
        out += (out.empty() ? "" : " ") + in.substr(p + 1, q - p - 1);
        p = q + 1;
    }
    return out;
}

struct model_t {
    std::unique_ptr<Loader> prog;
    std::string parts;
    int n_parts = 0, segment = 0, nfft = 0, hop = 0, frames = 0;
    size_t bytes = 0;
};

}

struct agt_demucs {
    int card = 0;
    model_t m[2];
};

namespace {

void open_one(model_t &m, const std::string &file, const std::string &dir, const std::string &name, const at::Device &dev) {
    const std::string map = file_text(dir + "/" + name + ".map.json");
    m.parts = map_sources(map);
    m.n_parts = 1;
    for (char c : m.parts) m.n_parts += c == ' ';
    m.segment = static_cast<int>(map_number(map, "segment_samples"));
    m.nfft = static_cast<int>(map_number(map, "nfft"));
    m.hop = static_cast<int>(map_number(map, "hop"));
    m.frames = static_cast<int>(map_number(map, "frames"));
    m.prog = std::make_unique<Loader>(dir + "/" + name + ".pt2");
    ag_torch_file f{};
    char why[512];
    if (ag_torch_open(file.c_str(), &f, why, sizeof(why)) != 0) throw std::runtime_error(why);
    std::unordered_map<std::string, at::Tensor> w;
    for (int i = 0; i < f.n; i++) {
        const ag_torch_tensor &t = f.t[i];
        std::vector<int64_t> sizes(static_cast<size_t>(t.n_dims));
        for (int d = 0; d < t.n_dims; d++) sizes[static_cast<size_t>(d)] = t.ne[t.n_dims - 1 - d];
        const at::ScalarType ty = t.type == AG_TORCH_F32 ? at::kFloat : t.type == AG_TORCH_F16 ? at::kHalf : at::kBFloat16;
        std::string key = t.name;
        if (key.rfind("state.", 0) == 0) key = key.substr(6);
        w[key] = at::from_blob(const_cast<void *>(t.data), sizes, at::TensorOptions().dtype(ty));
    }
    const c10::IValue own_v = torch::jit::pickle_load([&] {
        const std::string b = file_text(dir + "/" + name + ".consts.pt");
        return std::vector<char>(b.begin(), b.end());
    }());
    const auto own = own_v.toGenericDict();
    std::unordered_map<std::string, at::Tensor> consts;
    for (const std::string &fq : m.prog->get_constant_fqns()) {
        at::Tensor t;
        const auto i = w.find(fq);
        if (i != w.end()) t = i->second.to(dev).to(at::kFloat).contiguous();
        else if (own.contains(fq)) t = own.at(fq).toTensor().to(dev).contiguous();
        else {
            ag_torch_close(&f);
            throw std::runtime_error(fq + " is neither in " + file + " nor made by Demucs' code");
        }
        m.bytes += t.nbytes();
        consts.emplace(fq, t);
    }
    ag_torch_close(&f);
    m.prog->load_constants(consts, false, true);
}

at::Tensor spec_of(const model_t &m, const at::Tensor &x) {
    const int64_t hl = m.hop, L = x.size(-1), le = (L + hl - 1) / hl, pad = hl / 2 * 3;
    at::Tensor xp = at::reflection_pad1d(x, {pad, pad + le * hl - L});
    const auto other = xp.sizes().vec();
    at::Tensor flat = xp.reshape({-1, xp.size(-1)});
    at::Tensor z = at::stft(flat, m.nfft, hl, m.nfft, at::hann_window(m.nfft, flat.options()), true, "reflect", true, std::nullopt, true);
    z = z.view({other[0], other[1], z.size(-2), z.size(-1)});
    z = z.slice(-2, 0, z.size(-2) - 1);
    return z.slice(-1, 2, 2 + le);
}

at::Tensor ispec_of(const model_t &m, const at::Tensor &z, int64_t length) {
    const int64_t hl = m.hop, pad = hl / 2 * 3, le = hl * ((length + hl - 1) / hl) + 2 * pad;
    at::Tensor zz = at::constant_pad_nd(z, {0, 0, 0, 1});
    zz = at::constant_pad_nd(zz, {2, 2});
    const auto other = zz.sizes().vec();
    const int64_t freqs = zz.size(-2), frames = zz.size(-1), n_fft = 2 * freqs - 2;
    at::Tensor flat = zz.reshape({-1, freqs, frames});
    at::Tensor x = at::istft(flat, n_fft, hl, n_fft, at::hann_window(n_fft, flat.options().dtype(at::kFloat)), true, true, std::nullopt, le, false);
    std::vector<int64_t> shape(other.begin(), other.end() - 2);
    shape.push_back(x.size(-1));
    x = x.view(shape);
    return x.slice(-1, pad, pad + length);
}

at::Tensor forward(const model_t &m, const at::Tensor &mix) {
    const at::Tensor z = spec_of(m, mix);
    const int64_t B = z.size(0), C = z.size(1), Fr = z.size(2), T = z.size(3);
    const at::Tensor mag = at::view_as_real(z).permute({0, 1, 4, 2, 3}).reshape({B, C * 2, Fr, T});
    std::vector<at::Tensor> outs = m.prog->run({mix.contiguous(), mag.contiguous()});
    const at::Tensor x = outs[0], xt = outs[1];
    const int64_t S = x.size(1);
    at::Tensor zout = x.view({B, S, -1, 2, Fr, T}).permute({0, 1, 2, 4, 5, 3});
    zout = at::view_as_complex(zout.contiguous());
    return xt + ispec_of(m, zout, mix.size(-1));
}

}

extern "C" {

__attribute__((visibility("default"))) agt_demucs *agt_demucs_open(const char *file4, const char *file6, const char *programs, int card,
                                                                   char *why, size_t why_len) {
    try {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || card >= count) { say(why, why_len, "PyTorch's CUDA finds no card " + std::to_string(card)); return nullptr; }
        c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(card));
        const at::Device dev(at::kCUDA, static_cast<c10::DeviceIndex>(card));
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, card);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, card);
        const std::string arch = "sm_" + std::to_string(major) + std::to_string(minor), dir = std::string(programs) + "/" + arch;
        if (!std::ifstream(dir + "/htdemucs.pt2")) {
            say(why, why_len, "Demucs' code is not built for this card's architecture (" + arch + "): " + dir + " has no htdemucs.pt2");
            return nullptr;
        }
        auto d = std::make_unique<agt_demucs>();
        d->card = card;
        open_one(d->m[0], file4, dir, "htdemucs", dev);
        if (file6 && *file6) open_one(d->m[1], file6, dir, "htdemucs_6s", dev);
        return d.release();
    } catch (const std::exception &e) {
        say(why, why_len, std::string("Demucs could not be opened: ") + e.what());
        return nullptr;
    }
}

__attribute__((visibility("default"))) void agt_demucs_close(agt_demucs *d) { delete d; }

__attribute__((visibility("default"))) const char *agt_demucs_parts(agt_demucs *d, int six) {
    return d && d->m[six ? 1 : 0].prog ? d->m[six ? 1 : 0].parts.c_str() : "";
}

__attribute__((visibility("default"))) size_t agt_demucs_card_bytes(agt_demucs *d) { return d ? d->m[0].bytes + d->m[1].bytes : 0; }

__attribute__((visibility("default"))) int agt_demucs_separate(agt_demucs *d, int six, const float *song, int n, float **out, int *n_parts,
                                                               char *why, size_t why_len) {
    *out = nullptr, *n_parts = 0;
    try {
        const model_t &m = d->m[six ? 1 : 0];
        if (!m.prog) { say(why, why_len, "the six-part model (guitar, piano) is not installed beside the four-part one"); return -1; }
        c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(d->card));
        const at::Device dev(at::kCUDA, static_cast<c10::DeviceIndex>(d->card));
        at::NoGradGuard ng;
        at::Tensor mix = at::from_blob(const_cast<float *>(song), {2, n}, at::kFloat).to(dev);
        const at::Tensor ref = mix.mean(0), mean = ref.mean(), std = ref.std();
        mix = (mix - mean) / std;
        mix = mix.unsqueeze(0);
        const int64_t L = m.segment, stride = static_cast<int64_t>((1.0 - 0.25) * static_cast<double>(L)), length = n;
        at::Tensor weight = at::cat({at::arange(1, L / 2 + 1, at::TensorOptions().dtype(at::kLong).device(dev)),
                                     at::arange(L - L / 2, 0, -1, at::TensorOptions().dtype(at::kLong).device(dev))});
        weight = at::pow(weight / weight.max(), 1.0);
        at::Tensor sum = at::zeros({1, m.n_parts, 2, length}, mix.options()), sum_w = at::zeros({length}, mix.options());
        for (int64_t offset = 0; offset < length; offset += stride) {
            const int64_t chunk = std::min(length - offset, L);
            const int64_t delta = L - chunk, start = offset - delta / 2, end = start + L;
            const int64_t cs = std::max<int64_t>(0, start), ce = std::min(length, end);
            const at::Tensor padded = at::constant_pad_nd(mix.slice(-1, cs, ce), {cs - start, end - ce});
            at::Tensor o = forward(m, padded);
            const int64_t dl = o.size(-1) - chunk;
            if (dl) o = o.slice(-1, dl / 2, o.size(-1) - (dl - dl / 2));
            sum.slice(-1, offset, offset + chunk) += weight.slice(0, 0, chunk) * o;
            sum_w.slice(0, offset, offset + chunk) += weight.slice(0, 0, chunk);
        }
        sum /= sum_w;
        const at::Tensor parts = (sum[0] * std + mean).contiguous().to(at::kCPU);
        const size_t bytes = static_cast<size_t>(parts.numel()) * sizeof(float);
        *out = static_cast<float *>(malloc(bytes));
        if (!*out) { say(why, why_len, "no memory for the parts"); return -1; }
        memcpy(*out, parts.data_ptr<float>(), bytes);
        *n_parts = m.n_parts;
        return 0;
    } catch (const std::exception &e) {
        say(why, why_len, std::string("Demucs could not separate the song: ") + e.what());
        return -1;
    }
}

}
