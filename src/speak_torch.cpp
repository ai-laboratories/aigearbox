#include "torch_ram.h"
#include "speak_torch.h"
#include "torchfile.h"

#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/csrc/jit/serialization/pickle.h>
#include <torch/library.h>

#include <chrono>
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

static std::mutex lstm_mu;
static std::unordered_map<const void *, std::vector<at::Tensor>> lstm_laid;

static at::Tensor lstm_op(const at::Tensor &x, at::TensorList weights, int64_t layers, bool bidirectional, bool batch_first) {
    const int64_t hidden = weights[1].size(1);
    std::vector<at::Tensor> w;
    if (x.is_cuda()) {
        std::lock_guard<std::mutex> lock(lstm_mu);
        auto it = lstm_laid.find(weights[0].data_ptr());
        if (it == lstm_laid.end()) {
            std::vector<at::Tensor> c;
            for (const at::Tensor &t : weights) c.push_back(t.clone());
            at::NoGradGuard ng;
            at::_cudnn_rnn_flatten_weight(c, 4, weights[0].size(1), 2, hidden, 0, layers, batch_first, bidirectional);
            it = lstm_laid.emplace(weights[0].data_ptr(), std::move(c)).first;
        }
        w = it->second;
    } else {
        w = weights.vec();
    }
    const at::Tensor h0 = at::zeros({layers * (bidirectional ? 2 : 1), batch_first ? x.size(0) : x.size(1), hidden}, x.options());
    return std::get<0>(at::lstm(x, {h0, h0}, w, true, layers, 0.0, false, bidirectional, batch_first));
}

TORCH_LIBRARY(aigearbox, m) { m.def("lstm(Tensor x, Tensor[] weights, int layers, bool bidirectional, bool batch_first) -> Tensor"); }
TORCH_LIBRARY_IMPL(aigearbox, CompositeExplicitAutograd, m) { m.impl("lstm", lstm_op); }

struct agt_kokoro {
    int card = 0;
    std::unique_ptr<Loader> text, voice;
    std::unordered_map<std::string, at::Tensor> weights;
    std::map<std::string, at::Tensor> voices;
    size_t card_bytes = 0;
};

static void say(char *why, size_t n, const std::string &s) {
    if (why && n) snprintf(why, n, "%s", s.c_str());
}

static std::vector<char> file_bytes(const std::string &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error(path + " could not be read");
    std::vector<char> b(static_cast<size_t>(f.tellg()));
    f.seekg(0);
    if (!f.read(b.data(), static_cast<std::streamsize>(b.size()))) throw std::runtime_error(path + " could not be read");
    return b;
}

struct file_weights_t {
    ag_torch_file f{};
    std::unordered_map<std::string, at::Tensor> w;
    explicit file_weights_t(const std::string &path) {
        char why[512];
        if (ag_torch_open(path.c_str(), &f, why, sizeof(why)) != 0) throw std::runtime_error(why);
        for (int i = 0; i < f.n; i++) {
            const ag_torch_tensor &t = f.t[i];
            std::vector<int64_t> sizes(static_cast<size_t>(t.n_dims));
            for (int d = 0; d < t.n_dims; d++) sizes[static_cast<size_t>(d)] = t.ne[t.n_dims - 1 - d];
            const at::ScalarType ty = t.type == AG_TORCH_F32 ? at::kFloat : t.type == AG_TORCH_F16 ? at::kHalf : at::kBFloat16;
            w[t.name] = at::from_blob(const_cast<void *>(t.data), sizes, at::TensorOptions().dtype(ty));
        }
    }
    ~file_weights_t() { ag_torch_close(&f); }
    file_weights_t(const file_weights_t &) = delete;
    file_weights_t &operator=(const file_weights_t &) = delete;
};

static void on_card(agt_kokoro *k, Loader &L, const std::string &consts, const std::unordered_map<std::string, at::Tensor> &file,
                    const at::Device &dev) {
    const c10::IValue own_v = torch::jit::pickle_load(file_bytes(consts));
    const auto own = own_v.toGenericDict();
    for (const std::string &f : L.get_constant_fqns()) {
        if (k->weights.count(f)) continue;
        at::Tensor t;
        const auto i = file.find(f);
        if (i != file.end()) t = i->second;
        else if (own.contains(f)) t = own.at(f).toTensor();
        else throw std::runtime_error(f + " is neither in the model's file nor made by its code");
        k->weights.emplace(f, t.to(dev).contiguous());
    }
}

static void give(agt_kokoro *k, Loader &L) {
    std::unordered_map<std::string, at::Tensor> m;
    for (const std::string &f : L.get_constant_fqns()) m[f] = k->weights.at(f);
    L.load_constants(m, false, true);
}

static agt_kokoro *kokoro_open(const char *code_dir, const char *weights, int card, char *why, size_t why_len) {
    try {
        int count = 0;
        const cudaError_t ce = cudaGetDeviceCount(&count);
        if (ce != cudaSuccess || card >= count) {
            say(why, why_len, "PyTorch's CUDA finds no card " + std::to_string(card) + " (" + std::to_string(count) + " cards: " +
                                  cudaGetErrorString(ce) + ")");
            return nullptr;
        }
        c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(card));
        const at::Device dev(at::kCUDA, static_cast<c10::DeviceIndex>(card));
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, card) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, card) != cudaSuccess)
            throw std::runtime_error("the card " + std::to_string(card) + " is not there");
        const std::string arch = "sm_" + std::to_string(major) + std::to_string(minor), dir = std::string(code_dir) + "/" + arch;
        if (!std::ifstream(dir + "/text.pt2")) {
            say(why, why_len, "Kokoro's code is not built for this card's architecture (" + arch + "): " + dir + " has no text.pt2");
            return nullptr;
        }
        auto k = std::make_unique<agt_kokoro>();
        k->card = card;
        {
            agt_ram_scope ram(agt_ram_asked() > 0);
            k->text = std::make_unique<Loader>(dir + "/text.pt2");
            k->voice = std::make_unique<Loader>(dir + "/voice.pt2");
            const file_weights_t file(weights);
            on_card(k.get(), *k->text, dir + "/text.consts.pt", file.w, dev);
            on_card(k.get(), *k->voice, dir + "/voice.consts.pt", file.w, dev);
        }
        give(k.get(), *k->text);
        give(k.get(), *k->voice);
        for (const auto &w : k->weights) k->card_bytes += w.second.nbytes();
        return k.release();
    } catch (const std::exception &e) {
        say(why, why_len, std::string("Kokoro could not be opened: ") + e.what());
        return nullptr;
    }
}

static double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

static int kokoro_say(agt_kokoro *k, const int64_t *ids, int n, const char *voice_file, int voice_row, float speed, float noise,
                      uint64_t seed, float **pcm, int *n_pcm, double *ms, char *why, size_t why_len) {
    *pcm = nullptr, *n_pcm = 0;
    try {
        c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(k->card));
        at::NoGradGuard no_grad;
        const at::Device dev(at::kCUDA, static_cast<c10::DeviceIndex>(k->card));
        auto v = k->voices.find(voice_file);
        if (v == k->voices.end()) {
            const c10::IValue t = torch::jit::pickle_load(file_bytes(voice_file));
            if (!t.isTensor() || t.toTensor().dim() != 3 || t.toTensor().size(2) != 256)
                throw std::runtime_error(std::string(voice_file) + " is not one of Kokoro's voices (rows of 256)");
            v = k->voices.emplace(voice_file, t.toTensor().to(dev, at::kFloat).contiguous()).first;
        }
        const at::Tensor &pack = v->second;
        const int64_t row = std::min<int64_t>(voice_row, pack.size(0) - 1);
        const at::Tensor ref = pack[row];
        auto t0 = std::chrono::steady_clock::now();
        const at::Tensor x = at::from_blob(const_cast<int64_t *>(ids), {1, n}, at::kLong).to(dev);
        const std::vector<at::Tensor> a = k->text->run({x, ref});
        if (ms) c10::cuda::getCurrentCUDAStream().synchronize(), ms[0] = ms_since(t0), t0 = std::chrono::steady_clock::now();
        const at::Tensor dur = at::round(a[1] / static_cast<double>(speed)).clamp_min(1).to(at::kLong).squeeze(0);
        const at::Tensor idx = at::repeat_interleave(at::arange(n, at::TensorOptions().dtype(at::kLong).device(dev)), dur);
        const at::Tensor en = a[0].index_select(1, idx).transpose(1, 2).contiguous();
        const at::Tensor asr = a[2].index_select(2, idx).contiguous();
        if (ms) c10::cuda::getCurrentCUDAStream().synchronize(), ms[1] = ms_since(t0), t0 = std::chrono::steady_clock::now();
        if (seed) at::manual_seed(seed);
        const at::Tensor nz = at::full({1}, noise, at::TensorOptions().dtype(at::kFloat).device(dev));
        const at::Tensor audio = k->voice->run({asr, en, ref, nz})[0].to(at::kCPU).contiguous();
        if (ms) ms[2] = ms_since(t0);
        const int64_t len = audio.numel();
        float *out = static_cast<float *>(malloc(sizeof(float) * static_cast<size_t>(len)));
        if (!out) throw std::runtime_error("no memory for the samples");
        memcpy(out, audio.data_ptr<float>(), sizeof(float) * static_cast<size_t>(len));
        *pcm = out, *n_pcm = static_cast<int>(len);
        return 0;
    } catch (const std::exception &e) {
        say(why, why_len, std::string("Kokoro could not say it: ") + e.what());
        return -1;
    }
}

static size_t kokoro_card_bytes(const agt_kokoro *k) { return k->card_bytes; }

static void kokoro_close(agt_kokoro *k) {
    delete k;
    std::lock_guard<std::mutex> lock(lstm_mu);
    lstm_laid.clear();
}

static const agt_api API = {AGT_API_VERSION, kokoro_open, kokoro_say, kokoro_card_bytes, kokoro_close};

extern "C" __attribute__((visibility("default"))) const agt_api *agt_api_get(void) { return &API; }
