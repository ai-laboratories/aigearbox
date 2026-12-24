#include "speak_torch.h"
#include "torch_parts.h"
#include "torch_ram.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/csrc/jit/serialization/pickle.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

using SdLoader = torch::inductor::AOTIModelPackageLoader;

namespace {

constexpr int IDS = 77, CHANNELS = 4, CONTEXT = 768;
constexpr double VAE_SCALE = 0.18215;

struct schedule_t {
    std::vector<int64_t> timesteps;
    std::vector<float> sigmas;
};

std::map<int, schedule_t> schedule_read(const std::string &path) {
    const std::vector<char> b = file_bytes(path);
    ag_json j = {b.data(), b.data() + b.size(), 0};
    std::map<int, schedule_t> out;
    char key[64];
    auto bad = [&]() { return std::runtime_error(path + " is not a schedule the road wrote"); };
    if (!ag_json_take(&j, '{') || !ag_json_string(&j, key, sizeof(key)) || strcmp(key, "steps") != 0 || !ag_json_take(&j, ':') ||
        !ag_json_take(&j, '{'))
        throw bad();
    do {
        if (!ag_json_string(&j, key, sizeof(key)) || !ag_json_take(&j, ':') || !ag_json_take(&j, '{')) throw bad();
        schedule_t s;
        const int n = atoi(key);
        do {
            char field[32];
            if (!ag_json_string(&j, field, sizeof(field)) || !ag_json_take(&j, ':') || !ag_json_take(&j, '[')) throw bad();
            const bool ts = !strcmp(field, "timesteps");
            do {
                if (ts) {
                    int64_t v;
                    if (!ag_json_int(&j, &v)) throw bad();
                    s.timesteps.push_back(v);
                } else {
                    while (j.p < j.end && (*j.p == ' ' || *j.p == '\n')) j.p++;
                    char *end = nullptr;
                    const double v = strtod(j.p, &end);
                    if (end == j.p) throw bad();
                    j.p = end;
                    s.sigmas.push_back(static_cast<float>(v));
                }
            } while (ag_json_take(&j, ','));
            if (!ag_json_take(&j, ']')) throw bad();
        } while (ag_json_take(&j, ','));
        if (!ag_json_take(&j, '}') || static_cast<int>(s.timesteps.size()) != n || s.sigmas.size() != s.timesteps.size() + 1) throw bad();
        out.emplace(n, std::move(s));
    } while (ag_json_take(&j, ','));
    if (!ag_json_take(&j, '}') || !ag_json_take(&j, '}') || j.bad) throw bad();
    return out;
}

at::Tensor one(const std::vector<at::Tensor> &r) { return r.at(0); }

std::pair<at::Tensor, at::Tensor> alpha_sigma(const at::Tensor &sigma) {
    const at::Tensor alpha = at::pow(at::pow(sigma, 2) + 1, 0.5).reciprocal() * 1;
    return {alpha, sigma * alpha};
}

}

struct agt_sd {
    int card = 0;
    std::string code;
    files_t files;
    std::unique_ptr<SdLoader> text, unet, vae;
    std::map<int, schedule_t> schedule;
    size_t card_bytes = 0;
    size_t ram_left = 0;
};

static std::unique_ptr<SdLoader> sd_part(agt_sd *s, const std::string &name, size_t *bytes) {
    const size_t free0 = card_free();
    std::unique_ptr<SdLoader> L;
    {
        const size_t ram0 = agt_ram_now();
        agt_ram_scope ram(s->ram_left > 0);
        L = std::make_unique<SdLoader>(s->code + "/" + name + ".pt2");
        const size_t in_ram = agt_ram_now() - ram0;
        s->ram_left = in_ram >= s->ram_left ? 0 : s->ram_left - in_ram;
        if (in_ram)
            fprintf(stderr, "aigearbox: DreamShaper's %s holds its %.2f GiB of weights in the computer's memory, the card reading them there "
                            "(ruling 31)\n", name.c_str(), static_cast<double>(in_ram) / (1u << 30));
    }
    const std::map<std::string, weight_t> names = map_read(s->code + "/" + name + ".json");
    c10::IValue made;
    if (std::ifstream(s->code + "/" + name + ".consts.pt")) made = torch::jit::pickle_load(file_bytes(s->code + "/" + name + ".consts.pt"));
    std::unordered_map<std::string, at::Tensor> given;
    for (const std::string &f : L->get_constant_fqns()) {
        const auto i = names.find(f);
        if (i != names.end()) given[f] = weight_of(s->files, i->second);
        else if (made.isGenericDict() && made.toGenericDict().contains(f)) given[f] = made.toGenericDict().at(f).toTensor().contiguous();
        else throw std::runtime_error(f + " (" + name + ") is neither in the model's file nor made by its code");
    }
    L->load_constants(given, false, true);
    *bytes = free0 - card_free();
    return L;
}

static agt_sd *sd_open(const char *code_dir, const char *model, int card, char *why, size_t why_len) {
    try {
        int count = 0;
        const cudaError_t ce = cudaGetDeviceCount(&count);
        if (ce != cudaSuccess || card >= count) {
            snprintf(why, why_len, "PyTorch's CUDA finds no card %d (%d cards: %s)", card, count, cudaGetErrorString(ce));
            return nullptr;
        }
        c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(card));
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, card) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, card) != cudaSuccess)
            throw std::runtime_error("the card " + std::to_string(card) + " is not there");
        const std::string arch = "sm_" + std::to_string(major) + std::to_string(minor);
        auto s = std::make_unique<agt_sd>();
        s->card = card;
        s->code = std::string(code_dir) + "/" + arch;
        if (!std::ifstream(s->code + "/unet.pt2")) {
            snprintf(why, why_len, "DreamShaper's code is not built for this card's architecture (%s): %s has no unet.pt2", arch.c_str(),
                     s->code.c_str());
            return nullptr;
        }
        s->files.model = model;
        s->ram_left = agt_ram_asked();
        s->schedule = schedule_read(s->code + "/schedule.json");
        at::NoGradGuard ng;
        size_t b = 0;
        s->text = sd_part(s.get(), "text", &b), s->card_bytes += b;
        s->vae = sd_part(s.get(), "vae", &b), s->card_bytes += b;
        s->unet = sd_part(s.get(), "unet", &b), s->card_bytes += b;
        s->files.open.clear();
        return s.release();
    } catch (const std::exception &e) {
        snprintf(why, why_len, "DreamShaper could not be opened: %s", e.what());
        return nullptr;
    }
}

static at::Tensor predict(SdLoader &unet, const std::vector<at::Tensor> &in) { return one(unet.run(in)); }

static int sd_paint(agt_sd *s, const int32_t *ids, const int32_t *uids, int width, int height, int steps, float guidance, uint64_t seed,
                    unsigned char **rgb, double *ms, char *why, size_t why_len) {
    *rgb = nullptr;
    try {
        if (width % 64 || height % 64 || width < 64 || height < 64 || width > 1536 || height > 1536)
            throw std::runtime_error("a picture's sides are each a multiple of 64 from 64 to 1536");
        const auto sc = s->schedule.find(steps);
        if (sc == s->schedule.end()) throw std::runtime_error("its steps are 1 to 100");
        c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(s->card));
        at::NoGradGuard ng;
        const at::Device dev(at::kCUDA, static_cast<c10::DeviceIndex>(s->card));
        const auto t0 = std::chrono::steady_clock::now();
        const at::Tensor ti = at::from_blob(const_cast<int32_t *>(ids), {1, IDS}, at::kInt).to(dev, at::kLong);
        const at::Tensor tu = at::from_blob(const_cast<int32_t *>(uids), {1, IDS}, at::kInt).to(dev, at::kLong);
        const at::Tensor cond = one(s->text->run({ti})), unc = one(s->text->run({tu}));
        const at::Tensor ctx = at::cat({unc, cond});
        cudaStreamSynchronize(c10::cuda::getCurrentCUDAStream());
        const double t_words = ms_since(t0);
        at::Generator gen = at::cuda::detail::createCUDAGenerator(static_cast<c10::DeviceIndex>(s->card));
        {
            std::lock_guard<std::mutex> lock(gen.mutex());
            gen.set_current_seed(seed);
        }
        at::Tensor lat = at::randn({1, CHANNELS, height / 8, width / 8}, gen, at::TensorOptions().dtype(at::kHalf).device(dev));
        const at::Tensor sigmas = at::tensor(sc->second.sigmas, at::TensorOptions().dtype(at::kFloat));
        std::vector<at::Tensor> ts;
        for (const int64_t t : sc->second.timesteps) ts.push_back(at::scalar_tensor(t, at::TensorOptions().dtype(at::kLong)).to(dev));
        at::Tensor prev_x0;
        int lower = 0;
        const auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < steps; i++) {
            at::Tensor noise = predict(*s->unet, {at::cat({lat, lat}), ts[i], ctx});
            const std::vector<at::Tensor> uc = noise.chunk(2);
            noise = uc[0] + (uc[1] - uc[0]) * static_cast<double>(guidance);
            const auto [a_s0, s_s0] = alpha_sigma(sigmas[i]);
            const at::Tensor x0 = (lat - s_s0 * noise) / a_s0;
            const at::Tensor sample = lat.to(at::kFloat);
            const auto [a_t, s_t] = alpha_sigma(sigmas[i + 1]);
            const at::Tensor lam_t = at::log(a_t) - at::log(s_t), lam_s0 = at::log(a_s0) - at::log(s_s0);
            const at::Tensor h = lam_t - lam_s0;
            at::Tensor prev;
            if (lower < 1 || i == steps - 1) {
                prev = (s_t / s_s0) * sample - (a_t * (at::exp(-h) - 1.0)) * x0;
            } else {
                const auto [a_s1, s_s1] = alpha_sigma(sigmas[i - 1]);
                const at::Tensor lam_s1 = at::log(a_s1) - at::log(s_s1);
                const at::Tensor r0 = (lam_s0 - lam_s1) / h;
                const at::Tensor D1 = (r0.reciprocal() * 1.0) * (x0 - prev_x0);
                prev = (s_t / s_s0) * sample - (a_t * (at::exp(-h) - 1.0)) * x0 - (0.5 * (a_t * (at::exp(-h) - 1.0))) * D1;
            }
            lower = lower < 2 ? lower + 1 : 2;
            prev_x0 = x0;
            lat = prev.to(x0.scalar_type());
            if (getenv("AG_PAINT_TIMES")) {
                cudaStreamSynchronize(c10::cuda::getCurrentCUDAStream());
                fprintf(stderr, "AG_PAINT_TIMES step %d: %.0f ms\n", i, ms_since(t1) / (i + 1));
            }
        }
        cudaStreamSynchronize(c10::cuda::getCurrentCUDAStream());
        const double t_steps = ms_since(t1);
        const auto t2 = std::chrono::steady_clock::now();
        at::Tensor img = one(s->vae->run({lat / VAE_SCALE}));
        img = (img * 0.5 + 0.5).clamp(0, 1);
        const at::Tensor bytes = (img.cpu().permute({0, 2, 3, 1}).to(at::kFloat) * 255).round().to(at::kByte).contiguous();
        *rgb = static_cast<unsigned char *>(malloc(static_cast<size_t>(bytes.numel())));
        if (!*rgb) throw std::runtime_error("no memory for the picture");
        memcpy(*rgb, bytes.data_ptr(), static_cast<size_t>(bytes.numel()));
        if (ms) ms[0] = t_words, ms[1] = t_steps, ms[2] = ms_since(t2);
        return 0;
    } catch (const std::exception &e) {
        free(*rgb), *rgb = nullptr;
        snprintf(why, why_len, "DreamShaper could not paint: %s", e.what());
        return -1;
    }
}

static size_t sd_card_bytes(const agt_sd *s) { return s->card_bytes; }
static void sd_close(agt_sd *s) { delete s; }

extern "C" __attribute__((visibility("default"))) const agt_sd_api *agt_sd_api_get(void) {
    static const agt_sd_api api = {sd_open, sd_paint, sd_card_bytes, sd_close};
    return &api;
}
