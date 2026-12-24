#include "lips_torch.h"
#include "stfile.h"
#include "torch_ram.h"
#include "torchfile.h"

#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using Loader = torch::inductor::AOTIModelPackageLoader;

namespace {

constexpr int RUN = 16;
constexpr int MUSE = 256;
struct sides_t {
    int side = 256;
    int lat() const { return side / 8; }
    double ratio() const { return side / 256.0 * 2.8; }
    int cut_w() const { return static_cast<int>(std::lround(75 * ratio())); }
    int cut_h() const { return static_cast<int>(std::lround(100 * ratio())); }
    int vae() const { return side > 256 ? 4 : RUN; }
};
constexpr double SCALING = 0.18215, GUIDANCE = 1.5;

void say(char *why, size_t n, const std::string &s) {
    if (why && n) snprintf(why, n, "%s", s.c_str());
}

struct clock_t_ {
    bool on = getenv("AG_LIPS_TIMES") != nullptr;
    std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
    std::vector<std::pair<const char *, double>> spent;
    void lap(const char *what) {
        if (!on) return;
        cudaDeviceSynchronize();
        const auto now = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - t).count();
        t = now;
        for (auto &[w, v] : spent) if (!strcmp(w, what)) { v += ms; return; }
        spent.emplace_back(what, ms);
    }
    void done(int n) const {
        if (!on) return;
        fprintf(stderr, "AG_LIPS_TIMES %d pictures:", n);
        for (const auto &[w, v] : spent) fprintf(stderr, " %s %.0f ms,", w, v);
        fprintf(stderr, "\n");
    }
};

using consts_t = std::unordered_map<std::string, at::Tensor>;

struct part_t {
    std::unique_ptr<Loader> prog;
    size_t bytes = 0;
    at::Tensor run(std::vector<at::Tensor> in) const { return prog->run(in).at(0); }
};

std::unique_ptr<Loader> opened(const std::string &pt2, at::Device &dev) {
    const bool there = agt_ram_now() < agt_ram_asked();
    agt_ram_scope ram(there);
    if (there) dev = at::Device(at::kCPU);
    return std::make_unique<Loader>(pt2);
}

part_t open_torch(const std::string &pt2, const std::string &file, const std::string &lead, const std::string &prefix, at::ScalarType kind, at::Device dev) {
    part_t p;
    p.prog = opened(pt2, dev);
    ag_torch_file f{};
    char why[512];
    if (ag_torch_open_turned(file.c_str(), &f, why, sizeof(why)) != 0) throw std::runtime_error(why);
    std::unique_ptr<ag_torch_file, void (*)(ag_torch_file *)> hold(&f, ag_torch_close);
    consts_t c;
    for (const std::string &fq : p.prog->get_constant_fqns()) {
        if (fq.rfind(lead, 0) != 0) throw std::runtime_error(pt2 + " asks for " + fq + ", which is no weight of its model");
        const ag_torch_tensor *t = ag_torch_find(&f, (prefix + fq.substr(lead.size())).c_str());
        if (!t) throw std::runtime_error(file + " has no " + prefix + fq.substr(lead.size()));
        std::vector<int64_t> sizes(static_cast<size_t>(t->n_dims));
        for (int d = 0; d < t->n_dims; d++) sizes[static_cast<size_t>(d)] = t->ne[t->n_dims - 1 - d];
        const at::ScalarType ty = t->type == AG_TORCH_F32 ? at::kFloat : t->type == AG_TORCH_F16 ? at::kHalf : at::kBFloat16;
        if (t->turned) std::swap(sizes[0], sizes[1]);
        at::Tensor x = at::from_blob(const_cast<void *>(t->data), sizes, at::TensorOptions().dtype(ty));
        x = (t->turned ? x.t() : x).to(dev).to(kind).contiguous();
        p.bytes += x.nbytes();
        c.emplace(fq, x);
    }
    p.prog->load_constants(c, false, true);
    return p;
}

part_t open_st(const std::string &pt2, const std::string &file, at::Device dev) {
    part_t p;
    p.prog = opened(pt2, dev);
    ag_st_file f{};
    char why[512];
    if (ag_st_open(file.c_str(), &f, why, sizeof(why)) != 0) throw std::runtime_error(why);
    std::unique_ptr<ag_st_file, void (*)(ag_st_file *)> hold(&f, ag_st_close);
    consts_t c;
    for (const std::string &fq : p.prog->get_constant_fqns()) {
        std::string key = fq.substr(fq.find('.') + 1);
        const ag_st_tensor *t = ag_st_find(&f, key.c_str());
        if (!t) {
            static const std::array<std::pair<const char *, const char *>, 4> OLD = {{{"to_q", "query"}, {"to_k", "key"}, {"to_v", "value"}, {"to_out.0", "proj_attn"}}};
            for (const auto &[now, was] : OLD) {
                const size_t at = key.find(now);
                if (at != std::string::npos) { key.replace(at, strlen(now), was); break; }
            }
            t = ag_st_find(&f, key.c_str());
        }
        if (!t || (t->kind != AG_ST_F32 && t->kind != AG_ST_F16)) throw std::runtime_error(file + " has no " + key);
        at::Tensor x = at::from_blob(const_cast<void *>(t->data), std::vector<int64_t>(t->shape, t->shape + t->n_dims),
                                     at::TensorOptions().dtype(t->kind == AG_ST_F32 ? at::kFloat : at::kHalf)).to(dev).to(at::kHalf).contiguous();
        p.bytes += x.nbytes();
        c.emplace(fq, x);
    }
    p.prog->load_constants(c, false, true);
    return p;
}

struct pt { double x = 0, y = 0; };
struct face_t { double x, y, w, h, score; pt eye[2], nose; };
struct points_t { pt left, right, nose; std::vector<pt> all; bool front = false; };

at::Tensor sampled(const at::Tensor &img, const std::array<double, 6> &m, int64_t w, int64_t h, double fill, bool filled) {
    const auto o = at::TensorOptions().dtype(at::kFloat).device(img.device());
    const at::Tensor xs = at::arange(w, o).unsqueeze(0).expand({h, w}), ys = at::arange(h, o).unsqueeze(1).expand({h, w});
    const at::Tensor sx = xs * m[0] + ys * m[1] + m[2], sy = xs * m[3] + ys * m[4] + m[5];
    const double W = static_cast<double>(img.size(2)), H = static_cast<double>(img.size(1));
    const at::Tensor grid = at::stack({sx * (2.0 / (W - 1)) - 1.0, sy * (2.0 / (H - 1)) - 1.0}, -1).unsqueeze(0);
    at::Tensor x = at::grid_sampler(img.unsqueeze(0), grid, 0, filled ? 0 : 1, true);
    if (filled && fill != 0.0) {
        const at::Tensor in = at::grid_sampler(at::ones({1, 1, img.size(1), img.size(2)}, o), grid, 0, 0, true);
        x = x + (1.0 - in) * fill;
    }
    return x.squeeze(0);
}

std::array<double, 6> inverse(const std::array<double, 6> &m) {
    const double d = m[0] * m[4] - m[1] * m[3];
    const double a = m[4] / d, b = -m[1] / d, c = -m[3] / d, e = m[0] / d;
    return {a, b, -(a * m[2] + b * m[5]), c, e, -(c * m[2] + e * m[5])};
}

double turned(const face_t &f) { return std::abs(f.eye[1].x - f.eye[0].x) / std::max(1.0, f.w); }

std::vector<face_t> faces_of(const float *v, double k) {
    const int cells[3] = {6400, 1600, 400}, all = 8400;
    std::vector<face_t> out;
    for (int s = 0, base = 0; s < 3; base += cells[s], s++) {
        const int stride = 8 << s, cols = 640 / stride;
        for (int i = 0; i < cells[s]; i++) {
            const double c = std::clamp(static_cast<double>(v[base + i]), 0.0, 1.0), o = std::clamp(static_cast<double>(v[all + base + i]), 0.0, 1.0), score = std::sqrt(c * o);
            if (score < 0.5) continue;
            const float *b = v + 2 * all + 4 * (base + i), *p = v + 6 * all + 10 * (base + i);
            const double col = i % cols, row = i / cols, bw = std::exp(b[2]) * stride, bh = std::exp(b[3]) * stride;
            const auto at_ = [&](int n) { return pt{(p[2 * n] + col) * stride / k, (p[2 * n + 1] + row) * stride / k}; };
            out.push_back({((col + b[0]) * stride - bw / 2) / k, ((row + b[1]) * stride - bh / 2) / k, bw / k, bh / k, score, {at_(0), at_(1)}, at_(2)});
        }
    }
    std::sort(out.begin(), out.end(), [](const face_t &a, const face_t &b) { return a.score > b.score; });
    std::vector<face_t> keep;
    for (const face_t &f : out) {
        const bool over = std::any_of(keep.begin(), keep.end(), [&](const face_t &g) {
            const double iw = std::min(f.x + f.w, g.x + g.w) - std::max(f.x, g.x), ih = std::min(f.y + f.h, g.y + g.h) - std::max(f.y, g.y);
            return iw > 0 && ih > 0 && iw * ih / (f.w * f.h + g.w * g.h - iw * ih) > 0.3;
        });
        if (!over) keep.push_back(f);
    }
    return keep;
}

std::vector<std::vector<face_t>> faces_in(const part_t &find, const std::vector<at::Tensor> &rgb) {
    const int64_t H = rgb[0].size(1), W = rgb[0].size(2);
    const double k = 640.0 / static_cast<double>(std::max(H, W));
    const int64_t w = std::min<int64_t>(640, std::llround(static_cast<double>(W) * k)), h = std::min<int64_t>(640, std::llround(static_cast<double>(H) * k));
    at::Tensor x = at::zeros({RUN, 3, 640, 640}, rgb[0].options());
    const int64_t have = static_cast<int64_t>(rgb.size());
    x.slice(0, 0, have).slice(2, 0, h).slice(3, 0, w).copy_(at::upsample_bilinear2d(at::stack(rgb).flip(1), {h, w}, false));
    const at::Tensor got = find.run({x}).to(at::kCPU).contiguous();
    std::vector<std::vector<face_t>> out;
    for (int64_t i = 0; i < have; i++) out.push_back(faces_of(got.data_ptr<float>() + i * got.size(1), k));
    return out;
}

struct look_t { const at::Tensor *rgb = nullptr; pt c; double size = 0, angle = 0; bool ok = false; std::vector<pt> all; };

void mesh_at(const part_t &mesh, std::vector<look_t> &looks) {
    at::Tensor x;
    std::vector<std::array<double, 6>> at_(looks.size());
    for (size_t i = 0; i < looks.size(); i++) {
        if (!looks[i].rgb) continue;
        const double s = looks[i].size / 192.0, co = std::cos(looks[i].angle) * s, si = std::sin(looks[i].angle) * s;
        at_[i] = {co, -si, looks[i].c.x - 95.5 * co + 95.5 * si, si, co, looks[i].c.y - 95.5 * si - 95.5 * co};
        if (!x.defined()) x = at::zeros({RUN, 192, 192, 3}, looks[i].rgb->options());
        x[static_cast<int64_t>(i)].copy_((sampled(*looks[i].rgb, at_[i], 192, 192, 0, false) / 255.0).permute({1, 2, 0}));
    }
    if (!x.defined()) return;
    const at::Tensor got = mesh.run({x}).to(at::kCPU).contiguous();
    for (size_t i = 0; i < looks.size(); i++) {
        if (!looks[i].rgb) continue;
        const float *v = got.data_ptr<float>() + static_cast<int64_t>(i) * got.size(1);
        const auto &m = at_[i];
        looks[i].all.resize(468);
        for (int k = 0; k < 468; k++) {
            const double px = v[3 * k] - 0.5, py = v[3 * k + 1] - 0.5;
            looks[i].all[static_cast<size_t>(k)] = {m[0] * px + m[1] * py + m[2], m[3] * px + m[4] * py + m[5]};
        }
        const double flag = v[1404];
        looks[i].ok = (flag < 0.0 || flag > 1.0 ? 1.0 / (1.0 + std::exp(-flag)) : flag) > 0.5;
    }
}

pt middle(const std::vector<pt> &p, std::initializer_list<int> which) {
    pt m;
    for (int i : which) m.x += p[static_cast<size_t>(i)].x, m.y += p[static_cast<size_t>(i)].y;
    return {m.x / static_cast<double>(which.size()), m.y / static_cast<double>(which.size())};
}

struct finder_t {
    const part_t &find, &mesh;
    int side = 0;
    bool seen = false;
    face_t last{};
    points_t held{};

    const face_t *theirs(const std::vector<face_t> &all) {
        const face_t *f = nullptr;
        if (!seen && side) {
            std::vector<const face_t *> two;
            for (const face_t &g : all) two.push_back(&g);
            std::sort(two.begin(), two.end(), [](const face_t *a, const face_t *b) { return a->w * a->h > b->w * b->h; });
            if (two.size() < 2 || two[1]->w * two[1]->h < 0.3 * two[0]->w * two[0]->h) return nullptr;
            f = (two[0]->x + two[0]->w / 2 < two[1]->x + two[1]->w / 2) == (side == 1) ? two[0] : two[1];
        } else if (!seen) {
            double best = -1;
            for (const face_t &g : all) {
                const double v = g.w * g.h * g.score * turned(g) * turned(g);
                if (v > best) best = v, f = &g;
            }
        } else {
            const double cx = last.x + last.w / 2, cy = last.y + last.h / 2, size = std::max(last.w, last.h);
            double best = 0.6 * size;
            for (const face_t &g : all) {
                const double d = std::hypot(g.x + g.w / 2 - cx, g.y + g.h / 2 - cy), r = std::max(g.w, g.h) / size;
                if (d < best && r > 0.6 && r < 1.7) best = d, f = &g;
            }
        }
        if (f) last = *f, seen = true;
        return f;
    }

    void next(const std::vector<at::Tensor> &rgb, points_t *to, bool *was) {
        const std::vector<std::vector<face_t>> all = faces_in(find, rgb);
        std::vector<face_t> f(rgb.size());
        std::vector<look_t> looks(rgb.size());
        for (size_t i = 0; i < rgb.size(); i++) {
            const face_t *g = theirs(all[i]);
            was[i] = seen;
            if (!g) continue;
            f[i] = *g;
            if (f[i].eye[0].x > f[i].eye[1].x) std::swap(f[i].eye[0], f[i].eye[1]);
            const pt l = f[i].eye[0], r = f[i].eye[1];
            looks[i].rgb = &rgb[i], looks[i].c = {g->x + g->w / 2, g->y + g->h / 2}, looks[i].size = 1.5 * std::max(g->w, g->h), looks[i].angle = std::atan2(r.y - l.y, r.x - l.x);
        }
        mesh_at(mesh, looks);
        std::vector<look_t> again = looks;
        for (look_t &k : again) {
            if (!k.rgb || !k.ok) { k.rgb = nullptr, k.ok = false; continue; }
            double x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
            for (const pt &q : k.all) x0 = std::min(x0, q.x), y0 = std::min(y0, q.y), x1 = std::max(x1, q.x), y1 = std::max(y1, q.y);
            const pt a = k.all[33], b = k.all[263];
            k.c = {(x0 + x1) / 2, (y0 + y1) / 2}, k.size = 1.5 * std::max(x1 - x0, y1 - y0), k.angle = std::atan2(b.y - a.y, b.x - a.x);
        }
        mesh_at(mesh, again);
        for (size_t i = 0; i < rgb.size(); i++) {
            held.front = false;
            if (looks[i].rgb && again[i].ok) {
                const std::vector<pt> &p = again[i].all;
                held = {middle(p, {70, 63, 105, 66, 107}), middle(p, {336, 296, 334, 293, 300}), middle(p, {197, 5, 98, 327}), p, true};
            } else if (looks[i].rgb) {
                const pt l = f[i].eye[0], r = f[i].eye[1], e{(l.x + r.x) / 2, (l.y + r.y) / 2}, d{f[i].nose.x - e.x, f[i].nose.y - e.y}, nose{e.x + 0.78 * d.x, e.y + 0.78 * d.y};
                std::vector<pt> moved = std::move(held.all);
                for (pt &q : moved) q.x += nose.x - held.nose.x, q.y += nose.y - held.nose.y;
                held = {{l.x - 0.42 * d.x, l.y - 0.42 * d.y}, {r.x - 0.42 * d.x, r.y - 0.42 * d.y}, nose, std::move(moved), false};
            }
            to[i] = held;
        }
    }
};

struct laid_t {
    double k;
    bool any = false;
    double bx = 0, by = 0;

    std::array<double, 6> on_template(const points_t &q) {
        const double P[3][2] = {{std::round(q.left.x), std::round(q.left.y)}, {std::round(q.right.x), std::round(q.right.y)}, {std::round(q.nose.x), std::round(q.nose.y)}};
        const double Q[3][2] = {{17 * k, 20 * k}, {58 * k, 20 * k}, {37.5 * k, 40 * k}};
        double c1[2] = {0, 0}, c2[2] = {0, 0}, s1 = 0, s2 = 0, a = 0, b = 0;
        for (int i = 0; i < 3; i++)
            for (int d = 0; d < 2; d++) c1[d] += P[i][d] / 3, c2[d] += Q[i][d] / 3;
        for (int i = 0; i < 3; i++)
            for (int d = 0; d < 2; d++) s1 += (P[i][d] - c1[d]) * (P[i][d] - c1[d]) / 5, s2 += (Q[i][d] - c2[d]) * (Q[i][d] - c2[d]) / 5;
        s1 = std::sqrt(s1), s2 = std::sqrt(s2);
        for (int i = 0; i < 3; i++) {
            const double px = P[i][0] - c1[0], py = P[i][1] - c1[1], qx = Q[i][0] - c2[0], qy = Q[i][1] - c2[1];
            a += px * qx + py * qy, b += px * qy - py * qx;
        }
        const double n = std::hypot(a, b), co = a / n * (s2 / s1), si = b / n * (s2 / s1);
        std::array<double, 6> m = {co, -si, 0, si, co, 0};
        m[2] = c2[0] - (co * c1[0] - si * c1[1]), m[5] = c2[1] - (si * c1[0] + co * c1[1]);
        double x = (Q[2][0] - c2[0]) / s2 - (P[2][0] - c1[0]) / s1, y = (Q[2][1] - c2[1]) / s2 - (P[2][1] - c1[1]) / s1;
        if (any) x = bx * 0.2 + x * 0.8, y = by * 0.2 + y * 0.8;
        any = true, bx = x, by = y;
        m[2] += x, m[5] += y;
        return m;
    }
};

at::Tensor mel_bands(const at::Device &dev) {
    const auto hz = [](double m) { return m < 15.0 ? m * 200.0 / 3.0 : 1000.0 * std::exp((m - 15.0) * std::log(6.4) / 27.0); };
    const double top = 15.0 + std::log(8000.0 / 1000.0) / (std::log(6.4) / 27.0);
    at::Tensor t = at::zeros({80, 201});
    float *w = t.data_ptr<float>();
    for (int b = 0; b < 80; b++) {
        const double lo = hz(top * b / 81.0), mid = hz(top * (b + 1) / 81.0), hi = hz(top * (b + 2) / 81.0);
        for (int f = 0; f < 201; f++) {
            const double x = 40.0 * f, v = std::min((x - lo) / (mid - lo), (hi - x) / (hi - mid));
            if (v > 0) w[b * 201 + f] = static_cast<float>(v * 2.0 / (hi - lo));
        }
    }
    return t.to(dev);
}

at::Tensor heard(const part_t &hear, const float *voice, int n, int64_t pictures, const at::Device &dev) {
    const at::Tensor a = at::from_blob(const_cast<float *>(voice), {n}, at::kFloat).to(dev);
    const at::Tensor z = at::stft(a, 400, 160, 400, at::hann_window(400, a.options()), true, "reflect", false, std::nullopt, true);
    at::Tensor mel = at::matmul(mel_bands(dev), z.slice(1, 0, z.size(1) - 1).abs().pow(2)).clamp_min(1e-10).log10();
    mel = (at::maximum(mel, mel.max() - 8.0) + 4.0) / 4.0;
    std::vector<at::Tensor> all;
    for (int64_t at_ = 0; at_ < mel.size(1); at_ += 3000) {
        const int64_t end = std::min<int64_t>(at_ + 3000, mel.size(1));
        const at::Tensor seg = at::constant_pad_nd(mel.slice(1, at_, end), {0, 3000 - (end - at_)});
        all.push_back(hear.run({seg.unsqueeze(0).to(at::kHalf).contiguous()}).slice(0, 0, (end - at_) / 2).to(at::kFloat));
    }
    const at::Tensor f = at::cat(all);
    at::Tensor idx = at::empty({pictures, 10}, at::kLong);
    int64_t *q = idx.data_ptr<int64_t>();
    for (int64_t i = 0; i < pictures; i++)
        for (int64_t k = 0; k < 10; k++) q[i * 10 + k] = std::clamp<int64_t>(2 * i - 4 + k, 0, f.size(0) - 1);
    return f.index_select(0, idx.to(dev).view(-1)).view({pictures, 50, 384});
}

at::Tensor heard_by_musetalk(const part_t &hear, const float *voice, int n, int64_t pictures, const at::Device &dev) {
    constexpr int64_t LONG = 480000;
    std::vector<at::Tensor> all;
    for (int64_t at_ = 0; at_ < n; at_ += LONG) {
        const int64_t have = std::min<int64_t>(LONG, n - at_);
        const at::Tensor a = at::constant_pad_nd(at::from_blob(const_cast<float *>(voice) + at_, {have}, at::kFloat).to(dev), {0, LONG - have});
        const at::Tensor z = at::stft(a, 400, 160, 400, at::hann_window(400, a.options()), true, "reflect", false, std::nullopt, true);
        at::Tensor mel = at::matmul(mel_bands(dev), z.slice(1, 0, z.size(1) - 1).abs().pow(2)).clamp_min(1e-10).log10();
        mel = (at::maximum(mel, mel.max() - 8.0) + 4.0) / 4.0;
        all.push_back(hear.run({mel.unsqueeze(0).to(at::kHalf).contiguous()}).to(at::kFloat));
    }
    const at::Tensor f = at::cat(all).slice(0, 0, static_cast<int64_t>(n) / 320);
    const at::Tensor wide = at::cat({f, at::zeros({1, 5, 384}, f.options())});
    at::Tensor idx = at::empty({pictures, 10}, at::kLong);
    int64_t *q = idx.data_ptr<int64_t>();
    for (int64_t i = 0; i < pictures; i++)
        for (int64_t k = 0; k < 10; k++) {
            const int64_t w = 2 * i - 4 + k;
            q[i * 10 + k] = w < 0 || w >= f.size(0) ? f.size(0) : w;
        }
    const auto o = f.options();
    const at::Tensor place = at::arange(50, o).unsqueeze(1), div = at::exp(at::arange(0, 384, 2, o) * (-std::log(10000.0) / 384.0));
    const at::Tensor pe = at::stack({at::sin(place * div), at::cos(place * div)}, 2).view({1, 50, 384});
    return wide.index_select(0, idx.to(dev).view(-1)).view({pictures, 50, 384}) + pe;
}

at::Tensor eroded(const at::Tensor &x, int64_t k) {
    if (k < 2) return x;
    const int64_t before = k / 2, after = k - 1 - before;
    return -at::max_pool2d(at::constant_pad_nd(-x, {before, after, before, after}, -1e4), {k, k}, {1, 1});
}

at::Tensor blurred(const at::Tensor &x, int64_t edge) {
    const int64_t blur = edge * 2 + 1;
    const double sigma = 0.3 * ((static_cast<double>(blur) - 1) * 0.5 - 1) + 0.8;
    at::Tensor g = at::arange(blur, x.options()) - static_cast<double>(blur / 2);
    g = at::exp(-g * g / (2 * sigma * sigma));
    g = g / g.sum();
    return at::conv2d(at::conv2d(at::reflection_pad2d(x, {edge, edge, edge, edge}), g.view({1, 1, 1, blur})), g.view({1, 1, blur, 1}));
}

at::Tensor laid_back(const at::Tensor &picture, const at::Tensor &face, const std::array<double, 6> &m) {
    const int64_t H = picture.size(1), W = picture.size(2);
    const at::Tensor back = (sampled(face, m, W, H, 127.0, true) / 2 + 0.5).clamp(0, 1) * 255.0;
    at::Tensor mask = sampled(at::ones({1, face.size(1), face.size(2)}, face.options()), m, W, H, 0, true).unsqueeze(0);
    mask = eroded(mask, 2);
    const int64_t edge = static_cast<int64_t>(std::sqrt(mask.sum().item<double>())) / 20;
    const at::Tensor soft = blurred(eroded(mask, edge * 2), edge).squeeze(0);
    return soft * (mask.squeeze(0) * back) + (1 - soft) * picture;
}

constexpr std::array<int, 36> OVAL = {10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109};
struct box_t { int64_t x0, y0, x1, y1; };

box_t box_of(const std::vector<pt> &p, int w, int h) {
    double x0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (int i : OVAL) x0 = std::min(x0, p[static_cast<size_t>(i)].x), x1 = std::max(x1, p[static_cast<size_t>(i)].x), y1 = std::max(y1, p[static_cast<size_t>(i)].y);
    const double y0 = 2 * p[5].y - y1;
    const auto in = [](double v, int most) { return std::clamp<int64_t>(static_cast<int64_t>(v), 0, most); };
    box_t b{in(x0, w), in(y0, h), in(x1, w), in(y1 + 10, h)};
    if (b.x1 - b.x0 < 8) b.x0 = std::max<int64_t>(0, b.x0 - 8), b.x1 = std::min<int64_t>(w, b.x0 + 16);
    if (b.y1 - b.y0 < 8) b.y0 = std::max<int64_t>(0, b.y0 - 8), b.y1 = std::min<int64_t>(h, b.y0 + 16);
    return b;
}

at::Tensor lower_face(const std::vector<pt> &p, const box_t &b, int w, int h, const at::Device &dev) {
    std::vector<pt> q, hull;
    for (int i : OVAL) if (p[static_cast<size_t>(i)].y > p[5].y) q.push_back(p[static_cast<size_t>(i)]);
    const auto o = at::TensorOptions().dtype(at::kFloat).device(dev);
    if (q.size() < 3) return at::zeros({1, h, w}, o);
    std::sort(q.begin(), q.end(), [](const pt &a, const pt &c) { return a.x < c.x || (a.x == c.x && a.y < c.y); });
    const auto cross = [](const pt &a, const pt &c, const pt &d) { return (c.x - a.x) * (d.y - a.y) - (c.y - a.y) * (d.x - a.x); };
    for (int pass = 0; pass < 2; pass++) {
        const size_t from = hull.size();
        for (const pt &c : q) {
            while (hull.size() >= from + 2 && cross(hull[hull.size() - 2], hull.back(), c) <= 0) hull.pop_back();
            hull.push_back(c);
        }
        hull.pop_back();
        std::reverse(q.begin(), q.end());
    }
    const at::Tensor xs = at::arange(w, o).view({1, w}), ys = at::arange(h, o).view({h, 1});
    at::Tensor in = at::ones({h, w}, o);
    for (size_t i = 0; i < hull.size(); i++) {
        const pt a = hull[i], c = hull[(i + 1) % hull.size()];
        in = in * ((c.x - a.x) * (ys - a.y) - (c.y - a.y) * (xs - a.x) >= 0).to(at::kFloat);
    }
    const int64_t edge = std::max<int64_t>(1, static_cast<int64_t>(0.05 * static_cast<double>(b.x1 - b.x0) * 1.5));
    return blurred(eroded(in.view({1, 1, h, w}), edge + 1), edge).squeeze(0);
}

}

struct mouths_t {
    std::vector<int64_t> example;
    std::vector<double> painted;
    bool seen = false;
};

static mouths_t mouths(const std::vector<points_t> &p, const float *voice, int n_voice) {
    constexpr int A_PICTURE = 640;
    constexpr double TURNED = 0.80;
    constexpr size_t A_MOMENT = 5;
    constexpr double HEARD = 0.02, WIDE = 0.11;
    const size_t n = p.size();
    mouths_t out{std::vector<int64_t>(n), std::vector<double>(n, 1.0)};
    std::vector<double> open(n, 1e9), jaw(n, 0), yaw(n, 0), nod(n, 0);
    for (size_t i = 0; i < n; i++) {
        out.example[i] = static_cast<int64_t>(i);
        if (p[i].all.size() < 468) continue;
        const auto far = [&q = p[i].all](size_t a, size_t b) { return std::hypot(q[a].x - q[b].x, q[a].y - q[b].y); };
        const double high = std::max(1.0, far(10, 152)), l = far(5, 234), r = far(5, 454);
        jaw[i] = far(13, 14) / high, open[i] = jaw[i] + 0.25 * std::max(0.0, far(61, 291) / high - 0.30);
        yaw[i] = (l - r) / std::max(1.0, l + r), nod[i] = far(5, 10) / high;
    }
    const auto quiet = [&](size_t i, int about) {
        const int at = static_cast<int>(i) * A_PICTURE;
        return std::none_of(voice + std::min(n_voice, std::max(0, at - about)), voice + std::min(n_voice, at + A_PICTURE + about), [](float v) { return std::abs(v) > HEARD; });
    };
    const auto away = [&](size_t i) { return !p[i].front || std::abs(yaw[i]) > TURNED; };
    std::vector<double> sorted = open, given(n, 1.0);
    std::sort(sorted.begin(), sorted.end());
    const double calm = sorted[n / 5];
    for (size_t a = 0; a < n;) {
        size_t b = a;
        while (b < n && quiet(b, A_PICTURE * 2)) b++;
        const size_t wide = static_cast<size_t>(std::find_if(jaw.begin() + static_cast<std::ptrdiff_t>(a), jaw.begin() + static_cast<std::ptrdiff_t>(b), [](double v) { return v > WIDE; }) - jaw.begin());
        if (wide < b)
            for (size_t i = std::max(a, wide > 3 ? wide - 3 : 0); i < b; i++) given[i] = 0.0;
        else if (calm < 1e9)
            for (size_t i = a; i < b; i++) {
                if (!quiet(i, A_PICTURE * 5)) continue;
                double best = 1e9;
                for (size_t k = 0; k < n; k++)
                    if (const double d = std::abs(yaw[k] - yaw[i]) + std::abs(nod[k] - nod[i]); open[k] <= calm && !away(k) && d < best) best = d, out.example[i] = static_cast<int64_t>(k);
            }
        a = std::max(b, a + 1);
    }
    for (size_t a = 0; a < n;) {
        size_t b = a;
        while (b < n && away(b)) b++;
        if (b - a >= std::min(A_MOMENT, n))
            for (size_t i = a; i < b; i++) given[i] = 0.0;
        else
            out.seen = true;
        a = std::max(b, a + 1);
    }
    for (size_t i = 0; i < n; i++) {
        double sum = 0;
        for (int k = -2; k <= 2; k++) sum += given[static_cast<size_t>(std::clamp<int64_t>(static_cast<int64_t>(i) + k, 0, static_cast<int64_t>(n) - 1))];
        out.painted[i] = sum / 5;
    }
    return out;
}

struct agt_lips {
    int card = 0;
    bool musetalk = false;
    part_t unet, encode, decode, hear, find, mesh;
    sides_t of;
    at::Tensor mask;
};

template <class Picture>
static int by_musetalk(const agt_lips &l, unsigned char *rgb, int n, int w, int h, const float *voice, int n_voice, std::vector<points_t> &p, const Picture &picture, clock_t_ &clk, void (*step)(void *ctx, int done, int of), void *ctx,
                       char *why, size_t why_len) {
    const size_t meshed = static_cast<size_t>(std::find_if(p.begin(), p.end(), [](const points_t &q) { return !q.all.empty(); }) - p.begin());
    if (meshed == p.size()) { say(why, why_len, "nobody's face is seen from the front in this shot, so no lips can follow the words"); return -1; }
    for (size_t i = 0; i < meshed; i++) p[i].all = p[meshed].all;
    const at::Device dev(at::kCUDA, static_cast<c10::DeviceIndex>(l.card));
    std::vector<std::vector<pt>> still(p.size(), std::vector<pt>(468));
    for (size_t i = 0; i < p.size(); i++) {
        const size_t a = i < 2 ? 0 : i - 2, b = std::min(p.size(), i + 3);
        for (size_t k = 0; k < 468; k++) {
            for (size_t j = a; j < b; j++) still[i][k].x += p[j].all[k].x, still[i][k].y += p[j].all[k].y;
            still[i][k].x /= static_cast<double>(b - a), still[i][k].y /= static_cast<double>(b - a);
        }
    }
    const at::Tensor said = heard_by_musetalk(l.hear, voice, n_voice, n, dev).to(at::kHalf);
    clk.lap("the voice");
    const at::Tensor zero = at::scalar_tensor(0, at::TensorOptions().dtype(at::kLong).device(dev));
    const size_t one = static_cast<size_t>(w) * static_cast<size_t>(h) * 3;
    const int runs = (n + RUN - 1) / RUN;
    const auto latents = [&](const at::Tensor &x) { return l.encode.run({x.to(at::kHalf).contiguous()}).slice(1, 0, 4) * SCALING; };
    for (int r = 0; r < runs; r++) {
        std::vector<at::Tensor> faces, words;
        std::vector<box_t> boxes;
        for (int i = r * RUN; i < (r + 1) * RUN; i++) {
            const int at_ = std::min(i, n - 1);
            const box_t b = box_of(still[static_cast<size_t>(at_)], w, h);
            const at::Tensor cut = picture(at_).slice(1, b.y0, b.y1).slice(2, b.x0, b.x1).unsqueeze(0);
            faces.push_back(at::_upsample_bicubic2d_aa(cut, {MUSE, MUSE}, false).round().clamp(0, 255) / 127.5 - 1.0);
            words.push_back(said[at_]), boxes.push_back(b);
        }
        const at::Tensor face = at::cat(faces);
        at::Tensor hidden = face.clone();
        hidden.slice(2, MUSE / 2).fill_(-1.0);
        clk.lap("the faces cut");
        const at::Tensor in = at::cat({latents(hidden), latents(face)}, 1).contiguous();
        clk.lap("to latents");
        const at::Tensor z = l.unet.run({in, zero, at::stack(words).contiguous()});
        clk.lap("the network");
        const at::Tensor made = (l.decode.run({(z / SCALING).contiguous()}).to(at::kFloat) / 2 + 0.5).clamp(0, 1) * 255.0;
        clk.lap("from latents");
        for (int i = r * RUN, k = 0; i < std::min(n, (r + 1) * RUN); i++, k++) {
            const box_t &b = boxes[static_cast<size_t>(k)];
            const at::Tensor was = picture(i);
            at::Tensor now = was.clone();
            now.slice(1, b.y0, b.y1).slice(2, b.x0, b.x1).copy_(at::_upsample_bicubic2d_aa(made[k].unsqueeze(0), {b.y1 - b.y0, b.x1 - b.x0}, false).squeeze(0));
            const at::Tensor soft = lower_face(still[static_cast<size_t>(i)], b, w, h, dev);
            const at::Tensor out = (now * soft + was * (1 - soft)).round().clamp(0, 255).to(at::kByte).permute({1, 2, 0}).contiguous().to(at::kCPU);
            memcpy(rgb + one * static_cast<size_t>(i), out.data_ptr<uint8_t>(), one);
        }
        clk.lap("laid back");
        if (step) step(ctx, r + 1, runs);
    }
    clk.done(n);
    return 0;
}

extern "C" {

__attribute__((visibility("default"))) agt_lips *agt_lips_open(const char *family, const char *unet, const char *vae, const char *ear, const char *programs, const char *faces, int card, char *why, size_t why_len) {
    try {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || card >= count) { say(why, why_len, "PyTorch's CUDA finds no card " + std::to_string(card)); return nullptr; }
        c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(card));
        const at::Device dev(at::kCUDA, static_cast<c10::DeviceIndex>(card));
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, card);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, card);
        const std::string arch = "/sm_" + std::to_string(major) + std::to_string(minor), dir = programs + arch, fdir = faces + arch;
        if (!std::ifstream(dir + "/unet.pt2") || !std::ifstream(fdir + "/find.pt2")) {
            say(why, why_len, std::string(family) + "'s code is not built for this card's architecture: " + dir + " has no unet.pt2");
            return nullptr;
        }
        auto l = std::make_unique<agt_lips>();
        l->card = card;
        l->find.prog = std::make_unique<Loader>(fdir + "/find.pt2");
        l->mesh.prog = std::make_unique<Loader>(fdir + "/mesh.pt2");
        l->musetalk = !strcmp(family, "musetalk");
        l->unet = open_torch(dir + "/unet.pt2", unet, "u.", l->musetalk ? "" : "state_dict.", at::kHalf, dev);
        l->hear = open_torch(dir + "/hear.pt2", ear, "e.", "model_state_dict.encoder.", at::kFloat, dev);
        l->encode = open_st(dir + "/encode.pt2", vae, dev);
        l->decode = open_st(dir + "/decode.pt2", vae, dev);
        if (l->musetalk) return l.release();
        std::ifstream f(std::string(programs) + "/mask.bin", std::ios::binary);
        l->of.side = !strcmp(family, "latentsync-512") ? 512 : 256;
        const int64_t side = l->of.side;
        std::vector<char> b(static_cast<size_t>(side * side));
        if (!f.read(b.data(), static_cast<std::streamsize>(b.size()))) throw std::runtime_error("its mask of the mouth (mask.bin) could not be read");
        l->mask = (at::from_blob(b.data(), {1, 1, side, side}, at::kByte).to(dev).to(at::kFloat) / 255.0).contiguous();
        return l.release();
    } catch (const std::exception &e) {
        say(why, why_len, std::string(family) + " could not be opened: " + e.what());
        return nullptr;
    }
}

__attribute__((visibility("default"))) void agt_lips_close(agt_lips *l) { delete l; }

__attribute__((visibility("default"))) size_t agt_lips_card_bytes(agt_lips *l) { return l ? l->unet.bytes + l->encode.bytes + l->decode.bytes + l->hear.bytes : 0; }

__attribute__((visibility("default"))) int agt_lips_paint(agt_lips *l, unsigned char *rgb, int n, int w, int h, const float *voice, int n_voice, int steps, unsigned long long seed, int face, int test,
                                                          void (*step)(void *ctx, int done, int of), void *ctx, char *why, size_t why_len) {
    try {
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(l->card));
        const at::Device dev(at::kCUDA, static_cast<c10::DeviceIndex>(l->card));
        at::NoGradGuard ng;
        const size_t one = static_cast<size_t>(w) * static_cast<size_t>(h) * 3;
        const auto picture = [&](int i) { return at::from_blob(rgb + one * static_cast<size_t>(i), {h, w, 3}, at::kByte).to(dev).permute({2, 0, 1}).to(at::kFloat).contiguous(); };
        if (l->musetalk) steps = 1;
        clock_t_ clk;
        const int runs = (n + RUN - 1) / RUN, of = runs * steps;
        finder_t who{l->find, l->mesh, face};
        const int64_t SIDE = l->of.side, LAT = l->of.lat(), CUT_W = l->of.cut_w(), CUT_H = l->of.cut_h(), FEW = l->of.vae();
        const double ratio = l->of.ratio();
        laid_t lay{ratio};
        std::vector<std::array<double, 6>> turn(static_cast<size_t>(n));
        std::vector<points_t> p(static_cast<size_t>(n));
        int first = -1;
        for (int i = 0; i < n; i += RUN) {
            std::vector<at::Tensor> these;
            bool was[RUN] = {false};
            for (int k = i; k < std::min(n, i + RUN); k++) these.push_back(picture(k));
            who.next(these, &p[static_cast<size_t>(i)], was);
            for (int k = 0; k < static_cast<int>(these.size()) && first < 0; k++) if (was[k]) first = i + k;
        }
        clk.lap("the face found");
        if (first < 0 && test) {
            first = 0;
            const double x = (w - 210) / 2.0, y = (h - 280) / 2.0;
            std::vector<pt> round(468, pt{w / 2.0, h / 2.0});
            for (size_t i = 0; i < OVAL.size(); i++) {
                const double a = 2 * M_PI * static_cast<double>(i) / static_cast<double>(OVAL.size());
                round[static_cast<size_t>(OVAL[i])] = {w / 2.0 + 80 * std::sin(a), h / 2.0 - 110 * std::cos(a)};
            }
            for (auto &q : p) q = {{x + 17 * 2.8, y + 20 * 2.8}, {x + 58 * 2.8, y + 20 * 2.8}, {x + 37.5 * 2.8, y + 40 * 2.8}, round, true};
        }
        if (first < 0) { say(why, why_len, face ? "two people's faces are not seen together in this shot, so the lips of the one on that side cannot follow the words" : "nobody's face is seen in this shot, so no lips can follow the words"); return -1; }
        for (int i = 0; i < first; i++) p[static_cast<size_t>(i)] = p[static_cast<size_t>(first)], p[static_cast<size_t>(i)].front = false;
        if (l->musetalk) return by_musetalk(*l, rgb, n, w, h, voice, n_voice, p, picture, clk, step, ctx, why, why_len);
        at::Tensor faces = at::empty({n, 3, SIDE, SIDE}, at::TensorOptions().dtype(at::kFloat).device(dev));
        for (int i = 0; i < n; i++) {
            auto &m = turn[static_cast<size_t>(i)];
            m = lay.on_template(p[static_cast<size_t>(i)]);
            const at::Tensor cut = sampled(picture(i), inverse(m), CUT_W, CUT_H, 127.0, true).floor().clamp(0, 255);
            faces[i].copy_(at::upsample_bicubic2d(cut.unsqueeze(0), {SIDE, SIDE}, false).squeeze(0).round().clamp(0, 255) / 127.5 - 1.0);
        }
        clk.lap("the faces cut");
        const mouths_t mouth = mouths(p, voice, n_voice);
        if (!mouth.seen) { say(why, why_len, "nobody's face is seen from the front in this shot, so no lips can follow the words"); return -1; }
        const at::Tensor states = heard(l->hear, voice, n_voice, n, dev);
        clk.lap("the voice");
        const at::Tensor betas = at::linspace(std::sqrt(0.00085), std::sqrt(0.012), 1000, at::kDouble).pow(2);
        const at::Tensor alphas = at::cumprod(1.0 - betas, 0).contiguous();
        const double *ac = alphas.data_ptr<double>();
        at::Generator gen = at::globalContext().defaultGenerator(dev).clone();
        gen.set_current_seed(seed);
        const auto noise = [&](at::IntArrayRef s) { return at::randn(s, gen, at::TensorOptions().dtype(at::kHalf).device(dev)); };
        const at::Tensor start = noise({1, 4, 1, LAT, LAT}).expand({1, 4, RUN, LAT, LAT}).contiguous();
        const auto latents = [&](const at::Tensor &x) {
            std::vector<at::Tensor> some;
            for (int64_t i = 0; i < RUN; i += FEW) some.push_back(l->encode.run({x.slice(0, i, i + FEW).to(at::kHalf).contiguous()}));
            const std::vector<at::Tensor> ml = at::cat(some).chunk(2, 1);
            const at::Tensor z = ml[0] + at::exp(0.5 * ml[1].clamp(-30.0, 20.0)) * noise(ml[0].sizes());
            return (z * SCALING).permute({1, 0, 2, 3}).unsqueeze(0);
        };
        const at::Tensor small = at::upsample_nearest2d(l->mask, {LAT, LAT}).to(at::kHalf).view({1, 1, 1, LAT, LAT}).expand({1, 1, RUN, LAT, LAT});
        for (int r = 0; r < runs; r++) {
            const int from = r * RUN, have = std::min(RUN, n - from);
            if (std::all_of(mouth.painted.begin() + from, mouth.painted.begin() + from + have, [](double v) { return v <= 0; })) {
                if (step) step(ctx, (r + 1) * steps, of);
                continue;
            }
            at::Tensor idx = at::arange(from, from + RUN, at::kLong).clamp_max(n - 1).to(dev);
            const at::Tensor face = faces.index_select(0, idx), v = states.index_select(0, idx).to(at::kHalf);
            std::vector<int64_t> as(RUN);
            for (int i = 0; i < RUN; i++) as[static_cast<size_t>(i)] = mouth.example[static_cast<size_t>(std::min(from + i, n - 1))];
            const at::Tensor kept = latents(face * l->mask), ref = latents(faces.index_select(0, at::tensor(as, at::kLong).to(dev)));
            clk.lap("to latents");
            const at::Tensor about = at::cat({small, kept, ref}, 1).expand({2, 9, RUN, LAT, LAT});
            const at::Tensor said = at::stack({at::zeros_like(v), v}).contiguous();
            at::Tensor x = start.clone();
            for (int s = 0; s < steps; s++) {
                const auto at_step = [&](int k) { return SIDE == 512 ? 999 - k * 1000 / steps : (steps - 1 - k) * (1000 / steps) + 1; };
                const int t = at_step(s), prev = s + 1 < steps ? at_step(s + 1) : -1;
                const at::Tensor in = at::cat({x.expand({2, 4, RUN, LAT, LAT}), about}, 1).contiguous();
                const std::vector<at::Tensor> e = l->unet.run({in, at::scalar_tensor(t, at::TensorOptions().dtype(at::kLong).device(dev)), said}).to(at::kFloat).chunk(2, 0);
                const at::Tensor eps = e[0] + GUIDANCE * (e[1] - e[0]);
                const double a = ac[t], b = prev >= 0 ? ac[prev] : ac[0];
                const at::Tensor x0 = (x.to(at::kFloat) - std::sqrt(1 - a) * eps) / std::sqrt(a);
                x = (std::sqrt(b) * x0 + std::sqrt(1 - b) * eps).to(at::kHalf);
                if (step) step(ctx, r * steps + s + 1, of);
            }
            clk.lap("the network");
            const at::Tensor z = (x / SCALING).squeeze(0).permute({1, 0, 2, 3}).contiguous();
            std::vector<at::Tensor> some;
            for (int64_t i = 0; i < RUN; i += FEW) some.push_back(l->decode.run({z.slice(0, i, i + FEW).contiguous()}));
            const at::Tensor made = at::cat(some).to(at::kFloat) * (1 - l->mask) + face * l->mask;
            clk.lap("from latents");
            const at::Tensor cut = at::_upsample_bicubic2d_aa(made, {CUT_H, CUT_W}, false);
            for (int i = 0; i < have; i++) {
                const double some = mouth.painted[static_cast<size_t>(from + i)];
                if (some <= 0) continue;
                const size_t at_ = static_cast<size_t>(from + i);
                const at::Tensor was = picture(from + i);
                at::Tensor now = laid_back(was, cut[i], turn[at_]);
                if (mouth.example[at_] != from + i && p[at_].all.size() >= 468) {
                    const at::Tensor in = lower_face(p[at_].all, box_of(p[at_].all, w, h), w, h, dev);
                    now = now * in + was * (1 - in);
                }
                const at::Tensor out = (some < 1 ? now * some + was * (1 - some) : now).clamp(0, 255).to(at::kByte).permute({1, 2, 0}).contiguous().to(at::kCPU);
                memcpy(rgb + one * static_cast<size_t>(from + i), out.data_ptr<uint8_t>(), one);
            }
            clk.lap("laid back");
        }
        clk.done(n);
        return 0;
    } catch (const std::exception &e) {
        say(why, why_len, std::string("the lips could not be painted: ") + e.what());
        return -1;
    }
}

}
