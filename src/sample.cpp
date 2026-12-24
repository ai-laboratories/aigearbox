#include "aigearbox/sample.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <random>
#include <unordered_map>
#include <vector>

extern "C" int ag_model_meta_number(const struct ag_model *m, const char *key, double *out);

namespace {

struct cand {
    int32_t id;
    float logit;
    float p;
};

struct cand_array {
    cand *data;
    size_t size;
    bool sorted;
};

bool comp(const cand &a, const cand &b) { return a.logit > b.logit; }

void partial_sort_to(const cand_array &cur, int npartial, std::vector<cand> &res) {
    constexpr int nbuckets = 128;
    constexpr float bucket_low = -10.0f, bucket_high = 10.0f;
    constexpr float bucket_scale = nbuckets / (bucket_high - bucket_low);
    constexpr float bucket_inter = -bucket_low * bucket_scale;
    std::vector<int> bucket_idx;
    std::vector<int> histo(nbuckets, 0);
    std::vector<cand *> bucket_ptrs;
    bucket_idx.reserve(cur.size);
    for (int i = 0; i < (int)cur.size; ++i) {
        const float val = cur.data[i].logit;
        int ib = int(bucket_scale * val + bucket_inter);
        ib = std::max(0, std::min(nbuckets - 1, ib));
        bucket_idx.push_back(ib);
        ++histo[ib];
    }
    int nhave = 0, ib = nbuckets - 1;
    for (; ib >= 0; --ib) {
        nhave += histo[ib];
        if (nhave >= npartial) break;
    }
    res.resize(nhave);
    cand *ptr = res.data();
    bucket_ptrs.reserve(nbuckets - ib);
    for (int j = nbuckets - 1; j >= ib; --j) {
        bucket_ptrs.push_back(ptr);
        ptr += histo[j];
    }
    for (int i = 0; i < (int)cur.size; ++i) {
        const int j = bucket_idx[i];
        if (j >= ib) *bucket_ptrs[nbuckets - 1 - j]++ = cur.data[i];
    }
    ptr = res.data();
    int ndone = 0;
    for (int j = nbuckets - 1; j > ib; --j) {
        std::sort(ptr, ptr + histo[j], comp);
        ptr += histo[j];
        ndone += histo[j];
    }
    std::partial_sort(ptr, ptr + npartial - ndone, ptr + histo[ib], comp);
}

void partial_sort_inplace(cand_array *cur, int npartial) {
    if (npartial <= 128) {
        std::partial_sort(cur->data, cur->data + npartial, cur->data + cur->size, comp);
        cur->size = npartial;
        cur->sorted = true;
        return;
    }
    std::vector<cand> tmp;
    partial_sort_to(*cur, npartial, tmp);
    std::copy(tmp.data(), tmp.data() + npartial, cur->data);
    cur->size = npartial;
    cur->sorted = true;
}

void softmax(cand_array *cur, bool do_sort) {
    if (do_sort && !cur->sorted) partial_sort_inplace(cur, (int)cur->size);
    float max_l = cur->data[0].logit;
    if (!cur->sorted)
        for (size_t i = 1; i < cur->size; ++i) max_l = std::max(max_l, cur->data[i].logit);
    float cum_sum = 0.0f;
    for (size_t i = 0; i < cur->size; ++i) {
        const float p = expf(cur->data[i].logit - max_l);
        cur->data[i].p = p;
        cum_sum += p;
    }
    for (size_t i = 0; i < cur->size; ++i) cur->data[i].p /= cum_sum;
}

void top_k(cand_array *cur, int32_t k) {
    if (k <= 0) return;
    k = std::min(k, (int)cur->size);
    if (!cur->sorted) partial_sort_inplace(cur, k);
    cur->size = k;
}

void top_p(cand_array *cur, float p, size_t min_keep, std::vector<cand> &buf_sort) {
    if (p >= 1.0f) return;
    softmax(cur, false);
    size_t k = cur->size;
    cand *pdata = cur->data;
    if (!cur->sorted && cur->size > 1024) {
        k = std::min<size_t>(256, cur->size);
        partial_sort_to(*cur, (int)k, buf_sort);
        pdata = buf_sort.data();
    } else if (!cur->sorted) {
        partial_sort_inplace(cur, (int)k);
    }
    float cum_sum = 0.0f;
    size_t last_idx = cur->size;
    for (size_t i = 0; i < cur->size; ++i) {
        cum_sum += pdata[i].p;
        if (cum_sum >= p && i + 1 >= min_keep) {
            last_idx = i + 1;
            break;
        }
        if (!cur->sorted && i == k - 1) {
            k = cur->size;
            partial_sort_to(*cur, (int)k, buf_sort);
            pdata = buf_sort.data();
        }
    }
    if (!cur->sorted) {
        std::copy(buf_sort.data(), buf_sort.data() + last_idx, cur->data);
        cur->sorted = true;
    }
    cur->size = last_idx;
}

void min_p(cand_array *cur, float p, size_t min_keep) {
    if (p <= 0.0f || !cur->size) return;
    bool applied = false;
    if (!cur->sorted) {
        std::vector<cand> filtered;
        float max_logit = -FLT_MAX;
        for (size_t i = 0; i < cur->size; ++i) max_logit = std::max(max_logit, cur->data[i].logit);
        const float min_logit = max_logit + logf(p);
        for (size_t i = 0; i < cur->size; ++i)
            if (cur->data[i].logit >= min_logit) filtered.push_back(cur->data[i]);
        if (!filtered.empty() && filtered.size() >= min_keep) {
            std::copy(filtered.begin(), filtered.end(), cur->data);
            cur->size = filtered.size();
            applied = true;
        }
    }
    if (!applied) {
        if (!cur->sorted) partial_sort_inplace(cur, (int)cur->size);
        const float min_logit = cur->data[0].logit + logf(p);
        size_t i = 1;
        for (; i < cur->size; ++i)
            if (cur->data[i].logit < min_logit && i >= min_keep) break;
        cur->size = i;
    }
}

void temperature(cand_array *cur, float temp) {
    if (cur->size == 0) return;
    if (temp <= 0.0f) {
        size_t max_i = 0;
        float max_l = cur->data[0].logit;
        for (size_t i = 1; i < cur->size; ++i) {
            if (cur->data[i].logit > max_l) {
                cur->data[max_i].logit = -INFINITY;
                max_i = i;
                max_l = cur->data[i].logit;
            } else {
                cur->data[i].logit = -INFINITY;
            }
        }
        return;
    }
    for (size_t i = 0; i < cur->size; ++i) cur->data[i].logit /= temp;
}

size_t greedy(const cand_array *cur) {
    size_t sel = 0;
    for (size_t i = 1; i < cur->size; ++i)
        if (cur->data[i].logit > cur->data[sel].logit) sel = i;
    return sel;
}

long dist(cand_array *cur, std::mt19937 &rng) {
    if (cur->size == 0) return -1;
    std::uniform_real_distribution<double> u(0.0f, 1.0f);
    if (cur->size == 1) {
        (void)u(rng);
        cur->data[0].p = 1.0f;
        return 0;
    }
    float max_l = cur->data[0].logit;
    if (!cur->sorted)
        for (size_t i = 1; i < cur->size; ++i) max_l = std::max(max_l, cur->data[i].logit);
    double sum_cum = 0.0f;
    for (size_t i = 0; i < cur->size; ++i) {
        const float p = expf(cur->data[i].logit - max_l);
        cur->data[i].p = p;
        sum_cum += p;
    }
    const double rnd = u(rng);
    double sum_run = 0.0f;
    const double sum_tgt = sum_cum * rnd;
    long sel = (long)cur->size - 1;
    bool found = false;
    for (size_t i = 0; i < cur->size; ++i) {
        if (!found) {
            sum_run += cur->data[i].p;
            if (sum_run >= sum_tgt) {
                sel = (long)i;
                found = true;
            }
        }
        cur->data[i].p /= sum_cum;
    }
    return sel;
}

uint32_t rng_seed(uint32_t seed) {
    if (seed == AG_SEED_RANDOM) {
        static bool is_rd_prng = std::random_device().entropy() == 0;
        if (is_rd_prng) return (uint32_t)std::chrono::system_clock::now().time_since_epoch().count();
        std::random_device rd;
        return rd();
    }
    return seed;
}

}

struct ag_sampler {
    ag_sampling sp;
    int n_vocab;
    uint32_t seed_cur;
    std::mt19937 rng;
    std::vector<cand> cur, buf_sort;
    std::vector<int32_t> ring;
    size_t ring_first = 0, ring_size = 0;
    std::unordered_map<int32_t, int> count;
};

extern "C" void ag_sampling_defaults(ag_sampling *sp, const struct ag_model *m) {
    *sp = ag_sampling{};
    sp->temp = 0.80f;
    sp->top_k = 40;
    sp->top_p = 0.95f;
    sp->min_p = 0.05f;
    sp->penalty_last_n = 64;
    sp->penalty_repeat = 1.00f;
    sp->seed = AG_SEED_RANDOM;
    if (!m) return;
    double v;
    if (ag_model_meta_number(m, "general.sampling.top_k", &v) == 0) sp->top_k = (int)v;
    if (ag_model_meta_number(m, "general.sampling.top_p", &v) == 0) sp->top_p = (float)v;
    if (ag_model_meta_number(m, "general.sampling.min_p", &v) == 0) sp->min_p = (float)v;
    if (ag_model_meta_number(m, "general.sampling.temp", &v) == 0) sp->temp = (float)v;
    if (ag_model_meta_number(m, "general.sampling.penalty_last_n", &v) == 0) sp->penalty_last_n = (int)v;
    if (ag_model_meta_number(m, "general.sampling.penalty_repeat", &v) == 0) sp->penalty_repeat = (float)v;
}

extern "C" ag_sampler *ag_sampler_new(const ag_sampling *sp, int n_vocab) {
    ag_sampler *s = new ag_sampler;
    s->sp = *sp;
    s->n_vocab = n_vocab;
    s->seed_cur = rng_seed(sp->seed);
    s->rng = std::mt19937(s->seed_cur);
    s->cur.resize((size_t)n_vocab);
    if (sp->penalty_last_n > 0) s->ring.resize((size_t)sp->penalty_last_n);
    return s;
}

extern "C" void ag_sampler_free(ag_sampler *s) { delete s; }

extern "C" uint32_t ag_sampler_seed(const ag_sampler *s) { return s->seed_cur; }

extern "C" void ag_sampler_accept(ag_sampler *s, int32_t token) {
    const int n = s->sp.penalty_last_n;
    if (n <= 0) return;
    s->count[token]++;
    if (s->ring_size >= (size_t)n) {
        const int32_t old = s->ring[s->ring_first];
        if (--s->count[old] == 0) s->count.erase(old);
        s->ring[s->ring_first] = token;
        s->ring_first = (s->ring_first + 1) % (size_t)n;
    } else {
        s->ring[(s->ring_first + s->ring_size) % (size_t)n] = token;
        s->ring_size++;
    }
}

extern "C" int ag_sampler_cand_ok(const ag_sampler *s, int n_cand) {
    const ag_sampling &sp = s->sp;
    if (sp.top_k <= 0 || sp.n_probs != 0) return 0;
    const bool penalties = sp.penalty_last_n != 0 && !(sp.penalty_repeat == 1.0f && sp.penalty_freq == 0.0f && sp.penalty_present == 0.0f);
    if (!penalties) return sp.top_k <= n_cand;
    if (sp.penalty_repeat < 1.0f || sp.penalty_freq < 0.0f || sp.penalty_present < 0.0f) return 0;
    return sp.top_k + (int)s->count.size() <= n_cand;
}

static int32_t sample_from(ag_sampler *s, size_t n);

extern "C" int32_t ag_sampler_sample_cand(ag_sampler *s, const int32_t *ids, const float *vals, int n) {
    std::vector<std::pair<int32_t, float>> v((size_t)n);
    for (int i = 0; i < n; i++) v[(size_t)i] = {ids[i], vals[i]};
    std::sort(v.begin(), v.end(), [](const std::pair<int32_t, float> &a, const std::pair<int32_t, float> &b) { return a.first < b.first; });
    for (int i = 0; i < n; i++) s->cur[(size_t)i] = cand{v[(size_t)i].first, v[(size_t)i].second, 0.0f};
    return sample_from(s, (size_t)n);
}

extern "C" int32_t ag_sampler_sample(ag_sampler *s, const float *logits) {
    for (int i = 0; i < s->n_vocab; i++) s->cur[(size_t)i] = cand{i, logits[i], 0.0f};
    return sample_from(s, (size_t)s->n_vocab);
}

static int32_t sample_from(ag_sampler *s, size_t n) {
    const ag_sampling &sp = s->sp;
    cand_array a{s->cur.data(), n, false};
    const bool penalties = sp.penalty_last_n != 0 && !(sp.penalty_repeat == 1.0f && sp.penalty_freq == 0.0f && sp.penalty_present == 0.0f);
    if (penalties) {
        for (size_t i = 0; i < a.size; ++i) {
            const auto it = s->count.find(a.data[i].id);
            if (it == s->count.end()) continue;
            const int c = it->second;
            if (a.data[i].logit <= 0) a.data[i].logit *= sp.penalty_repeat;
            else a.data[i].logit /= sp.penalty_repeat;
            a.data[i].logit -= float(c) * sp.penalty_freq + float(c > 0) * sp.penalty_present;
        }
        a.sorted = false;
    }
    top_k(&a, sp.top_k);
    top_p(&a, sp.top_p, (size_t)sp.min_keep, s->buf_sort);
    min_p(&a, sp.min_p, (size_t)sp.min_keep);
    temperature(&a, sp.temp);
    const bool use_greedy = sp.n_probs == 0 && sp.temp == 0.0f;
    const long sel = use_greedy ? (long)greedy(&a) : dist(&a, s->rng);
    return sel < 0 ? -1 : a.data[sel].id;
}
