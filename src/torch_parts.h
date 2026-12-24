#ifndef AIGEARBOX_TORCH_PARTS_H
#define AIGEARBOX_TORCH_PARTS_H

#include "json.h"
#include "stfile.h"

#include <ATen/ATen.h>
#include <cuda_runtime_api.h>

#include <chrono>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<char> file_bytes(const std::string &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error(path + " could not be read");
    std::vector<char> b(static_cast<size_t>(f.tellg()));
    f.seekg(0);
    if (!f.read(b.data(), static_cast<std::streamsize>(b.size()))) throw std::runtime_error(path + " could not be read");
    return b;
}

at::ScalarType kind_named(const std::string &k) {
    static const std::map<std::string, at::ScalarType> K = {
        {"float32", at::kFloat}, {"float16", at::kHalf}, {"bfloat16", at::kBFloat16}, {"float8_e4m3fn", at::kFloat8_e4m3fn},
        {"uint8", at::kByte}, {"int64", at::kLong}, {"bool", at::kBool}};
    const auto i = K.find(k);
    if (i == K.end()) throw std::runtime_error("a weight of kind " + k + ", which this module does not take");
    return i->second;
}

at::ScalarType kind_of(ag_st_kind k) {
    switch (k) {
    case AG_ST_F32: return at::kFloat;
    case AG_ST_F16: return at::kHalf;
    case AG_ST_BF16: return at::kBFloat16;
    case AG_ST_F8_E4M3: return at::kFloat8_e4m3fn;
    case AG_ST_U8: return at::kByte;
    case AG_ST_I64: return at::kLong;
    case AG_ST_BOOL: return at::kBool;
    case AG_ST_I8: return at::kChar;
    }
    throw std::runtime_error("a tensor of a kind this module does not take");
}

struct weight_t {
    std::string file, key, kind;
    std::string with, with_key, share;
    std::vector<int64_t> shape;
};

std::map<std::string, weight_t> map_read(const std::string &path) {
    const std::vector<char> b = file_bytes(path);
    ag_json j = {b.data(), b.data() + b.size(), 0};
    std::map<std::string, weight_t> out;
    char key[512], word[512];
    auto bad = [&]() { return std::runtime_error(path + " is not a map the road wrote"); };
    if (!ag_json_take(&j, '{')) throw bad();
    do {
        if (!ag_json_string(&j, key, sizeof(key)) || !ag_json_take(&j, ':')) throw bad();
        if (strcmp(key, "weights") != 0) {
            if (!ag_json_skip(&j)) throw bad();
            continue;
        }
        if (!ag_json_take(&j, '{')) throw bad();
        if (ag_json_take(&j, '}')) continue;
        do {
            char name[512];
            if (!ag_json_string(&j, name, sizeof(name)) || !ag_json_take(&j, ':') || !ag_json_take(&j, '{')) throw bad();
            weight_t w;
            do {
                if (!ag_json_string(&j, key, sizeof(key)) || !ag_json_take(&j, ':')) throw bad();
                if (!strcmp(key, "shape")) {
                    if (!ag_json_take(&j, '[')) throw bad();
                    if (!ag_json_take(&j, ']')) {
                        do {
                            int64_t d;
                            if (!ag_json_int(&j, &d)) throw bad();
                            w.shape.push_back(d);
                        } while (ag_json_take(&j, ','));
                        if (!ag_json_take(&j, ']')) throw bad();
                    }
                } else {
                    if (!ag_json_string(&j, word, sizeof(word))) throw bad();
                    if (!strcmp(key, "file")) w.file = word;
                    else if (!strcmp(key, "key")) w.key = word;
                    else if (!strcmp(key, "kind")) w.kind = word;
                    else if (!strcmp(key, "with")) w.with = word;
                    else if (!strcmp(key, "with_key")) w.with_key = word;
                    else if (!strcmp(key, "share")) w.share = word;
                }
            } while (ag_json_take(&j, ','));
            if (!ag_json_take(&j, '}') || w.file.empty() || w.key.empty() || w.kind.empty()) throw bad();
            out.emplace(name, std::move(w));
        } while (ag_json_take(&j, ','));
        if (!ag_json_take(&j, '}')) throw bad();
    } while (ag_json_take(&j, ','));
    if (!ag_json_take(&j, '}') || j.bad) throw bad();
    return out;
}

struct files_t {
    std::string model, companions;
    std::map<std::string, std::unique_ptr<ag_st_file, void (*)(ag_st_file *)>> open;
    const ag_st_file &get(const std::string &label) {
        auto i = open.find(label);
        if (i != open.end()) return *i->second;
        const size_t slash = label.rfind('/');
        const std::string path = slash == std::string::npos ? model : companions + "/" + label.substr(slash + 1);
        std::unique_ptr<ag_st_file, void (*)(ag_st_file *)> f(new ag_st_file{}, [](ag_st_file *p) { ag_st_close(p); delete p; });
        char why[512];
        if (ag_st_open(path.c_str(), f.get(), why, sizeof(why)) != 0) throw std::runtime_error(why);
        return *open.emplace(label, std::move(f)).first->second;
    }
};

at::Tensor weight_of(files_t &files, const weight_t &w) {
    const ag_st_file &f = files.get(w.file);
    const ag_st_tensor *t = ag_st_find(&f, w.key.c_str());
    if (!t) throw std::runtime_error(w.file + " has no " + w.key);
    std::vector<int64_t> shape(t->shape, t->shape + t->n_dims);
    at::Tensor x = at::from_blob(const_cast<void *>(t->data), shape, at::TensorOptions().dtype(kind_of(t->kind)));
    return x.to(kind_named(w.kind)).reshape(w.shape).contiguous();
}

size_t card_free() {
    size_t f = 0, total = 0;
    cudaMemGetInfo(&f, &total);
    return f;
}

double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

}

#endif
