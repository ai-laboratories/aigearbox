#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

struct agt_gguf {
    enum kind_t : uint32_t { F32 = 0, F16 = 1, Q8_0 = 8 };
    struct tensor_t {
        std::vector<int64_t> shape;
        uint32_t kind = 0;
        uint64_t off = 0;
        const uint8_t *data = nullptr;
        int64_t n = 1;
    };
    std::map<std::string, tensor_t> tensors;

    explicit agt_gguf(const std::string &path) : path_(path) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat st {};
        if (fd < 0 || fstat(fd, &st) != 0 || st.st_size < 24) {
            if (fd >= 0) ::close(fd);
            throw std::runtime_error(path + " could not be read");
        }
        len_ = static_cast<size_t>(st.st_size);
        void *m = mmap(nullptr, len_, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) throw std::runtime_error(path + " could not be mapped");
        map_ = static_cast<const uint8_t *>(m);
        try {
            read();
        } catch (...) {
            munmap(const_cast<uint8_t *>(map_), len_);
            throw;
        }
    }
    ~agt_gguf() { munmap(const_cast<uint8_t *>(map_), len_); }
    agt_gguf(const agt_gguf &) = delete;
    agt_gguf &operator=(const agt_gguf &) = delete;

    const tensor_t &get(const std::string &name) const {
        const auto i = tensors.find(name);
        if (i == tensors.end()) throw std::runtime_error(path_ + " has no " + name);
        return i->second;
    }

private:
    std::string path_;
    const uint8_t *map_ = nullptr;
    size_t len_ = 0, at_ = 0;

    [[noreturn]] void bad() const { throw std::runtime_error(path_ + " is not a GGUF file this module reads"); }
    const uint8_t *take(uint64_t n) {
        if (n > len_ - at_) bad();
        const uint8_t *p = map_ + at_;
        at_ += static_cast<size_t>(n);
        return p;
    }
    template <typename T> T num() {
        T v;
        memcpy(&v, take(sizeof(T)), sizeof(T));
        return v;
    }
    std::string text() {
        const uint64_t n = num<uint64_t>();
        return std::string(reinterpret_cast<const char *>(take(n)), static_cast<size_t>(n));
    }
    void skip(uint32_t kind, int deep = 0) {
        static const uint8_t WIDE[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        if (kind == 8) { take(num<uint64_t>()); return; }
        if (kind == 9) {
            const uint32_t of = num<uint32_t>();
            const uint64_t n = num<uint64_t>();
            if (deep > 2) bad();
            if (of < 13 && WIDE[of]) {
                if (n > len_) bad();
                take(n * WIDE[of]);
            } else
                for (uint64_t i = 0; i < n; i++) skip(of, deep + 1);
            return;
        }
        if (kind > 12) bad();
        take(WIDE[kind]);
    }
    void read() {
        if (memcmp(take(4), "GGUF", 4) != 0 || num<uint32_t>() < 2) bad();
        const uint64_t n = num<uint64_t>(), pairs = num<uint64_t>();
        uint64_t wide = 32;
        for (uint64_t i = 0; i < pairs; i++) {
            const std::string key = text();
            const uint32_t kind = num<uint32_t>();
            if (key == "general.alignment" && kind == 4) wide = num<uint32_t>();
            else skip(kind);
        }
        if (!wide || wide > 65536) bad();
        for (uint64_t i = 0; i < n; i++) {
            const std::string name = text();
            tensor_t t;
            const uint32_t dims = num<uint32_t>();
            if (dims < 1 || dims > 8) bad();
            for (uint32_t d = 0; d < dims; d++) {
                const uint64_t e = num<uint64_t>();
                if (!e || e > len_) bad();
                t.shape.insert(t.shape.begin(), static_cast<int64_t>(e));
                if (t.n > static_cast<int64_t>(len_) / static_cast<int64_t>(e) * 2) bad();
                t.n *= static_cast<int64_t>(e);
            }
            t.kind = num<uint32_t>(), t.off = num<uint64_t>();
            tensors.emplace(name, std::move(t));
        }
        const uint64_t data = (at_ + wide - 1) / wide * wide;
        for (auto &[name, t] : tensors) {
            const uint64_t bytes = t.kind == F32 ? 4 * static_cast<uint64_t>(t.n) : t.kind == F16 ? 2 * static_cast<uint64_t>(t.n) : static_cast<uint64_t>(t.n) / 32 * 34;
            if (data > len_ || t.off > len_ - data || ((t.kind == F32 || t.kind == F16 || t.kind == Q8_0) && bytes > len_ - data - t.off)) bad();
            t.data = map_ + data + t.off;
        }
    }
};
