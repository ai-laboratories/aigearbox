#pragma once

#include <cstddef>

size_t agt_ram_asked();
size_t agt_ram_now();

class agt_ram_scope {
public:
    explicit agt_ram_scope(bool on);
    ~agt_ram_scope();
    agt_ram_scope(const agt_ram_scope &) = delete;
    agt_ram_scope &operator=(const agt_ram_scope &) = delete;

private:
    bool was_;
};
