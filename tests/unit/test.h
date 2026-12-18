// A minimal test harness: TEST(name) { CHECK(...); }, run by main.cpp. No third-party framework, no GPU.
#pragma once

#include <cstdio>
#include <vector>

namespace srup_test {

struct Case {
    const char* name;
    void (*fn)();
};

std::vector<Case>& registry();
extern int failures;

struct Register {
    Register(const char* name, void (*fn)()) { registry().push_back({name, fn}); }
};

}  // namespace srup_test

#define TEST(name)                                                       \
    static void name();                                                  \
    static const srup_test::Register register_##name(#name, &name);      \
    static void name()

#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::printf("  FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
            ++srup_test::failures;                                                     \
        }                                                                              \
    } while (0)
