// Runs every TEST, or those whose name contains the first argument. Exit code 1 when a check failed.
#include <cstring>
#include <exception>

#include "test.h"

namespace srup_test {

std::vector<Case>& registry() {
    static std::vector<Case> cases;
    return cases;
}
int failures = 0;

}  // namespace srup_test

int main(int argc, char** argv) {
    const char* filter = argc > 1 ? argv[1] : nullptr;
    int run = 0;
    for (const auto& c : srup_test::registry()) {
        if (filter && !std::strstr(c.name, filter)) continue;
        std::printf("%s\n", c.name);
        const int before = srup_test::failures;
        try {
            c.fn();
        } catch (const std::exception& e) {
            std::printf("  FAILED: exception: %s\n", e.what());
            ++srup_test::failures;
        } catch (...) {
            std::printf("  FAILED: unknown exception\n");
            ++srup_test::failures;
        }
        if (srup_test::failures == before) std::printf("  ok\n");
        ++run;
    }
    std::printf("%d tests, %d failed checks\n", run, srup_test::failures);
    return srup_test::failures ? 1 : 0;
}
