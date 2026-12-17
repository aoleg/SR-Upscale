#include "linear_backend.h"

#include <atomic>
#include <stdexcept>

namespace srup {

namespace {
std::atomic<int> g_backend{static_cast<int>(LinearBackend::Cutlass)};
}

LinearBackend parse_linear_backend(const std::string& name) {
    if (name == "cutlass") return LinearBackend::Cutlass;
    if (name == "cutlass-sk") return LinearBackend::CutlassStreamK;
    throw std::runtime_error("unknown GEMM kernels " + name + " (cutlass|cutlass-sk)");
}

void set_linear_backend(LinearBackend b) { g_backend.store(static_cast<int>(b)); }

LinearBackend linear_backend() { return static_cast<LinearBackend>(g_backend.load()); }

}  // namespace srup
