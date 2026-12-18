// SR Upscale engine: shared helpers (errors, host BF16 conversion, timing).
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

namespace srup {

[[noreturn]] void throw_cuda_error(cudaError_t err, const char* expr, const char* file, int line);

// Errors the C interface maps to its status codes. A failed allocation leaves no sticky error behind (it is
// cleared), so the engine stays usable after DeviceOutOfMemory.
class CudaError : public std::runtime_error {
public:
    CudaError(cudaError_t code, const std::string& msg) : std::runtime_error(msg), code_(code) {}
    cudaError_t code() const { return code_; }

private:
    cudaError_t code_;
};
class DeviceOutOfMemory : public std::runtime_error {
public:
    explicit DeviceOutOfMemory(const std::string& msg, uint64_t needed = 0, uint64_t free_bytes = 0)
        : std::runtime_error(msg), needed_(needed), free_(free_bytes) {}
    uint64_t needed() const { return needed_; }      // dedicated VRAM the call needed (with the margin)
    uint64_t free_bytes() const { return free_; }    // dedicated VRAM free when it checked
private:
    uint64_t needed_, free_;
};
// Thrown at a cancellation point when the caller's cancel flag is set.
// The system could not provide memory (the commit limit reached): SRUP_E_HOST_OUT_OF_MEMORY with the message.
class HostOutOfMemory : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};
class Cancelled : public std::exception {
public:
    const char* what() const noexcept override { return "cancelled"; }
};
// The cancel flags the engine polls: the caller's token and, for engine calls, the engine's own flag, which
// srup_engine_destroy sets to stop a call in progress (Eject); with several devices also the call's own stop flag,
// which an error on one device sets to stop the others. Any one set means cancelled; none: no cancellation.
struct CancelFlag {
    const std::atomic<int>* a = nullptr;
    const std::atomic<int>* b = nullptr;
    const std::atomic<int>* c = nullptr;
    CancelFlag() = default;
    CancelFlag(std::nullptr_t) {}
    CancelFlag(const std::atomic<int>* f) : a(f) {}
    CancelFlag(const std::atomic<int>* f, const std::atomic<int>* g) : a(f), b(g) {}
    CancelFlag(const std::atomic<int>* f, const std::atomic<int>* g, const std::atomic<int>* h) : a(f), b(g), c(h) {}
    explicit operator bool() const { return a || b || c; }
};
inline bool cancel_requested(CancelFlag f) {
    return (f.a && f.a->load(std::memory_order_relaxed) != 0) || (f.b && f.b->load(std::memory_order_relaxed) != 0) ||
           (f.c && f.c->load(std::memory_order_relaxed) != 0);
}
inline void check_cancel(CancelFlag f) {
    if (cancel_requested(f)) throw Cancelled();
}
// The cancel flag of the C-interface call running on this thread (null outside such a call or without a token).
// Engine code deep inside the call polls it at its cancellation points.
CancelFlag& current_cancel();
class CancelScope {
public:
    explicit CancelScope(CancelFlag f) : prev_(current_cancel()) { current_cancel() = f; }
    ~CancelScope() { current_cancel() = prev_; }
    CancelScope(const CancelScope&) = delete;
    CancelScope& operator=(const CancelScope&) = delete;

private:
    CancelFlag prev_;
};
// Model loading on this thread: bytes of tensor data taken from the files so far, for progress and cancellation.
struct LoadMonitor {
    uint64_t total = 0, done = 0;
    void (*progress)(void* user, double fraction) = nullptr;
    void* user = nullptr;
    double reported = -1.0;
};
LoadMonitor*& current_load_monitor();
// Called for each tensor read from a model file: progress (at most every 1 %) and a cancellation point.
void load_point(uint64_t bytes);

#define SRUP_CUDA(expr)                                                              \
    do {                                                                             \
        cudaError_t srup_err_ = (expr);                                              \
        if (srup_err_ != cudaSuccess) ::srup::throw_cuda_error(srup_err_, #expr, __FILE__, __LINE__); \
    } while (0)

#define SRUP_CHECK_LAUNCH() SRUP_CUDA(cudaGetLastError())

#define SRUP_REQUIRE(cond, msg)                                                      \
    do {                                                                             \
        if (!(cond)) throw std::runtime_error(std::string(msg));                     \
    } while (0)

// BF16 <-> float on the host, round to nearest even (matches torch's .to(bfloat16)).
inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40);  // NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float round_bf16(float f) { return bf16_to_f32(f32_to_bf16(f)); }

class Stopwatch {
public:
    Stopwatch() : start_(std::chrono::steady_clock::now()) {}
    double seconds() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
    }
    void reset() { start_ = std::chrono::steady_clock::now(); }

private:
    std::chrono::steady_clock::time_point start_;
};

std::string utf8_from_wide(const std::wstring& w);
std::wstring wide_from_utf8(const std::string& s);

}  // namespace srup
