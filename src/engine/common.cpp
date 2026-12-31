#include "common.h"
#include "cuda_text.h"

#include <algorithm>

#include <windows.h>

namespace srup {

CancelFlag& current_cancel() {
    thread_local CancelFlag f = nullptr;
    return f;
}

LoadMonitor*& current_load_monitor() {
    thread_local LoadMonitor* m = nullptr;
    return m;
}

void load_point(uint64_t bytes) {
    check_cancel(current_cancel());
    LoadMonitor* m = current_load_monitor();
    if (!m) return;
    m->done += bytes;
    if (m->progress && m->total > 0) {
        const double f = std::min(1.0, static_cast<double>(m->done) / static_cast<double>(m->total));
        if (f >= m->reported + 0.01) {
            m->reported = f;
            m->progress(m->user, f);
        }
    }
}

void throw_cuda_error(cudaError_t err, const char* expr, const char* file, int line) {
    const std::string msg = std::string("CUDA error ") + cuda_error_name(err) + " (" + cuda_error_text(err) +
                            ") in " + expr + " at " + file + ":" + std::to_string(line);
    if (err == cudaErrorMemoryAllocation) {
        cudaGetLastError();  // not sticky: clear it so that later launch checks do not report it again
        throw DeviceOutOfMemory(msg);
    }
    throw CudaError(err, msg);
}

std::string utf8_from_wide(const std::wstring& w) {
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}

std::wstring wide_from_utf8(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

}  // namespace srup
