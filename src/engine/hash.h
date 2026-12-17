// SHA-256 through Windows CNG (no third-party code).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace srup {

class Sha256 {
public:
    Sha256();
    ~Sha256();
    Sha256(const Sha256&) = delete;
    Sha256& operator=(const Sha256&) = delete;
    void update(const void* data, size_t bytes);
    std::string hex();  // finishes the hash: 64 lowercase hex digits

private:
    void* alg_ = nullptr;   // BCRYPT_ALG_HANDLE
    void* hash_ = nullptr;  // BCRYPT_HASH_HANDLE
};

}  // namespace srup
