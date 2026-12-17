/*
 * Copyright 2026 Khanh D. Nguyen, Hoang M. Truong, An T. Le.
 * Licensed under the Apache License, Version 2.0.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "aligned.h"
#include "env.h"
#include "../arch.h"
#include <algorithm>
#include <mutex>
#if TCPU_HAL_RVV && defined(__linux__)
#include <sys/mman.h>
#endif

namespace tcpu {

#if TCPU_HAL_RVV && defined(__linux__) && defined(MADV_HUGEPAGE)

namespace {
constexpr std::size_t HP = (std::size_t)2 << 20, BLOCK = (std::size_t)32 << 20;

// Weight blocks. A block is released when its last weight is; nothing inside it
// is reused before that, so only load-time, model-lifetime memory belongs here.
struct Block { char* base; std::size_t size, used, live; };
std::mutex mu;
std::vector<Block>& blocks() { static auto* b = new std::vector<Block>; return *b; }   // outlives every model
} // namespace

void* huge_buffer(std::size_t bytes) {
    if (!hal::env::huge()) return nullptr;
    const std::size_t n = (bytes + HP - 1)/HP*HP;
    void* p = std::aligned_alloc(HP, n);
    if (p) madvise(p, n, MADV_HUGEPAGE);              // advice: without it the buffer still works
    return p;
}

void* weight_alloc(std::size_t bytes) {
    if (bytes == 0) bytes = 128;
    if (!hal::env::huge()) return std::aligned_alloc(128, bytes);
    std::lock_guard<std::mutex> lock(mu);
    auto& bs = blocks();
    if (bs.empty() || bs.back().size - bs.back().used < bytes) {
        const std::size_t n = std::max(BLOCK, bytes);
        char* p = static_cast<char*>(huge_buffer(n));
        if (!p) return nullptr;
        bs.push_back({p, n, 0, 0});
    }
    Block& b = bs.back();
    void* p = b.base + b.used;
    b.used += bytes;
    b.live++;
    return p;
}

void weight_free(void* p) {
    if (!p) return;
    if (!hal::env::huge()) { std::free(p); return; }
    std::lock_guard<std::mutex> lock(mu);
    auto& bs = blocks();
    for (std::size_t i = 0; i < bs.size(); i++) {
        Block& b = bs[i];
        if ((char*)p < b.base || (char*)p >= b.base + b.size) continue;
        if (--b.live == 0) {
            std::free(b.base);
            bs.erase(bs.begin() + (std::ptrdiff_t)i);
        }
        return;
    }
}

#else

void* huge_buffer(std::size_t) { return nullptr; }
void* weight_alloc(std::size_t bytes) { return std::aligned_alloc(128, bytes ? bytes : 128); }
void  weight_free(void* p) { std::free(p); }

#endif

} // namespace tcpu
