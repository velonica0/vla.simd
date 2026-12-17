/*
 * Copyright 2026 Khanh D. Nguyen, Hoang M. Truong, An T. Le.
 * Licensed under the Apache License, Version 2.0.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <cstddef>
#include <cstdlib>
#include <new>
#include <vector>

// std::vector whose storage is aligned to 128 bytes, one full vector register
// on the K3's A100 cores. A vector load there pays a penalty per load
// instruction unless its address is a multiple of 128 (measured: 12 -> 54 ns per
// k-step for the tile kernel's loads at malloc's 16-byte alignment), so the
// operands of the IME kernels live in these. Everywhere else it is a plain
// vector with a larger alignment.
//
// On RVV builds large buffers also ask for transparent huge pages. The K3's cores
// stream tens of MB of weights per query, and with 4 KB pages the tile GEMM spent
// a large part of its time on address translation, not on the transfers: huge
// pages took TurboVLA from 85 to 72 ms per chunk. avec does it per buffer from 1
// MB up; wvec, for weights, which are many, smaller and live as long as the
// model, places them back to back in shared 2 MB-aligned blocks. TCPU_HUGE=0
// turns both off.

namespace tcpu {

void* huge_buffer(std::size_t bytes);             // 2 MB-aligned, free with std::free; nullptr when off
void* weight_alloc(std::size_t bytes);            // from the shared blocks, or plain aligned memory
void  weight_free(void* p);
constexpr std::size_t HUGE_MIN = (std::size_t)1 << 20;

template <class T>
struct Aligned128 {
    using value_type = T;
    Aligned128() = default;
    template <class U> Aligned128(const Aligned128<U>&) {}
    T* allocate(std::size_t n) {
        const std::size_t bytes = (n*sizeof(T) + 127) & ~(std::size_t)127;
        void* p = bytes >= HUGE_MIN ? huge_buffer(bytes) : nullptr;
        if (!p) p = std::aligned_alloc(128, bytes ? bytes : 128);
        if (!p) throw std::bad_alloc();
        return static_cast<T*>(p);
    }
    void deallocate(T* p, std::size_t) { std::free(p); }
    template <class U> bool operator==(const Aligned128<U>&) const { return true; }
    template <class U> bool operator!=(const Aligned128<U>&) const { return false; }
};

template <class T> using avec = std::vector<T, Aligned128<T>>;

template <class T>
struct WeightAlloc {
    using value_type = T;
    WeightAlloc() = default;
    template <class U> WeightAlloc(const WeightAlloc<U>&) {}
    T* allocate(std::size_t n) {
        void* p = weight_alloc((n*sizeof(T) + 127) & ~(std::size_t)127);
        if (!p) throw std::bad_alloc();
        return static_cast<T*>(p);
    }
    void deallocate(T* p, std::size_t) { weight_free(p); }
    template <class U> bool operator==(const WeightAlloc<U>&) const { return true; }
    template <class U> bool operator!=(const WeightAlloc<U>&) const { return false; }
};

template <class T> using wvec = std::vector<T, WeightAlloc<T>>;

} // namespace tcpu
