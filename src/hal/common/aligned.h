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

namespace tcpu {

template <class T>
struct Aligned128 {
    using value_type = T;
    Aligned128() = default;
    template <class U> Aligned128(const Aligned128<U>&) {}
    T* allocate(std::size_t n) {
        const std::size_t bytes = (n*sizeof(T) + 127) & ~(std::size_t)127;
        void* p = std::aligned_alloc(128, bytes ? bytes : 128);
        if (!p) throw std::bad_alloc();
        return static_cast<T*>(p);
    }
    void deallocate(T* p, std::size_t) { std::free(p); }
    template <class U> bool operator==(const Aligned128<U>&) const { return true; }
    template <class U> bool operator!=(const Aligned128<U>&) const { return false; }
};

template <class T> using avec = std::vector<T, Aligned128<T>>;

} // namespace tcpu
