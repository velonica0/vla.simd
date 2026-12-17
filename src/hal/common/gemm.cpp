/*
 * Copyright 2026 Khanh D. Nguyen, Hoang M. Truong, An T. Le.
 * Licensed under the Apache License, Version 2.0.
 * SPDX-License-Identifier: Apache-2.0
 */

// Portable GEMM pieces shared by every backend: the 16-wide weight packer and
// the reference fallbacks for capabilities a backend does not implement
// natively (K^T-output packed GEMM, bf16 kernels).

#include "../arch.h"
#include "../../ops/lm_ops.h"
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <cstddef>
using std::size_t;

namespace tcpu {

void pack_weights16(const float* W, float* Wp, int N, int K) {
    for (int b=0; b<N/16; b++)
        for (int k=0; k<K; k++)
            for (int j=0; j<16; j++)
                Wp[((size_t)b*K+k)*16+j] = W[(size_t)(b*16+j)*K+k];
}

#if !TCPU_HAL_X86
// K^T-output packed GEMM: only the AVX2 backend has the in-register transpose
// epilogue; elsewhere compute token-major and copy (callers on these backends
// only take this path when forced - see nn::Linear::kt_native).
void dense_linear_packed_kt(float* out_t, const float* x, const float* Wp, const float* bias,
                            int seq, int N, int K, int ldo) {
    std::vector<float> tmp((size_t)seq*N);
    dense_linear_packed(tmp.data(), x, Wp, bias, seq, N, K);
    for (int t=0; t<seq; t++)
        for (int n=0; n<N; n++)
            out_t[(size_t)n*ldo+t] = tmp[(size_t)t*N+n];
}

// bf16-weight row GEMM: AVX2 has the dequant-block kernel; scalar elsewhere.
void dense_linear_bf16(float* out, const float* x, const uint16_t* W, const float* bias,
                       int seq, int N, int K) {
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int nn=0; nn<N; nn++) {
        const uint16_t* wr = W+(size_t)nn*K;
        for (int t=0; t<seq; t++) {
            const float* xt = x+(size_t)t*K;

            float s = 0.0f;
            for (int k=0; k<K; k++)
                s += xt[k]*bf16_f32(wr[k]);

            out[(size_t)t*N+nn] = bias ? s+bias[nn] : s;
        }
    }
}
#endif // !TCPU_HAL_X86

#if !TCPU_HAL_NEON && !TCPU_HAL_RVV
// bf16 packed-panel GEMM: native on the Pi NEON and RVV backends (where it was
// measured to win); reference loop elsewhere.
void dense_linear_packed_bf16(float* out, const float* x, const uint16_t* Wp, const float* bias,
                              int seq, int N, int K) {
    for (int n=0; n<N; n++) {
        const int b = n/16;
        const int j = n%16;
        for (int t=0; t<seq; t++) {
            float s = 0.0f;
            for (int k=0; k<K; k++)
                s += x[(size_t)t*K+k]*bf16_f32(Wp[((size_t)b*K+k)*16+j]);

            out[(size_t)t*N+n] = bias ? s+bias[n] : s;
        }
    }
}
#endif // !TCPU_HAL_NEON && !TCPU_HAL_RVV

#if !(TCPU_HAL_RVV && TCPU_RVV_IME)
// No IME in this build: Linear never selects it.
bool ime_available() { return false; }
size_t ime_packed_size(int, int) { return 0; }
bool pack_weights_ime(const float*, uint16_t*, int, int) { std::abort(); }
bool pack_weights_ime_bf16(const uint16_t*, uint16_t*, int, int) { std::abort(); }
void unpack_weights_ime(const uint16_t*, float*, int, int) { std::abort(); }
void dense_linear_ime(float*, const float*, const uint16_t*, const float*, int, int, int) {
    std::abort();
}
bool ime_f16_enabled() { return false; }
size_t ime_f16_size(int, int) { return 0; }
void ime_f16_bias_tiles(float*, const float*, int) { std::abort(); }
void ime_f16_pack(uint16_t*, const float*, int, int) { std::abort(); }
bool ime_f16_unpack(float*, const uint16_t*, int, int) { std::abort(); }
void ime_f16_linear(const ImeF16Job*, int, const uint16_t*, int, int) { std::abort(); }
void ime_f16_layernorm(uint16_t*, const uint16_t*, const float*, const float*, int, int, float) { std::abort(); }
void ime_f16_add(uint16_t*, const uint16_t*, int, int) { std::abort(); }
void ime_f16_gelu_tanh(uint16_t*, int, int) { std::abort(); }
void ime_f16_gelu_erf(uint16_t*, int, int) { std::abort(); }
void ime_f16_relu(uint16_t*, int, int) { std::abort(); }
size_t ime_f16_rope_size(int, int) { return 0; }
void ime_f16_rope_tables(float*, float*, const float*, const float*, int, int, int) { std::abort(); }
void ime_f16_rope(uint16_t*, const float*, const float*, int, int, int) { std::abort(); }
bool ime_f16_attention(uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*, int, int, int, float) {
    return false;
}
void ime_f16_rmsnorm(uint16_t*, const uint16_t*, const float*, int, int, float) { std::abort(); }
void ime_f16_silu_gate(uint16_t*, const uint16_t*, int, int) { std::abort(); }
size_t ime_f16_mask_size(int, int) { return 0; }
void ime_f16_mask_tiles(float*, const float*, int, int) { std::abort(); }
size_t ime_f16_kv_size(int, int, int) { return 0; }
bool ime_f16_attention_kv(uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*, uint16_t*, int, int, int, int,
                          int, int, float, const float*) { return false; }
bool ime_f16_attention_gqa(uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*, int, int, int, int,
                           int, float, const float*) {
    return false;
}
bool ime_attention_enabled() { return false; }
bool ime_attention(float*, const float*, const float*, const float*, int, int, int, int, int,
                   float, const float*) {
    return false;
}
#endif

} // namespace tcpu
