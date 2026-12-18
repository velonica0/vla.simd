/*
 * Copyright 2026 Khanh D. Nguyen, Hoang M. Truong, An T. Le.
 * Licensed under the Apache License, Version 2.0.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "linear.h"
#include "../hal/arch.h"
#include "../hal/common/blas.h"
#include "../hal/common/env.h"
#include "../ops/lm_ops.h"
#include "../ops/quant_ops.h"
#include <cstring>
#include <cstddef>
#include <climits>
using std::size_t;

namespace tcpu {
namespace nn {

using hal::accel_on;

void Linear::init(const float* W_, const float* bias_, int N_, int K_, Role role_) {
    W    = W_;
    bias = bias_;
    N    = N_;
    K    = K_;
    role = role_;
    Wp   = nullptr;
    Wb   = nullptr;
    Wr16 = nullptr;
    Wq   = nullptr;
    Wh   = nullptr;
    packed.clear();
    packed_bf16.clear();
    packed_i8.clear();
    packed_ime.clear();
    bias_ime.clear();

    if (role == Role::Generic || (TCPU_HAL_APPLE && accel_on())) return;

    // IME2 fp16 tiles on the K3's A100 cores (TCPU_IME=1); W stays as the raw
    // fallback the int8 packer can read. Weights past the fp16 range keep the
    // fp32 paths below.
    if (N%16 == 0 && ime_available()) {
        packed_ime.resize(ime_packed_size(N, K));
        if (pack_weights_ime(W, packed_ime.data(), N, K)) {
            Wh = packed_ime.data();
            init_ime_bias();
            return;
        }
        packed_ime.clear();
        packed_ime.shrink_to_fit();
    }

    // Pack once for the packed-panel kernel (TCPU_PACKED=0 keeps the raw path;
    // the packer produces N/16 full blocks, so N must be a multiple of 16).
    if ((hal::env::packed() || role == Role::StemGemm) && N%16 == 0) {
        packed.resize((size_t)N*K);
        pack_weights16(W, packed.data(), N, K);
        Wp = packed.data();
#if TCPU_HAL_NEON
        // bf16 mirror of the packed weights (same [b][k][16] layout), used for
        // the memory-bound MLP GEMMs when TCPU_BF16_MLP=1. Round-to-nearest-even
        // to bf16 (top 16 bits). Pi backend only - the one place it was measured.
        if (role == Role::Mlp && hal::env::bf16_mlp()) {
            packed_bf16.resize(packed.size());
            for (size_t i=0; i<packed.size(); i++) {
                uint32_t u;
                std::memcpy(&u, &packed[i], 4);
                packed_bf16[i] = (u & 0x7fffffffu) > 0x7f800000u ? (uint16_t)((u >> 16) | 0x40u)
                                                                 : (uint16_t)((u+0x7fff+((u>>16) & 1)) >> 16);
            }
            Wb = packed_bf16.data();
            packed.clear();
            packed.shrink_to_fit();
            Wp = nullptr;
        }
#endif
    }
}

bool Linear::init_int8() {
    if (K <= 0 || K > INT_MAX / (255*127) || !int8_gemm_available() || N%16 != 0) return false;
    if (!W && !Wp && !Wb && !Wr16 && !Wh) return false;

    // The packer wants a plain [N,K] fp32 matrix, but a layer holds whichever
    // representation its init picked: raw fp32 (init), packed bf16 panels or raw
    // bf16 (init_bf16's per-backend choices - SmolVLA's towers are bf16, ACT's
    // are fp32). Rebuild [N,K] transiently here rather than teach the packer four
    // layouts; this runs once, at load, and the temporary dies with the scope.
    std::vector<float> tmp;
    const float* src = W;
    if (!src) {
        tmp.resize((size_t)N*K);
        if (Wr16) {
            for (size_t i=0; i<tmp.size(); i++)
                tmp[i] = bf16_f32(Wr16[i]);
        } else if (Wp) {
            for (int b=0; b<N/16; b++)
                for (int k=0; k<K; k++)
                    for (int j=0; j<16; j++)
                        tmp[(size_t)(b*16+j)*K+k] = Wp[((size_t)b*K+k)*16+j];
        } else if (Wh) {
            // init_bf16 on the A100 cores keeps only the IME tiles.
            unpack_weights_ime(Wh, tmp.data(), N, K);
        } else {
            // packed panels [N/16][K][16]: element [b][k][j] is W[b*16+j][k]
            for (int b=0; b<N/16; b++)
                for (int k=0; k<K; k++)
                    for (int j=0; j<16; j++)
                        tmp[(size_t)(b*16+j)*K+k] = bf16_f32(Wb[((size_t)b*K+k)*16+j]);
        }
        src = tmp.data();
    }

    packed_i8.resize(packed_i8_words(N, K));
    wscale.resize(N);
    pack_weights_i8(src, (int8_t*)packed_i8.data(), wscale.data(), N, K);
    Wq = (const int8_t*)packed_i8.data();
    i8_ws_tiles.clear();
    i8_bias_tiles.clear();
    if ((ime_f16_i8_ok() || ime_f32_i8_ok()) && N%16 == 0) {
        i8_ws_tiles.resize((size_t)N*8);
        i8_bias_tiles.resize((size_t)N*8);
        ime_f16_bias_tiles(i8_ws_tiles.data(), wscale.data(), N);
        ime_f16_bias_tiles(i8_bias_tiles.data(), bias, N);
    }
    // Ternary weights (BitNet) also keep a 2-bit copy for ime_f32_linear_i8.
    packed_t2.clear();
    if (ime_f32_i8_ok() && N%16 == 0 && K%16 == 0) {
        packed_t2.resize(i8_t2_bytes(N, K));
        if (!i8_t2_pack(packed_t2.data(), Wq, N, K)) {
            packed_t2.clear();
            packed_t2.shrink_to_fit();
        }
    }

    // The fp32/bf16 panels are dead weight once the int8 path owns forward():
    // drop them (4 or 2 bytes/weight against 1) rather than keep a fallback
    // nothing selects.
    if (W == deq.data()) W = nullptr;
    deq.clear();
    deq.shrink_to_fit();
    packed.clear();
    packed.shrink_to_fit();
    packed_bf16.clear();
    packed_bf16.shrink_to_fit();
    packed_ime.clear();
    packed_ime.shrink_to_fit();
    bias_ime.clear();
    bias_ime.shrink_to_fit();
    Wp = nullptr;
    Wb = nullptr;
    Wh = nullptr;
    return true;
}

bool Linear::init_int8_from(const float* W_, const float* bias_, int N_, int K_, Role role_) {
    // Generic: no fp32 panels or IME tiles are packed only to be dropped again.
    init(W_, bias_, N_, K_, Role::Generic);
    if (init_int8()) {
        W = nullptr;
        return true;
    }
    deq.assign(W_, W_ + (size_t)N_*K_);
    init(deq.data(), bias_, N_, K_, role_);
    return false;
}

// Linear::init_bf16 / bf16_keeps_raw live in linear_bf16.cpp (linked last):
// load-time-only code here shifted the hot nn objects and measurably slowed
// the Cortex-A72 attention path.

void Linear::init_ime_bias() {
    bias_ime.clear();
    if (!ime_f16_enabled()) return;
    bias_ime.resize((size_t)N*8);
    ime_f16_bias_tiles(bias_ime.data(), bias, N);
}

void Linear::forward_tiles(std::initializer_list<TileJob> jobs, const uint16_t* x, int rows) {
    ImeF16Job fj[4];
    ImeI8Job ij[4];
    int nf = 0, ni = 0, K = 0;
    for (const TileJob& j : jobs) {
        K = j.l->K;
        if (j.l->Wq) ij[ni++] = {j.out, j.l->Wq, j.l->i8_ws_tiles.data(), j.l->i8_bias_tiles.data(), j.l->N};
        else         fj[nf++] = j.l->f16_job(j.out);
    }
    if (nf) ime_f16_linear(fj, nf, x, rows, K);
    if (ni) ime_f16_linear_i8(ij, ni, x, rows, K);
}

void Linear::forward_rows(std::initializer_list<RowJob> jobs, const float* x, int rows) {
    ImeI8F32Job ij[4];
    int ni = 0, K = 0;
    for (const RowJob& j : jobs) {
        const Linear& l = *j.l;
        if (ni < 4 && l.Wq && !l.i8_ws_tiles.empty() && l.K%16 == 0 && ime_f32_i8_ok()) {
            ij[ni++] = {j.out, l.Wq, l.i8_ws_tiles.data(), l.i8_bias_tiles.data(), l.N,
                        l.packed_t2.empty() ? nullptr : l.packed_t2.data()};
            K = l.K;
        } else {
            l.forward(j.out, x, rows);
        }
    }
    if (ni) ime_f32_linear_i8(ij, ni, x, rows, K);
}

void Linear::forward(float* out, const float* x, int seq) const {
    if (Wh) {
        dense_linear_ime(out, x, Wh, bias, seq, N, K);
        return;
    }

    if (Wq) {
        // thread_local, not a member: the view fan-out runs several threads
        // through one Linear, and per-object scratch raced. One buffer per thread
        // also costs less RAM than one per layer.
        static thread_local std::vector<int8_t> xq;
        static thread_local std::vector<float> ascale;
        const size_t need = (size_t)seq*i8_kpad(K);
        if (xq.size() < need) xq.resize(need);
        if (ascale.size() < (size_t)seq) ascale.resize(seq);
        dense_linear_i8(out, x, Wq, wscale.data(), bias, seq, N, K,
                        xq.data(), ascale.data());
        return;
    }

    if (Wr16) {
        dense_linear_bf16(out, x, Wr16, bias, seq, N, K);
        return;
    }

    if (role != Role::Generic) {
        if (accel_on()) {
            dense_linear_blas(out, x, W, bias, seq, N, K);
            return;
        }
        if (Wb) {
            dense_linear_packed_bf16(out, x, Wb, bias, seq, N, K);
            return;
        }
        if (Wp) {
            dense_linear_packed(out, x, Wp, bias, seq, N, K);
            return;
        }
    }

    dense_linear(out, x, W, bias, seq, N, K);
}

void Linear::forward_gelu(float* out, const float* x, int seq) const {
#if TCPU_HAL_X86
    if (Wp && !Wr16 && hal::env::fuse_gelu()) {
        dense_linear_packed_gelu(out, x, Wp, bias, seq, N, K);
        return;
    }
#endif
    forward(out, x, seq);
    gelu_tanh(out, seq*N);
}

void Linear::forward_quantized(float* out, const int8_t* x, const float* scales, int seq) const {
    dense_linear_i8_pre(out, x, scales, Wq, wscale.data(), bias, seq, N, K);
}

void Linear::forward_add(float* out, const float* x, int seq) const {
#if TCPU_HAL_X86
    if (Wp && hal::env::fuse_res()) {
        dense_linear_packed_add(out, x, Wp, bias, seq, N, K);
        return;
    }
#endif
    std::vector<float> tmp((size_t)seq*N);
    forward(tmp.data(), x, seq);
    for (size_t i=0; i<(size_t)seq*N; i++)
        out[i] += tmp[i];
}

bool Linear::add_native() {
#if TCPU_HAL_X86
    return hal::env::packed() && hal::env::fuse_res();
#else
    return false;
#endif
}

void Linear::forward_kt(float* out_t, const float* x, int seq, int ldo) const {
    if (accel_on()) {
        dense_linear_blas_kt(out_t, x, W, bias, seq, N, K, ldo);
        return;
    }

    dense_linear_packed_kt(out_t, x, Wp, bias, seq, N, K, ldo);
}

bool Linear::kt_native() {
#if TCPU_HAL_X86
    return hal::env::packed();
#else
    return accel_on();
#endif
}

bool Linear::kt_ok() const { return kt_native() && !Wq && (Wp || accel_on()); }

bool Linear::drop_raw() {
    if (accel_on() || (!Wp && !Wq)) return false;
    W = nullptr;
    return true;
}

} // namespace nn
} // namespace tcpu
