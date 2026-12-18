/*
 * Copyright 2026 Khanh D. Nguyen, Hoang M. Truong, An T. Le.
 * Licensed under the Apache License, Version 2.0.
 * SPDX-License-Identifier: Apache-2.0
 */

// SpacemiT IME integer matrix kernel (vmadot) for the W8A8 GEMM on the K3.
//
// vmadot vd, vs1, vs2 (vtype e8/m1, vl = M*KT): vd, an MxM int32 tile held
// row-major in a register pair, accumulates vs1 * vs2^T, where vs1 holds M rows
// of KT int8 activations and vs2 M rows of KT int8 weights. The tile follows
// the vector length: 4x4 with KT = 8 on the X100 cores (VLEN 256, 128
// multiply-adds per instruction) and 8x8 with KT = 16 on the A100 cores (VLEN
// 1024, 1024 per instruction). One micro-kernel serves both, since only vl
// differs; the two clusters differ only in how the operands are loaded (wide
// loads on the A100 cores, one register at a time on the X100 cores). This is
// the only file built with _xsmtvdot.
//
// pack_weights_i8 appends a second copy of the quantized weights in tile order,
// [N/(2M)][KS][2][M][KT] with KS = ceil(K/KT), after the row-sum table of the
// portable layout (i8_ime_bytes, i8_ime_pack). Activations are packed per call
// into [ceil(seq/(4M))][KS][4][M][KT]. Accumulation is int32 and the epilogue
// is the reference's fma(acc*wscale, ascale, bias), so results equal
// dense_linear_i8_ref bit for bit.

#include "../arch.h"
#if TCPU_HAL_RVV && TCPU_RVV_IME_I8

#include "../common/aligned.h"
#include "../common/env.h"
#include "../../ops/quant_ops.h"
#include "../../ops/lm_ops.h"
#include <riscv_vector.h>
#include <atomic>
#include <csetjmp>
#include <csignal>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstddef>
#include <algorithm>
#include <limits>
#include <vector>
#if defined(_OPENMP)
#include <omp.h>
#endif
using std::size_t;

namespace tcpu {

namespace {

// 4 activation tiles x 2 weight tiles over ks k-steps; c receives the 8 int32
// tiles as [4][2][M*M], and with init != 0 they accumulate onto what c holds. a: [ks][4][vl1] int8, b: [ks][2][vl1] int8, vl1 = M*KT.
// Two k-steps per iteration, so the 8 activation tiles come from one e8/m8 load
// and the 4 weight tiles from one e8/m4 load: the loop is bound by its loads.
void i8_tile(int32_t* c, const int8_t* a, const int8_t* b, size_t ks, size_t vl1, size_t vlc, size_t init) {
    const size_t vl2 = 2*vl1, vl4 = 4*vl1, vl8 = 8*vl1, odd = ks & 1, st = vlc*sizeof(int32_t);
    size_t n2 = ks/2;
    __asm__ volatile(
        "vsetvli  zero, %[vlc], e32, m2, ta, ma \n\t"
        "beqz %[init], 8f \n\t"
        "mv t1, %[c] \n\t"
        "vle32.v  v16, (t1) \n\t" "add t1, t1, %[st] \n\t" "vle32.v  v18, (t1) \n\t" "add t1, t1, %[st] \n\t"
        "vle32.v  v20, (t1) \n\t" "add t1, t1, %[st] \n\t" "vle32.v  v22, (t1) \n\t" "add t1, t1, %[st] \n\t"
        "vle32.v  v24, (t1) \n\t" "add t1, t1, %[st] \n\t" "vle32.v  v26, (t1) \n\t" "add t1, t1, %[st] \n\t"
        "vle32.v  v28, (t1) \n\t" "add t1, t1, %[st] \n\t" "vle32.v  v30, (t1) \n\t"
        "j 9f \n\t"
        "8: \n\t"
        "vmv.v.i  v16, 0 \n\t" "vmv.v.i  v18, 0 \n\t" "vmv.v.i  v20, 0 \n\t" "vmv.v.i  v22, 0 \n\t"
        "vmv.v.i  v24, 0 \n\t" "vmv.v.i  v26, 0 \n\t" "vmv.v.i  v28, 0 \n\t" "vmv.v.i  v30, 0 \n\t"
        "9: \n\t"
        "beqz %[n2], 2f \n\t"
        "1: \n\t"
        "vsetvli  zero, %[vl8], e8, m8, ta, ma \n\t"
        "vle8.v   v0, (%[a]) \n\t" "add %[a], %[a], %[vl8] \n\t"
        "vsetvli  zero, %[vl4], e8, m4, ta, ma \n\t"
        "vle8.v   v8, (%[b]) \n\t" "add %[b], %[b], %[vl4] \n\t"
        "vsetvli  zero, %[vl1], e8, m1, ta, ma \n\t"
        "vmadot v16, v0, v8 \n\t"  "vmadot v18, v0, v9 \n\t"
        "vmadot v20, v1, v8 \n\t"  "vmadot v22, v1, v9 \n\t"
        "vmadot v24, v2, v8 \n\t"  "vmadot v26, v2, v9 \n\t"
        "vmadot v28, v3, v8 \n\t"  "vmadot v30, v3, v9 \n\t"
        "vmadot v16, v4, v10 \n\t" "vmadot v18, v4, v11 \n\t"
        "vmadot v20, v5, v10 \n\t" "vmadot v22, v5, v11 \n\t"
        "vmadot v24, v6, v10 \n\t" "vmadot v26, v6, v11 \n\t"
        "vmadot v28, v7, v10 \n\t" "vmadot v30, v7, v11 \n\t"
        "addi %[n2], %[n2], -1 \n\t"
        "bnez %[n2], 1b \n\t"
        "2: \n\t"
        "beqz %[odd], 3f \n\t"
        "vsetvli  zero, %[vl4], e8, m4, ta, ma \n\t"
        "vle8.v   v0, (%[a]) \n\t"
        "vsetvli  zero, %[vl2], e8, m2, ta, ma \n\t"
        "vle8.v   v8, (%[b]) \n\t"
        "vsetvli  zero, %[vl1], e8, m1, ta, ma \n\t"
        "vmadot v16, v0, v8 \n\t"  "vmadot v18, v0, v9 \n\t"
        "vmadot v20, v1, v8 \n\t"  "vmadot v22, v1, v9 \n\t"
        "vmadot v24, v2, v8 \n\t"  "vmadot v26, v2, v9 \n\t"
        "vmadot v28, v3, v8 \n\t"  "vmadot v30, v3, v9 \n\t"
        "3: \n\t"
        "vsetvli  zero, %[vlc], e32, m2, ta, ma \n\t"
        "vse32.v  v16, (%[c]) \n\t" "add %[c], %[c], %[st] \n\t"
        "vse32.v  v18, (%[c]) \n\t" "add %[c], %[c], %[st] \n\t"
        "vse32.v  v20, (%[c]) \n\t" "add %[c], %[c], %[st] \n\t"
        "vse32.v  v22, (%[c]) \n\t" "add %[c], %[c], %[st] \n\t"
        "vse32.v  v24, (%[c]) \n\t" "add %[c], %[c], %[st] \n\t"
        "vse32.v  v26, (%[c]) \n\t" "add %[c], %[c], %[st] \n\t"
        "vse32.v  v28, (%[c]) \n\t" "add %[c], %[c], %[st] \n\t"
        "vse32.v  v30, (%[c]) \n\t"
        : [a] "+r"(a), [b] "+r"(b), [c] "+r"(c), [n2] "+r"(n2)
        : [vl1] "r"(vl1), [vl2] "r"(vl2), [vl4] "r"(vl4), [vl8] "r"(vl8), [vlc] "r"(vlc),
          [odd] "r"(odd), [st] "r"(st), [init] "r"(init)
        : "cc", "memory", "t1", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

// The same tile with one e8/m1 load per operand tile and no vsetvli in the loop.
// The X100 cores run this about 20% faster than the wide loads (185 against 153
// G multiply-adds/s per core); the A100 cores run it three times slower.
void i8_tile_narrow(int32_t* c, const int8_t* a, const int8_t* b, size_t ks, size_t vl1, size_t vlc, size_t init) {
    const size_t st = vlc*sizeof(int32_t);
    __asm__ volatile(
        "vsetvli  zero, %[vlc], e32, m2, ta, ma \n\t"
        "beqz %[init], 8f \n\t"
        "mv t1, %[c] \n\t"
        "vle32.v  v16, (t1) \n\t" "add t1, t1, %[st] \n\t" "vle32.v  v18, (t1) \n\t" "add t1, t1, %[st] \n\t"
        "vle32.v  v20, (t1) \n\t" "add t1, t1, %[st] \n\t" "vle32.v  v22, (t1) \n\t" "add t1, t1, %[st] \n\t"
        "vle32.v  v24, (t1) \n\t" "add t1, t1, %[st] \n\t" "vle32.v  v26, (t1) \n\t" "add t1, t1, %[st] \n\t"
        "vle32.v  v28, (t1) \n\t" "add t1, t1, %[st] \n\t" "vle32.v  v30, (t1) \n\t"
        "j 9f \n\t"
        "8: \n\t"
        "vmv.v.i  v16, 0 \n\t" "vmv.v.i  v18, 0 \n\t" "vmv.v.i  v20, 0 \n\t" "vmv.v.i  v22, 0 \n\t"
        "vmv.v.i  v24, 0 \n\t" "vmv.v.i  v26, 0 \n\t" "vmv.v.i  v28, 0 \n\t" "vmv.v.i  v30, 0 \n\t"
        "9: \n\t"
        "vsetvli  zero, %[vl1], e8, m1, ta, ma \n\t"
        "1: \n\t"
        "vle8.v v8, (%[b]) \n\t" "add %[b], %[b], %[vl1] \n\t"
        "vle8.v v9, (%[b]) \n\t" "add %[b], %[b], %[vl1] \n\t"
        "vle8.v v0, (%[a]) \n\t" "add %[a], %[a], %[vl1] \n\t"
        "vle8.v v1, (%[a]) \n\t" "add %[a], %[a], %[vl1] \n\t"
        "vle8.v v2, (%[a]) \n\t" "add %[a], %[a], %[vl1] \n\t"
        "vle8.v v3, (%[a]) \n\t" "add %[a], %[a], %[vl1] \n\t"
        "vmadot v16, v0, v8 \n\t"  "vmadot v18, v0, v9 \n\t"
        "vmadot v20, v1, v8 \n\t"  "vmadot v22, v1, v9 \n\t"
        "vmadot v24, v2, v8 \n\t"  "vmadot v26, v2, v9 \n\t"
        "vmadot v28, v3, v8 \n\t"  "vmadot v30, v3, v9 \n\t"
        "addi %[ks], %[ks], -1 \n\t"
        "bnez %[ks], 1b \n\t"
        "vsetvli  zero, %[vlc], e32, m2, ta, ma \n\t"
        "vse32.v  v16, (%[c]) \n\t" "add %[c], %[c], %[st] \n\t"
        "vse32.v  v18, (%[c]) \n\t" "add %[c], %[c], %[st] \n\t"
        "vse32.v  v20, (%[c]) \n\t" "add %[c], %[c], %[st] \n\t"
        "vse32.v  v22, (%[c]) \n\t" "add %[c], %[c], %[st] \n\t"
        "vse32.v  v24, (%[c]) \n\t" "add %[c], %[c], %[st] \n\t"
        "vse32.v  v26, (%[c]) \n\t" "add %[c], %[c], %[st] \n\t"
        "vse32.v  v28, (%[c]) \n\t" "add %[c], %[c], %[st] \n\t"
        "vse32.v  v30, (%[c]) \n\t"
        : [a] "+r"(a), [b] "+r"(b), [c] "+r"(c), [ks] "+r"(ks)
        : [vl1] "r"(vl1), [vlc] "r"(vlc), [st] "r"(st), [init] "r"(init)
        : "cc", "memory", "t1", "v0", "v1", "v2", "v3", "v8", "v9",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

inline void i8_tile_for(int M, int32_t* c, const int8_t* a, const int8_t* b, size_t ks, size_t vl1, size_t vlc,
                        size_t init = 0) {
    if (M == 4) i8_tile_narrow(c, a, b, ks, vl1, vlc, init);
    else i8_tile(c, a, b, ks, vl1, vlc, init);
}

sigjmp_buf probe_jmp;
void on_sigill(int) { siglongjmp(probe_jmp, 1); }

// Tile rows M (4 or 8) when every thread has the same supported vector length
// and vmadot gives the right answer there; 0 otherwise.
int detect() {
    if (!hal::env::ime_i8()) return 0;
    const size_t vlen = __riscv_vlenb()*8;
    bool same = true;
#if defined(_OPENMP)
    #pragma omp parallel reduction(&& : same)
    same = same && __riscv_vlenb()*8 == vlen;
#endif
    const int M = vlen == 1024 ? 8 : vlen == 256 ? 4 : 0;
    if (!same || !M) return 0;
    const size_t vl1 = (size_t)M*2*M, vlc = (size_t)M*M;
    // 3 k-steps: the paired loop and the odd tail both run
    std::vector<int8_t> a(3*4*vl1), b(3*2*vl1);
    std::vector<int32_t> c(8*vlc);
    for (size_t i=0; i<a.size(); i++) a[i] = (int8_t)((i*37 + 11) % 255 - 127);
    for (size_t i=0; i<b.size(); i++) b[i] = (int8_t)((i*53 + 5) % 255 - 127);
    struct sigaction sa = {}, old = {};
    sa.sa_handler = on_sigill;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGILL, &sa, &old);
    volatile bool ran = false;
    if (sigsetjmp(probe_jmp, 1) == 0) {
        i8_tile_for(M, c.data(), a.data(), b.data(), 3, vl1, vlc);
        ran = true;
    }
    sigaction(SIGILL, &old, nullptr);
    bool ok = ran;
    const int KT = 2*M;
    for (int t=0; t<4 && ok; t++) for (int h=0; h<2 && ok; h++)
        for (int i=0; i<M && ok; i++) for (int j=0; j<M && ok; j++) {
            int32_t s = 0;
            for (int ks=0; ks<3; ks++) for (int k=0; k<KT; k++)
                s += (int32_t)a[((size_t)ks*4 + t)*vl1 + i*KT + k]*(int32_t)b[((size_t)ks*2 + h)*vl1 + j*KT + k];
            ok = c[((size_t)t*2 + h)*vlc + i*M + j] == s;
        }
    if (hal::env::ime_i8_verbose() || !ok)
        std::fprintf(stderr, "vla_simd: IME int8 GEMM %s (vmadot %dx%dx%d, VLEN %zu)\n",
                     ok ? "on" : ran ? "off (vmadot gave a wrong result)" : "off (vmadot raised SIGILL)",
                     M, M, KT, vlen);
    return ok ? M : 0;
}

int tile_m() {
    static const int v = detect();
    return v;
}

inline size_t ks_of(int K, int KT) { return (size_t)(K + KT - 1)/KT; }

// xq [rows][Kp4] -> one block of 4 activation tiles per k-step: [KS][4][M][KT].
// Rows past `rows` and k past Kp4 are zero.
void pack_block(int8_t* d, const int8_t* xq, int rows, int Kp4, int M, int KT, size_t KS) {
    const size_t step = (size_t)4*M*KT;
    const int full = Kp4/KT, rem = Kp4 - full*KT;
    if (rows < 4*M || rem) std::memset(d, 0, KS*step);
    for (int r=0; r<rows; r++) {
        const int8_t* s = xq + (size_t)r*Kp4;
        int8_t* dr = d + (size_t)r*KT;   // (t, i) = (r / M, r % M) is r*KT into a k-step
        if (KT == 16) for (int ks=0; ks<full; ks++) std::memcpy(dr + ks*step, s + (size_t)ks*16, 16);
        else          for (int ks=0; ks<full; ks++) std::memcpy(dr + ks*step, s + (size_t)ks*8, 8);
        if (rem) std::memcpy(dr + full*step, s + (size_t)full*KT, rem);
    }
}

} // namespace

bool int8_gemm_available() { return tile_m() != 0; }

// The tile-order copy starts on a 128-byte boundary of the buffer (the owners
// allocate it 128-byte aligned): an A100 load pays per instruction otherwise.
size_t i8_ime_offset(int N, int K) {
    return ((size_t)N*i8_kpad(K) + (size_t)N*sizeof(int32_t) + 127) & ~(size_t)127;
}

size_t i8_ime_bytes(int N, int K) {
    // room for either tile size: KS*KT <= K rounded up to 16
    return (size_t)N*(((size_t)K + 15) & ~(size_t)15);
}

// Wq: the portable [N/16][Kp/4][16][4] panels. dst: [N/(2M)][KS][2][M][KT].
void i8_ime_pack(int8_t* dst, const int8_t* Wq, int N, int K) {
    const int M = tile_m();
    if (!M) return;
    const int KT = 2*M, KG = i8_kpad(K)/4;
    const size_t KS = ks_of(K, KT);
    std::memset(dst, 0, i8_ime_bytes(N, K));
    for (int n=0; n<N; n++) {
        const int b = n/16, j = n%16;
        const int nb = n/(2*M), h = (n/M) & 1, r = n%M;
        for (int k=0; k<K; k++)
            dst[((nb*KS + k/KT)*2 + h)*(size_t)M*KT + r*KT + k%KT] =
                Wq[((size_t)(b*KG + k/4)*16 + j)*4 + (k%4)];
    }
}

namespace {

// The blocked GEMM and its epilogue over packed activations A [MB][KS][4][M][KT].
void i8_core(float* out, const int8_t* A, const float* ascale,
             const int8_t* Wq, const float* wscale, const float* bias,
             int seq, int N, int K, int M) {
    const int KT = 2*M, RB = 4*M;
    const size_t KS = ks_of(K, KT), vl1 = (size_t)M*KT, vlc = (size_t)M*M;
    const int MB = (seq + RB - 1)/RB, NB = N/(2*M);
    // tile-order weights sit after the portable panels and their row sums
    const int8_t* Wt = Wq + i8_ime_offset(N, K);
    const size_t astep = KS*4*vl1, wstep = KS*2*vl1;

    // element e = i*M + j of a tile: i is the token row, j the output column
    uint32_t idx_j[64], idx_i[64];
    for (int e=0; e<M*M; e++) { idx_j[e] = (uint32_t)(e % M); idx_i[e] = (uint32_t)(e / M); }

    // Blocked like a BLAS GEMM, because the kernel reads a byte of operands per
    // five multiply-adds and runs several times slower once those bytes come
    // from L2 instead of L1 (64 KB on both clusters). A cell is a group of GR
    // activation blocks (64 rows) and a group of weight panels; inside it K is
    // cut into chunks of about 512 bytes, so the group's activation slice (32
    // KB) stays in L1 while each panel's slice (4 or 8 KB) sweeps it. With more
    // than one chunk the int32 tiles wait in a per-thread buffer between chunks.
    const int GR = 64/RB;                                     // activation blocks per row group
    const int NG = (MB + GR - 1)/GR;
    const size_t kcs_max = (size_t)512/KT;                    // k-steps per chunk
    const size_t nchunk = (KS + kcs_max - 1)/kcs_max;
    const size_t kcs = ((KS + nchunk - 1)/nchunk + 1) & ~(size_t)1;
    int nt = 1;
#if defined(_OPENMP)
    nt = omp_in_parallel() ? 1 : omp_get_max_threads();
#endif
    // panels per cell: about four cells per thread, and a weight slice of at most 256 KB
    long PG = ((long)NB*NG + 4L*nt - 1)/(4L*nt);
    const long pg_max = (long)((size_t)256*1024/(2*vl1*kcs));
    if (PG > pg_max) PG = pg_max;
    if (PG > NB) PG = NB;
    if (PG < 1) PG = 1;
    const int NPG = (int)((NB + PG - 1)/PG);
    const size_t ctile = 8*vlc;                               // int32 per kernel call

#if defined(_OPENMP)
    #pragma omp parallel for schedule(dynamic) collapse(2) if((long)NG*NPG > 1)
#endif
    for (int g=0; g<NG; g++) {
        for (int pg=0; pg<NPG; pg++) {
            const int mb0 = g*GR, nmb = MB - mb0 < GR ? MB - mb0 : GR;
            const int nb0 = (int)(pg*PG), nnb = NB - nb0 < PG ? NB - nb0 : (int)PG;
            static thread_local std::vector<int32_t> cbuf;
            int32_t c1[8*64];
            int32_t* C = c1;
            if (nchunk > 1) {
                if (cbuf.size() < (size_t)nnb*nmb*ctile) cbuf.resize((size_t)PG*GR*ctile);
                C = cbuf.data();
            }
            float f[8*64];
            for (size_t ch=0; ch<nchunk; ch++) {
                const size_t k0 = ch*kcs, kn = KS - k0 < kcs ? KS - k0 : kcs;
                const bool last = ch + 1 == nchunk;
                for (int nbi=0; nbi<nnb; nbi++) {
                    const int nb = nb0 + nbi, n0 = nb*2*M;
                    const int8_t* w = Wt + (size_t)nb*wstep + k0*2*vl1;
                    for (int mbi=0; mbi<nmb; mbi++) {
                        const int mb = mb0 + mbi;
                        int32_t* c = nchunk > 1 ? C + ((size_t)nbi*nmb + mbi)*ctile : C;
                        i8_tile_for(M, c, A + (size_t)mb*astep + k0*4*vl1, w, kn, vl1, vlc, ch != 0);
                        if (!last) continue;

                        const int t0 = mb*RB, rows = seq - t0 < RB ? seq - t0 : RB;
                        float asp[32];
                        for (int i=0; i<RB; i++) asp[i] = i < rows ? ascale[t0+i] : 0.0f;
                        const vuint32m2_t vj = __riscv_vle32_v_u32m2(idx_j, vlc);
                        const vuint32m2_t vi = __riscv_vle32_v_u32m2(idx_i, vlc);
                        const vfloat32m2_t zero = __riscv_vfmv_v_f_f32m2(0.0f, vlc);
                        const vfloat32m2_t ws0 = __riscv_vrgather_vv_f32m2(__riscv_vle32_v_f32m2(wscale + n0, M), vj, vlc);
                        const vfloat32m2_t ws1 = __riscv_vrgather_vv_f32m2(__riscv_vle32_v_f32m2(wscale + n0 + M, M), vj, vlc);
                        const vfloat32m2_t bs0 = bias ? __riscv_vrgather_vv_f32m2(__riscv_vle32_v_f32m2(bias + n0, M), vj, vlc) : zero;
                        const vfloat32m2_t bs1 = bias ? __riscv_vrgather_vv_f32m2(__riscv_vle32_v_f32m2(bias + n0 + M, M), vj, vlc) : zero;
                        for (int t=0; t<4; t++) {
                            const vfloat32m2_t sa = __riscv_vrgather_vv_f32m2(__riscv_vle32_v_f32m2(asp + t*M, M), vi, vlc);
                            const vfloat32m2_t v0 = __riscv_vfcvt_f_x_v_f32m2(__riscv_vle32_v_i32m2(c + ((size_t)t*2    )*vlc, vlc), vlc);
                            const vfloat32m2_t v1 = __riscv_vfcvt_f_x_v_f32m2(__riscv_vle32_v_i32m2(c + ((size_t)t*2 + 1)*vlc, vlc), vlc);
                            // fma(acc*wscale, ascale, bias), as dense_linear_i8_ref
                            __riscv_vse32_v_f32m2(f + ((size_t)t*2    )*vlc,
                                __riscv_vfmadd_vv_f32m2(__riscv_vfmul_vv_f32m2(v0, ws0, vlc), sa, bs0, vlc), vlc);
                            __riscv_vse32_v_f32m2(f + ((size_t)t*2 + 1)*vlc,
                                __riscv_vfmadd_vv_f32m2(__riscv_vfmul_vv_f32m2(v1, ws1, vlc), sa, bs1, vlc), vlc);
                        }
                        for (int r=0; r<rows; r++) {
                            const int t = r/M, i = r%M;
                            float* o = out + (size_t)(t0 + r)*N + n0;
                            const float* f0 = f + ((size_t)t*2    )*vlc + (size_t)i*M;
                            const float* f1 = f + ((size_t)t*2 + 1)*vlc + (size_t)i*M;
                            // constant sizes, so the copies are inlined
                            if (M == 8) { std::memcpy(o, f0, 32); std::memcpy(o + 8, f1, 32); }
                            else        { std::memcpy(o, f0, 16); std::memcpy(o + 4, f1, 16); }
                        }
                    }
                }
            }
        }
    }
}

} // namespace

void dense_linear_i8_pre(float* out, const int8_t* xq, const float* ascale,
                         const int8_t* Wq, const float* wscale, const float* bias,
                         int seq, int N, int K) {
    const int M = tile_m();
    if (!M) { dense_linear_i8_ref(out, xq, ascale, Wq, wscale, bias, seq, N, K); return; }
    const int KT = 2*M, Kp4 = i8_kpad(K), RB = 4*M;
    const size_t KS = ks_of(K, KT), astep = KS*4*(size_t)M*KT;
    const int MB = (seq + RB - 1)/RB;

    static thread_local avec<int8_t> at;
    if (at.size() < (size_t)MB*astep) at.resize((size_t)MB*astep);
    int8_t* A = at.data();
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if((size_t)seq*K > (size_t)hal::env::omp_min())
#endif
    for (int mb=0; mb<MB; mb++)
        pack_block(A + (size_t)mb*astep, xq + (size_t)mb*RB*Kp4, seq - mb*RB < RB ? seq - mb*RB : RB,
                   Kp4, M, KT, KS);
    i8_core(out, A, ascale, Wq, wscale, bias, seq, N, K, M);
}

// ---- int8 layers inside an fp16 tile-tensor pipeline (A100 cores) ----
//
// x16 is an fp16 tile tensor [rows][K] ([rows/32][K/8][4][8][8]); every job is a
// W8A8 Linear over it that writes an fp16 tile tensor [rows][N]. The rows are
// quantized once for all jobs, with the per-token absmax scale of
// quantize_act_i8, straight into the int8 kernel's activation layout
// [rows/32][K/16][4][8 rows][16 k]: two fp16 tiles side by side make one int8
// tile. So a layer can be int8 while its neighbours stay fp16, with no fp32
// tensor in between.
bool ime_f16_i8_ok() { return tile_m() == 8 && ime_f16_enabled(); }

#if TCPU_RVV_IME
void* ime_tcm_bytes(size_t* bytes);                       // hal/rvv/ime.cpp
#else
static void* ime_tcm_bytes(size_t* bytes) { *bytes = 0; return nullptr; }
#endif

namespace {

// One 32-row block of an fp16 tile tensor -> the int8 kernel's activation block
// d [KS][4][8 rows][16 k], with the rows' scales as tiles sc [4][8 rows][8].
void quant_block(int8_t* d, float* sc, const _Float16* xb, int K8, size_t KS) {
    for (int t=0; t<4; t++) {
        // 8 rows: tiles [8 rows][8 k] at a stride of one slab (256 fp16)
        const _Float16* p = xb + (size_t)t*64;
        float* sc8 = sc + (size_t)t*64;
        alignas(128) float tile[64];
        alignas(128) int8_t q0[64], q1[64];
        vfloat16m1_t mx = __riscv_vfmv_v_f_f16m1((_Float16)0.0f, 64);
        for (int k8=0; k8<K8; k8++)
            mx = __riscv_vfmax_vv_f16m1(mx, __riscv_vfabs_v_f16m1(__riscv_vle16_v_f16m1(p + (size_t)k8*256, 64), 64), 64);
        __riscv_vse32_v_f32m2(tile, __riscv_vfwcvt_f_f_v_f32m2(mx, 64), 64);
        for (int r=0; r<8; r++) {
            float amax = 0.0f;
            for (int c=0; c<8; c++) amax = tile[r*8 + c] > amax ? tile[r*8 + c] : amax;
            const float s1 = amax > 0.0f ? std::max(amax/127.0f, std::numeric_limits<float>::min()) : 1.0f;
            const float inv = 1.0f/s1;
            for (int c=0; c<8; c++) { sc8[r*8 + c] = s1; tile[r*8 + c] = inv; }
        }
        const vfloat32m2_t inv = __riscv_vle32_v_f32m2(tile, 64);
        for (size_t ks=0; ks<KS; ks++) {
            for (int half=0; half<2; half++) {
                const vint32m2_t i = __riscv_vfcvt_x_f_v_i32m2(__riscv_vfmul_vv_f32m2(
                    __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(p + (ks*2 + half)*256, 64), 64), inv, 64), 64);
                const vint16m1_t h16 = __riscv_vnclip_wx_i16m1(i, 0, __RISCV_VXRM_RNU, 64);
                __riscv_vse8_v_i8mf2(half ? q1 : q0, __riscv_vnclip_wx_i8mf2(h16, 0, __RISCV_VXRM_RNU, 64), 64);
            }
            int8_t* dk = d + (ks*4 + t)*128;
            for (int r=0; r<8; r++) {
                std::memcpy(dk + r*16, q0 + r*8, 8);
                std::memcpy(dk + r*16 + 8, q1 + r*8, 8);
            }
        }
    }
}

// One kernel call over all of K and its epilogue: int32 tiles -> fp16 tiles with
// fma(acc*wscale, ascale, bias), as dense_linear_i8_ref. The scales and the bias
// are tiles already, so there are no gathers.
inline void i8_cell(_Float16* out, const int8_t* a, const float* sc, const ImeI8Job& job, const int8_t* Wt,
                    int nb, int mb, size_t KS) {
    alignas(128) int32_t c[8*64];
    const int N8 = job.N/8;
    i8_tile(c, a, Wt + (size_t)nb*KS*256, KS, 128, 64, 0);
    for (int h=0; h<2; h++) {
        const vfloat32m2_t ws = __riscv_vle32_v_f32m2(job.ws_tiles + ((size_t)nb*2 + h)*64, 64);
        const vfloat32m2_t bs = __riscv_vle32_v_f32m2(job.bias_tiles + ((size_t)nb*2 + h)*64, 64);
        for (int t=0; t<4; t++) {
            const vfloat32m2_t v = __riscv_vfcvt_f_x_v_f32m2(__riscv_vle32_v_i32m2(c + ((size_t)t*2 + h)*64, 64), 64);
            const vfloat32m2_t f = __riscv_vfmadd_vv_f32m2(__riscv_vfmul_vv_f32m2(v, ws, 64),
                __riscv_vle32_v_f32m2(sc + (size_t)t*64, 64), bs, 64);
            __riscv_vse16_v_f16m1(out + (((size_t)mb*N8 + nb*2 + h)*4 + t)*64, __riscv_vfncvt_f_f_w_f16m1(f, 64), 64);
        }
    }
}

} // namespace

void ime_f16_linear_i8(const ImeI8Job* jobs, int n_jobs, const uint16_t* x16, int rows, int K) {
    const int MB = (rows + 31)/32, K8 = K/8;
    const size_t KS = (size_t)K/16, astep = KS*4*128, xblk = (size_t)K8*256;
    const _Float16* x = reinterpret_cast<const _Float16*>(x16);
#if defined(_OPENMP)
    const int nt = omp_in_parallel() ? 1 : omp_get_max_threads();
#else
    const int nt = 1;
#endif
    // As the fp16 tile GEMM: the rows are the reused operand. A thread quantizes
    // a chunk of row blocks into its TCM block (or, without TCM, a buffer of the
    // same size) and runs every weight panel over it, so the int8 rows are never
    // written to or re-read from DRAM. Cells (row block, panel) are split evenly
    // and statically, block-major, and all threads sweep the panels in the same
    // order. With fewer row blocks than threads the panels are shared out instead.
    if (MB >= nt) {
        int total_nb = 0;
        for (int j=0; j<n_jobs; j++) total_nb += jobs[j].N/16;
        auto run = [&](int b0, int bn, int p0, int p1) {
            static thread_local avec<int8_t> heap;
            static thread_local avec<float> scs;
            size_t tb = 0;
            int8_t* buf = static_cast<int8_t*>(ime_tcm_bytes(&tb));
            int cap = (int)(tb/astep);
            if (cap < 1) {
                cap = std::max(1, (int)(((size_t)384 << 10)/astep));
                if (heap.size() < (size_t)cap*astep) heap.resize((size_t)cap*astep);
                buf = heap.data();
            }
            if (scs.size() < (size_t)cap*256) scs.resize((size_t)cap*256);
            for (int c0=b0; c0<b0+bn; c0+=cap) {
                const int cn = std::min(cap, b0 + bn - c0);
                for (int i=0; i<cn; i++)
                    quant_block(buf + (size_t)i*astep, scs.data() + (size_t)i*256, x + (size_t)(c0 + i)*xblk, K8, KS);
                int base = 0;
                for (int j=0; j<n_jobs; j++) {
                    const ImeI8Job& job = jobs[j];
                    const int NB = job.N/16;
                    const int nb0 = std::max(p0 - base, 0), nb1 = std::min(p1 - base, NB);
                    base += NB;
                    const int8_t* Wt = job.Wq + i8_ime_offset(job.N, K);
                    _Float16* out = reinterpret_cast<_Float16*>(job.out);
                    for (int nb=nb0; nb<nb1; nb++)
                        for (int i=0; i<cn; i++)
                            i8_cell(out, buf + (size_t)i*astep, scs.data() + (size_t)i*256, job, Wt, nb, c0 + i, KS);
                }
            }
        };
        const long cells = (long)MB*total_nb;
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static, 1) num_threads(nt)
#endif
        for (int t=0; t<nt; t++) {
            const long f0 = cells*t/nt, f1 = cells*(t + 1)/nt;
            int bs = (int)(f0/total_nb), ps = (int)(f0%total_nb);
            const int be = (int)(f1/total_nb), pe = (int)(f1%total_nb);
            if (bs == be) { run(bs, 1, ps, pe); continue; }
            if (ps > 0) { run(bs, 1, ps, total_nb); bs++; }
            if (be > bs) run(bs, be - bs, 0, total_nb);
            if (pe > 0) run(be, 1, 0, pe);
        }
        return;
    }

    static thread_local avec<int8_t> at;
    static thread_local avec<float> asc;
    if (at.size() < (size_t)MB*astep) at.resize((size_t)MB*astep);
    if (asc.size() < (size_t)MB*256) asc.resize((size_t)MB*256);
    int8_t* A = at.data();
    float* as = asc.data();
    for (int mb=0; mb<MB; mb++) quant_block(A + (size_t)mb*astep, as + (size_t)mb*256, x + (size_t)mb*xblk, K8, KS);
    for (int j=0; j<n_jobs; j++) {
        const ImeI8Job& job = jobs[j];
        const int NB = job.N/16;
        const int8_t* Wt = job.Wq + i8_ime_offset(job.N, K);
        _Float16* out = reinterpret_cast<_Float16*>(job.out);
#if defined(_OPENMP)
        #pragma omp parallel for schedule(dynamic, 1) collapse(2)
#endif
        for (int nb=0; nb<NB; nb++)
            for (int mb=0; mb<MB; mb++)
                i8_cell(out, A + (size_t)mb*astep, as + (size_t)mb*256, job, Wt, nb, mb, KS);
    }
}

// ---- the same with fp32 activations on both sides ----
bool ime_f32_i8_ok() { return tile_m() == 8 && ime_available(); }

namespace {

// Up to 32 fp32 rows x [n][K] (row stride K) -> one activation block d
// [KS][4][8 rows][16 k] and the rows' scales as tiles sc [4][8 rows][8]; rows
// past n quantize to zero. Per-token absmax/127, round to nearest even, as
// quantize_act_i8. row8 is K bytes of scratch.
void quant_rows_f32(int8_t* d, float* sc, const float* x, int n, int K, size_t KS, int8_t* row8) {
    const size_t vmax = __riscv_vsetvlmax_e32m8();
    for (int r=0; r<32; r++) {
        const int t = r/8, i = r%8;
        float s1 = 0.0f;
        if (r < n) {
            const float* xr = x + (size_t)r*K;
            vfloat32m8_t mx = __riscv_vfmv_v_f_f32m8(0.0f, vmax);
            for (size_t k=0, vl; k<(size_t)K; k+=vl) {
                vl = __riscv_vsetvl_e32m8((size_t)K - k);
                mx = __riscv_vfmax_vv_f32m8_tu(mx, mx, __riscv_vfabs_v_f32m8(__riscv_vle32_v_f32m8(xr + k, vl), vl), vl);
            }
            const float amax = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredmax_vs_f32m8_f32m1(mx, __riscv_vfmv_v_f_f32m1(0.0f, 1), vmax));
            s1 = amax > 0.0f ? std::max(amax/127.0f, std::numeric_limits<float>::min()) : 1.0f;
            const float inv = 1.0f/s1;
            for (size_t k=0, vl; k<(size_t)K; k+=vl) {
                vl = __riscv_vsetvl_e32m8((size_t)K - k);
                const vint32m8_t q = __riscv_vfcvt_x_f_v_i32m8(__riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(xr + k, vl), inv, vl), vl);
                const vint16m4_t q16 = __riscv_vnclip_wx_i16m4(q, 0, __RISCV_VXRM_RNU, vl);
                __riscv_vse8_v_i8m2(row8 + k, __riscv_vnclip_wx_i8m2(q16, 0, __RISCV_VXRM_RNU, vl), vl);
            }
            for (size_t ks=0; ks<KS; ks++) std::memcpy(d + (ks*4 + t)*128 + i*16, row8 + ks*16, 16);
        } else {
            for (size_t ks=0; ks<KS; ks++) std::memset(d + (ks*4 + t)*128 + i*16, 0, 16);
        }
        for (int c=0; c<8; c++) sc[(size_t)t*64 + i*8 + c] = s1;
    }
}

// int32 tiles c [4][2][64] of (row block mb, panel nb) -> fp32 rows [0, n) of
// dst (row stride ld floats) at column col: fma(acc*wscale, ascale, bias), as
// dense_linear_i8_ref.
inline void i8_epi_to(float* dst, size_t ld, size_t col, const int32_t* c, const float* sc,
                      const ImeI8F32Job& job, int nb, int n) {
    alignas(128) float f[64];
    for (int h=0; h<2; h++) {
        const vfloat32m2_t ws = __riscv_vle32_v_f32m2(job.ws_tiles + ((size_t)nb*2 + h)*64, 64);
        const vfloat32m2_t bs = __riscv_vle32_v_f32m2(job.bias_tiles + ((size_t)nb*2 + h)*64, 64);
        for (int t=0; t<4 && t*8 < n; t++) {
            const vfloat32m2_t v = __riscv_vfcvt_f_x_v_f32m2(__riscv_vle32_v_i32m2(c + ((size_t)t*2 + h)*64, 64), 64);
            __riscv_vse32_v_f32m2(f, __riscv_vfmadd_vv_f32m2(__riscv_vfmul_vv_f32m2(v, ws, 64),
                __riscv_vle32_v_f32m2(sc + (size_t)t*64, 64), bs, 64), 64);
            for (int i=0; i<8 && t*8 + i < n; i++)
                std::memcpy(dst + (size_t)(t*8 + i)*ld + col + h*8, f + i*8, 32);
        }
    }
}

} // namespace

size_t i8_t2_bytes(int N, int K) { return (size_t)N*K/4; }

bool i8_t2_pack(uint8_t* dst, const int8_t* Wq, int N, int K) {
    if (N%16 || K%16) return false;
    const size_t KS = (size_t)K/16, P = KS*256, Q = P/4;
    const int8_t* Wt = Wq + i8_ime_offset(N, K);
    for (int nb=0; nb<N/16; nb++) {
        const int8_t* w = Wt + (size_t)nb*P;
        uint8_t* d = dst + (size_t)nb*Q;
        for (size_t b=0; b<Q; b++) {
            uint8_t v = 0;
            for (int s=0; s<4; s++) {
                const int q = w[s*Q + b];
                if (q != 0 && q != 127 && q != -127) return false;
                v |= (uint8_t)(q/127 + 1) << (2*s);
            }
            d[b] = v;
        }
    }
    return true;
}

namespace {

// One panel of i8_t2_pack planes (Q bytes each) -> KS*256 int8 of -127, 0, 127:
// the int8 panel itself, so results are bit-identical to the int8 copy's.
inline void t2_unpack(int8_t* out, const uint8_t* in, size_t Q) {
    for (size_t b=0, vl; b<Q; b+=vl) {
        vl = __riscv_vsetvl_e8m4(Q - b);
        const vuint8m4_t v = __riscv_vle8_v_u8m4(in + b, vl);
        for (int s=0; s<4; s++) {
            const vuint8m4_t c = __riscv_vand_vx_u8m4(__riscv_vsrl_vx_u8m4(v, 2*s, vl), 3, vl);
            __riscv_vse8_v_i8m4(out + s*Q + b, __riscv_vmul_vx_i8m4(__riscv_vsub_vx_i8m4(
                __riscv_vreinterpret_v_u8m4_i8m4(c), 1, vl), 127, vl), vl);
        }
    }
}

} // namespace

namespace {

// Spin barrier for the threads of one cluster: they sit on dedicated cores, and
// a futex round trip would cost more than the work between two barriers.
struct alignas(64) SpinBarrier {
    std::atomic<int> count{0}, gen{0};
    void wait(int n) {
        const int g = gen.load(std::memory_order_acquire);
        if (count.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
            count.store(0, std::memory_order_relaxed);
            gen.store(g + 1, std::memory_order_release);
        } else {
            while (gen.load(std::memory_order_acquire) == g) {}
        }
    }
};

} // namespace

void ime_f32_linear_i8(const ImeI8F32Job* jobs, int n_jobs, const float* x, int rows, int K) {
    const int MB = (rows + 31)/32;
    const size_t KS = (size_t)K/16, astep = KS*4*128;
    constexpr int SG = 8;                                     // panels per output group
#if defined(_OPENMP)
    const int nt = omp_in_parallel() ? 1 : omp_get_max_threads();
#else
    const int nt = 1;
#endif
    int total_nb = 0;
    for (int j=0; j<n_jobs; j++) total_nb += jobs[j].N/16;

    // Per thread: a TCM block (or a heap buffer of its size) for quantized rows,
    // their scale tiles, a stage for the fp32 output of SG panels.
    struct Ctx { int8_t* buf; float* scs; float* stage; int8_t* row8; int cap; };
    auto ctx = [&]() {
        static thread_local avec<float> stage, scs;
        static thread_local avec<int8_t> heap, row8;
        if (row8.size() < (size_t)K) row8.resize((size_t)K);
        size_t tb = 0;
        int8_t* buf = static_cast<int8_t*>(ime_tcm_bytes(&tb));
        int cap = (int)(tb/astep);
        if (cap < 1) {
            cap = std::max(1, (int)(((size_t)384 << 10)/astep));
            if (heap.size() < (size_t)cap*astep) heap.resize((size_t)cap*astep);
            buf = heap.data();
        }
        if (scs.size() < (size_t)cap*256) scs.resize((size_t)cap*256);
        if (stage.size() < (size_t)cap*32*SG*16) stage.resize((size_t)cap*32*SG*16);
        return Ctx{buf, scs.data(), stage.data(), row8.data(), cap};
    };
    auto quant = [&](const Ctx& c, int c0, int cn) {
        for (int i=0; i<cn; i++)
            quant_rows_f32(c.buf + (size_t)i*astep, c.scs + (size_t)i*256, x + (size_t)(c0 + i)*32*K,
                           std::min(32, rows - (c0 + i)*32), K, KS, c.row8);
    };
    // Panels [g0, g0+gn) of one job over the cn quantized blocks starting at c0:
    // cells into the stage, then one gn*64-byte run per output row. A cell's fp32
    // rows are 64 bytes each, and stored straight into a wide [rows][N] matrix
    // they cost more than the GEMM (BitNet's gate/up, N = 13824): staging took
    // 30% off BitVLA's int8 layers.
    // Ternary layers with a 2-bit copy expand each panel into L1 just before the
    // kernel when at least three row blocks then use it: a quarter of the weight
    // bytes cross the L2 and DRAM (BitVLA's gate/up -21%, o -30%), while with one
    // or two blocks per panel the expansion costs more than it saves.
    auto group = [&](const Ctx& c, const ImeI8F32Job& job0, int g0, int gn, int c0, int cn) {
        const bool t2 = job0.W2 && cn >= 3;
        const ImeI8F32Job& job = job0;
        const int8_t* Wt = job.Wq + i8_ime_offset(job.N, K);
        static thread_local avec<int8_t> wbuf;
        if (t2 && wbuf.size() < KS*256) wbuf.resize(KS*256);
        for (int nb=g0; nb<g0+gn; nb++) {
            const int8_t* w = Wt + (size_t)nb*KS*256;
            if (t2) {
                t2_unpack(wbuf.data(), job.W2 + (size_t)nb*KS*64, KS*64);
                w = wbuf.data();
            }
            for (int i=0; i<cn; i++) {
                alignas(128) int32_t acc[8*64];
                i8_tile(acc, c.buf + (size_t)i*astep, w, KS, 128, 64, 0);
                i8_epi_to(c.stage + (size_t)i*32*SG*16, (size_t)SG*16, (size_t)(nb - g0)*16, acc,
                          c.scs + (size_t)i*256, job, nb, std::min(32, rows - (c0 + i)*32));
            }
        }
        for (int i=0; i<cn; i++) {
            const int n = std::min(32, rows - (c0 + i)*32);
            for (int r=0; r<n; r++)
                std::memcpy(job.out + ((size_t)(c0 + i)*32 + r)*job.N + (size_t)g0*16,
                            c.stage + ((size_t)i*32 + r)*SG*16, (size_t)gn*64);
        }
    };
    // Panels [p0, p1) of the flattened job list, SG at a time (a group never spans jobs).
    auto sweep = [&](const Ctx& c, int p0, int p1, int c0, int cn, SpinBarrier* bar, int nbar) {
        int base = 0;
        for (int j=0; j<n_jobs; j++) {
            const int NB = jobs[j].N/16;
            const int nb0 = std::max(p0 - base, 0), nb1 = std::min(p1 - base, NB);
            base += NB;
            for (int g0=nb0; g0<nb1; g0+=SG) {
                if (cn > 0) group(c, jobs[j], g0, std::min(SG, nb1 - g0), c0, cn);
                if (bar) bar->wait(nbar);
            }
        }
    };

    // Weights from DRAM are what bounds this GEMM: a weight byte serves only the
    // rows one thread holds in TCM (128 at K = 2560, 32 at K = 6912), so threads
    // that sweep the panels on their own each stream nearly all of them. The four
    // cores of a cluster share an L2, and when they walk the same panels at the
    // same time it fetches each panel once for all four (3.2x the throughput of
    // private streams in a probe). So each cluster (threads alternate between the
    // clusters) takes half the panels, its threads split the rows, and a spin
    // barrier after every group of SG panels keeps them in step.
    // Below about 8 MB of weights (BitVLA's vision layers) the barriers cost more
    // than the shared fetches save, and the plain split below is kept.
    const int groups = 2, ng = nt/groups;
    const size_t wbytes = (size_t)total_nb*16*K;
    if (nt >= 4 && nt%2 == 0 && MB >= ng && total_nb >= 2*SG && wbytes >= ((size_t)8 << 20)) {
        static SpinBarrier bars[2];
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static, 1) num_threads(nt)
#endif
        for (int t=0; t<nt; t++) {
            const int g = t%groups, tg = t/groups;
            const int q0 = (int)((long)total_nb*g/groups), q1 = (int)((long)total_nb*(g + 1)/groups);
            const int b0 = (int)((long)MB*tg/ng), b1 = (int)((long)MB*(tg + 1)/ng);
            const Ctx c = ctx();
            // every thread of the cluster runs the same number of passes, so the barriers match
            const int most = (MB + ng - 1)/ng, passes = (most + c.cap - 1)/c.cap;
            for (int ps=0; ps<passes; ps++) {
                const int c0 = b0 + ps*c.cap, cn = std::max(0, std::min(c.cap, b1 - c0));
                if (cn > 0) quant(c, c0, cn);
                sweep(c, q0, q1, c0, cn, &bars[g], ng);
            }
        }
        return;
    }

    // Otherwise the cells (row block, panel) are split evenly and statically, block-major.
    auto run = [&](int b0, int bn, int p0, int p1) {
        const Ctx c = ctx();
        for (int c0=b0; c0<b0+bn; c0+=c.cap) {
            const int cn = std::min(c.cap, b0 + bn - c0);
            quant(c, c0, cn);
            sweep(c, p0, p1, c0, cn, nullptr, 0);
        }
    };
    const long cells = (long)MB*total_nb;
    const int nw = (int)std::min<long>(nt, cells);
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static, 1) num_threads(nw)
#endif
    for (int t=0; t<nw; t++) {
        const long f0 = cells*t/nw, f1 = cells*(t + 1)/nw;
        int bs = (int)(f0/total_nb), ps = (int)(f0%total_nb);
        const int be = (int)(f1/total_nb), pe = (int)(f1%total_nb);
        if (bs == be) { if (pe > ps) run(bs, 1, ps, pe); continue; }
        if (ps > 0) { run(bs, 1, ps, total_nb); bs++; }
        if (be > bs) run(bs, be - bs, 0, total_nb);
        if (pe > 0) run(be, 1, 0, pe);
    }
}

} // namespace tcpu

#endif // TCPU_HAL_RVV && TCPU_RVV_IME_I8
