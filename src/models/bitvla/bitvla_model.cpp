/*
 * Copyright 2026 Khanh D. Nguyen, Hoang M. Truong, An T. Le.
 * Licensed under the Apache License, Version 2.0.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "bitvla_model.h"
#include "models/arena.h"
#include "ops/lm_ops.h"
#include "io/files.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#if defined(__riscv_v_intrinsic)
#include <riscv_vector.h>
#endif

namespace tcpu {

namespace {

using Role = nn::Linear::Role;

// h += o
void add_into(float* h, const float* o, size_t n) {
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(n > 65536)
#endif
    for (size_t i = 0; i < n; i++) h[i] += o[i];
}

// RMSNorm over rows of n in fp32 (the shared rmsnorm sums in scalar double,
// which the A100 cores run slowly: BitNet has four norms per layer).
void rms_rows(float* out, const float* x, const float* w, int rows, int n, float eps) {
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int r = 0; r < rows; r++) {
        const float* xr = x + (size_t)r*n;
        float* o = out + (size_t)r*n;
#if defined(__riscv_v_intrinsic)
        const size_t vmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t acc = __riscv_vfmv_v_f_f32m8(0.0f, vmax);
        for (size_t i = 0, vl; i < (size_t)n; i += vl) {
            vl = __riscv_vsetvl_e32m8((size_t)n - i);
            const vfloat32m8_t v = __riscv_vle32_v_f32m8(xr + i, vl);
            acc = __riscv_vfmacc_vv_f32m8_tu(acc, v, v, vl);
        }
        const float ss = __riscv_vfmv_f_s_f32m1_f32(
            __riscv_vfredusum_vs_f32m8_f32m1(acc, __riscv_vfmv_v_f_f32m1(0.0f, 1), vmax));
        const float inv = 1.0f/std::sqrt(ss/(float)n + eps);
        for (size_t i = 0, vl; i < (size_t)n; i += vl) {
            vl = __riscv_vsetvl_e32m8((size_t)n - i);
            __riscv_vse32_v_f32m8(o + i, __riscv_vfmul_vv_f32m8(__riscv_vfmul_vf_f32m8(
                __riscv_vle32_v_f32m8(xr + i, vl), inv, vl), __riscv_vle32_v_f32m8(w + i, vl), vl), vl);
        }
#else
        double ss = 0.0;
        for (int i = 0; i < n; i++) ss += (double)xr[i]*xr[i];
        const float inv = (float)(1.0/std::sqrt(ss/n + eps));
        for (int i = 0; i < n; i++) o[i] = xr[i]*inv*w[i];
#endif
    }
}

// h += o, then x = rms_norm(h)*w: add_into and rms_rows in one pass over h
// (same arithmetic, so the same bits).
void add_rms_rows(float* h, const float* o, float* x, const float* w, int rows, int n, float eps) {
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int r = 0; r < rows; r++) {
        float* hr = h + (size_t)r*n;
        const float* orow = o + (size_t)r*n;
        float* xr = x + (size_t)r*n;
#if defined(__riscv_v_intrinsic)
        const size_t vmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t acc = __riscv_vfmv_v_f_f32m8(0.0f, vmax);
        for (size_t i = 0, vl; i < (size_t)n; i += vl) {
            vl = __riscv_vsetvl_e32m8((size_t)n - i);
            const vfloat32m8_t v = __riscv_vfadd_vv_f32m8(__riscv_vle32_v_f32m8(hr + i, vl),
                                                          __riscv_vle32_v_f32m8(orow + i, vl), vl);
            __riscv_vse32_v_f32m8(hr + i, v, vl);
            acc = __riscv_vfmacc_vv_f32m8_tu(acc, v, v, vl);
        }
        const float ss = __riscv_vfmv_f_s_f32m1_f32(
            __riscv_vfredusum_vs_f32m8_f32m1(acc, __riscv_vfmv_v_f_f32m1(0.0f, 1), vmax));
        const float inv = 1.0f/std::sqrt(ss/(float)n + eps);
        for (size_t i = 0, vl; i < (size_t)n; i += vl) {
            vl = __riscv_vsetvl_e32m8((size_t)n - i);
            __riscv_vse32_v_f32m8(xr + i, __riscv_vfmul_vv_f32m8(__riscv_vfmul_vf_f32m8(
                __riscv_vle32_v_f32m8(hr + i, vl), inv, vl), __riscv_vle32_v_f32m8(w + i, vl), vl), vl);
        }
#else
        double ss = 0.0;
        for (int i = 0; i < n; i++) { hr[i] += orow[i]; ss += (double)hr[i]*hr[i]; }
        const float inv = (float)(1.0/std::sqrt(ss/n + eps));
        for (int i = 0; i < n; i++) xr[i] = hr[i]*inv*w[i];
#endif
    }
}

// If o: h += o. Then x = layernorm(h)*w + b with double mean and variance as
// the shared layernorm, vectorized (that one sums in scalar double, which the
// A100 cores run slowly); only the summation order differs.
void add_ln_rows(float* h, const float* o, float* x, const float* w, const float* b,
                 int rows, int n, float eps) {
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int r = 0; r < rows; r++) {
        float* hr = h + (size_t)r*n;
        float* xr = x + (size_t)r*n;
#if defined(__riscv_v_intrinsic)
        const size_t vmax = __riscv_vsetvlmax_e64m8();
        vfloat64m8_t acc = __riscv_vfmv_v_f_f64m8(0.0, vmax);
        for (size_t i = 0, vl; i < (size_t)n; i += vl) {
            vl = __riscv_vsetvl_e32m4((size_t)n - i);
            vfloat32m4_t v = __riscv_vle32_v_f32m4(hr + i, vl);
            if (o) {
                v = __riscv_vfadd_vv_f32m4(v, __riscv_vle32_v_f32m4(o + (size_t)r*n + i, vl), vl);
                __riscv_vse32_v_f32m4(hr + i, v, vl);
            }
            acc = __riscv_vfwadd_wv_f64m8_tu(acc, acc, v, vl);
        }
        const double mean = __riscv_vfmv_f_s_f64m1_f64(
            __riscv_vfredusum_vs_f64m8_f64m1(acc, __riscv_vfmv_v_f_f64m1(0.0, 1), vmax))/n;
        acc = __riscv_vfmv_v_f_f64m8(0.0, vmax);
        for (size_t i = 0, vl; i < (size_t)n; i += vl) {
            vl = __riscv_vsetvl_e32m4((size_t)n - i);
            const vfloat64m8_t d = __riscv_vfsub_vf_f64m8(
                __riscv_vfwcvt_f_f_v_f64m8(__riscv_vle32_v_f32m4(hr + i, vl), vl), mean, vl);
            acc = __riscv_vfmacc_vv_f64m8_tu(acc, d, d, vl);
        }
        const double var = __riscv_vfmv_f_s_f64m1_f64(
            __riscv_vfredusum_vs_f64m8_f64m1(acc, __riscv_vfmv_v_f_f64m1(0.0, 1), vmax));
        const float inv = (float)(1.0/std::sqrt(var/n + eps));
        for (size_t i = 0, vl; i < (size_t)n; i += vl) {
            vl = __riscv_vsetvl_e32m4((size_t)n - i);
            const vfloat32m4_t d = __riscv_vfncvt_f_f_w_f32m4(__riscv_vfsub_vf_f64m8(
                __riscv_vfwcvt_f_f_v_f64m8(__riscv_vle32_v_f32m4(hr + i, vl), vl), mean, vl), vl);
            __riscv_vse32_v_f32m4(xr + i, __riscv_vfmadd_vv_f32m4(__riscv_vfmul_vf_f32m4(d, inv, vl),
                __riscv_vle32_v_f32m4(w + i, vl), __riscv_vle32_v_f32m4(b + i, vl), vl), vl);
        }
#else
        if (o) for (int i = 0; i < n; i++) hr[i] += o[(size_t)r*n + i];
        double mean = 0.0;
        for (int i = 0; i < n; i++) mean += hr[i];
        mean /= n;
        double var = 0.0;
        for (int i = 0; i < n; i++) { const double d = hr[i] - mean; var += d*d; }
        const float inv = (float)(1.0/std::sqrt(var/n + eps));
        for (int i = 0; i < n; i++) xr[i] = ((float)(hr[i] - mean))*inv*w[i] + b[i];
#endif
    }
}

// u = rms_norm(relu(g)^2*u)*w: relu2_gate and rms_rows in one pass. The gated
// row stays in a per-thread buffer, so g is only read (same arithmetic as the
// two separate passes).
void relu2_rms_rows(const float* g, float* u, const float* w, int rows, int n, float eps) {
#if defined(_OPENMP)
    #pragma omp parallel
#endif
  {
    std::vector<float> buf(n);
    float* b = buf.data();
#if defined(_OPENMP)
    #pragma omp for schedule(static)
#endif
    for (int r = 0; r < rows; r++) {
        const float* gr = g + (size_t)r*n;
        float* ur = u + (size_t)r*n;
#if defined(__riscv_v_intrinsic)
        const size_t vmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t acc = __riscv_vfmv_v_f_f32m8(0.0f, vmax);
        for (size_t i = 0, vl; i < (size_t)n; i += vl) {
            vl = __riscv_vsetvl_e32m8((size_t)n - i);
            const vfloat32m8_t rl = __riscv_vfmax_vf_f32m8(__riscv_vle32_v_f32m8(gr + i, vl), 0.0f, vl);
            const vfloat32m8_t v = __riscv_vfmul_vv_f32m8(__riscv_vfmul_vv_f32m8(rl, rl, vl),
                                                          __riscv_vle32_v_f32m8(ur + i, vl), vl);
            __riscv_vse32_v_f32m8(b + i, v, vl);
            acc = __riscv_vfmacc_vv_f32m8_tu(acc, v, v, vl);
        }
        const float ss = __riscv_vfmv_f_s_f32m1_f32(
            __riscv_vfredusum_vs_f32m8_f32m1(acc, __riscv_vfmv_v_f_f32m1(0.0f, 1), vmax));
        const float inv = 1.0f/std::sqrt(ss/(float)n + eps);
        for (size_t i = 0, vl; i < (size_t)n; i += vl) {
            vl = __riscv_vsetvl_e32m8((size_t)n - i);
            __riscv_vse32_v_f32m8(ur + i, __riscv_vfmul_vv_f32m8(__riscv_vfmul_vf_f32m8(
                __riscv_vle32_v_f32m8(b + i, vl), inv, vl), __riscv_vle32_v_f32m8(w + i, vl), vl), vl);
        }
#else
        double ss = 0.0;
        for (int i = 0; i < n; i++) {
            const float rl = gr[i] > 0.0f ? gr[i] : 0.0f;
            b[i] = rl*rl*ur[i];
            ss += (double)b[i]*b[i];
        }
        const float inv = (float)(1.0/std::sqrt(ss/n + eps));
        for (int i = 0; i < n; i++) ur[i] = b[i]*inv*w[i];
#endif
    }
  }
}

// NeoX RoPE with cos/sin tables [rows][hd/2] computed once per call, as rope_neox.
void rope_rows(float* x, const float* ct, const float* st, int rows, int heads, int hd) {
    const int half = hd/2;
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int r = 0; r < rows; r++) {
        const float* c = ct + (size_t)r*half;
        const float* s = st + (size_t)r*half;
        for (int h = 0; h < heads; h++) {
            float* v = x + ((size_t)r*heads + h)*hd;
            for (int i = 0; i < half; i++) {
                const float a = v[i], b = v[i + half];
                v[i] = a*c[i] - b*s[i];
                v[i + half] = b*c[i] + a*s[i];
            }
        }
    }
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Adds the time since the last lap to part[p].
struct Laps {
    double* part;
    std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
    void operator()(int p) {
        const auto n = std::chrono::steady_clock::now();
        part[p] += std::chrono::duration<double, std::milli>(n - t).count();
        t = n;
    }
};

// vla.cpp's int2 "ladder" layout (scripts/convert_bitvla_to_gguf.py there,
// pack_ladder_int2): 16 ternary values per 4-byte slot, slot order
// (16-row block, 128-wide k step, 32-wide k quarter, 8-row half, 16-wide k
// sixteenth, row). Value i of a slot sits in byte i%4 at bits 2*(i/4), stored
// as t+2. Writes the ternary values times `scale` into W [N][K].
void unpack_ladder_int2(const uint8_t* packed, int N, int K, float scale, float* W) {
    const size_t n_slots = (size_t)N*K/16, per_block = (size_t)16*K/16;
    for (size_t slot = 0; slot < n_slots; slot++) {
        const size_t n_block = slot/per_block, in_block = slot%per_block;
        const size_t k_0 = in_block/128, in_k0 = in_block%128;
        const size_t major_k = in_k0/32, in_major = in_k0%32;
        const size_t y_half = in_major/16, in_yhalf = in_major%16;
        const size_t sub_k = in_yhalf/8, y_in_half = in_yhalf%8;
        const size_t n = n_block*16 + y_half*8 + y_in_half;
        const size_t k = k_0*128 + major_k*32 + sub_k*16;
        const uint8_t* b = packed + slot*4;
        float* row = W + n*K + k;
        for (int i = 0; i < 16; i++)
            row[i] = (float)((int)((b[i%4] >> (2*(i/4))) & 3) - 2)*scale;
    }
}

} // namespace

bool BitvlaModel::load(const std::string& path) {
    const io::Mount mount(path);
    if (!mount.ok()) return false;

    io::InFile meta(path + "/bitvla.meta");
    if (!meta) { std::fprintf(stderr, "bitvla: cannot open %s/bitvla.meta\n", path.c_str()); return false; }
    size_t fp32_bytes = 0;
    std::string line;
    while (std::getline(meta, line)) {
        std::istringstream ls(line);
        std::string key;
        double v = 0;
        if (!(ls >> key)) continue;
        if (!(ls >> v) || !std::isfinite(v)) return false;
        if      (key == "vit_hidden")    cfg.vit_hidden = metadata_int(v);
        else if (key == "vit_layers")    cfg.vit_layers = metadata_int(v);
        else if (key == "vit_heads")     cfg.vit_heads = metadata_int(v);
        else if (key == "vit_inter")     cfg.vit_inter = metadata_int(v);
        else if (key == "vit_inter_pad") cfg.vit_inter_pad = metadata_int(v);
        else if (key == "img")           cfg.img = metadata_int(v);
        else if (key == "patch")         cfg.patch = metadata_int(v);
        else if (key == "vit_eps")       cfg.vit_eps = (float)v;
        else if (key == "lm_hidden")     cfg.lm_hidden = metadata_int(v);
        else if (key == "lm_layers")     cfg.lm_layers = metadata_int(v);
        else if (key == "n_q")           cfg.n_q = metadata_int(v);
        else if (key == "n_kv")          cfg.n_kv = metadata_int(v);
        else if (key == "head_dim")      cfg.head_dim = metadata_int(v);
        else if (key == "lm_inter")      cfg.lm_inter = metadata_int(v);
        else if (key == "rope_theta")    cfg.rope_theta = (float)v;
        else if (key == "rms_eps")       cfg.rms_eps = (float)v;
        else if (key == "chunk")         cfg.chunk = metadata_int(v);
        else if (key == "action_dim")    cfg.action_dim = metadata_int(v);
        else if (key == "proprio_dim")   cfg.proprio_dim = metadata_int(v);
        else if (key == "head_eps")      cfg.head_eps = (float)v;
        else if (key == "vocab")         cfg.vocab = metadata_int(v);
        else if (key == "image_id")      cfg.image_id = metadata_int(v);
        else if (key == "proprio_id")    cfg.proprio_id = metadata_int(v);
        else if (key == "stop_id")       cfg.stop_id = metadata_int(v);
        else if (key == "fp32_bytes")    fp32_bytes = (size_t)v;
    }
    const int VH = cfg.vit_hidden, VI = cfg.vit_inter, VIP = cfg.vit_inter_pad, NP = cfg.n_patches();
    const int LH = cfg.lm_hidden, QF = cfg.n_q*cfg.head_dim, KVF = cfg.n_kv*cfg.head_dim, LI = cfg.lm_inter;
    const int AD = cfg.action_dim, HIN = AD*LH;
    if (!shape_fits({VH, VIP}) || !shape_fits({LI*2, LH}) || !shape_fits({LH, HIN}) ||
        cfg.vit_hidden % cfg.vit_heads || cfg.n_q % cfg.n_kv || cfg.head_dim % 2 || VIP < VI ||
        VIP % 128 || VH % 128 || LH % 128 || QF % 128 || LI % 128 || cfg.img % cfg.patch ||
        fp32_bytes % 4 || cfg.stop_id < 0 || cfg.stop_id >= cfg.vocab) {
        std::fprintf(stderr, "bitvla: %s/bitvla.meta has an unsupported shape\n", path.c_str());
        return false;
    }

    io::InFile bin(path + "/bitvla.bin", std::ios::binary);
    if (!bin) { std::fprintf(stderr, "bitvla: cannot open %s/bitvla.bin\n", path.c_str()); return false; }
    fp.resize(fp32_bytes/4);
    bin.read((char*)fp.data(), (std::streamsize)fp32_bytes);
    if (!bin) return false;

    ArenaCursor<float> c{fp};
    const float* patch_w = c((size_t)VH*cfg.patch_dim());
    const float* patch_b = c(VH);
    pos = c((size_t)NP*VH);
    vit.resize(cfg.vit_layers);
    std::vector<float> vit_scales((size_t)cfg.vit_layers*6);
    for (int L = 0; L < cfg.vit_layers; L++) {
        VitLayer& w = vit[L];
        w.ln1w = c(VH); w.ln1b = c(VH); w.ln2w = c(VH); w.ln2b = c(VH);
        w.bq = c(VH); w.bk = c(VH); w.bv = c(VH); w.bo = c(VH);
        w.bfc1 = c(VI); w.bfc2 = c(VH);
        const float* s = c(6);
        if (s) std::memcpy(&vit_scales[(size_t)L*6], s, 6*sizeof(float));
    }
    const float *mm1w = c((size_t)LH*VH), *mm1b = c(LH), *mm2w = c((size_t)LH*LH), *mm2b = c(LH);
    const float *pp1w = c((size_t)LH*cfg.proprio_dim), *pp1b = c(LH), *pp2w = c((size_t)LH*LH), *pp2b = c(LH);
    lm.resize(cfg.lm_layers);
    std::vector<float> lm_scales((size_t)cfg.lm_layers*7);
    for (int L = 0; L < cfg.lm_layers; L++) {
        LmLayer& w = lm[L];
        w.attn_norm = c(LH); w.attn_sub = c(QF); w.ffn_norm = c(LH); w.ffn_sub = c(LI);
        const float* s = c(7);   // q k v o gate up down
        if (s) std::memcpy(&lm_scales[(size_t)L*7], s, 7*sizeof(float));
    }
    out_norm = c(LH);
    stop_emb = c(LH);
    h_ln1w = c(HIN); h_ln1b = c(HIN);
    const float *hfc1w = c((size_t)LH*HIN), *hfc1b = c(LH);
    h_b0w = c(LH); h_b0b = c(LH);
    const float *hb0w = c((size_t)LH*LH), *hb0b = c(LH);
    h_b1w = c(LH); h_b1b = c(LH);
    const float *hb1w = c((size_t)LH*LH), *hb1b = c(LH);
    h_ln2w = c(LH); h_ln2b = c(LH);
    const float *hfc2w = c((size_t)AD*LH), *hfc2b = c(AD);
    q01 = c(AD); q99 = c(AD); umask = c(AD);
    if (!c.done()) {
        std::fprintf(stderr, "bitvla: %s/bitvla.bin fp32 section does not match bitvla.meta\n", path.c_str());
        return false;
    }

    patch_lin.init(patch_w, patch_b, VH, cfg.patch_dim(), Role::StemGemm);
    mm1.init(mm1w, mm1b, LH, VH, Role::Gemm);
    mm2.init(mm2w, mm2b, LH, LH, Role::Gemm);
    pp1.init(pp1w, pp1b, LH, cfg.proprio_dim, Role::Generic);
    pp2.init(pp2w, pp2b, LH, LH, Role::Gemm);
    h_fc1.init(hfc1w, hfc1b, LH, HIN, Role::Gemm);
    h_b0.init(hb0w, hb0b, LH, LH, Role::Gemm);
    h_b1.init(hb1w, hb1b, LH, LH, Role::Gemm);
    h_fc2.init(hfc2w, hfc2b, AD, LH, Role::Generic);

    // ---- BitLinears: unpack one matrix at a time into a transient fp32 W ----
    std::vector<uint8_t> pk;
    std::vector<float> wt;
    n_int8 = 0;
    bool ok = true;
    auto bitlin = [&](nn::Linear& l, int N, int K, int Kstored, float scale, const float* bias, Role role) {
        if (!ok) return;
        pk.resize((size_t)N*Kstored/4);
        bin.read((char*)pk.data(), (std::streamsize)pk.size());
        if (!bin || !std::isfinite(scale) || scale <= 0) { ok = false; return; }
        wt.resize((size_t)N*Kstored);
        unpack_ladder_int2(pk.data(), N, Kstored, scale, wt.data());
        if (Kstored != K)   // drop vla.cpp's zero K padding (vit fc2)
            for (int n = 0; n < N; n++)
                std::memmove(wt.data() + (size_t)n*K, wt.data() + (size_t)n*Kstored, (size_t)K*sizeof(float));
        n_int8 += l.init_int8_from(wt.data(), bias, N, K, role);
    };
    for (int L = 0; L < cfg.vit_layers && ok; L++) {
        VitLayer& w = vit[L];
        const float* s = &vit_scales[(size_t)L*6];
        bitlin(w.q, VH, VH, VH, s[0], w.bq, Role::Gemm);
        bitlin(w.k, VH, VH, VH, s[1], w.bk, Role::Gemm);
        bitlin(w.v, VH, VH, VH, s[2], w.bv, Role::Gemm);
        bitlin(w.o, VH, VH, VH, s[3], w.bo, Role::Gemm);
        bitlin(w.fc1, VI, VH, VH, s[4], w.bfc1, Role::Mlp);
        bitlin(w.fc2, VH, VI, VIP, s[5], w.bfc2, Role::Mlp);
    }
    for (int L = 0; L < cfg.lm_layers && ok; L++) {
        LmLayer& w = lm[L];
        const float* s = &lm_scales[(size_t)L*7];
        bitlin(w.q, QF, LH, LH, s[0], nullptr, Role::Gemm);
        bitlin(w.k, KVF, LH, LH, s[1], nullptr, Role::Gemm);
        bitlin(w.v, KVF, LH, LH, s[2], nullptr, Role::Gemm);
        bitlin(w.o, LH, QF, QF, s[3], nullptr, Role::Gemm);
        // fused gate/up: rows [0, LI) are gate with scale s[4], [LI, 2LI) up with s[5].
        // vla.cpp packs them as one [2LI, LH] matrix; split it after unpacking.
        if (!ok) break;
        pk.resize((size_t)2*LI*LH/4);
        bin.read((char*)pk.data(), (std::streamsize)pk.size());
        if (!bin) { ok = false; break; }
        wt.resize((size_t)2*LI*LH);
        unpack_ladder_int2(pk.data(), 2*LI, LH, 1.0f, wt.data());
        for (size_t i = 0; i < (size_t)LI*LH; i++) { wt[i] *= s[4]; wt[(size_t)LI*LH + i] *= s[5]; }
        n_int8 += w.gate.init_int8_from(wt.data(), nullptr, LI, LH, Role::Mlp);
        n_int8 += w.up.init_int8_from(wt.data() + (size_t)LI*LH, nullptr, LI, LH, Role::Mlp);
        bitlin(w.down, LH, LI, LI, s[6], nullptr, Role::Mlp);
    }
    if (!ok || bin.peek() != EOF) {
        std::fprintf(stderr, "bitvla: %s/bitvla.bin int2 section does not match bitvla.meta\n", path.c_str());
        return false;
    }
    pk = {};
    wt = {};

    io::InFile eb(path + "/embed.bin", std::ios::binary);
    if (!eb || !file_size_is(eb, (size_t)cfg.vocab*LH*2)) {
        std::fprintf(stderr, "bitvla: %s/embed.bin is missing or has the wrong size\n", path.c_str());
        return false;
    }
    embed.resize((size_t)cfg.vocab*LH);
    eb.read((char*)embed.data(), (std::streamsize)(embed.size()*2));
    return (bool)eb;
}

void BitvlaModel::encode_views(const uint8_t* frames, int n_views, float* out) {
    const int H = cfg.img, P = cfg.patch, G = H/P, NP = cfg.n_patches(), PD = cfg.patch_dim();
    const int D = cfg.vit_hidden, NH = cfg.vit_heads, HD = D/NH, I = cfg.vit_inter, LH = cfg.lm_hidden;
    // All views go through the matrix products together (each weight panel is
    // fetched once for every view's rows); attention stays within a view.
    const int R = n_views*NP;
    const size_t view_bytes = (size_t)H*H*3;

    // patches [R][c, kh, kw], pixels mapped to [-1, 1] (SigLIP mean = std = 0.5)
    std::vector<float> patches((size_t)R*PD);
    for (int vw = 0; vw < n_views; vw++) {
        const uint8_t* rgb = frames + vw*view_bytes;
        for (int pi = 0; pi < G; pi++)
            for (int pj = 0; pj < G; pj++) {
                float* dst = patches.data() + (size_t)(vw*NP + pi*G + pj)*PD;
                for (int ch = 0; ch < 3; ch++)
                    for (int kh = 0; kh < P; kh++)
                        for (int kw = 0; kw < P; kw++)
                            *dst++ = rgb[((size_t)(pi*P + kh)*H + pj*P + kw)*3 + ch]/127.5f - 1.0f;
            }
    }
    std::vector<float> h((size_t)R*D), x((size_t)R*D), q(h.size()), k(h.size()), v(h.size()),
                       a(h.size()), f((size_t)R*I);
    Laps lap{tm.part};
    patch_lin.forward(h.data(), patches.data(), R);
    for (int vw = 0; vw < n_views; vw++)
        for (size_t i = 0; i < (size_t)NP*D; i++) h[(size_t)vw*NP*D + i] += pos[i];
    lap(V_PATCH);

    const float scale = 1.0f/std::sqrt((float)HD);
    add_ln_rows(h.data(), nullptr, x.data(), vit[0].ln1w, vit[0].ln1b, R, D, cfg.vit_eps);
    lap(V_NORM);
    for (size_t L = 0; L < vit.size(); L++) {
        const VitLayer& w = vit[L];
        nn::Linear::forward_rows({{&w.q, q.data()}, {&w.k, k.data()}, {&w.v, v.data()}}, x.data(), R);
        lap(V_QKV);
        for (int vw = 0; vw < n_views; vw++) {
            const size_t o = (size_t)vw*NP*D;
            gqa_attention_dense(a.data() + o, q.data() + o, k.data() + o, v.data() + o, NP, NP, NH, NH, HD, scale);
        }
        lap(V_ATTN);
        nn::Linear::forward_rows({{&w.o, x.data()}}, a.data(), R);
        lap(V_O);
        add_ln_rows(h.data(), x.data(), x.data(), w.ln2w, w.ln2b, R, D, cfg.vit_eps);
        lap(V_ADD);
        nn::Linear::forward_rows({{&w.fc1, f.data()}}, x.data(), R);
        lap(V_FC1);
        gelu_tanh(f.data(), R*I);
        lap(V_GELU);
        nn::Linear::forward_rows({{&w.fc2, x.data()}}, f.data(), R);
        lap(V_FC2);
        // the residual add with the next layer's first norm
        if (L + 1 < vit.size())
            add_ln_rows(h.data(), x.data(), x.data(), vit[L + 1].ln1w, vit[L + 1].ln1b, R, D, cfg.vit_eps);
        else
            add_into(h.data(), x.data(), h.size());
        lap(V_ADD);
    }
    // the projector per view: its fp16 GEMM is faster on 256 rows than on 512
    std::vector<float> m((size_t)NP*LH);
    for (int vw = 0; vw < n_views; vw++) {
        mm1.forward(m.data(), h.data() + (size_t)vw*NP*D, NP);
        gelu_erf(m.data(), NP*LH);
        mm2.forward(out + (size_t)vw*NP*LH, m.data(), NP);
    }
    lap(V_PROJ);
}

void BitvlaModel::lm_forward(std::vector<float>& h, int seq) {
    const int D = cfg.lm_hidden, QF = cfg.n_q*cfg.head_dim, KVF = cfg.n_kv*cfg.head_dim, I = cfg.lm_inter;
    const float scale = 1.0f/std::sqrt((float)cfg.head_dim);
    const int half = cfg.head_dim/2;
    std::vector<float> ct((size_t)seq*half), st((size_t)seq*half);
    for (int t = 0; t < seq; t++)
        for (int i = 0; i < half; i++) {
            const double th = t*std::pow((double)cfg.rope_theta, -2.0*i/cfg.head_dim);
            ct[(size_t)t*half + i] = (float)std::cos(th);
            st[(size_t)t*half + i] = (float)std::sin(th);
        }
    std::vector<float> x((size_t)seq*D), q((size_t)seq*QF), k((size_t)seq*KVF), v((size_t)seq*KVF),
                       a((size_t)seq*QF), s((size_t)seq*QF), g((size_t)seq*I), u((size_t)seq*I), o((size_t)seq*D);
    Laps lap{tm.part};
    rms_rows(x.data(), h.data(), lm[0].attn_norm, seq, D, cfg.rms_eps);
    lap(L_NORM);
    for (size_t L = 0; L < lm.size(); L++) {
        const LmLayer& w = lm[L];
        nn::Linear::forward_rows({{&w.q, q.data()}, {&w.k, k.data()}, {&w.v, v.data()}}, x.data(), seq);
        lap(L_QKV);
        rope_rows(q.data(), ct.data(), st.data(), seq, cfg.n_q, cfg.head_dim);
        rope_rows(k.data(), ct.data(), st.data(), seq, cfg.n_kv, cfg.head_dim);
        lap(L_ROPE);
        // bidirectional: OFT decodes the whole action chunk in one pass
        gqa_attention_dense(a.data(), q.data(), k.data(), v.data(), seq, seq, cfg.n_q, cfg.n_kv,
                            cfg.head_dim, scale);
        lap(L_ATTN);
        rms_rows(s.data(), a.data(), w.attn_sub, seq, QF, cfg.rms_eps);
        lap(L_NORM);
        nn::Linear::forward_rows({{&w.o, o.data()}}, s.data(), seq);
        lap(L_O);
        add_rms_rows(h.data(), o.data(), x.data(), w.ffn_norm, seq, D, cfg.rms_eps);
        lap(L_ADD);

        nn::Linear::forward_rows({{&w.gate, g.data()}, {&w.up, u.data()}}, x.data(), seq);
        lap(L_GATEUP);
        relu2_rms_rows(g.data(), u.data(), w.ffn_sub, seq, I, cfg.rms_eps);
        lap(L_RELU2);
        nn::Linear::forward_rows({{&w.down, o.data()}}, u.data(), seq);
        lap(L_DOWN);
        // the residual add with the next layer's attention norm (or the final norm)
        add_rms_rows(h.data(), o.data(), x.data(), L + 1 < lm.size() ? lm[L + 1].attn_norm : out_norm,
                     seq, D, cfg.rms_eps);
        lap(L_ADD);
    }
    h.swap(x);
}

bool BitvlaModel::predict(const uint8_t* frames, int n_views, const int32_t* tokens, int n_tokens,
                          const float* state, float* actions) {
    const int LH = cfg.lm_hidden, NP = cfg.n_patches(), NA = cfg.n_action(), AD = cfg.action_dim;
    if (n_views <= 0 || n_tokens <= 0) return false;
    int n_img = 0, n_pp = 0;
    for (int i = 0; i < n_tokens; i++) {
        const int32_t t = tokens[i];
        if (t == cfg.image_id) n_img++;
        else if (t == cfg.proprio_id) n_pp++;
        else if (t < 0 || t >= cfg.vocab) return false;
    }
    if (n_img != n_views*NP || n_pp != 1) {
        std::fprintf(stderr, "bitvla: the prompt has %d image and %d proprio markers, expected %d and 1\n",
                     n_img, n_pp, n_views*NP);
        return false;
    }

    for (double& p : tm.part) p = 0;
    auto t0 = std::chrono::steady_clock::now();
    tr.img_embeds.resize((size_t)n_views*NP*LH);
    encode_views(frames, n_views, tr.img_embeds.data());
    tm.vision_ms = ms_since(t0);

    // proprio projector
    tr.proprio.resize(LH);
    std::vector<float> p1(LH);
    pp1.forward(p1.data(), state, 1);
    gelu_erf(p1.data(), LH);
    pp2.forward(tr.proprio.data(), p1.data(), 1);

    // LM input: prompt rows (image and proprio markers replaced), zero action
    // slots, the stop token last (vla.cpp's full-prefix layout)
    t0 = std::chrono::steady_clock::now();
    const int seq = n_tokens + NA + 1;
    std::vector<float> h((size_t)seq*LH, 0.0f);
    int k_img = 0;
    for (int i = 0; i < n_tokens; i++) {
        float* row = h.data() + (size_t)i*LH;
        const int32_t t = tokens[i];
        if (t == cfg.image_id) {
            std::memcpy(row, tr.img_embeds.data() + (size_t)(k_img++)*LH, (size_t)LH*sizeof(float));
        } else if (t == cfg.proprio_id) {
            std::memcpy(row, tr.proprio.data(), (size_t)LH*sizeof(float));
        } else {
            const uint16_t* e = embed.data() + (size_t)t*LH;
            for (int j = 0; j < LH; j++) {
                const uint32_t bits = (uint32_t)e[j] << 16;
                std::memcpy(row + j, &bits, 4);
            }
        }
    }
    std::memcpy(h.data() + (size_t)(seq - 1)*LH, stop_emb, (size_t)LH*sizeof(float));
    lm_forward(h, seq);
    tm.lm_ms = ms_since(t0);

    // action head over the rows one before each action slot
    t0 = std::chrono::steady_clock::now();
    const int CH = cfg.chunk, HIN = AD*LH;
    tr.ah_input.assign(h.begin() + (size_t)(seq - 2 - NA)*LH, h.begin() + (size_t)(seq - 2)*LH);
    std::vector<float> x((size_t)CH*HIN), y((size_t)CH*LH), z((size_t)CH*LH), t((size_t)CH*LH);
    layernorm(x.data(), tr.ah_input.data(), h_ln1w, h_ln1b, CH, HIN, cfg.head_eps);
    h_fc1.forward(y.data(), x.data(), CH);
    relu(y.data(), CH*LH);
    const struct { const nn::Linear* l; const float *w, *b; } blk[2] = {{&h_b0, h_b0w, h_b0b}, {&h_b1, h_b1w, h_b1b}};
    for (const auto& bk : blk) {
        layernorm(z.data(), y.data(), bk.w, bk.b, CH, LH, cfg.head_eps);
        bk.l->forward(t.data(), z.data(), CH);
        relu(t.data(), CH*LH);
        for (size_t i = 0; i < y.size(); i++) y[i] += t[i];
    }
    layernorm(z.data(), y.data(), h_ln2w, h_ln2b, CH, LH, cfg.head_eps);
    tr.actions_norm.resize((size_t)CH*AD);
    h_fc2.forward(tr.actions_norm.data(), z.data(), CH);
    for (int c = 0; c < CH; c++)
        for (int d = 0; d < AD; d++) {
            const float a = tr.actions_norm[(size_t)c*AD + d];
            actions[(size_t)c*AD + d] = umask[d] != 0.0f ? 0.5f*(a + 1.0f)*(q99[d] - q01[d] + 1e-8f) + q01[d] : a;
        }
    tm.head_ms = ms_since(t0);
    return true;
}

} // namespace tcpu
