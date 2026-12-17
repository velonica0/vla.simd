/*
 * Copyright 2026 Khanh D. Nguyen, Hoang M. Truong, An T. Le.
 * Licensed under the Apache License, Version 2.0.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "models/arena.h"
#include "action_expert.h"
#include "hal/common/env.h"
#include "hal/common/threads.h"
#include "ops/lm_ops.h"
#include "io/files.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>

namespace tcpu {

// Per-op attribution inside the denoise loop (SMOLVLA_PROFILE_EX=1). The loop is
// 10 steps x 32 layers of seq-50 ops, so it is the phase where OMP region count,
// not FLOPs, can dominate - this is what tells the two apart.
namespace {
struct ExpertProf {
    bool on = std::getenv("SMOLVLA_PROFILE_EX") != nullptr;
    double embed = 0, norm = 0, qkv = 0, rope = 0, concat = 0, attn = 0;
    double proj = 0, mlp = 0, silu = 0, res = 0, out = 0, wall = 0;
    std::chrono::steady_clock::time_point t0;

    void tic() { if (on) t0 = std::chrono::steady_clock::now(); }
    void toc(double& acc) {
        if (!on) return;
        acc += std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0).count();
    }
    void report() const {
        if (!on) return;
        double sum = embed+norm+qkv+rope+concat+attn+proj+mlp+silu+res+out;
        std::fprintf(stderr,
            "  [expert] embed %5.1f  norm %5.1f  qkv %5.1f  rope %5.1f  concat %5.1f  attn %5.1f\n"
            "           proj %5.1f  mlp %5.1f  silu %5.1f  res %5.1f  out %5.1f | other %5.1f | wall %6.1f ms\n",
            embed, norm, qkv, rope, concat, attn, proj, mlp, silu, res, out, wall-sum, wall);
    }
};

// denoise() drives denoise_step() sequentially (all parallelism is inside the
// ops), so one instance keeps the public signatures unchanged. thread_local: the
// reset and the wall write run whether or not profiling is on.
ExpertProf& prof() { static thread_local ExpertProf p; return p; }
} // namespace

bool ActionExpert::load(const std::string& dir) {
    io::InFile meta(dir + "/aex.meta");
    if (!meta) { std::fprintf(stderr, "smolvla: cannot open %s/aex.meta\n", dir.c_str()); return false; }
    std::string k; double v;
    int san = cfg.self_attn_every_n;
    while (meta >> k) {
        if (!(meta >> v) || !std::isfinite(v)) return false;
        if      (k == "expert_h"         ) cfg.expert_h = metadata_int(v);
        else if (k == "expert_ffn"       ) cfg.expert_ffn = metadata_int(v);
        else if (k == "n_q"              ) cfg.n_q = metadata_int(v);
        else if (k == "n_kv"             ) cfg.n_kv = metadata_int(v);
        else if (k == "head_dim"         ) cfg.head_dim = metadata_int(v);
        else if (k == "eps"              ) cfg.rms_eps = v;
        else if (k == "rope_base"        ) cfg.rope_base = v;
        else if (k == "n_layers"         ) cfg.n_layers = metadata_int(v);
        else if (k == "self_attn_every_n") san = metadata_int(v);
        else if (k == "chunk"            ) cfg.chunk = metadata_int(v);
        else if (k == "num_steps"        ) cfg.num_steps = metadata_int(v);
        else if (k == "max_action_dim"   ) cfg.max_action_dim = metadata_int(v);
        else if (k == "min_period"       ) cfg.min_period = v;
        else if (k == "max_period"       ) cfg.max_period = v;
    }
    cfg.self_attn_every_n = san;

    // SMOLVLA_NUM_STEPS overrides the checkpoint's flow-matching step count. The
    // Euler integrator is exact in the limit and the chunk moves smoothly as the
    // count drops, so this is the one knob that trades action accuracy for
    // latency directly (~50 ms/step on a Pi 5). Serving default is the checkpoint's.
    const int steps = hal::env::int_env("SMOLVLA_NUM_STEPS", 0);
    if (steps > 0) cfg.num_steps = steps;

    if (!shape_fits({cfg.n_q, cfg.head_dim}) || !shape_fits({cfg.n_kv, cfg.head_dim}) ||
        cfg.n_q % cfg.n_kv || cfg.head_dim % 2 || cfg.expert_h % 2 ||
        !shape_fits({cfg.n_layers, cfg.expert_h, cfg.q_full()}) ||
        !shape_fits({cfg.n_layers, cfg.kv_full(), cfg.kv_full()}) ||
        !shape_fits({cfg.n_layers, cfg.expert_ffn, cfg.expert_h}) ||
        !shape_fits({2, cfg.expert_h, cfg.expert_h}) ||
        !shape_fits({cfg.chunk, cfg.max_action_dim}) ||
        !shape_fits({cfg.expert_h, cfg.max_action_dim}) || cfg.num_steps < 1 || san < 0 ||
        !std::isfinite(cfg.rms_eps) || cfg.rms_eps <= 0 ||
        !std::isfinite(cfg.rope_base) || cfg.rope_base <= 0 ||
        !std::isfinite(cfg.min_period) || !std::isfinite(cfg.max_period) ||
        cfg.min_period <= 0 || cfg.max_period <= cfg.min_period) return false;
    const int EH = cfg.expert_h, EF = cfg.expert_ffn, QF = cfg.q_full(), KV = cfg.kv_full();
    const int NL = cfg.n_layers, MAD = cfg.max_action_dim;

    // total float count
    size_t total = 0, wtotal = 0;
    auto layer_w = [&](bool self) {
        size_t kvw = self ? (size_t)KV*EH : (size_t)KV*KV;
        return (size_t)QF*EH + kvw*2 + (size_t)EH*QF + (size_t)EF*EH*2 + (size_t)EH*EF;
    };
    for (int L = 0; L < NL; L++) {
        const size_t w = layer_w(cfg.self_attn_every_n > 0 && L % cfg.self_attn_every_n == 0);
        wtotal += w;
        total  += w + (size_t)EH*2;
    }
    total += (size_t)EH;                                   // out_norm
    total += (size_t)EH*MAD + EH;                          // action_in_proj
    total += (size_t)EH*(2*EH) + EH;                       // action_time_mlp_in
    total += (size_t)EH*EH + EH;                           // action_time_mlp_out
    total += (size_t)MAD*EH + MAD;                         // action_out_proj

    io::InFile bin(dir + "/aex.bin", std::ios::binary);
    if (!bin) { std::fprintf(stderr, "smolvla: cannot open %s/aex.bin\n", dir.c_str()); return false; }
    if (!file_size_is(bin, total*sizeof(float))) return false;
    blob.resize(total - wtotal);
    raw.resize(wtotal);
    size_t bo = 0, ro = 0;
    auto rd = [&](std::vector<float>& dst, size_t& off, size_t n) {
        float* p = dst.data()+off;
        off += n;
        bin.read(reinterpret_cast<char*>(p), n*sizeof(float));
        return (const float*)p;
    };
    auto take  = [&](size_t n) { return rd(raw, ro, n); };
    auto small = [&](size_t n) { return rd(blob, bo, n); };

    using Role = nn::Linear::Role;
    layers.resize(NL);
    for (int L = 0; L < NL; L++) {
        ExpertLayerW& w = layers[L];
        w.is_self_attn = cfg.self_attn_every_n > 0 && L % cfg.self_attn_every_n == 0;
        const int kk = w.is_self_attn ? EH : KV;
        w.ln_in = small(EH);
        w.q   .init(take((size_t)QF*EH), nullptr, QF, EH, Role::Gemm);
        w.k   .init(take((size_t)KV*kk), nullptr, KV, kk, Role::Gemm);
        w.v   .init(take((size_t)KV*kk), nullptr, KV, kk, Role::Gemm);
        w.o   .init(take((size_t)EH*QF), nullptr, EH, QF, Role::Gemm);
        w.ln_post = small(EH);
        w.gate.init(take((size_t)EF*EH), nullptr, EF, EH, Role::Mlp);
        w.up  .init(take((size_t)EF*EH), nullptr, EF, EH, Role::Mlp);
        w.down.init(take((size_t)EH*EF), nullptr, EH, EF, Role::Mlp);
    }
    out_norm     = small(EH);
    flow.ain_w   = small((size_t)EH*MAD);   flow.ain_b  = small(EH);
    flow.at1_w   = small((size_t)EH*2*EH);  flow.at1_b  = small(EH);
    flow.at2_w   = small((size_t)EH*EH);    flow.at2_b  = small(EH);
    flow.aout_w  = small((size_t)MAD*EH);   flow.aout_b = small(MAD);
    if (!bin || bin.peek() != EOF) {
        std::fprintf(stderr, "smolvla: %s/aex.bin size does not match aex.meta (need %zu floats)\n", dir.c_str(), total);
        return false;
    }

    f16 = ime_f16_enabled() && hal::env::ime_f16_lm() && EH%16 == 0 && EF%16 == 0 && KV%16 == 0 &&
          cfg.head_dim%16 == 0 && cfg.head_dim <= 256;
    for (ExpertLayerW& w : layers)
        for (nn::Linear* l : {&w.q, &w.k, &w.v, &w.o, &w.gate, &w.up, &w.down})
            f16 = f16 && l->tile_ok();
    ln_tiles.clear();
    if (f16) {
        at1_l.init(flow.at1_w, flow.at1_b, EH, 2*EH, Role::Gemm);
        at2_l.init(flow.at2_w, flow.at2_b, EH, EH, Role::Gemm);
        ln_tiles.resize((size_t)NL*2*EH*8);
        for (int L = 0; L < NL; L++) {
            ime_f16_bias_tiles(ln_tiles.data() + (size_t)(2*L)*EH*8, layers[L].ln_in, EH);
            ime_f16_bias_tiles(ln_tiles.data() + (size_t)(2*L + 1)*EH*8, layers[L].ln_post, EH);
        }
    }

    bool all = true;
    for (ExpertLayerW& w : layers)
        for (nn::Linear* l : {&w.q, &w.k, &w.v, &w.o, &w.gate, &w.up, &w.down})
            all &= l->drop_raw();
    if (all) {
        raw.clear();
        raw.shrink_to_fit();
    }
    return true;
}

void ActionExpert::embed_suffix(const float* x_t, float time, float* suffix) const {
    const int EH = cfg.expert_h, MAD = cfg.max_action_dim, C = cfg.chunk, half = EH/2;
    auto grow = [](std::vector<float>& v, size_t n) { if (v.size() < n) v.resize(n); };
    grow(ds.aemb, (size_t)C*EH); grow(ds.te, EH);
    grow(ds.at, (size_t)C*2*EH); grow(ds.mlp1, (size_t)C*EH);
    std::vector<float>& action_emb = ds.aemb;
    std::vector<float>& te = ds.te;

    dense_linear(action_emb.data(), x_t, flow.ain_w, flow.ain_b, C, EH, MAD);

    // sinusoidal time embedding (double math, matches create_sinusoidal_pos_embedding)
    for (int i = 0; i < half; i++) {
        double frac = (half == 1) ? 0.0 : (double)i/(double)(half-1);
        double period = cfg.min_period*std::pow((double)cfg.max_period/cfg.min_period, frac);
        double s = (2.0*M_PI/period)*(double)time;
        te[i]      = (float)std::sin(s);
        te[half+i] = (float)std::cos(s);
    }

    // action_time = concat(action_emb, time_emb) -> [C, 2*EH]
    std::vector<float>& at = ds.at;
    for (int t = 0; t < C; t++) {
        std::memcpy(at.data() + (size_t)t*2*EH, action_emb.data() + (size_t)t*EH, EH*sizeof(float));
        std::memcpy(at.data() + (size_t)t*2*EH + EH, te.data(), EH*sizeof(float));
    }

    std::vector<float>& mlp1 = ds.mlp1;
    if (f16) {
        // the tile path: the two wide layers on the packed GEMM, silu vectorized
        at1_l.forward(mlp1.data(), at.data(), C);
        if (ds.ones.size() < (size_t)C*EH) ds.ones.assign((size_t)C*EH, 1.0f);
        silu_gate(mlp1.data(), mlp1.data(), ds.ones.data(), C*EH);
        at2_l.forward(suffix, mlp1.data(), C);
        return;
    }
    dense_linear(mlp1.data(), at.data(), flow.at1_w, flow.at1_b, C, EH, 2*EH);
    for (size_t i = 0; i < (size_t)C*EH; i++) { float x = mlp1[i]; mlp1[i] = x/(1.0f + std::exp(-x)); }
    dense_linear(suffix, mlp1.data(), flow.at2_w, flow.at2_b, C, EH, EH);
}

void ActionExpert::prepare_denoise(const std::vector<VlmKV>& kv, int n_prefix) const {
    const int EH = cfg.expert_h, EF = cfg.expert_ffn, QF = cfg.q_full(), KV = cfg.kv_full();
    const int C = cfg.chunk, SK = n_prefix + C;
    auto grow = [](std::vector<float>& v, size_t n) { if (v.size() < n) v.resize(n); };

    grow(ds.h,  (size_t)C*EH); grow(ds.hn, (size_t)C*EH); grow(ds.q,   (size_t)C*QF);
    grow(ds.attn,(size_t)C*QF); grow(ds.o, (size_t)C*EH); grow(ds.hn2, (size_t)C*EH);
    grow(ds.g,  (size_t)C*EF); grow(ds.u,  (size_t)C*EF); grow(ds.gu,  (size_t)C*EF);
    grow(ds.dn, (size_t)C*EH); grow(ds.ks, (size_t)C*KV); grow(ds.vs,  (size_t)C*KV);

    ds.Kf.resize(cfg.n_layers);
    ds.Vf.resize(cfg.n_layers);
    for (int L = 0; L < cfg.n_layers; L++) {
        if (!layers[L].is_self_attn) continue;
        ds.Kf[L].resize((size_t)SK*KV);
        ds.Vf[L].resize((size_t)SK*KV);
        // the prefix half is the VLM cache, constant across the denoise loop
        std::memcpy(ds.Kf[L].data(), kv[L].k.data(), (size_t)n_prefix*KV*sizeof(float));
        std::memcpy(ds.Vf[L].data(), kv[L].v.data(), (size_t)n_prefix*KV*sizeof(float));
    }
}

void ActionExpert::denoise_step(int n_prefix, const float* x_t, float time,
                                const float* mask_full, const float* mask_prefix,
                                const int* pos_full, const int* pos_rebased, float* v_t,
                                const std::vector<std::vector<float>>& cK,
                                const std::vector<std::vector<float>>& cV) const {
    const int EH = cfg.expert_h, EF = cfg.expert_ffn, KV = cfg.kv_full();
    const int C = cfg.chunk, HD = cfg.head_dim, MAD = cfg.max_action_dim;
    const float scale = 1.0f/std::sqrt((float)HD);
    const int SK = n_prefix + C;   // self-attn key length

    ExpertProf& P = prof();

    // Grow-only members, see DenoiseScratch.
    std::vector<float>& h = ds.h;
    P.tic();
    embed_suffix(x_t, time, h.data());
    P.toc(P.embed);

    std::vector<float>&hn=ds.hn; std::vector<float>&q=ds.q; std::vector<float>&attn=ds.attn;
    std::vector<float>&o=ds.o;   std::vector<float>&hn2=ds.hn2; std::vector<float>&g=ds.g;
    std::vector<float>&u=ds.u;   std::vector<float>&gu=ds.gu;  std::vector<float>&dn=ds.dn;
    std::vector<float>&ks=ds.ks; std::vector<float>&vs=ds.vs;

    for (int L = 0; L < cfg.n_layers; L++) {
        const ExpertLayerW& w = layers[L];
        P.tic();
        rmsnorm(hn.data(), h.data(), w.ln_in, C, EH, cfg.rms_eps);
        P.toc(P.norm);
        P.tic();
        w.q.forward(q.data(), hn.data(), C);
        P.toc(P.qkv);

        if (w.is_self_attn) {
            P.tic();
            w.k.forward(ks.data(), hn.data(), C);
            w.v.forward(vs.data(), hn.data(), C);
            P.toc(P.qkv);
            P.tic();
            rope_neox(q.data(),  pos_full, C, cfg.n_q,  HD, cfg.rope_base);
            rope_neox(ks.data(), pos_full, C, cfg.n_kv, HD, cfg.rope_base);
            P.toc(P.rope);
            P.tic();
            // only the suffix tail changes between steps; the [0, n_prefix)
            // half is the VLM cache, written once by prepare_denoise()
            std::vector<float>& Kf = ds.Kf[L];
            std::vector<float>& Vf = ds.Vf[L];
            std::memcpy(Kf.data() + (size_t)n_prefix*KV, ks.data(), (size_t)C*KV*sizeof(float));
            std::memcpy(Vf.data() + (size_t)n_prefix*KV, vs.data(), (size_t)C*KV*sizeof(float));
            P.toc(P.concat);
            P.tic();
            gqa_attention_masked(attn.data(), q.data(), Kf.data(), Vf.data(),
                                 C, SK, cfg.n_q, cfg.n_kv, HD, scale, mask_full);
            P.toc(P.attn);
        } else {
            // cross-attn: K/V are the reprojected VLM cache (precomputed once, constant across
            // denoise steps). Q gets rebased RoPE; K is not re-RoPE'd.
            P.tic();
            rope_neox(q.data(), pos_rebased, C, cfg.n_q, HD, cfg.rope_base);
            P.toc(P.rope);
            P.tic();
            gqa_attention_masked(attn.data(), q.data(), cK[L].data(), cV[L].data(),
                                 C, n_prefix, cfg.n_q, cfg.n_kv, HD, scale, mask_prefix);
            P.toc(P.attn);
        }
        P.tic();
        if (w.o.add_ok()) {
            w.o.forward_add(h.data(), attn.data(), C);
            P.toc(P.proj);
        } else {
            w.o.forward(o.data(), attn.data(), C);
            P.toc(P.proj);
            P.tic();
            for (size_t i = 0; i < (size_t)C*EH; i++) h[i] += o[i];
            P.toc(P.res);
        }

        P.tic();
        rmsnorm(hn2.data(), h.data(), w.ln_post, C, EH, cfg.rms_eps);
        P.toc(P.norm);
        P.tic();
        w.gate.forward(g.data(), hn2.data(), C);
        w.up  .forward(u.data(), hn2.data(), C);
        P.toc(P.mlp);
        P.tic();
        silu_gate(gu.data(), g.data(), u.data(), C*EF);
        P.toc(P.silu);
        P.tic();
        if (w.down.add_ok()) {
            w.down.forward_add(h.data(), gu.data(), C);
            P.toc(P.mlp);
        } else {
            w.down.forward(dn.data(), gu.data(), C);
            P.toc(P.mlp);
            P.tic();
            for (size_t i = 0; i < (size_t)C*EH; i++) h[i] += dn[i];
            P.toc(P.res);
        }
    }

    if (ds.hf.size() < (size_t)C*EH) ds.hf.resize((size_t)C*EH);
    std::vector<float>& hf = ds.hf;
    P.tic();
    rmsnorm(hf.data(), h.data(), out_norm, C, EH, cfg.rms_eps);
    dense_linear(v_t, hf.data(), flow.aout_w, flow.aout_b, C, MAD, EH);
    P.toc(P.out);
}

void ActionExpert::denoise(const std::vector<VlmKV>& kv, int n_prefix, const float* noise,
                           const float* mask_full, const int* pos_full, float* out,
                           const float* prev, const float* weights, float max_guidance) const {
    const int C = cfg.chunk, MAD = cfg.max_action_dim, SK = n_prefix + C;

    // The whole loop is seq-50 ops repeated 10 x 32 times, so its cost is part
    // FLOPs and part OMP region overhead; TCPU_EXPERT_THREADS caps the team for
    // the loop only (threading, never math). 0 = inherit the global team.
    hal::ScopedTeamClamp clamp(hal::env::expert_threads());

    ExpertProf& P = prof();
    P = ExpertProf{};
    const auto wall0 = std::chrono::steady_clock::now();

    // derive cross-attn mask (prefix columns) and rebased positions
    std::vector<float> mask_prefix((size_t)C*n_prefix);
    for (int i = 0; i < C; i++)
        std::memcpy(mask_prefix.data() + (size_t)i*n_prefix, mask_full + (size_t)i*SK, n_prefix*sizeof(float));
    std::vector<int> pos_rebased(C);
    int pmin = pos_full[0];
    for (int i = 1; i < C; i++) if (pos_full[i] < pmin) pmin = pos_full[i];
    for (int i = 0; i < C; i++) pos_rebased[i] = pos_full[i] - pmin;

    // Precompute cross-attn K/V reprojections once: they depend only on the VLM cache,
    // which is constant across denoise steps (was redundantly recomputed 10x before).
    const int KV = cfg.kv_full();
    std::vector<std::vector<float>> cK(cfg.n_layers), cV(cfg.n_layers);
    for (int L = 0; L < cfg.n_layers; L++) {
        if (layers[L].is_self_attn) continue;
        cK[L].resize((size_t)n_prefix*KV);
        cV[L].resize((size_t)n_prefix*KV);
        layers[L].k.forward(cK[L].data(), kv[L].k.data(), n_prefix);
        layers[L].v.forward(cV[L].data(), kv[L].v.data(), n_prefix);
    }

    prepare_denoise(kv, n_prefix);

    std::vector<float> x((size_t)C*MAD, 0.0f);
    std::memcpy(x.data(), noise, (size_t)C*MAD*sizeof(float));
    std::vector<float> v_t((size_t)C*MAD);
    const float dt = -1.0f/(float)cfg.num_steps;

    for (int step = 0; step < cfg.num_steps; step++) {
        const double td = 1.0 + step*(-1.0/cfg.num_steps);
        const float time = (float)td;
        denoise_step(n_prefix, x.data(), time, mask_full, mask_prefix.data(),
                     pos_full, pos_rebased.data(), v_t.data(), cK, cV);
        if (prev) {
            const float tau = (float)(1.0 - td), s = (1.0f - tau)*(1.0f - tau);
            const float gw = std::min((1.0f - tau)/tau*((s + tau*tau)/s), max_guidance);
            for (int r = 0; r < C; r++)
                for (int j = 0; j < MAD; j++) {
                    const size_t i = (size_t)r*MAD + j;
                    v_t[i] -= gw*((prev[i] - (x[i] - time*v_t[i]))*weights[r]);
                }
        }
        for (size_t i = 0; i < x.size(); i++) x[i] += dt*v_t[i];
    }
    std::memcpy(out, x.data(), (size_t)C*MAD*sizeof(float));

    P.wall = std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now() - wall0).count();
    P.report();
}

// The denoise loop with every layer on fp16 tile tensors. The suffix is one
// tensor of `chunk` rows. Self-attention keys are ordered suffix first, padded to
// whole 32-row blocks, then the prefix: the K and V projections then write the
// suffix's blocks in place each step and the prefix blocks, copied once, never
// move. Key order does not matter to attention; the mask is permuted to match.
// The embedding in front and the output norm and projection behind are tiny and
// stay in fp32, as does the Euler integration.
bool ActionExpert::denoise_f16(const std::vector<VlmKV>& kv, int n_prefix, const float* noise,
                               const float* mask_full, const int* pos_full, float* out,
                               const float* prev, const float* weights, float max_guidance) const {
    const int EH = cfg.expert_h, EF = cfg.expert_ffn, QF = cfg.q_full(), KV = cfg.kv_full();
    const int C = cfg.chunk, HD = cfg.head_dim, MAD = cfg.max_action_dim, NL = cfg.n_layers;
    const int SK = n_prefix + C, CP = (C + 31)/32*32, SKS = CP + n_prefix;
    const float scale = 1.0f/std::sqrt((float)HD);
    const float BLOCK = std::numeric_limits<float>::lowest();

    hal::ScopedTeamClamp clamp(hal::env::expert_threads());
    ExpertProf& P = prof();
    P = ExpertProf{};
    const auto wall0 = std::chrono::steady_clock::now();

    // masks: cross-attention sees the prefix; self-attention sees [suffix | pad | prefix]
    std::vector<float> m((size_t)C*SKS), mt_self(ime_f16_mask_size(C, SKS)), mt_cross(ime_f16_mask_size(C, n_prefix));
    for (int i = 0; i < C; i++) {
        float* r = m.data() + (size_t)i*SKS;
        const float* src = mask_full + (size_t)i*SK;
        for (int j = 0; j < C; j++) r[j] = src[n_prefix + j];
        for (int j = C; j < CP; j++) r[j] = BLOCK;
        for (int j = 0; j < n_prefix; j++) r[CP + j] = src[j];
    }
    ime_f16_mask_tiles(mt_self.data(), m.data(), C, SKS);
    for (int i = 0; i < C; i++)
        std::memcpy(m.data() + (size_t)i*n_prefix, mask_full + (size_t)i*SK, n_prefix*sizeof(float));
    ime_f16_mask_tiles(mt_cross.data(), m.data(), C, n_prefix);

    std::vector<int> pos_rebased(C);
    int pmin = pos_full[0];
    for (int i = 1; i < C; i++) if (pos_full[i] < pmin) pmin = pos_full[i];
    for (int i = 0; i < C; i++) pos_rebased[i] = pos_full[i] - pmin;
    std::vector<float> ct_full, st_full, ct_reb, st_reb;
    rope_neox_f16_tables(ct_full, st_full, pos_full, C, HD, cfg.rope_base);
    rope_neox_f16_tables(ct_reb, st_reb, pos_rebased.data(), C, HD, cfg.rope_base);

    // per-layer keys and values: self layers [suffix blocks | prefix blocks], cross
    // layers the cache reprojected through the layer's k and v
    const size_t npk = ime_f16_size(n_prefix, KV), nsk = ime_f16_size(CP, KV);
    std::vector<avec<uint16_t>> Kt(NL), Vt(NL);
    for (int L = 0; L < NL; L++) {
        if (layers[L].is_self_attn) {
            Kt[L].assign(nsk + npk, 0);
            Vt[L].assign(nsk + npk, 0);
            std::memcpy(Kt[L].data() + nsk, kv[L].k16.data(), npk*sizeof(uint16_t));
            std::memcpy(Vt[L].data() + nsk, kv[L].v16.data(), npk*sizeof(uint16_t));
        } else {
            Kt[L].resize(npk);
            Vt[L].resize(npk);
            nn::Linear::forward_tiles({{&layers[L].k, Kt[L].data()}}, kv[L].k16.data(), n_prefix);
            nn::Linear::forward_tiles({{&layers[L].v, Vt[L].data()}}, kv[L].v16.data(), n_prefix);
        }
    }

    // The packed K/V heads of every layer, kept over the solver steps: after the
    // first step only a self layer's suffix keys (its first CP rows) are repacked.
    std::vector<avec<uint16_t>> Pk(NL);
    for (int L = 0; L < NL; L++)
        Pk[L].resize(ime_f16_kv_size(layers[L].is_self_attn ? SKS : n_prefix, cfg.n_kv, HD));

    const size_t nh = ime_f16_size(C, EH), nq = ime_f16_size(C, QF), nf = ime_f16_size(C, EF);
    avec<uint16_t> h(nh), hn(nh), o(nh), q(nq), attn(nq), g(nf), u(nf);
    std::vector<float> hf((size_t)C*EH), hfn(hf.size());
    std::vector<float> x(noise, noise + (size_t)C*MAD), v_t((size_t)C*MAD);
    const float dt = -1.0f/(float)cfg.num_steps;
    bool ok = true;

    for (int step = 0; step < cfg.num_steps && ok; step++) {
        const double td = 1.0 + step*(-1.0/cfg.num_steps);
        const float time = (float)td;
        P.tic();
        embed_suffix(x.data(), time, hf.data());
        ime_f16_pack(h.data(), hf.data(), C, EH);
        P.toc(P.embed);

        for (int L = 0; L < NL && ok; L++) {
            const ExpertLayerW& w = layers[L];
            const float* lt = ln_tiles.data() + (size_t)(2*L)*EH*8;
            P.tic();
            ime_f16_rmsnorm(hn.data(), h.data(), lt, C, EH, cfg.rms_eps);
            P.toc(P.norm);
            if (w.is_self_attn) {
                P.tic();
                nn::Linear::forward_tiles({{&w.q, q.data()}, {&w.k, Kt[L].data()}, {&w.v, Vt[L].data()}}, hn.data(), C);
                P.toc(P.qkv);
                P.tic();
                ime_f16_rope(q.data(), ct_full.data(), st_full.data(), C, cfg.n_q, HD);
                ime_f16_rope(Kt[L].data(), ct_full.data(), st_full.data(), C, cfg.n_kv, HD);
                P.toc(P.rope);
                P.tic();
                ok = ime_f16_attention_kv(attn.data(), q.data(), Kt[L].data(), Vt[L].data(), Pk[L].data(),
                                          step == 0 ? SKS : CP, C, SKS, cfg.n_q, cfg.n_kv, HD, scale, mt_self.data());
                P.toc(P.attn);
            } else {
                P.tic();
                nn::Linear::forward_tiles({{&w.q, q.data()}}, hn.data(), C);
                P.toc(P.qkv);
                P.tic();
                ime_f16_rope(q.data(), ct_reb.data(), st_reb.data(), C, cfg.n_q, HD);
                P.toc(P.rope);
                P.tic();
                ok = ime_f16_attention_kv(attn.data(), q.data(), Kt[L].data(), Vt[L].data(), Pk[L].data(),
                                          step == 0 ? n_prefix : 0, C, n_prefix, cfg.n_q, cfg.n_kv, HD, scale,
                                          mt_cross.data());
                P.toc(P.attn);
            }
            P.tic();
            nn::Linear::forward_tiles({{&w.o, o.data()}}, attn.data(), C);
            P.toc(P.proj);
            P.tic();
            ime_f16_add(h.data(), o.data(), C, EH);
            P.toc(P.res);

            P.tic();
            ime_f16_rmsnorm(hn.data(), h.data(), lt + (size_t)EH*8, C, EH, cfg.rms_eps);
            P.toc(P.norm);
            P.tic();
            nn::Linear::forward_tiles({{&w.gate, g.data()}, {&w.up, u.data()}}, hn.data(), C);
            P.toc(P.mlp);
            P.tic();
            ime_f16_silu_gate(g.data(), u.data(), C, EF);
            P.toc(P.silu);
            P.tic();
            nn::Linear::forward_tiles({{&w.down, o.data()}}, g.data(), C);
            P.toc(P.mlp);
            P.tic();
            ime_f16_add(h.data(), o.data(), C, EH);
            P.toc(P.res);
        }
        if (!ok) break;

        P.tic();
        ok = ime_f16_unpack(hf.data(), h.data(), C, EH);
        rmsnorm(hfn.data(), hf.data(), out_norm, C, EH, cfg.rms_eps);
        dense_linear(v_t.data(), hfn.data(), flow.aout_w, flow.aout_b, C, MAD, EH);
        P.toc(P.out);
        if (prev) {
            const float tau = (float)(1.0 - td), s = (1.0f - tau)*(1.0f - tau);
            const float gw = std::min((1.0f - tau)/tau*((s + tau*tau)/s), max_guidance);
            for (int r = 0; r < C; r++)
                for (int j = 0; j < MAD; j++) {
                    const size_t i = (size_t)r*MAD + j;
                    v_t[i] -= gw*((prev[i] - (x[i] - time*v_t[i]))*weights[r]);
                }
        }
        for (size_t i = 0; i < x.size(); i++) x[i] += dt*v_t[i];
    }
    for (float value : x) ok = ok && std::isfinite(value);
    if (ok) std::memcpy(out, x.data(), (size_t)C*MAD*sizeof(float));

    P.wall = std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now() - wall0).count();
    P.report();
    return ok;
}

} // namespace tcpu
