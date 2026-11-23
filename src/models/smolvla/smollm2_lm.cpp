/*
 * Copyright 2026 Khanh D. Nguyen, Hoang M. Truong, An T. Le.
 * Licensed under the Apache License, Version 2.0.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "smollm2_lm.h"
#include "models/arena.h"
#include "ops/lm_ops.h"
#include "hal/common/env.h"
#include "io/files.h"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>

namespace tcpu {

bool SmollmVlm::load(const std::string& dir) {
    io::InFile meta(dir + "/vlm.meta");
    if (!meta) { std::fprintf(stderr, "smolvla: cannot open %s/vlm.meta\n", dir.c_str()); return false; }
    std::string key; double val;
    while (meta >> key) {
        if (!(meta >> val) || !std::isfinite(val)) return false;
        if      (key == "hidden"   ) cfg.hidden = metadata_int(val);
        else if (key == "n_q"      ) cfg.n_q = metadata_int(val);
        else if (key == "n_kv"     ) cfg.n_kv = metadata_int(val);
        else if (key == "head_dim" ) cfg.head_dim = metadata_int(val);
        else if (key == "ffn"      ) cfg.ffn = metadata_int(val);
        else if (key == "eps"      ) cfg.rms_eps = val;
        else if (key == "rope_base") cfg.rope_base = val;
        else if (key == "n_layers" ) cfg.n_layers = metadata_int(val);
    }

    if (!shape_fits({cfg.n_q, cfg.head_dim}) || !shape_fits({cfg.n_kv, cfg.head_dim}) ||
        cfg.n_q % cfg.n_kv || cfg.head_dim % 2 || cfg.q_full() != cfg.hidden ||
        !shape_fits({cfg.n_layers, cfg.hidden, cfg.hidden}) ||
        !shape_fits({cfg.n_layers, cfg.ffn, cfg.hidden}) ||
        !std::isfinite(cfg.rms_eps) || cfg.rms_eps <= 0 ||
        !std::isfinite(cfg.rope_base) || cfg.rope_base <= 0) return false;
    const int H = cfg.hidden, QF = cfg.q_full(), KV = cfg.kv_full(), F = cfg.ffn, NL = cfg.n_layers;
    const size_t fcount = (size_t)2*H*NL + (size_t)H;   // per-layer ln_in+ln_post, then out_norm
    const size_t per_layer_w = (size_t)QF*H + (size_t)KV*H*2 + (size_t)H*QF
                             + (size_t)F*H*2 + (size_t)H*F;
    const size_t wcount = per_layer_w*NL;

    io::InFile bin(dir + "/vlm.bin", std::ios::binary);
    if (!bin) { std::fprintf(stderr, "smolvla: cannot open %s/vlm.bin\n", dir.c_str()); return false; }
    if (!file_size_is(bin, fcount*sizeof(float) + wcount*sizeof(uint16_t))) return false;
    fnorms.resize(fcount);
    bin.read(reinterpret_cast<char*>(fnorms.data()), fcount*sizeof(float));
    wbf.resize(wcount);
    bin.read(reinterpret_cast<char*>(wbf.data()), wcount*sizeof(uint16_t));
    if (!bin || bin.peek() != EOF) {
        std::fprintf(stderr, "smolvla: %s/vlm.bin size does not match vlm.meta\n", dir.c_str());
        return false;
    }

    layers.resize(NL);
    ArenaCursor<float> tf{fnorms};
    ArenaCursor<uint16_t> tw{wbf};
    for (int L = 0; L < NL; L++) {
        layers[L].ln_in   = tf(H);
        layers[L].ln_post = tf(H);
    }

    using Role = nn::Linear::Role;
    for (int L = 0; L < NL; L++) {
        VlmLayerW& w = layers[L];
        w.q   .init_bf16(tw((size_t)QF*H), nullptr, QF, H, Role::Gemm);
        w.k   .init_bf16(tw((size_t)KV*H), nullptr, KV, H, Role::Gemm);
        w.v   .init_bf16(tw((size_t)KV*H), nullptr, KV, H, Role::Gemm);
        w.o   .init_bf16(tw((size_t)H*QF), nullptr, H, QF, Role::Gemm);
        w.gate.init_bf16(tw((size_t)F*H),  nullptr, F, H,  Role::Mlp);
        w.up  .init_bf16(tw((size_t)F*H),  nullptr, F, H,  Role::Mlp);
        w.down.init_bf16(tw((size_t)H*F),  nullptr, H, F,  Role::Mlp);
    }

    if (!nn::Linear::bf16_keeps_raw()) {
        wbf.clear();
        wbf.shrink_to_fit();
    }

    f16 = ime_f16_enabled() && hal::env::ime_f16_lm() && H%16 == 0 && F%16 == 0 && KV%16 == 0 &&
          cfg.head_dim%16 == 0 && cfg.head_dim <= 256;
    for (const VlmLayerW& w : layers)
        f16 = f16 && w.q.f16_ok() && w.k.f16_ok() && w.v.f16_ok() && w.o.f16_ok() &&
              w.gate.f16_ok() && w.up.f16_ok() && w.down.f16_ok();
    ln_tiles.clear();
    if (f16) {
        ln_tiles.resize((size_t)NL*2*H*8);
        for (int L = 0; L < NL; L++) {
            ime_f16_bias_tiles(ln_tiles.data() + (size_t)(2*L)*H*8, layers[L].ln_in, H);
            ime_f16_bias_tiles(ln_tiles.data() + (size_t)(2*L + 1)*H*8, layers[L].ln_post, H);
        }
    }
    return true;
}

void rope_neox_f16_tables(std::vector<float>& ct, std::vector<float>& st, const int* pos, int rows,
                          int head_dim, float base) {
    const int half = head_dim/2;
    const double theta_scale = std::pow((double)base, -2.0/head_dim);
    std::vector<float> c((size_t)rows*head_dim), s(c.size());
    for (int t = 0; t < rows; t++) {
        double theta = (double)pos[t];
        for (int i = 0; i < half; i++) {
            const float cv = (float)std::cos(theta), sv = (float)std::sin(theta);
            c[(size_t)t*head_dim + i] = c[(size_t)t*head_dim + half + i] = cv;
            s[(size_t)t*head_dim + i] = s[(size_t)t*head_dim + half + i] = sv;
            theta *= theta_scale;
        }
    }
    ct.resize(ime_f16_rope_size(rows, head_dim));
    st.resize(ct.size());
    ime_f16_rope_tables(ct.data(), st.data(), c.data(), s.data(), rows, 0, head_dim);
}

bool SmollmVlm::prefix_forward_f16(const float* embs, const float* mask, const int* pos, int seq,
                                   std::vector<VlmKV>& kv_out) const {
    const int H = cfg.hidden, QF = cfg.q_full(), KV = cfg.kv_full(), F = cfg.ffn, HD = cfg.head_dim;
    const float scale = 1.0f/std::sqrt((float)HD);
    const size_t nh = ime_f16_size(seq, H), nq = ime_f16_size(seq, QF), nk = ime_f16_size(seq, KV),
                 nf = ime_f16_size(seq, F);
    avec<uint16_t> h(nh), xn(nh), q(nq), attn(nq), o(nh), g(nf), u(nf);
    ime_f16_pack(h.data(), embs, seq, H);
    std::vector<float> ct, st, mt(ime_f16_mask_size(seq, seq));
    rope_neox_f16_tables(ct, st, pos, seq, HD, cfg.rope_base);
    ime_f16_mask_tiles(mt.data(), mask, seq, seq);

    kv_out.resize(cfg.n_layers);
    for (int L = 0; L < cfg.n_layers; L++) {
        const VlmLayerW& w = layers[L];
        VlmKV& kv = kv_out[L];
        kv.k16.resize(nk);
        kv.v16.resize(nk);
        const float* lt = ln_tiles.data() + (size_t)(2*L)*H*8;
        const bool last = L + 1 == cfg.n_layers;

        ime_f16_rmsnorm(xn.data(), h.data(), lt, seq, H, cfg.rms_eps);
        const ImeF16Job kvq[3] = {w.k.f16_job(kv.k16.data()), w.v.f16_job(kv.v16.data()), w.q.f16_job(q.data())};
        ime_f16_linear(kvq, last ? 2 : 3, xn.data(), seq, H);
        ime_f16_rope(kv.k16.data(), ct.data(), st.data(), seq, cfg.n_kv, HD);
        if (last) break;
        ime_f16_rope(q.data(), ct.data(), st.data(), seq, cfg.n_q, HD);
        if (!ime_f16_attention_gqa(attn.data(), q.data(), kv.k16.data(), kv.v16.data(), seq, seq,
                                   cfg.n_q, cfg.n_kv, HD, scale, mt.data())) return false;
        const ImeF16Job jo = w.o.f16_job(o.data());
        ime_f16_linear(&jo, 1, attn.data(), seq, QF);
        ime_f16_add(h.data(), o.data(), seq, H);

        ime_f16_rmsnorm(xn.data(), h.data(), lt + (size_t)H*8, seq, H, cfg.rms_eps);
        const ImeF16Job gu[2] = {w.gate.f16_job(g.data()), w.up.f16_job(u.data())};
        ime_f16_linear(gu, 2, xn.data(), seq, H);
        ime_f16_silu_gate(g.data(), u.data(), seq, F);
        const ImeF16Job jd = w.down.f16_job(o.data());
        ime_f16_linear(&jd, 1, g.data(), seq, F);
        ime_f16_add(h.data(), o.data(), seq, H);
    }
    return true;
}

void SmollmVlm::prefix_forward(const float* embs, const float* mask, const int* pos, int seq,
                               std::vector<VlmKV>& kv_out) const {
    const int H = cfg.hidden, QF = cfg.q_full(), KV = cfg.kv_full(), F = cfg.ffn;
    const float scale = 1.0f/std::sqrt((float)cfg.head_dim);

    std::vector<float> h(embs, embs + (size_t)seq*H);
    std::vector<float> xn((size_t)seq*H), q((size_t)seq*QF), attn((size_t)seq*QF);
    std::vector<float> o((size_t)seq*H), h2((size_t)seq*H);
    std::vector<float> g((size_t)seq*F), u((size_t)seq*F), gu((size_t)seq*F), dn((size_t)seq*H);

    kv_out.resize(cfg.n_layers);

    for (int L = 0; L < cfg.n_layers; L++) {
        const VlmLayerW& w = layers[L];
        VlmKV& kv = kv_out[L];
        kv.k.resize((size_t)seq*KV);
        kv.v.resize((size_t)seq*KV);

        // attention
        rmsnorm(xn.data(), h.data(), w.ln_in, seq, H, cfg.rms_eps);
        w.k.forward(kv.k.data(), xn.data(), seq);
        w.v.forward(kv.v.data(), xn.data(), seq);
        rope_neox(kv.k.data(), pos, seq, cfg.n_kv, cfg.head_dim, cfg.rope_base);
        if (L + 1 == cfg.n_layers) break;
        w.q.forward(q.data(), xn.data(), seq);
        rope_neox(q.data(), pos, seq, cfg.n_q, cfg.head_dim, cfg.rope_base);
        gqa_attention_masked(attn.data(), q.data(), kv.k.data(), kv.v.data(),
                             seq, seq, cfg.n_q, cfg.n_kv, cfg.head_dim, scale, mask);
        if (w.o.add_ok()) {
            w.o.forward_add(h.data(), attn.data(), seq);
        } else {
            w.o.forward(o.data(), attn.data(), seq);
            for (size_t i = 0; i < (size_t)seq*H; i++) h[i] += o[i];
        }

        // SwiGLU MLP
        rmsnorm(h2.data(), h.data(), w.ln_post, seq, H, cfg.rms_eps);
        w.gate.forward(g.data(), h2.data(), seq);
        w.up  .forward(u.data(), h2.data(), seq);
        silu_gate(gu.data(), g.data(), u.data(), seq*F);
        if (w.down.add_ok()) {
            w.down.forward_add(h.data(), gu.data(), seq);
        } else {
            w.down.forward(dn.data(), gu.data(), seq);
            for (size_t i = 0; i < (size_t)seq*H; i++) h[i] += dn[i];
        }
    }
}

} // namespace tcpu
