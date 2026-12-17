/*
 * Copyright 2026 Khanh D. Nguyen, Hoang M. Truong, An T. Le.
 * Licensed under the Apache License, Version 2.0.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "action_head.h"
#include "models/arena.h"
#include "ops/lm_ops.h"
#include "hal/common/env.h"
#include "io/files.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fstream>
using std::size_t;

namespace tcpu {

bool TurboActionHead::load(const std::string& dir) {
    io::InFile meta(dir + "/head.meta");
    if (!meta) { std::fprintf(stderr, "turbovla: cannot open %s/head.meta\n", dir.c_str()); return false; }
    std::string key; double val;
    while (meta >> key) {
        if (!(meta >> val) || !std::isfinite(val)) return false;
        if      (key == "hidden"      ) cfg.hidden       = metadata_int(val);
        else if (key == "n_layers"    ) cfg.n_layers     = metadata_int(val);
        else if (key == "n_heads"     ) cfg.n_heads      = metadata_int(val);
        else if (key == "ff"          ) cfg.ff           = metadata_int(val);
        else if (key == "chunk"       ) cfg.chunk        = metadata_int(val);
        else if (key == "action_dim"  ) cfg.action_dim   = metadata_int(val);
        else if (key == "state_dim"   ) cfg.state_dim    = metadata_int(val);
        else if (key == "state_tokens") cfg.state_tokens = metadata_int(val);
        else if (key == "state_hidden") cfg.state_hidden = metadata_int(val);
        else if (key == "mlp_hidden"  ) cfg.mlp_hidden   = metadata_int(val);
        else if (key == "mlp_layers"  ) cfg.mlp_layers   = metadata_int(val);
        else if (key == "ln_eps"      ) cfg.ln_eps       = val;
    }

    if (!shape_fits({cfg.n_layers, cfg.hidden, cfg.hidden}) ||
        !shape_fits({cfg.n_layers, cfg.hidden, cfg.ff}) ||
        !shape_fits({cfg.state_tokens, cfg.hidden, cfg.state_hidden}) ||
        !shape_fits({cfg.state_dim, cfg.state_hidden}) ||
        !shape_fits({cfg.mlp_layers, cfg.mlp_hidden, cfg.mlp_hidden}) ||
        !shape_fits({cfg.chunk, cfg.hidden}) || !shape_fits({cfg.chunk, cfg.action_dim}) ||
        !std::isfinite(cfg.ln_eps) || cfg.ln_eps <= 0) return false;

    const bool bad = cfg.hidden < 1 || cfg.n_layers < 1 || cfg.n_heads < 1 || cfg.ff < 1 ||
                     cfg.chunk < 1 || cfg.action_dim < 1 || cfg.state_dim < 1 ||
                     cfg.state_tokens < 1 || cfg.state_hidden < 1 || cfg.mlp_hidden < 1 ||
                     cfg.mlp_layers < 2 || cfg.hidden % cfg.n_heads != 0;
    if (bad) {
        std::fprintf(stderr, "turbovla: %s/head.meta shapes do not close (hidden %d layers %d "
                     "heads %d ff %d chunk %d action %d state %d tokens %d shidden %d "
                     "mlp %d/%d)\n", dir.c_str(), cfg.hidden, cfg.n_layers, cfg.n_heads,
                     cfg.ff, cfg.chunk, cfg.action_dim, cfg.state_dim, cfg.state_tokens,
                     cfg.state_hidden, cfg.mlp_hidden, cfg.mlp_layers);
        return false;
    }

    if (!read_arena(dir + "/head.bin", data)) {
        std::fprintf(stderr, "turbovla: cannot read %s/head.bin\n", dir.c_str());
        return false;
    }
    const size_t D = (size_t)cfg.hidden, S = (size_t)cfg.state_dim;
    const size_t SH = (size_t)cfg.state_hidden, ST = (size_t)cfg.state_tokens;
    const size_t F = (size_t)cfg.ff, MH = (size_t)cfg.mlp_hidden, A = (size_t)cfg.action_dim;
    size_t mlp_floats = (MH*D + MH);                            // first layer
    for (int i = 1; i < cfg.mlp_layers-1; i++) mlp_floats += MH*MH + MH;
    mlp_floats += A*MH + A;                                     // last layer
    const size_t want = 2*S + (SH*S + SH) + (ST*D*SH + ST*D) + ST*D + 2*D   // state projection
                      + (size_t)cfg.chunk*D                                  // action queries
                      + (size_t)cfg.n_layers*(4*(D*D + D) + 2*D              // self-attn + norm1
                                              + 4*(D*D + D) + 2*D            // cross-attn + norm2
                                              + (F*D + F) + (D*F + D) + 2*D) // ff + norm3
                      + mlp_floats;
    if (data.size() != want) {
        std::fprintf(stderr, "turbovla: %s/head.bin has %zu floats, expected %zu\n",
                     dir.c_str(), data.size(), want);
        return false;
    }

    ArenaCursor<float> take{data};
    using Role = nn::Linear::Role;

    state_ln_w = take(S); state_ln_b = take(S);
    const float* s1w = take(SH*S); const float* s1b = take(SH);
    const float* s2w = take(ST*D*SH); const float* s2b = take(ST*D);
    state_pos = take(ST*D);
    state_norm_w = take(D); state_norm_b = take(D);
    sp1.init(s1w, s1b, cfg.state_hidden, cfg.state_dim, Role::Generic);
    sp2.init(s2w, s2b, cfg.state_tokens*cfg.hidden, cfg.state_hidden, Role::Generic);

    queries = take((size_t)cfg.chunk*D);
    layers.resize((size_t)cfg.n_layers);
    for (int L = 0; L < cfg.n_layers; L++) {
        TurboDecoderLayer& l = layers[(size_t)L];
        auto mha = [&](nn::Linear& wq, nn::Linear& wk, nn::Linear& wv, nn::Linear& wo) {
            const float* qw = take(D*D); const float* qb = take(D);
            const float* kw = take(D*D); const float* kb = take(D);
            const float* vw = take(D*D); const float* vb = take(D);
            const float* ow = take(D*D); const float* ob = take(D);
            wq.init(qw, qb, cfg.hidden, cfg.hidden, Role::Gemm);
            wk.init(kw, kb, cfg.hidden, cfg.hidden, Role::Gemm);
            wv.init(vw, vb, cfg.hidden, cfg.hidden, Role::Gemm);
            wo.init(ow, ob, cfg.hidden, cfg.hidden, Role::Gemm);
        };
        mha(l.self.wq, l.self.wk, l.self.wv, l.self.wo);
        l.self.set_shape(cfg.n_heads, cfg.head_dim());
        l.n1_w = take(D); l.n1_b = take(D);
        mha(l.cross.wq, l.cross.wk, l.cross.wv, l.cross.wo);
        l.cross.set_shape(cfg.n_heads, cfg.head_dim());
        l.n2_w = take(D); l.n2_b = take(D);
        const float* f1w = take(F*D); const float* f1b = take(F);
        const float* f2w = take(D*F); const float* f2b = take(D);
        l.ff1.init(f1w, f1b, cfg.ff, cfg.hidden, Role::Mlp);
        l.ff2.init(f2w, f2b, cfg.hidden, cfg.ff, Role::Mlp);
        l.n3_w = take(D); l.n3_b = take(D);
    }

    mlp.resize((size_t)cfg.mlp_layers);
    for (int i = 0; i < cfg.mlp_layers; i++) {
        const int in  = i == 0 ? cfg.hidden : cfg.mlp_hidden;
        const int out = i == cfg.mlp_layers-1 ? cfg.action_dim : cfg.mlp_hidden;
        const float* w = take((size_t)out*in);
        const float* b = take((size_t)out);
        mlp[(size_t)i].init(w, b, out, in, Role::Generic);
        if (i < cfg.mlp_layers-1 && ime_f16_enabled()) {
            mlp_t.emplace_back();
            mlp_t.back().init(w, b, out, in, Role::Gemm);
        }
    }
    prepare_f16();
    return true;
}

void TurboActionHead::prepare_f16() {
    const int D = cfg.hidden, HD = cfg.head_dim();
    f16 = ime_f16_enabled() && hal::env::ime_f16_fusion() && D%16 == 0 && cfg.ff%16 == 0 && HD%16 == 0 && HD <= 256 &&
          cfg.mlp_layers >= 2 && cfg.mlp_hidden%16 == 0;
    if (!f16) return;
    const size_t n = (size_t)D*8;
    ln_tiles.resize(layers.size()*6*n);
    for (size_t L = 0; L < layers.size(); L++) {
        const TurboDecoderLayer& l = layers[L];
        for (const nn::MhaQKV* m : {(const nn::MhaQKV*)&l.self, &l.cross})
            f16 = f16 && m->wq.tile_ok() && m->wk.tile_ok() && m->wv.tile_ok() && m->wo.tile_ok();
        f16 = f16 && l.ff1.tile_ok() && l.ff2.tile_ok();
        const float* src[6] = {l.n1_w, l.n1_b, l.n2_w, l.n2_b, l.n3_w, l.n3_b};
        for (size_t i = 0; i < 6; i++) ime_f16_bias_tiles(ln_tiles.data() + (L*6 + i)*n, src[i], D);
    }
    for (const nn::Linear& l : mlp_t) f16 = f16 && l.tile_ok();
}

bool TurboActionHead::decode_f16(const float* memory, int n_mem, float* actions_norm) const {
    const int D = cfg.hidden, C = cfg.chunk, F = cfg.ff, H = cfg.n_heads, HD = cfg.head_dim(), M = cfg.mlp_hidden;
    const float scale = 1.0f/std::sqrt((float)HD);
    const auto fit = [](avec<uint16_t>& t, size_t n) { if (t.size() < n) t.resize(n); return t.data(); };
    const size_t cd = ime_f16_size(C, D), md = ime_f16_size(n_mem, D);
    uint16_t *xt = fit(x16, cd), *ht = fit(h16, cd), *mem = fit(m16, md), *at = fit(a16, cd);
    uint16_t *q = fit(q16, cd), *k = fit(k16, md), *v = fit(v16, md);
    uint16_t *f = fit(ff16, ime_f16_size(C, std::max(F, 2*M)));
    if (mt_self.size() != ime_f16_mask_size(C, C) || mt_cross.size() != ime_f16_mask_size(C, n_mem)) {
        mt_self.resize(ime_f16_mask_size(C, C));
        mt_cross.resize(ime_f16_mask_size(C, n_mem));
        ime_f16_mask_tiles(mt_self.data(), nullptr, C, C);
        ime_f16_mask_tiles(mt_cross.data(), nullptr, C, n_mem);
    }
    ime_f16_pack(xt, queries, C, D);
    ime_f16_pack(mem, memory, n_mem, D);

    using L_ = nn::Linear;
    const size_t n = (size_t)D*8;
    for (size_t L = 0; L < layers.size(); L++) {
        const TurboDecoderLayer& l = layers[L];
        const float* t = ln_tiles.data() + L*6*n;
        ime_f16_layernorm(ht, xt, t, t + n, C, D, cfg.ln_eps);
        L_::forward_tiles({{&l.self.wq, q}, {&l.self.wk, k}, {&l.self.wv, v}}, ht, C);
        if (!ime_f16_attention_gqa(at, q, k, v, C, C, H, H, HD, scale, mt_self.data())) return false;
        L_::forward_tiles({{&l.self.wo, ht}}, at, C);
        ime_f16_add(xt, ht, C, D);

        ime_f16_layernorm(ht, xt, t + 2*n, t + 3*n, C, D, cfg.ln_eps);
        L_::forward_tiles({{&l.cross.wq, q}}, ht, C);
        L_::forward_tiles({{&l.cross.wk, k}, {&l.cross.wv, v}}, mem, n_mem);
        if (!ime_f16_attention_gqa(at, q, k, v, C, n_mem, H, H, HD, scale, mt_cross.data())) return false;
        L_::forward_tiles({{&l.cross.wo, ht}}, at, C);
        ime_f16_add(xt, ht, C, D);

        ime_f16_layernorm(ht, xt, t + 4*n, t + 5*n, C, D, cfg.ln_eps);
        L_::forward_tiles({{&l.ff1, f}}, ht, C);
        ime_f16_relu(f, C, F);
        L_::forward_tiles({{&l.ff2, ht}}, f, C);
        ime_f16_add(xt, ht, C, D);
    }
    // The action MLP: hidden layers on tiles, the 7-wide output layer in fp32.
    const size_t nm = ime_f16_size(C, M);
    const uint16_t* in = xt;
    for (size_t i = 0; i < mlp_t.size(); i++) {
        uint16_t* out = f + (i%2)*nm;
        L_::forward_tiles({{&mlp_t[i], out}}, in, C);
        ime_f16_relu(out, C, M);
        in = out;
    }
    if (ff.size() < (size_t)C*M) ff.resize((size_t)C*M);
    if (!ime_f16_unpack(ff.data(), in, C, M)) return false;
    mlp.back().forward(actions_norm, ff.data(), C);
    for (int i = 0; i < C*cfg.action_dim; i++) actions_norm[i] = std::tanh(actions_norm[i]);
    return true;
}

void TurboActionHead::state_tokens(const float* state_norm, float* tokens) const {
    const int D = cfg.hidden, ST = cfg.state_tokens;
    std::vector<float> s((size_t)cfg.state_dim), mid((size_t)cfg.state_hidden);
    layernorm(s.data(), state_norm, state_ln_w, state_ln_b, 1, cfg.state_dim, cfg.ln_eps);
    sp1.forward(mid.data(), s.data(), 1);
    gelu_erf(mid.data(), cfg.state_hidden);
    sp2.forward(tokens, mid.data(), 1);
    for (size_t i = 0; i < (size_t)ST*D; i++) tokens[i] += state_pos[i];
    layernorm(tokens, tokens, state_norm_w, state_norm_b, ST, D, cfg.ln_eps);
}

void TurboActionHead::decode(const float* memory, int n_mem, float* actions_norm) const {
    if (f16 && decode_f16(memory, n_mem, actions_norm)) return;
    const int D = cfg.hidden, C = cfg.chunk, F = cfg.ff;
    const size_t CD = (size_t)C*D;
    if (x.size()   < CD) x.resize(CD);
    if (h.size()   < CD) h.resize(CD);
    if (res.size() < CD) res.resize(CD);
    if (ff.size()  < (size_t)C*F) ff.resize((size_t)C*F);

    std::memcpy(x.data(), queries, CD*sizeof(float));
    for (int L = 0; L < cfg.n_layers; L++) {
        const TurboDecoderLayer& l = layers[(size_t)L];

        layernorm(h.data(), x.data(), l.n1_w, l.n1_b, C, D, cfg.ln_eps);
        l.self.forward(res.data(), h.data(), C, nullptr, -1, sc, nullptr);
        for (size_t i = 0; i < CD; i++) x[i] += res[i];

        layernorm(h.data(), x.data(), l.n2_w, l.n2_b, C, D, cfg.ln_eps);
        l.cross.forward(res.data(), h.data(), memory, memory, C, n_mem, sc);
        for (size_t i = 0; i < CD; i++) x[i] += res[i];

        layernorm(h.data(), x.data(), l.n3_w, l.n3_b, C, D, cfg.ln_eps);
        l.ff1.forward(ff.data(), h.data(), C);
        relu(ff.data(), C*F);
        l.ff2.forward(res.data(), ff.data(), C);
        for (size_t i = 0; i < CD; i++) x[i] += res[i];
    }
    // nn.TransformerDecoder(norm=None): no final LayerNorm.

    // Ping-pong buffers: nn::Linear::forward must not read and write the same
    // memory, and the hidden layers of this MLP are all mlp_hidden wide.
    std::vector<float> buf0((size_t)C*cfg.mlp_hidden), buf1((size_t)C*cfg.mlp_hidden);
    const float* in = x.data();
    for (int i = 0; i < cfg.mlp_layers; i++) {
        const bool last = i == cfg.mlp_layers-1;
        float* out = last ? actions_norm : (i % 2 == 0 ? buf0.data() : buf1.data());
        mlp[(size_t)i].forward(out, in, C);
        if (!last) {
            relu(out, C*cfg.mlp_hidden);
            in = out;
        }
    }
    for (int i = 0; i < C*cfg.action_dim; i++) actions_norm[i] = std::tanh(actions_norm[i]);
}

} // namespace tcpu
