/*
 * Copyright 2026 Khanh D. Nguyen, Hoang M. Truong, An T. Le.
 * Licensed under the Apache License, Version 2.0.
 * SPDX-License-Identifier: Apache-2.0
 */

// BitVLA from vla.cpp's GGUF (scripts/convert_bitvla_to_gguf.py there). Every
// BitLinear of the vision tower and the BitNet LM ships as ternary weights in
// vla.cpp's int2 "ladder" layout plus one absmean scale per matrix (two for the
// fused gate/up). They are copied through still packed; the loader unpacks one
// matrix at a time (models/bitvla/bitvla_model.cpp). Everything else is widened
// to fp32.
//
// Files produced:
//   bitvla.meta   shapes, eps, token ids
//   bitvla.bin    fp32 section, then the packed int2 section (order below)
//   embed.bin     token_embd as raw bf16 [vocab][lm_hidden]
// The action un-normalization (q01, q99, mask) comes from the GGUF's
// statistics_json, which holds exactly one dataset key.

#include "io/gguf_models.h"
#include "io/json.h"
#include <cstring>

namespace tcpu {
namespace io {

bool adapt_bitvla(const Gguf& g, const Sidecar&, Files& out, std::string& err) {
    TensorReader t{g, err};
    const std::string kv = "bitvla.";
    if (g.num(kv + "quant.int2_packed", 0) != 1) {
        err = g.path() + ": only vla.cpp's int2-packed BitVLA GGUF is supported";
        return false;
    }
    const int64_t VH = t.u32(kv + "vit.hidden"), VL = t.u32(kv + "vit.layers"), VNH = t.u32(kv + "vit.heads");
    const int64_t VI = t.u32(kv + "vit.inter"), IMG = t.u32(kv + "vit.image_size"), P = t.u32(kv + "vit.patch_size");
    const int64_t LH = t.u32(kv + "lm.hidden"), LL = t.u32(kv + "lm.layers"), NQ = t.u32(kv + "lm.q_heads");
    const int64_t NKV = t.u32(kv + "lm.kv_heads"), HD = t.u32(kv + "lm.head_dim"), LI = t.u32(kv + "lm.inter");
    const int64_t CH = t.u32(kv + "action.num_actions_chunk"), AD = t.u32(kv + "action.action_dim");
    const int64_t PD = t.u32(kv + "action.proprio_dim"), VOC = t.u32(kv + "lm.vocab_size");
    if (!t.ok()) return false;
    const int64_t NP = (IMG/P)*(IMG/P), PF = 3*P*P, VIpad = (VI + 127)/128*128;

    Json stats;
    if (!Json::parse(g.str(kv + "statistics_json", ""), stats) || stats.kind != Json::Object ||
        stats.obj.size() != 1) {
        err = g.path() + ": bitvla.statistics_json must hold exactly one dataset key";
        return false;
    }
    const Json* act = stats.obj.begin()->second.at("action");
    auto floats = [&](const char* key, std::vector<float>& v) {
        const Json* a = act ? act->at(key) : nullptr;
        if (!a || a->kind != Json::Array || (int64_t)a->arr.size() != AD) return false;
        for (const Json& e : a->arr) {
            if (!e.is_num()) return false;
            v.push_back((float)e.as_num());
        }
        return true;
    };
    std::vector<float> q01, q99, mask;
    if (!floats("q01", q01) || !floats("q99", q99)) {
        err = g.path() + ": statistics_json has no action q01/q99 of the action width";
        return false;
    }
    // No mask un-normalizes every dimension, as vla.cpp does.
    if (act->at("mask") && !floats("mask", mask)) {
        err = g.path() + ": statistics_json action mask is malformed";
        return false;
    }
    if (mask.empty()) mask.assign((size_t)AD, 1.0f);

    Blob b;
    // ---- fp32 section ----
    b.f32(t.f32("vit.patch_embd.weight", {VH, PF}));
    b.f32(t.f32("vit.patch_embd.bias", {VH}));
    b.f32(t.f32("vit.pos_embd.weight", {NP, VH}));
    auto scale = [&](const std::string& n, size_t want) {
        std::vector<float> s = t.f32(n + ".scale");
        if (t.ok() && s.size() != want) err = g.path() + ": " + n + ".scale has the wrong size";
        return s;
    };
    for (int64_t L = 0; L < VL; L++) {
        const std::string p = "vit.blk." + std::to_string(L) + ".";
        for (const char* n : {"ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias"}) b.f32(t.f32(p + n, {VH}));
        for (const char* n : {"attn_q", "attn_k", "attn_v", "attn_o"}) b.f32(t.f32(p + n + ".bias", {VH}));
        b.f32(t.f32(p + "fc1.bias", {VI}));
        b.f32(t.f32(p + "fc2.bias", {VH}));
        for (const char* n : {"attn_q", "attn_k", "attn_v", "attn_o", "fc1", "fc2"}) b.f32(scale(p + n, 1));
    }
    b.f32(t.f32("mm.linear_1.weight", {LH, VH}));
    b.f32(t.f32("mm.linear_1.bias", {LH}));
    b.f32(t.f32("mm.linear_2.weight", {LH, LH}));
    b.f32(t.f32("mm.linear_2.bias", {LH}));
    b.f32(t.f32("aex.proprio.fc1.weight", {LH, PD}));
    b.f32(t.f32("aex.proprio.fc1.bias", {LH}));
    b.f32(t.f32("aex.proprio.fc2.weight", {LH, LH}));
    b.f32(t.f32("aex.proprio.fc2.bias", {LH}));
    for (int64_t L = 0; L < LL; L++) {
        const std::string p = "lm.blk." + std::to_string(L) + ".";
        b.f32(t.f32(p + "attn_norm.weight", {LH}));
        b.f32(t.f32(p + "attn_sub_norm.weight", {NQ*HD}));
        b.f32(t.f32(p + "ffn_norm.weight", {LH}));
        b.f32(t.f32(p + "ffn_sub_norm.weight", {LI}));
        for (const char* n : {"attn_q", "attn_k", "attn_v", "attn_o"}) b.f32(scale(p + n, 1));
        b.f32(scale(p + "ffn_gate_up", 2));
        b.f32(scale(p + "ffn_down", 1));
    }
    b.f32(t.f32("lm.output_norm.weight", {LH}));
    const int32_t stop_id = (int32_t)t.u32(kv + "tokens.stop_id");
    const GgufTensor* emb = t.find("token_embd.weight");
    if (!t.ok()) return false;
    if (emb->type != GGML_BF16 || emb->numel() != VOC*LH || stop_id < 0 || stop_id >= VOC) {
        err = g.path() + ": token_embd.weight must be bf16 [vocab, lm_hidden]";
        return false;
    }
    {
        std::vector<float> stop((size_t)LH);
        const uint16_t* row = (const uint16_t*)emb->data + (size_t)stop_id*LH;
        for (int64_t i = 0; i < LH; i++) {
            const uint32_t u = (uint32_t)row[i] << 16;
            std::memcpy(&stop[i], &u, 4);
        }
        b.f32(stop);
    }
    b.f32(t.f32("aex.head.ln1.weight", {AD*LH}));
    b.f32(t.f32("aex.head.ln1.bias", {AD*LH}));
    b.f32(t.f32("aex.head.fc1.weight", {LH, AD*LH}));
    b.f32(t.f32("aex.head.fc1.bias", {LH}));
    for (int blk = 0; blk < 2; blk++) {
        const std::string p = "aex.head.blk." + std::to_string(blk) + ".";
        b.f32(t.f32(p + "ln.weight", {LH}));
        b.f32(t.f32(p + "ln.bias", {LH}));
        b.f32(t.f32(p + "fc.weight", {LH, LH}));
        b.f32(t.f32(p + "fc.bias", {LH}));
    }
    b.f32(t.f32("aex.head.ln2.weight", {LH}));
    b.f32(t.f32("aex.head.ln2.bias", {LH}));
    b.f32(t.f32("aex.head.fc2.weight", {AD, LH}));
    b.f32(t.f32("aex.head.fc2.bias", {AD}));
    b.f32(q01);
    b.f32(q99);
    b.f32(mask);
    if (!t.ok()) return false;
    const size_t fp32_bytes = b.bytes.size();

    // ---- packed int2 section: N*K/4 bytes per matrix ----
    auto packed = [&](const std::string& n, int64_t N, int64_t K) {
        const GgufTensor* w = t.find(n + ".weight");
        if (!w) return;
        if (w->type != GGML_I8 || (int64_t)w->nbytes != N*K/4) {
            err = g.path() + ": " + n + ".weight is not an int2-packed [" + std::to_string(N) + ", " +
                  std::to_string(K) + "] matrix";
            return;
        }
        b.raw(w->data, w->nbytes);
    };
    for (int64_t L = 0; L < VL; L++) {
        const std::string p = "vit.blk." + std::to_string(L) + ".";
        for (const char* n : {"attn_q", "attn_k", "attn_v", "attn_o"}) packed(p + n, VH, VH);
        packed(p + "fc1", VI, VH);
        packed(p + "fc2", VH, VIpad);
    }
    for (int64_t L = 0; L < LL; L++) {
        const std::string p = "lm.blk." + std::to_string(L) + ".";
        packed(p + "attn_q", NQ*HD, LH);
        packed(p + "attn_k", NKV*HD, LH);
        packed(p + "attn_v", NKV*HD, LH);
        packed(p + "attn_o", LH, NQ*HD);
        packed(p + "ffn_gate_up", 2*LI, LH);
        packed(p + "ffn_down", LH, LI);
    }
    if (!t.ok()) return false;

    Meta m;
    m.i("vit_hidden", VH).i("vit_layers", VL).i("vit_heads", VNH).i("vit_inter", VI).i("vit_inter_pad", VIpad)
     .i("img", IMG).i("patch", P).f("vit_eps", t.num(kv + "vit.ln_eps"))
     .i("lm_hidden", LH).i("lm_layers", LL).i("n_q", NQ).i("n_kv", NKV).i("head_dim", HD).i("lm_inter", LI)
     .f("rope_theta", t.num(kv + "lm.rope_theta")).f("rms_eps", t.num(kv + "lm.rms_eps"))
     .i("chunk", CH).i("action_dim", AD).i("proprio_dim", PD).f("head_eps", t.num(kv + "action.ln_eps"))
     .i("vocab", VOC).i("image_id", t.u32(kv + "tokens.image_id")).i("proprio_id", t.u32(kv + "tokens.proprio_id"))
     .i("stop_id", stop_id).i("fp32_bytes", (long long)fp32_bytes);
    if (!t.ok()) return false;
    out["bitvla.meta"] = m.text;
    out["bitvla.bin"] = std::move(b.bytes);
    out["embed.bin"].assign((const char*)emb->data, emb->nbytes);
    return true;
}

} // namespace io
} // namespace tcpu
