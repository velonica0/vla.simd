/*
 * Copyright 2026 Khanh D. Nguyen, Hoang M. Truong, An T. Le.
 * Licensed under the Apache License, Version 2.0.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "nn/linear.h"
#include <cstdint>
#include <string>
#include <vector>

// BitVLA (Wang et al., 2025): a W1.58-A8 LLaVA-style VLA fine-tuned with
// OpenVLA-OFT's recipe. Mirrors vla.cpp's src/models/bitvla.cpp.
//
//   vision   BitSigLIP-L: patch embed + position embed, 26 pre-LN blocks whose
//            q/k/v/o/fc1/fc2 are BitLinears, GELU-tanh MLP, no post-LN
//   project  Linear -> GELU(erf) -> Linear, vision width -> LM width
//   proprio  Linear -> GELU(erf) -> Linear, 8 -> LM width
//   LM       BitNet b1.58 2B: RMSNorm, GQA with NeoX RoPE and no causal mask,
//            sub-norm before o_proj, ReLU^2-gated MLP with a sub-norm before
//            down_proj; every projection a BitLinear
//   head     OFT parallel decoding: the hidden states one row before each of the
//            chunk*action_dim action slots, grouped per action, through an
//            MLP-ResNet (LN, Linear, ReLU, 2 residual blocks, LN, Linear)
//
// A BitLinear is y = s_w * (W_t @ q(x)) + b with W_t ternary, s_w the matrix's
// absmean and q() per-token absmax int8 fake quantization. Every one runs on the
// engine's W8A8 kernel (nn::Linear::init_int8_from): a ternary row scaled by s_w
// is exactly {-127, 0, 127} * s_w/127, and the kernel's activation quantizer is
// the same per-token absmax/127 with round-to-nearest-even, so the integer path
// computes BitNet's arithmetic, not an approximation of it.

namespace tcpu {

struct BitvlaConfig {
    int vit_hidden = 1152, vit_layers = 26, vit_heads = 16, vit_inter = 4304, vit_inter_pad = 4352;
    int img = 224, patch = 14;
    float vit_eps = 1e-6f;
    int lm_hidden = 2560, lm_layers = 30, n_q = 20, n_kv = 5, head_dim = 128, lm_inter = 6912;
    float rope_theta = 500000.0f, rms_eps = 1e-5f;
    int chunk = 8, action_dim = 7, proprio_dim = 8;
    float head_eps = 1e-5f;
    int vocab = 128264, image_id = 128010, proprio_id = 128011, stop_id = 128001;
    int n_patches() const { return (img/patch)*(img/patch); }
    int patch_dim() const { return 3*patch*patch; }
    int n_action() const { return chunk*action_dim; }
};

struct BitvlaTrace {
    std::vector<float> img_embeds;   // [views*n_patches, lm_hidden]
    std::vector<float> proprio;      // [lm_hidden]
    std::vector<float> ah_input;     // [chunk, action_dim*lm_hidden]
    std::vector<float> actions_norm; // [chunk, action_dim]
};

// Per-call times; part[] splits vision and the LM by step (BitvlaPart).
enum BitvlaPart { V_PATCH, V_NORM, V_QKV, V_ATTN, V_O, V_ADD, V_FC1, V_GELU, V_FC2, V_PROJ,
                  L_NORM, L_QKV, L_ROPE, L_ATTN, L_O, L_ADD, L_GATEUP, L_RELU2, L_DOWN, N_PARTS };
struct BitvlaTimes { double vision_ms = 0, lm_ms = 0, head_ms = 0, part[N_PARTS] = {}; };

class BitvlaModel {
public:
    // A converted directory or a vla.cpp GGUF (src/io/gguf_bitvla.cpp).
    bool load(const std::string& path);

    // frames: n_views x [img, img, 3] uint8 RGB, already preprocessed by the
    // client (flip, crop, resize). tokens: the client's prompt ids with one
    // image_id per patch and one proprio_id, as vla.cpp's full-prefix mode.
    // state: proprio_dim values, normalized by the client. actions:
    // [chunk, action_dim], un-normalized where the statistics' mask says so.
    // Returns false on malformed input.
    bool predict(const uint8_t* frames, int n_views, const int32_t* tokens, int n_tokens,
                 const float* state, float* actions);

    const BitvlaConfig& config() const { return cfg; }
    const BitvlaTrace& trace() const { return tr; }
    const BitvlaTimes& times() const { return tm; }
    int int8_layers() const { return n_int8; }

private:
    struct VitLayer {
        const float *ln1w, *ln1b, *ln2w, *ln2b, *bq, *bk, *bv, *bo, *bfc1, *bfc2;
        nn::Linear q, k, v, o, fc1, fc2;
    };
    struct LmLayer {
        const float *attn_norm, *attn_sub, *ffn_norm, *ffn_sub;
        nn::Linear q, k, v, o, gate, up, down;
    };

    BitvlaConfig cfg;
    std::vector<float> fp;                      // fp32 section of bitvla.bin
    std::vector<uint16_t> embed;                // token_embd, bf16 [vocab][lm_hidden]
    nn::Linear patch_lin, mm1, mm2, pp1, pp2, h_fc1, h_b0, h_b1, h_fc2;
    const float *pos = nullptr, *out_norm = nullptr, *stop_emb = nullptr;
    const float *h_ln1w, *h_ln1b, *h_b0w, *h_b0b, *h_b1w, *h_b1b, *h_ln2w, *h_ln2b;
    const float *q01, *q99, *umask;
    std::vector<VitLayer> vit;
    std::vector<LmLayer> lm;
    int n_int8 = 0;
    BitvlaTrace tr;
    BitvlaTimes tm;

    void encode_views(const uint8_t* frames, int n_views, float* out);   // out [n_views*n_patches, lm_hidden]
    void lm_forward(std::vector<float>& h, int seq);    // in place, ends with the output norm
};

} // namespace tcpu
