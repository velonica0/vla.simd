/*
 * Copyright 2026 Khanh D. Nguyen, Hoang M. Truong, An T. Le.
 * Licensed under the Apache License, Version 2.0.
 * SPDX-License-Identifier: Apache-2.0
 */

// C ABI for BitvlaModel (include/vla_simd.h). Built as the shared lib vla_simd_bitvla.

#include "vla_simd.h"
#include "models/bitvla/bitvla_model.h"
#include <cstring>
#include <memory>

using tcpu::BitvlaModel;

extern "C" {

void* vla_bitvla_load(const char* model_dir) try {
    if (!model_dir) return nullptr;
    auto m = std::make_unique<BitvlaModel>();
    if (!m->load(model_dir)) return nullptr;
    return m.release();
} catch (...) {
    return nullptr;
}

void vla_bitvla_free(void* h) { delete static_cast<BitvlaModel*>(h); }

#define BITVLA_GET(name, expr) \
    int32_t vla_bitvla_##name(void* h) { \
        const auto* m = static_cast<const BitvlaModel*>(h); \
        return m ? (int32_t)(expr) : 0; \
    }

BITVLA_GET(chunk,       m->config().chunk)
BITVLA_GET(action_dim,  m->config().action_dim)
BITVLA_GET(proprio_dim, m->config().proprio_dim)
BITVLA_GET(img_size,    m->config().img)
BITVLA_GET(n_patches,   m->config().n_patches())
BITVLA_GET(int8_layers, m->int8_layers())

#undef BITVLA_GET

int32_t vla_bitvla_predict(void* h, const uint8_t* frames, int32_t n_views,
                           const int32_t* tokens, int32_t n_tokens,
                           const float* state, float* actions) try {
    if (!h || !frames || !tokens || !state || !actions) return VLA_ERR_ARG;
    return static_cast<BitvlaModel*>(h)->predict(frames, n_views, tokens, n_tokens, state, actions)
        ? VLA_OK : VLA_ERR_SHAPE;
} catch (...) {
    return VLA_ERR_EXCEPTION;
}

int32_t vla_bitvla_tensor(void* h, int32_t which, float* out, int32_t max_elems) try {
    if (!h) return VLA_ERR_ARG;
    const auto* m = static_cast<const BitvlaModel*>(h);
    const tcpu::BitvlaTrace& t = m->trace();
    std::vector<float> times;
    const std::vector<float>* v = nullptr;
    switch (which) {
        case VLA_BITVLA_IMG_EMBEDS:   v = &t.img_embeds; break;
        case VLA_BITVLA_PROPRIO:      v = &t.proprio; break;
        case VLA_BITVLA_AH_INPUT:     v = &t.ah_input; break;
        case VLA_BITVLA_ACTIONS_NORM: v = &t.actions_norm; break;
        case VLA_BITVLA_TIMES_MS:
            times = {(float)m->times().vision_ms, (float)m->times().lm_ms, (float)m->times().head_ms};
            for (double p : m->times().part) times.push_back((float)p);
            v = &times;
            break;
        default: return VLA_ERR_ARG;
    }
    const int32_t n = (int32_t)v->size();
    if (!out) return n;
    if (max_elems < n) return VLA_ERR_SHAPE;
    std::memcpy(out, v->data(), (size_t)n*sizeof(float));
    return n;
} catch (...) {
    return VLA_ERR_EXCEPTION;
}

} // extern "C"
