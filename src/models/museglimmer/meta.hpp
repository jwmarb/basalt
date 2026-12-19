// src/models/museglimmer/meta.hpp - Muse Glimmer pack metadata and dense geometry, without runtime dependencies.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/dense/model.hpp"
#include "basalt/model/adapter.hpp"

#include <cstdint>
#include <string>

namespace basalt::models::museglimmer {

inline constexpr const char* kArch = "museglimmer";
inline constexpr int kLayers = 52;
inline constexpr int kEmbedding = 6656;
inline constexpr int kFeedForward = 19968;
inline constexpr int kHeads = 32;
inline constexpr int kKvHeads = 2;
inline constexpr int kHeadDim = 256;       // the converter pads the release's 128-wide heads for the dense stack
inline constexpr int kRopeDim = 128;
inline constexpr int64_t kContextLength = 2048;  // MVP cap: the pack's sliding window is also capped to this
inline constexpr int kTypeF32 = 0, kTypeQ8_0 = 8, kTypeBf16 = 30, kTypeFracq4 = 47;

inline const MetaValue* key(const GgufFile& g, const char* suffix) {
    return g.get(std::string(kArch) + "." + suffix);
}
inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = key(g, suffix);
    return v ? v->u : 0;
}
inline double key_f(const GgufFile& g, const char* suffix) {
    const MetaValue* v = key(g, suffix);
    return v ? v->num() : 0.0;
}

/// The release's required metadata.  The two per-layer arrays are checked in full, not just their sampled items.
inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', this adapter requires 'museglimmer'";

    static constexpr const char* kRequired[] = {
        "block_count", "embedding_length", "feed_forward_length", "attention.head_count", "attention.head_count_kv",
        "attention.key_length", "attention.sliding_window", "attention.layer_norm_rms_epsilon",
        "attention.post_norm_epsilon", "rope.freq_base", "rope.dimension_count", "output_multiplier",
        "final_logit_softcapping",
    };
    for (const char* k : kRequired) {
        const MetaValue* v = key(g, k);
        if (!v || !v->is_num()) return std::string("missing or invalid museglimmer.") + k;
    }
    static constexpr const char* kPositive[] = {
        "block_count", "embedding_length", "feed_forward_length", "attention.head_count", "attention.head_count_kv",
        "attention.key_length", "attention.sliding_window", "attention.layer_norm_rms_epsilon",
        "attention.post_norm_epsilon", "rope.freq_base", "rope.dimension_count", "output_multiplier",
    };
    for (const char* k : kPositive)
        if (key_f(g, k) <= 0) return std::string("museglimmer.") + k + " must be positive";
    if (key_f(g, "final_logit_softcapping") < 0) return "museglimmer.final_logit_softcapping must not be negative";

    for (const char* k : {"attention.sliding_window_pattern", "rope_layers"}) {
        const MetaValue* v = key(g, k);
        if (!v || v->type != MetaType::ARRAY || v->count != (uint64_t) kLayers || v->items.size() != (size_t) kLayers)
            return std::string("museglimmer.") + k + " must be an array of 52 entries";
    }
    const MetaValue* tokens = g.get("tokenizer.ggml.tokens");
    if (!tokens || tokens->count == 0) return "missing tokenizer.ggml.tokens";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    // The release declares a much longer context.  This MVP runs at most its 2048-token sliding window; within that
    // cap full attention and the sliding-window layers have the same visible history.
    d.context_length = kContextLength;
    return d;
}

/// The dense stack's geometry from the metadata; empty `err` when it is the supported release shape.
inline dense::Geometry geometry(const GgufFile& g, std::string& err) {
    dense::Geometry o;
    err = validate_meta(g);
    if (!err.empty()) return o;

    o.n_layers = (int) key_u(g, "block_count");
    o.n_embd = (int) key_u(g, "embedding_length");
    o.n_ff = (int) key_u(g, "feed_forward_length");
    o.n_head = (int) key_u(g, "attention.head_count");
    o.n_kv = (int) key_u(g, "attention.head_count_kv");
    o.head_dim = (int) key_u(g, "attention.key_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) o.n_vocab = (int) t->count;
    if (o.n_layers != kLayers || o.n_embd != kEmbedding || o.n_ff != kFeedForward || o.n_head != kHeads ||
        o.n_kv != kKvHeads || o.head_dim != kHeadDim || o.n_vocab <= 0) {
        err = "museglimmer: unsupported geometry; expected 52 layers, 6656 x 19968, 32/2 heads of 256";
        return o;
    }

    o.context_length = kContextLength;
    o.eps = (float) key_f(g, "attention.layer_norm_rms_epsilon");
    o.post_eps = (float) key_f(g, "attention.post_norm_epsilon");
    o.rope.rot = (int) key_u(g, "rope.dimension_count");
    o.rope.theta = (float) key_f(g, "rope.freq_base");
    o.rope.scaling.freq_base = o.rope.theta;
    o.kinds.assign((size_t) o.n_layers, dense::Mixer::Attention);

    // A full-attention layer has no rotary positions in this release.  The sliding-window pattern itself needs no
    // per-layer cache policy while the context is capped at the pack's 2048-token window.
    const MetaValue* rope_layers = key(g, "rope_layers");
    o.layer_rope_rot.reserve((size_t) o.n_layers);
    for (int il = 0; il < o.n_layers; ++il)
        o.layer_rope_rot.push_back(rope_layers->items[(size_t) il].num() != 0 ? o.rope.rot : 0);
    err = o.check();
    return o;
}

}  // namespace basalt::models::museglimmer
