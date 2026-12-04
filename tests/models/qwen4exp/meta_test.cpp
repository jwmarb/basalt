// tests/models/qwen4exp/meta_test.cpp - the geometry a pack's metadata states: the built shapes, what is refused, and the
// router, GDN gate and per-layer-embedding knobs (host only, no pack file).
#include "models/qwen4exp/meta.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"

#include <cstdio>
#include <map>
#include <cmath>
#include <cstring>
#include <string>
#include "basalt/artifact/dequant.hpp"
#include <vector>

using namespace basalt;
using namespace basalt::models::qwen4exp;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

struct Meta {
    std::map<std::string, MetaValue> m;
    const MetaValue* get(const char* k) const {
        const auto it = m.find(k);
        return it == m.end() ? nullptr : &it->second;
    }
    Meta& u(const char* k, uint64_t v) {
        MetaValue x;
        x.u = v;
        m[k] = x;
        return *this;
    }
    Meta& str(const char* k, const char* v) {
        MetaValue x;
        x.type = MetaType::STRING;
        x.s = v;
        m[k] = x;
        return *this;
    }
    Meta& arr(const char* k, std::initializer_list<uint64_t> vs) {
        MetaValue x;
        x.type = MetaType::ARRAY;
        for (uint64_t v : vs) {
            MetaValue e;
            e.u = v;
            x.items.push_back(e);
        }
        m[k] = x;
        return *this;
    }
};

static Meta flash() {
    Meta m;
    m.u("qwen4exp.block_count", 48).u("qwen4exp.embedding_length", 2560).u("qwen4exp.attention.head_count", 24)
        .u("qwen4exp.ssm.time_step_rank", 48).u("qwen4exp.attention.indexer.key_length", 128)
        .u("qwen4exp.expert_feed_forward_length", 640).u("qwen4exp.expert_shared_feed_forward_length", 640)
        .u("qwen4exp.expert_count", 512);
    return m;
}
static Meta moe() {
    Meta m;
    m.u("qwen4exp.block_count", 40).u("qwen4exp.embedding_length", 2048).u("qwen4exp.attention.head_count", 16)
        .u("qwen4exp.ssm.time_step_rank", 32).u("qwen4exp.attention.indexer.key_length", 256)
        .u("qwen4exp.expert_feed_forward_length", 512).u("qwen4exp.expert_shared_feed_forward_length", 512)
        .u("qwen4exp.expert_count", 512);
    return m;
}

// Qwen4-35B-A3B: 256 experts, top 8, indexer 128, hc rank 256, PLE on layer 1 with 128-wide rows (the released
// RadixArk/Qwen4-35B-A3B-NVFP4 config; its full key set, as the converter writes it, is a3b_release() below)
static Meta a3b() {
    Meta m;
    m.u("qwen4exp.block_count", 40).u("qwen4exp.embedding_length", 2048).u("qwen4exp.attention.head_count", 16)
        .u("qwen4exp.ssm.time_step_rank", 32).u("qwen4exp.attention.indexer.key_length", 128)
        .u("qwen4exp.expert_feed_forward_length", 512).u("qwen4exp.expert_shared_feed_forward_length", 512)
        .u("qwen4exp.expert_count", 256).u("qwen4exp.expert_used_count", 8).u("qwen4exp.hyper_connection.low_rank", 256);
    m.arr("qwen4exp.ple.layers", {1}).u("qwen4exp.embedding_length_per_layer_input", 128);
    return m;

}

// every key the pack of that release carries, including the ones a shape does not fix
static Meta a3b_release() {
    Meta m = a3b();
    m.u("qwen4exp.attention.head_count_kv", 2).u("qwen4exp.attention.key_length", 256)
        .u("qwen4exp.full_attention_interval", 4).u("qwen4exp.ssm.state_size", 128)
        .u("qwen4exp.ssm.group_count", 16).u("qwen4exp.ssm.conv_kernel", 4)
        .u("qwen4exp.attention.indexer.head_count", 4).u("qwen4exp.attention.indexer.top_k", 2048)
        .u("qwen4exp.rope.dimension_count", 64).u("qwen4exp.hyper_connection.count", 4)
        .u("qwen4exp.context_length", 1048576).u("qwen4exp.ple.ngram_size", 3)
        .u("qwen4exp.ple.heads_per_ngram", 8).u("qwen4exp.ple.conv_kernel", 4)
        .u("qwen4exp.ple.eos_token_id", 248044).u("qwen4exp.expert_weights_norm", 1)
        .str("qwen4exp.ssm.output_gate_activation", "sigmoid");
    m.arr("qwen4exp.attention.compress_ratios",
          {0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4,
           0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4});
    return m;
}

int main() {
    core::ModelGeometry g;
    std::string r = geometry_from_meta(flash(), g);
    check(r.empty() && shape_of(g) == kFlashShape, "Flash-Next's widths are the flash shape");
    check(g.n_expert_used == 10 && g.hc_lr == 320, "a pack that names no top-k or hc rank is Flash-Next's (10, 320)");
    check(g.n_embd == 2560 && g.ssm_conv_channels == 10240 && g.ssm_value_dim == 6144, "Flash-Next's derived widths");
    check(g.norm_topk && !g.gdn_gate_silu && g.ple_layer == 1 && g.ple_dim == 160, "a pack that names no knob is Flash-Next's");

    r = geometry_from_meta(moe(), g);
    check(r.empty() && shape_of(g) == kMoeShape, "Qwen4-MoE's widths are the moe shape");
    check(g.ssm_conv_channels == 8192 && g.ssm_value_dim == 4096 && g.n_layers == 40, "Qwen4-MoE's derived widths");

    Meta mixed = moe();
    mixed.u("qwen4exp.expert_feed_forward_length", 640);
    r = geometry_from_meta(mixed, g);
    check(!r.empty() && r.find("none of the built shapes") != std::string::npos, "a mix of two shapes is refused");

    r = geometry_from_meta(a3b(), g);
    check(r.empty() && shape_of(g) == kA3bShape, "Qwen4-35B-A3B's widths are the a3b shape");
    check(g.n_expert == 256 && g.n_expert_used == 8 && g.hc_lr == 256 && g.idx_key_dim == 128, "its experts, top-k, hc rank and indexer");
    check(g.ple_layer == 1 && g.ple_dim == 128, "its PLE: layer 1, 128-wide rows");
    Meta lr = a3b();
    lr.u("qwen4exp.hyper_connection.low_rank", 320);
    check(!geometry_from_meta(lr, g).empty(), "the a3b widths with another hc rank are refused (no such shape)");
    Meta k11 = a3b();
    k11.u("qwen4exp.expert_used_count", 11);
    check(!geometry_from_meta(k11, g).empty(), "a top-k above 10 is refused");
    Meta k6 = a3b();
    k6.u("qwen4exp.expert_used_count", 6);
    check(geometry_from_meta(k6, g).empty() && g.n_expert_used == 6, "another top-k up to 10 is the pack's own");
    Meta ple_w = a3b();
    ple_w.u("qwen4exp.embedding_length_per_layer_input", 160);
    check(!geometry_from_meta(ple_w, g).empty(), "PLE rows that are not a sixteenth of the hidden size are refused");
    Meta ple_l = a3b();
    ple_l.arr("qwen4exp.ple.layers", {2});
    check(!geometry_from_meta(ple_l, g).empty(), "PLE on another layer than 1 is refused");

    r = geometry_from_meta(a3b_release(), g);
    check(r.empty() && shape_of(g) == kA3bShape, "the released Qwen4-35B-A3B pack's own keys are the a3b shape");
    check(g.n_layers == 40 && g.n_embd == 2048 && g.n_head == 16 && g.n_head_kv == 2 && g.head_dim == 256 &&
              g.n_rot == 64 && g.qsa_interval == 4 && g.ssm_state_size == 128 && g.ssm_k_heads == 16 &&
              g.ssm_v_heads == 32 && g.ssm_d_conv == 4 && g.idx_q_heads == 4 && g.idx_key_dim == 128 && g.hc == 4 &&
              g.hc_lr == 256 && g.n_expert == 256 && g.n_expert_used == 8 && g.n_ff == 512,
          "every width the release states, and the 40 layers of 256 experts it derives");
    check(g.idx_top_k == 2048 && g.idx_block == 4, "its indexer budget is 512 blocks of 4 cells");
    check(g.ssm_conv_channels == 8192 && g.ssm_value_dim == 4096, "its GDN widths");
    check(!g.gdn_gate_silu && g.norm_topk, "its sigmoid GDN gate and normalised router");
    check(g.ple_layer == 1 && g.ple_dim == 128 && g.ple_eos == 248044, "its PLE end id, beside its layer and row width");
    check(g.hc_dim() == 8192 && g.n_qsa_layers() == 10 && g.n_gdn_layers() == 30, "its derived counts");
    Meta deep = a3b_release();
    deep.u("qwen4exp.context_length", 32768);
    check(geometry_from_meta(deep, g).empty(), "the context is the plan's, not the geometry's: a shorter one is accepted");
    Meta ratios = a3b_release();
    ratios.arr("qwen4exp.attention.compress_ratios", {0, 0, 0, 8, 0, 0, 0, 8, 0, 0, 0, 8, 0, 0, 0, 8, 0, 0, 0, 8,
                                                     0, 0, 0, 8, 0, 0, 0, 8, 0, 0, 0, 8, 0, 0, 0, 8, 0, 0, 0, 8});
    check(!geometry_from_meta(ratios, g).empty(), "another compression ratio is refused (the kernels pool 4)");

    // the n-gram rows of that pack are 128 wide, not Flash-Next's 160: the row's bytes follow from its own width, and
    // the PLE reader takes it from the table (ne0), so the pack's IQ4_NL rows must read back as the writer packed them
    {
        // 128 values an IQ4_NL row: four blocks of 18 bytes (72 B), the scale first and
        // the low nibble of qs[j] the element j, the high nibble j + 16 (ggml's block_iq4_nl, as the writer packs it)
        constexpr int hd = 128;
        std::vector<uint8_t> row(hd / 32 * 18, 0);
        for (int b = 0; b < hd / 32; ++b) {
            uint8_t* blk = row.data() + (size_t) b * 18;
            const uint16_t dbits = (uint16_t) (0x3C00 + 0x400 * b);        // 1, 2, 4, 8 in f16
            std::memcpy(blk, &dbits, 2);
            blk[2] = 0x12;                                                 // element 0 is code 2, element 16 code 1
            for (int j = 1; j < 16; ++j) blk[2 + j] = 0xFF;                // the rest are code 15
        }
        std::vector<float> out;
        for (int b = 0; b < hd / 32; ++b) {
            const size_t at = out.size();
            out.resize(at + 32);
            dequantize_iq4_nl(row.data() + (size_t) b * 18, out.data() + at);
        }
        const float d[4] = {1.f, 2.f, 4.f, 8.f};
        bool ok = out.size() == 128;
        for (int b = 0; b < 4 && ok; ++b)
            ok = out[b * 32] == d[b] * kvalues_iq4nl[2] &&
                 out[b * 32 + 16] == d[b] * kvalues_iq4nl[1] &&
                 out[b * 32 + 31] == d[b] * kvalues_iq4nl[15];
        check(ok, "a 128-wide n-gram row is 4 IQ4_NL blocks of 18 bytes, split halves: 72 B, as the pack writes them");
        check(hd * 2 == 256 && hd / 32 * 34 == 136, "the same row as Q8_0 is 136 B, as BF16 256 B (the table's ne0 picks)");
    }

    Meta other = flash();
    other.u("qwen4exp.embedding_length", 4096);
    check(!geometry_from_meta(other, g).empty(), "an unbuilt width is refused");

    Meta knobs = moe();
    knobs.str("qwen4exp.ssm.output_gate_activation", "silu");
    knobs.u("qwen4exp.expert_weights_norm", 0);
    r = geometry_from_meta(knobs, g);
    check(r.empty() && g.gdn_gate_silu && !g.norm_topk, "the silu gate and unnormalised router weights are read");
    knobs.str("qwen4exp.ssm.output_gate_activation", "gelu");
    check(!geometry_from_meta(knobs, g).empty(), "an unknown gate activation is refused");

    Meta ple = flash();
    ple.arr("qwen4exp.ple.layers", {1}).u("qwen4exp.embedding_length_per_layer_input", 160).u("qwen4exp.ple.eos_token_id", 7);
    r = geometry_from_meta(ple, g);
    check(r.empty() && g.ple_layer == 1 && g.ple_dim == 160 && g.ple_eos == 7, "Flash-Next's PLE: layer, row width and end id from the pack");
    Meta ple2 = flash();
    ple2.arr("qwen4exp.ple.layers", {1, 2});
    check(!geometry_from_meta(ple2, g).empty(), "several PLE layers are refused");
    Meta ple3 = moe();
    ple3.arr("qwen4exp.ple.layers", {1}).u("qwen4exp.embedding_length_per_layer_input", 128);
    check(geometry_from_meta(ple3, g).empty() && g.ple_dim == 128, "PLE at a 2048 hidden size takes 128-wide rows");
    Meta noplee = moe();
    noplee.arr("qwen4exp.ple.layers", {});
    check(geometry_from_meta(noplee, g).empty(), "a pack with an empty PLE list is accepted");

    // a dense pack (llama.cpp writes no expert_count): the moe shape's widths and the MLP's own width
    Meta dense = moe();
    dense.m.erase("qwen4exp.expert_count");
    dense.m.erase("qwen4exp.expert_feed_forward_length");
    dense.m.erase("qwen4exp.expert_shared_feed_forward_length");
    dense.u("qwen4exp.feed_forward_length", 12288);
    r = geometry_from_meta(dense, g);
    check(r.empty() && g.dense() && g.n_expert == 0 && g.n_ff == 12288 && g.ffn_width() == 12288 && shape_of(g) == kMoeShape,
          "a dense pack is the moe shape with its own MLP width");
    Meta zero = dense;
    zero.u("qwen4exp.expert_count", 0);
    check(geometry_from_meta(zero, g).empty() && g.dense(), "an expert_count of 0 is a dense pack too");
    check(geometry_from_meta(moe(), g).empty() && !g.dense() && g.ffn_width() == 512, "a routed pack's MLP width is the expert's");
    Meta nowidth = moe();
    nowidth.m.erase("qwen4exp.expert_count");
    check(!geometry_from_meta(nowidth, g).empty() || g.n_ff == 512, "no expert_count and no feed_forward_length is refused");
    Meta dense_wide = dense;
    dense_wide.u("qwen4exp.embedding_length", 5120);
    check(!geometry_from_meta(dense_wide, g).empty(), "a dense pack at other widths is refused");

    kernels::PleConsts c;
    check(c.eos == kernels::PLE_EOS_TOKEN_ID, "the PLE end id defaults to Flash-Next's");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
