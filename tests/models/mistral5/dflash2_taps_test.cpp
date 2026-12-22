// tests/models/mistral5/dflash2_taps_test.cpp - host tests for the DFlash 2 tap mapping helper and lane layout: the
// real NemoChonk-Nano-95B pattern maps target t to the block of its t-th mixer (or the Kind::Mlp block right after it
// when the pattern has a `-` there), and the tap buffer's lane/slot offsets follow the drafter's [row][slot][n_embd]
// layout. Host-testable mapping: no GPU, no runtime.
#include "models/mistral5/dflash2_taps.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::models::mistral5;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    // NemoChonk-Nano-95B-A7B-Preview-Derisked params.json hybrid_layer_pattern (72 chars: 40 mixers + 4 Mlp).
    const std::string pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    Geometry g;
    g.pattern = pattern;
    g.n_embd = 3072;
    int n_moe = 0;
    std::string err;
    check(parse_pattern(pattern, g.blocks, n_moe, err), "the real mistral5 pattern parses");
    check(g.blocks.size() == 44 && n_moe == 28, "44 blocks (40 mixers, 4 Mlp) and 28 MoE layers");

    // Targets are the mixers 4, 12, 20, 28 and 36 (pattern chars 7, 21, 36, 50, 64); with the two '-' Mlps after
    // mixers 0 and 1 interleaved in Geometry::blocks their blocks[] indices are 6, 14, 22, 30 and 38.
    const int targets[5] = {4, 12, 20, 28, 36};
    const int want_block[5] = {6, 14, 22, 30, 38};
    for (int k = 0; k < 5; ++k) {
        const int block = dflash2_tap_block(g, targets[k]);
        char msg[128];
        std::snprintf(msg, sizeof(msg), "target %d -> block %d (its mixer block, post-block)", targets[k], want_block[k]);
        check(block == want_block[k], msg);
        check(block >= 0 && (g.blocks[(size_t) block].kind == Kind::Gdp || g.blocks[(size_t) block].kind == Kind::Sdsa),
              "the capture block is a mixer block");
    }

    // A mixer followed by a '-' Mlps captures after that Mlp block: mixers 0, 1, 38 and 39.
    const int mlp_targets[4] = {0, 1, 38, 39};
    const int mlp_blocks[4] = {1, 3, 41, 43};
    for (int k = 0; k < 4; ++k) {
        const int block = dflash2_tap_block(g, mlp_targets[k]);
        char msg[128];
        std::snprintf(msg, sizeof(msg), "target %d -> block %d (the Mlp after its mixer)", mlp_targets[k], mlp_blocks[k]);
        check(block == mlp_blocks[k], msg);
        check(block >= 0 && g.blocks[(size_t) block].kind == Kind::Mlp, "the capture block is the Mlp after the mixer");
    }
    check(g.blocks[0].kind != Kind::Mlp && g.blocks[1].kind == Kind::Mlp, "block 0 is mixer 0 and block 1 its Mlp");
    check(g.blocks[2].kind != Kind::Mlp && g.blocks[3].kind == Kind::Mlp, "block 2 is mixer 1 and block 3 its Mlp");
    check(dflash2_tap_block(g, 40) == -1, "target 40 is outside the model");
    check(dflash2_tap_block(g, -1) == -1, "a negative target id is invalid");

    // Layout: lane 0 (window) then lane 1 (prompt chunk), [row][slot][n_embd], ld = targets * n_embd.
    check(kTapWindowRows == kBatchCap, "the window lane holds kBatchCap rows");
    check(kTapPromptRows == 2048, "the prompt lane holds the drafter's kTapRows rows");
    check(dflash2_tap_ld(g, 5) == 5 * 3072, "row stride is targets * n_embd");
    check(dflash2_tap_floats(g, 5) == (int64_t) (kTapWindowRows + kTapPromptRows) * 5 * 3072,
          "buffer holds both lanes");
    check(dflash2_tap_first_row(0, 5) == 0, "window lane keeps every row");
    check(dflash2_tap_first_row(1, 5) == 0, "a short prompt chunk keeps every row");
    check(dflash2_tap_first_row(1, kTapPromptRows + 7) == 7, "a wide prompt chunk keeps its last kTapPromptRows rows");

    // Lane 1's slicing for a pass of S chunks: each chunk writes its intersection with the pass's last
    // min(rows, kTapPromptRows) rows at lane row (global row) - (rows - take).
    const TapSlice win = dflash2_tap_window_slice(7);
    check(win.first == 0 && win.count == 7 && win.dst == 0, "a window's slice is all rows at lane row 0");
    const TapSlice one = dflash2_tap_prompt_slice(5, 512, 0);
    check(one.first == 0 && one.count == 5 && one.dst == 0, "a short S=1 pass writes every row at lane row 0");
    const TapSlice wide_one = dflash2_tap_prompt_slice(kTapPromptRows + 2, 4096, 0);
    check(wide_one.first == 2 && wide_one.count == kTapPromptRows && wide_one.dst == 0,
          "a wide S=1 pass keeps its last kTapPromptRows rows at row 0");
    const TapSlice s0 = dflash2_tap_prompt_slice(kTapPromptRows + 2, 1024, 0);
    check(s0.first == 2 && s0.count == 1022 && s0.dst == 0, "an S>1 first chunk clips the pass tail and starts at row 0");
    const TapSlice s1 = dflash2_tap_prompt_slice(kTapPromptRows + 2, 1024, 1);
    check(s1.first == 0 && s1.count == 1024 && s1.dst == 1022, "an S>1 next chunk lands after it");
    const TapSlice s2 = dflash2_tap_prompt_slice(kTapPromptRows + 2, 1024, 2);
    check(s2.first == 0 && s2.count == 2 && s2.dst == 2046, "an S>1 last chunk lands at the lane's end");
    const TapSlice before = dflash2_tap_prompt_slice(5000, 1024, 0);
    check(before.count == 0 && before.first == 0 && before.dst == 0, "a chunk wholly before the tail adds nothing");
    const TapSlice late = dflash2_tap_prompt_slice(5000, 1024, 2);
    check(late.first == 904 && late.count == 120 && late.dst == 0, "the first kept chunk is clipped at its start");

    // A whole long pass: the kept chunks chain to cover 0 .. take-1, each global row at g - (rows - take).
    {
        const int rows = 5000, R = 1024;
        const int take = std::min(rows, kTapPromptRows);
        const int tail0 = rows - take;
        std::vector<int> at_of_global((size_t) rows, -1);
        int next_dst = 0;
        bool chained = true;
        for (int s = 0; s * R < rows; ++s) {
            const TapSlice sl = dflash2_tap_prompt_slice(rows, R, s);
            if (sl.count == 0) continue;
            if (sl.dst != next_dst) chained = false;
            for (int i = 0; i < sl.count; ++i) at_of_global[(size_t) (s * R + sl.first + i)] = sl.dst + i;
            next_dst += sl.count;
        }
        check(chained && next_dst == take, "a pass's kept chunks chain to cover its last kTapPromptRows rows");
        bool cover = true;
        for (int g = 0; g < rows; ++g) {
            const int want = g < tail0 ? -1 : g - tail0;
            if (at_of_global[(size_t) g] != want) cover = false;
        }
        check(cover, "every kept global row lands at g - (rows - take)");
    }

    // The pass's commit: tail = pos0 + rows - take, gap when rows were skipped or ctx_end is not continued.
    const PromptCommit pc0 = dflash2_prompt_commit(0, 5, 0);
    check(pc0.tail == 0 && pc0.take == 5 && !pc0.gap, "a short first pass commits at 0 with no gap");
    const PromptCommit pc1 = dflash2_prompt_commit(0, 5000, 0);
    check(pc1.tail == 5000 - kTapPromptRows && pc1.take == kTapPromptRows && pc1.gap,
          "a long first pass keeps its last rows and marks the skipped prefix");
    const PromptCommit pc2 = dflash2_prompt_commit(5000, 300, 5000);
    check(pc2.tail == 5000 && pc2.take == 300 && !pc2.gap, "a short next pass continues the context");
    const PromptCommit pc3 = dflash2_prompt_commit(5000, 3000, 5000);
    check(pc3.tail == 8000 - kTapPromptRows && pc3.take == kTapPromptRows && pc3.gap,
          "a long next pass skips rows and marks the gap");
    const PromptCommit pc4 = dflash2_prompt_commit(5000, 300, 4500);
    check(pc4.gap, "a pass that does not continue ctx_end marks the gap");

    Geometry small;
    small.n_embd = 4;
    const int64_t ld = dflash2_tap_ld(small, 2);
    std::vector<float> taps((size_t) dflash2_tap_floats(small, 2), 0.f);
    check(dflash2_tap_slot_ptr(taps.data(), ld, 0, 1, 4) == taps.data() + 4, "lane 0 slot 1 starts after slot 0");
    check(dflash2_tap_slot_ptr(taps.data(), ld, 1, 1, 4) == taps.data() + (int64_t) kTapWindowRows * ld + 4,
          "lane 1 starts after the window lane and slot 1 after slot 0");

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
