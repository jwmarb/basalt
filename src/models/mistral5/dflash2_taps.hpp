// src/models/mistral5/dflash2_taps.hpp - where a DFlash 2 target slot captures from in a Mistral 5 forward and the lane
// layout of the session's tap buffer. Host-testable: no CUDA and no runtime.
#pragma once

#include "models/mistral5/pack.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::models::mistral5 {

/// The tap layout: plain fp32 on the device, [row][target slot][n_embd], row stride ld = targets * n_embd. Lane 0
/// holds a decode/verify window's rows (the drafter's lane 0 is sized kBatchCap); lane 1 holds a prompt pass's last
/// min(rows, kTapPromptRows) rows, each chunk of the pass writing its slice (dflash2_tap_prompt_slice).
inline constexpr int kTapWindowRows = kBatchCap;
inline constexpr int kTapPromptRows = 2048;   // Dflash2Drafter::kTapRows (static_asserted in session.cpp)

inline int64_t dflash2_tap_ld(const Geometry& g, int targets) { return (int64_t) targets * g.n_embd; }
inline int64_t dflash2_tap_floats(const Geometry& g, int targets) {
    return (int64_t) (kTapWindowRows + kTapPromptRows) * dflash2_tap_ld(g, targets);
}
/// The first row of `rows` a lane keeps: a prompt chunk keeps its last kTapPromptRows rows.
inline int dflash2_tap_first_row(int lane, int rows) { return lane == 1 ? rows - std::min(rows, kTapPromptRows) : 0; }
/// The rows one forward call writes to a tap lane and where: source rows [first, first + count) into lane row dst.
struct TapSlice {
    int first = 0;
    int count = 0;
    int dst = 0;
};
inline TapSlice dflash2_tap_window_slice(int rows) { return {0, rows, 0}; }
/// A prompt pass of `rows` rows in chunks of `chunk_rows` (`s` is the chunk, rows [s*chunk_rows, s*chunk_rows + n)):
/// the prompt lane holds the pass's last min(rows, kTapPromptRows) rows, global rows rows-take .. rows-1 at lane rows
/// 0 .. take-1, so global row g lands at lane row g - (rows - take). A chunk writes its intersection with that tail; a
/// chunk wholly before it returns count 0 and adds nothing.
inline TapSlice dflash2_tap_prompt_slice(int rows, int chunk_rows, int s) {
    if (rows <= 0 || chunk_rows <= 0 || s < 0) return {0, 0, 0};
    const int c0 = s * chunk_rows;
    const int n = rows > c0 ? std::min(chunk_rows, rows - c0) : 0;
    if (n <= 0) return {0, 0, 0};
    const int take = std::min(rows, kTapPromptRows);
    const int tail0 = rows - take;
    const int lo = std::max(c0, tail0);
    const int hi = std::min(c0 + n, rows);
    if (lo >= hi) return {0, 0, 0};
    return {lo - c0, hi - lo, lo - tail0};
}
/// A prompt pass's lane-1 commit: its last min(rows, kTapPromptRows) rows at `tail` = pos0 + rows - take. `gap` when
/// the pass skipped rows before `tail` or its tail does not continue `ctx_end` (one past the last committed position).
struct PromptCommit {
    int64_t tail = 0;
    int take = 0;
    bool gap = false;
};
inline PromptCommit dflash2_prompt_commit(int64_t pos0, int rows, int64_t ctx_end) {
    const int take = std::min(rows, kTapPromptRows);
    const int64_t tail = pos0 + rows - take;
    return {tail, take, take < rows || tail > ctx_end};
}
inline float* dflash2_tap_slot_ptr(float* taps, int64_t ld, int lane, int slot, int n_embd) {
    const int64_t row0 = lane == 0 ? 0 : kTapWindowRows;
    return taps + row0 * ld + (int64_t) slot * n_embd;
}

/// Where target slot `target_id` captures: the index in Geometry::blocks of the block after whose final stream write
/// the tap is taken (the trainer's post-block feature: the bf16-rounded mean of the three residual streams). Target t
/// is the model's t-th mixer (zero-based over the blocks of kind Gdp/Sdsa): its own mixer block, or the Kind::Mlp block
/// immediately after it when the pattern puts a `-` there (B-Line's block is the mixer and its attached ffn). -1 for a
/// target outside the model.
inline int dflash2_tap_block(const Geometry& g, int target_id) {
    if (target_id < 0) return -1;
    int mixers = 0;
    for (size_t bi = 0; bi < g.blocks.size(); ++bi) {
        if (g.blocks[bi].kind == Kind::Mlp) continue;
        if (mixers != target_id) {
            ++mixers;
            continue;
        }
        const size_t next = bi + 1;
        return (int) (next < g.blocks.size() && g.blocks[next].kind == Kind::Mlp ? next : bi);
    }
    return -1;
}
/// A batch draft's participants: `want[i]` is peer i's drafts after its readiness check (0: the slot drafts nothing). Writes
/// each live peer's index, ordered by its session id `sess[i]` (the batch pass's graph key is the active slot set, not the
/// round's order), to `order[0 .. n)`, and each peer's compact row to `row_of_peer[i]` (-1 when it is not in the pass).
/// `order` and `row_of_peer` hold `count` ints. Returns n.
inline int dflash2_batch_order(const int* sess, const int* want, int count, int* order, int* row_of_peer) {
    int n = 0;
    for (int i = 0; i < count; ++i) {
        row_of_peer[i] = -1;
        if (want[i] > 0) order[n++] = i;
    }
    for (int i = 1; i < n; ++i) {
        const int p = order[i], k = sess[p];
        int j = i;
        for (; j > 0 && sess[order[j - 1]] > k; --j) order[j] = order[j - 1];
        order[j] = p;
    }
    for (int r = 0; r < n; ++r) row_of_peer[order[r]] = r;
    return n;
}


}  // namespace basalt::models::mistral5
