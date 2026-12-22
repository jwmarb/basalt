// src/models/mistral5/session_dflash2_taps.cpp - the DFlash 2 target taps of a Mistral 5 session: their target slots,
// the post-block stream-mean capture and a batch window's per-segment writes. Off unless --drafter dflash2: the session
// holds no tap buffer and every entry point returns at once.
#include "models/mistral5/session_internal.hpp"

#include <algorithm>

namespace basalt::models::mistral5 {

void Session::dflash2_init_taps(int df_targets) {
    df_ld_ = 0;
    df_slots_ = 0;
    df_ref_.clear();
    if (df_targets <= 0 || !df_taps_) return;
    const auto& targets = m_.dflash2_config().targets;
    df_slots_ = std::min(df_targets, (int) targets.size());
    df_ld_ = (int64_t) df_slots_ * g_.n_embd;
    df_ref_.reserve((size_t) df_slots_);
    for (int k = 0; k < df_slots_; ++k) df_ref_.push_back(dflash2_tap_block(g_, targets[(size_t) k]));
}

// A block's final write has been applied to the streams: every target slot that captures after this block takes the
// mean of the three streams (rounded to bf16) as the trainer's post-block feature. A window's or a prompt chunk's
// `tap` slice goes to this session's buffer (lane 0 or 1; a prompt pass's chunks write their own rows of the lane); a
// batch window's rows go to each segment's own session buffer (lane 0).
void Session::df_capture_block(const float* streams, int block, int rows, bool window, TapSlice tap) {
    if (!df_taps_ || !streams || block < 0 || rows <= 0) return;
    const int E = g_.n_embd;
    if (segs_.empty()) {
        const int lane = window ? 0 : 1;
        const int lane_rows = lane == 0 ? kTapWindowRows : kTapPromptRows;
        if (tap.count <= 0 || tap.first < 0 || tap.first + tap.count > rows || tap.dst < 0 ||
            tap.dst + tap.count > lane_rows)
            return;
        for (int k = 0; k < df_slots_; ++k) {
            if (df_ref_[(size_t) k] != block) continue;
            float* dst = dflash2_tap_slot_ptr(df_taps_, df_ld_, lane, k, E) + (int64_t) tap.dst * df_ld_;
            streams_mean(streams + (size_t) tap.first * kStreams * E, tap.count, E, dst, df_ld_, 0, stream_);
        }
        return;
    }
    for (int k = 0; k < df_slots_; ++k) {
        if (df_ref_[(size_t) k] != block) continue;
        for (const Seg& sg : segs_) {
            if (!sg.s->df_taps_) continue;
            streams_mean(streams + (size_t) sg.row0 * kStreams * E, sg.rows, E,
                         dflash2_tap_slot_ptr(sg.s->df_taps_, sg.s->df_ld_, 0, k, E), sg.s->df_ld_, 0, stream_);
        }
    }
}

}  // namespace basalt::models::mistral5
