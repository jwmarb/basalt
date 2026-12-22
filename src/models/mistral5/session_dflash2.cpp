// src/models/mistral5/session_dflash2.cpp - a Mistral 5 session's DFlash 2 block drafter hooks (--drafter dflash2): the
// virtual draft hooks' dispatch, the captured taps committed as the drafter's context, and one session's draft per window.
#include "models/mistral5/session_internal.hpp"

#include "basalt/dflash2/dflash2.hpp"

#include <algorithm>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {

// The virtual draft hooks: the block drafter when --drafter dflash2, else the MTP block's chain (session_mtp.cpp).
model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    if (m_.dflash2_active()) return dflash2_draft_begin(anchor, pos, n);
    return mtp_draft_begin(anchor, pos, n);
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) {
    if (m_.dflash2_active()) return dflash2_draft_end(ids, conf, max_n, n, need);
    return mtp_draft_end(ids, conf, max_n, n, need);
}

model::Result Session::draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                                   int count) {
    if (m_.dflash2_active()) return dflash2_draft_batch(peers, anchors, pos, n, count);
    return mtp_draft_batch(peers, anchors, pos, n, count);
}

// After a window: the rows it keeps join the drafter's rings (lane 0 holds the window's rows from row 0). A batch window's
// sessions each hold their own segment's rows at row 0, so the same per-session commit serves both.
model::Result Session::decode_kept(model::ModelSession* const* sessions, const int* kept, int n) {
    if (!m_.dflash2_active()) return {};
    for (int i = 0; i < n; ++i) {
        Session* s = dynamic_cast<Session*>(sessions[i]);
        if (!s) return {model::Status::Error, "mistral5: a kept-row peer is not a mistral5 session"};
        if (!s->m_.dflash2_active() || s->win_rows_ <= 0 || s->df_win_committed_) continue;
        if (kept[i] < 0 || kept[i] > s->win_rows_)
            return {model::Status::Error, "mistral5: a kept row count out of range for the block drafter"};
        if (kept[i] == 0) continue;
        std::string err;
        if (!s->df_commit_lane0(kept[i], s->win_pos_, err)) return {model::Status::Error, "mistral5: " + err};
    }
    return {};
}

bool Session::df_rings(std::string& err) {
    return !m_.dflash2_active() || m_.dflash2().rings_for(df_sess_, err);
}

bool Session::df_commit_lane0(int n, int64_t pos, std::string& err) {
    if (!m_.dflash2_active() || n <= 0) return true;
    if (!df_rings(err)) return false;
    if (!m_.dflash2().commit(0, df_sess_, 0, n, pos, stream_, err, df_taps_)) return false;
    df_ctx_end_ = pos + n;
    df_win_committed_ = true;
    return true;
}

bool Session::df_commit_prompt(int64_t tail, int nt, bool gap, std::string& err) {
    if (!m_.dflash2_active() || nt <= 0) return true;
    if (!df_rings(err)) return false;
    // lane 1 commits on the drafter's own stream: the taps' writes on this session's stream must have run first
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "mistral5: the prompt stream failed before its taps' commit";
        return false;
    }
    if (gap) m_.dflash2().skip_prompt_gap(df_sess_, tail);
    if (!m_.dflash2().commit(1, df_sess_, 0, nt, tail, stream_, err, df_taps_ + (int64_t) kTapWindowRows * df_ld_))
        return false;
    df_ctx_end_ = tail + nt;
    return true;
}

model::Result Session::dflash2_draft_ready(int64_t pos, int& n) {
    df_pending_ = 0;
    df_batch_i_ = -1;
    df_batch_gen_ = 0;
    if (!m_.dflash2_active())
        return {model::Status::NotImplemented, "mistral5: the dflash2 drafter is off"};
    n = std::min(n, m_.dflash2_drafts());
    if (n < 1 || pos < 1 || pos + n > m_.context() || !ensured(pos + n).ok()) {
        n = 0;
        return {};
    }
    std::string err;
    if (!prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
    if (!df_rings(err)) return {model::Status::Error, "mistral5: " + err};
    // settle consumes the last window, committing its kept rows when decode_kept did not run (the generate path, a save)
    if (stale_ || !settle(pos, err)) n = 0;   // the next window reports what is wrong; no state for the row before the anchor
    if (n == 0) return {};
    if (df_ctx_end_ < pos) n = 0;             // the drafter never saw the row before the anchor
    return {};
}

model::Result Session::dflash2_draft_begin(int32_t anchor, int64_t pos, int n) {
    if (model::Result r = dflash2_draft_ready(pos, n); !r.ok() || n == 0) return r;
    std::string err;
    if (!df_rings(err)) return {model::Status::Error, "mistral5: " + err};
    if (!m_.dflash2().draft(df_sess_, anchor, pos, stream_, err))
        return {model::Status::Error, "mistral5: " + err};
    df_pending_ = n;
    return {};
}

model::Result Session::dflash2_draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    n = 0;
    if (!m_.dflash2_active())
        return {model::Status::NotImplemented, "mistral5: the dflash2 drafter is off"};
    if (df_pending_ == 0) return {};
    std::string err;
    int out_n = 0;
    const int cap = std::max(0, std::min(max_n, df_pending_));
    if (df_batch_gen_ != 0) {   // a batch pass (dflash2_draft_batch): this slot's compact row of its launch
        const uint64_t gen = std::exchange(df_batch_gen_, 0);
        const int row = std::exchange(df_batch_i_, -1);
        if (!m_.dflash2().take_batch(gen, row, stream_, ids, conf, cap, out_n, err)) {
            df_pending_ = 0;
            return {model::Status::Error, "mistral5: " + err};
        }
        n = std::max(0, std::min(out_n, max_n));
        df_pending_ = 0;
        return {};
    }
    if (!m_.dflash2().take(stream_, ids, conf, cap, out_n, err)) {
        df_pending_ = 0;
        return {model::Status::Error, "mistral5: " + err};
    }
    n = std::max(0, std::min(out_n, max_n));
    df_pending_ = 0;
    return {};
}

model::Result Session::dflash2_draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos,
                                           const int* n, int count) {
    if (count <= 1) return model::ModelSession::draft_batch(peers, anchors, pos, n, count);
    // every peer's readiness check first (it settles its last window and ensures its rings), then one pass of the live
    // ones: a peer that asks for no drafts takes no row and its draft_end reports n = 0
    std::vector<int> sess((size_t) count), want((size_t) count), order((size_t) count), row_of_peer((size_t) count);
    for (int i = 0; i < count; ++i) {
        Session* s = static_cast<Session*>(peers[i]);
        int k = n[i];
        if (model::Result r = s->dflash2_draft_ready(pos[i], k); !r.ok()) return r;
        sess[(size_t) i] = s->df_sess_;
        want[(size_t) i] = k;
    }
    const int nd = dflash2_batch_order(sess.data(), want.data(), count, order.data(), row_of_peer.data());
    if (nd == 0) return {};
    if (nd > core::Dflash2Drafter::kBatchSlots)
        return {model::Status::Error, "mistral5: the block drafter batches at most " +
                                         std::to_string(core::Dflash2Drafter::kBatchSlots) + " sessions"};
    std::vector<int> sb((size_t) nd);
    std::vector<int32_t> an((size_t) nd);
    std::vector<int64_t> ps((size_t) nd);
    for (int r = 0; r < nd; ++r) {
        const int i = order[(size_t) r];
        sb[(size_t) r] = sess[(size_t) i];
        an[(size_t) r] = anchors[i];
        ps[(size_t) r] = pos[i];
    }
    if (!core::Dflash2Drafter::batch_plan_valid(sb.data(), nd))
        return {model::Status::Error, "mistral5: the block drafter refuses the batch's sessions"};
    std::string err;
    // every session runs on the model's one stream, so the pass is ordered with its commits on this session's
    if (!m_.dflash2().draft_batch(sb.data(), an.data(), ps.data(), nd, stream_, err))
        return {model::Status::Error, "mistral5: " + err};
    const uint64_t gen = m_.dflash2().launch_gen();   // the draft_end of each live peer reads its compact row of it
    for (int i = 0; i < count; ++i) {
        if (row_of_peer[(size_t) i] < 0) continue;
        Session* s = static_cast<Session*>(peers[i]);
        s->df_pending_ = want[(size_t) i];
        s->df_batch_i_ = row_of_peer[(size_t) i];
        s->df_batch_gen_ = gen;
    }
    return {};
}

}  // namespace basalt::models::mistral5
