// include/basalt/dflash2/dflash2.hpp - the DFlash 2 block drafter on the GPU (the pack's `dflash2` section,
// meta.dflash2; tools/convert/dflash2_attach.py).
//
// Its context is the target: for a few target layers (the taps), the next layer's block input (the hyper-connection
// read's mixed rows, before attention), per position, projected (fc over the taps side by side), normed (hidden_norm)
// and, per drafter layer, keyed (k_proj, k_norm, RoPE) and valued (v_proj) into that layer's ring of `window`
// positions.  A draft is one block of `block` rows at the positions pos .. pos + block - 1: the target's embedding of
// the anchor (the token at pos), then of the mask token.  Each sliding-window layer wraps its attention and its SwiGLU
// MLP in a two-tap grouped dynamic convolution along the block's rows (prepare on the normed input, finish on the
// sublayer's output); the attention reads the context and the block's own keys, causal over the block when the drafter
// is.  Rows 1 .. block - 1, normed (norm), are scored by the target's head: their top candidates (with the pack's int8 head, its
// 16 best rows per column on tensor cores without the logits, head_topk.hpp; the selector's softmax over a row's
// candidates does not change with the row's log-sum-exp, so their raw scores stand for their log probabilities), and the
// selector's rank-`rank` bilinear walk (candidate_path) picks one path through them, each draft with its chance.
//
// Projections run on the window gemm as the pack stores them: BF16 as in the checkpoint, or rounded by the converter (q,
// k, v, o and the MLP's NVFP4 planes, the others Q8_0, read as Q8 planes); drafts only, every draft is verified exactly.
// The head is the target's own.  With the pack's draft vocabulary (its mtp/draft_vocab: the base tier) the head scores
// only the listed tokens' rows and kCtxRows context rows, read from the target's head through an id map: the context
// rows hold the tokens the list lacks that the conversations used (each draft's anchor, a prompt's latest ones), the
// oldest replaced first.  The candidates are the best of those rows, each the value the whole head gives it, so a draft
// changes only where a token outside the scored rows would have been among them.  The selector's codebooks then keep the
// listed tokens' rows on the device and the whole tables in mapped host memory, read for the other tokens (the same
// values, so the same picks).  One ring set per session (a batch slot
// or the main sequence).  Every call runs on the stream it is given.
#pragma once

#include "basalt/kernels/q8_mma.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/dflash2/dflash2_vocab_map.hpp"


#include <algorithm>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {


inline void bind_batch_drawn_row(kernels::SamplerParams& sp, int t, int j, int n, const int32_t* tokens) {
    if (sp.n_drawn > 0 && j < sp.n_drawn && j + 1 < n && sp.q_ids && sp.q_p && sp.q_n > 0) {
        sp.n_drawn = 1;
        sp.drafts = tokens + t + 1;
        sp.q_ids += (size_t) j * sp.q_n;
        sp.q_p += (size_t) j * sp.q_n;
    } else {
        sp.n_drawn = sp.q_n = 0;
        sp.drafts = sp.q_ids = nullptr;
        sp.q_p = nullptr;
    }
}

/// What the drafter reads of the target's shape: the hidden width every projection is checked against, and the layer
/// count a target layer index must fall inside.
struct Dflash2TargetShape {
    int64_t n_embd = 0;
    int64_t n_layers = 0;
};

/// The target's output head and token embedding as the drafter reads them, filled in by the model that owns them
/// when it binds: where the head's rows sit in the form its kernel reads, the kernel that scores quantized rows
/// against them, and the one that gathers embedding rows.  A model's own head type stays its own.
struct Dflash2TargetView {
    const void* weights = nullptr;       ///< the head's rows for `logits` (null: the head has none)
    const uint8_t* i8_planes = nullptr;  ///< a row-scaled int8 head as bit planes (null: not that form)
    const float* i8_scales = nullptr;    ///< the int8 head's FP32 row scales, following its planes
    int type = -1;                       ///< the rows' stored type for the scoring kernel; -1 for the int8 head
    bool loaded = false;                 ///< the model's head holds its rows
    bool planes = false;                 ///< the rows are Q8_0 held as bit planes
    /// Scores `rows` quantized columns of `x_q8_1` against the head into `out` (n_in values a row, n_out rows).
    void (*logits)(const Dflash2TargetView& head, const void* x_q8_1, float* out, int n_in, int n_out, int rows,
                   void* stream) = nullptr;
    /// Gathers the embedding rows of `tokens` into `out`.
    void (*gather)(const int32_t* tokens, int64_t n_tok, float* out, void* stream) = nullptr;
};

struct Dflash2Config {
    int layers = 0, block = 0, mask_id = 0, window = 0, n_head = 0, n_kv = 0, head_dim = 0, ff = 0, conv_group = 0;
    int rank = 0, top_k = 0;
    bool causal = false;
    float theta = 0.0f, eps = 1e-6f;
    std::vector<int> targets;   ///< zero-based ids of the target layers it taps (each through the next layer's block input), in the fc's order
    /// meta.dflash2 of a pack, checked against the target's widths; false with `err` when it cannot run.
    static bool from_meta(const Json& meta, const Dflash2TargetShape& shape, uint64_t section_bytes, Dflash2Config& out,
                          std::string& err);
};

/// Whether a drafter's mask token lies in the target's vocabulary.
inline constexpr bool dflash2_mask_in_vocab(int64_t mask_id, int64_t n_vocab) {
    return mask_id >= 0 && mask_id < n_vocab;
}

/// Per-session ring floors: the lowest position a session's rings hold of its conversation. A restore or a prompt gap
/// Per-session ring floors: the lowest position a session's rings hold of its conversation. A restore sets a floor
/// to the restored position (it may lower an earlier one), a prompt gap raises it, a commit lowers it to its first row.
/// Guarded: the serving thread and the prompt-read thread share it.
class Dflash2Floors {
public:
    void assign(int sessions);
    void forget_before(int sess, int64_t pos);
    void skip_prompt_gap(int sess, int64_t tail);
    void commit(int sess, int64_t pos);
    int64_t attention_floor(int sess, int64_t pos) const;
    bool window_clear(int sess, int64_t pos, int64_t window) const;
    int64_t floor(int sess) const;

private:
    mutable std::mutex mu_;
    std::vector<int64_t> from_;
};

inline void Dflash2Floors::assign(int sessions) {
    std::lock_guard<std::mutex> g(mu_);
    from_.assign((size_t) std::max(sessions, 0), 0);
}
inline void Dflash2Floors::forget_before(int sess, int64_t pos) {
    std::lock_guard<std::mutex> g(mu_);
    if (sess >= 0 && (size_t) sess < from_.size()) from_[(size_t) sess] = std::max<int64_t>(pos, 0);
}
inline void Dflash2Floors::skip_prompt_gap(int sess, int64_t tail) {
    std::lock_guard<std::mutex> g(mu_);
    if (sess >= 0 && (size_t) sess < from_.size()) from_[(size_t) sess] = std::max(from_[(size_t) sess], tail);
}
inline void Dflash2Floors::commit(int sess, int64_t pos) {
    std::lock_guard<std::mutex> g(mu_);
    if (sess >= 0 && (size_t) sess < from_.size()) from_[(size_t) sess] = std::min(from_[(size_t) sess], pos);
}
inline int64_t Dflash2Floors::attention_floor(int sess, int64_t pos) const {
    std::lock_guard<std::mutex> g(mu_);
    return sess >= 0 && (size_t) sess < from_.size() ? std::min(from_[(size_t) sess], pos) : pos;
}
inline bool Dflash2Floors::window_clear(int sess, int64_t pos, int64_t window) const {
    std::lock_guard<std::mutex> g(mu_);
    if (sess < 0 || (size_t) sess >= from_.size()) return true;
    return !(from_[(size_t) sess] > 0 && pos - window < from_[(size_t) sess]);
}
inline int64_t Dflash2Floors::floor(int sess) const {
    std::lock_guard<std::mutex> g(mu_);
    return sess >= 0 && (size_t) sess < from_.size() ? from_[(size_t) sess] : 0;
}


class Dflash2Drafter {
public:
    Dflash2Drafter() = default;
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    /// The bytes `load` and `bind` place on the device for `sessions` sessions and windows of up to `window_rows` rows
    /// (weights, session 0's ring set, the lanes, the scratch of `sessions` batch slots, the head's top-k scratch for an
    /// int8 head of `head_bytes`); the other sessions' ring sets come on their first use (`rings_for`). `own_taps` false
    /// leaves out both lanes' tap buffers (a model that always passes its own taps as `taps_override`).
    static uint64_t plan_bytes(const Dflash2Config& c, const Dflash2TargetShape& shape, int sessions, int window_rows,
                               uint64_t section_bytes, uint64_t head_bytes, bool own_taps = true);
    /// Reads the section's weights to the current device and holds `sessions` sessions, session 0's ring set allocated
    /// (the others' on their first use, `rings_for`); `vocab`: the draft vocabulary (int32 ids), empty for none;
    /// `window_rows`: the most rows a verify window writes to lane 0's taps; `batch_window_rows`: the rows a full
    /// batch verify window takes (a batch draft sizes its block to a slot's share of it). `own_taps` false allocates no
    /// lane tap buffers (neither lane's device taps nor lane 1's mapped host taps) and keeps only the lanes' scratch.
    bool load(const FileRange& section, const FileRange& vocab, const Json& meta, const Dflash2TargetShape& shape, int sessions,
              int window_rows, int batch_window_rows, std::string& err, bool mapped_shared = false, bool own_taps = true);
    /// One session's ring set, in bytes as it is allocated (one allocation).
    uint64_t ring_set_bytes() const { return ring_set_bytes(c_); }
    /// The same from the drafter's config alone (--gpu-plan counts it).
    static uint64_t ring_set_bytes(const Dflash2Config& c);
    /// A ring's cells: a window and a block past it, so a block's own cells never cover a position the window still reads.
    static int64_t ring_cells(const Dflash2Config& c) { return c.window + 64; }
    /// Session `sess` holds its ring set.
    bool has_rings(int sess) const { return sess >= 0 && (size_t) sess < rings_.size() && rings_[(size_t) sess][0].k != nullptr; }
    /// Allocates session `sess`'s ring set, zeroed before it returns, unless it holds one; on failure nothing is held. The
    /// caller makes room for it first (the server counts it against the expert cache); commit, commit_window, draft and
    /// draft_batch refuse a session without one.
    bool rings_for(int sess, std::string& err);
    /// A slot copy leaves its drafter's rings behind. Start attention at the copied position; 0 clears the floor.
    void forget_before(int sess, int64_t pos);
    /// Keep a copied slot's history contiguous when a prompt chunk only commits its tail.
    void skip_prompt_gap(int sess, int64_t tail);
    /// The target's head and embedding, as the view the model that owns them builds it, and the vocabulary it scores.
    bool bind(const Dflash2TargetView& target, int64_t n_vocab, std::string& err);
    /// The device bytes `bind` allocates after a `load` of this config, draft vocabulary and `sessions`, for a head of
    /// this kind (`head_i8`) and `n_vocab` rows: the int8 head's top-k scratch, or the logits and their log-prob scratch.
    /// From the pack and the flags alone: the start sizes its expert cache beside it, and --gpu-plan counts it.
    static uint64_t bind_bytes(const Dflash2Config& c, const FileRange& vocab, int64_t n_embd, int sessions, bool head_i8,
                               int64_t n_vocab);
    /// A request's prompt: its latest tokens the list lacks take context rows (with a draft vocabulary).
    void note_prompt(const int32_t* ids, int64_t n);
    bool on() const { return w_ != nullptr; }
    const Dflash2Config& config() const { return c_; }
    int drafts() const { return c_.block - 1; }

    /// The taps: [tap_rows(lane)][targets][n_embd] device-accessible fp32, one set a lane: lane 0 the windows' (the serving
    /// thread's drafts; a window's rows), lane 1 the prompt reads' (kTapRows rows of a chunk; a read may run beside other
    /// slots' windows).  Row r's tap of target slot k is at taps(lane) + (r * targets + k) * n_embd.
    static constexpr int kTapRows = 2048;
    static constexpr int kLane1Chunk = 256;
    // A prompt keeps all its taps even when a commit processes only a slice at a time.
    struct TapLayout {
        int rows, scratch_rows;
        uint64_t device_bytes(int64_t ld, bool mapped = false) const {
            return mapped ? 0 : (uint64_t) rows * ld * sizeof(float);
        }
    };
    static constexpr TapLayout prompt_taps() { return {kTapRows, kLane1Chunk}; }
    float* taps(int lane) const { return lane_[lane].taps; }
    int tap_rows(int lane) const { return lane_[lane].rows; }
    int64_t tap_ld() const { return (int64_t) c_.targets.size() * n_embd_; }
    /// The tap slot that reads completed layer `l`, or -1.
    int tap_slot(int64_t l) const;

    /// Context: tap rows [row0, row0 + n) of `lane` are positions pos .. pos + n - 1 of session `sess`.  Lane 1 runs on the
    /// drafter's own stream and returns once it has run.
    bool commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err,
                const float* taps_override = nullptr);
    /// commit(0, sess, 0, n, ...) on the drafter's early stream once `after` has fired (a solo window's taps), and work
    /// queued on `s` from now on waits for it.  The window's rejected rows land at positions the next draft's block
    /// writes before it reads them (pos + kept onwards, fewer than a block), so a window's rows commit before the host
    /// knows how many it keeps.
    bool commit_after(cudaEvent_t after, int sess, int n, int64_t pos, cudaStream_t s, std::string& err);
    /// A batch window's context on lane 0 at once: slot i's tap rows [row0[i], row0[i] + n[i]) are positions pos[i] ..
    /// of session sess[i].  One pass of the projections over the window's rows (each row's result is its own, so the
    /// same as `commit` slot by slot), then each slot's rows into its rings.
    bool commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count, cudaStream_t s,
                       std::string& err, const float* taps_override = nullptr);
    /// A block from `anchor` at `pos` for session `sess`: its drafts land in pinned memory, read by `take` once `s` has run.
    /// When `draw` is non-null with temperature > 0, draws drafts from softmax(score / draw->temperature) and writes the
    /// exact top-k proposal distribution and tokens into the dedicated solo bank.
    bool draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err,
               const kernels::CandidateDraw* draw = nullptr);
    static constexpr int kBatchSlots = 64;
    static size_t bank_offset(int bank, int drafts, int top_k) { return (size_t) bank * drafts * top_k; }
    const int32_t* slot_q_ids_dev(int sess, int out_bank = 0) const {
        return q_ids_bank_[mapped_shared_ ? (out_bank & 1) : 0] + bank_offset(sess, drafts(), c_.top_k);
    }
    const float* slot_q_p_dev(int sess, int out_bank = 0) const {
        return q_p_bank_[mapped_shared_ ? (out_bank & 1) : 0] + bank_offset(sess, drafts(), c_.top_k);
    }
    const int32_t* solo_ids_dev() const { return solo_ids_; }
    const int32_t* solo_q_ids_dev() const { return slot_q_ids_dev(kBatchSlots, 0); }
    const float* solo_q_p_dev() const { return slot_q_p_dev(kBatchSlots, 0); }
    static void bind_draw_bank(kernels::CandidateDraw& draw, const int* sess, int i, int drafts, int top_k, int32_t* ids, float* p) {
        const size_t off = bank_offset(sess ? sess[i] : kBatchSlots, drafts, top_k);
        draw.q_ids = draw.temperature > 0.0f ? ids + off : nullptr;
        draw.q_p = draw.temperature > 0.0f ? p + off : nullptr;
    }
    /// The last draft's tokens and chances (block - 1 of them, at most max_n); syncs `s`.
    bool take(cudaStream_t s, int32_t* ids, float* conf, int max_n, int& out_n, std::string& err);
    static bool batch_plan_valid(const int* sess, int count) {
        if (count < 1 || count > kBatchSlots) return false;
        bool seen[kBatchSlots] = {};
        for (int i = 0; i < count; ++i) {
            if (sess[i] < 0 || sess[i] >= kBatchSlots || seen[sess[i]]) return false;
            seen[sess[i]] = true;
        }
        return true;
    }
    /// The slots one pass takes: the projections' activation quantize holds at most kPassRows rows (a block each).
    static constexpr int kPassRows = 320;
    static int pass_slots(int block) { return std::max(1, std::min(kBatchSlots, kPassRows / block)); }
    /// The block a batch draft of `count` slots runs: the rows a slot's window takes in a full round (the anchor and its drafts),
    /// plus the anchor's own row, never more than the pack's block.
    int batch_block(int count) const;
    /// Each session drafts from anchor[i] at pos[i] using its own rings and proposal bank sess[i].
    /// Passes stage readbacks in compact launch order without waiting between passes.
    bool draft_batch(const int* sess, const int32_t* anchor, const int64_t* pos, int count, cudaStream_t s, std::string& err,
                     const kernels::CandidateDraw* draws = nullptr, int out_bank = 0);
    uint64_t launch_gen() const { return launch_gen_; }
    /// Read compact row i of launch gen. Its first read waits for the entire batch.
    bool take_batch(uint64_t gen, int i, cudaStream_t s, int32_t* ids, float* conf, int max_n, int& out_n, std::string& err);

    double ms_draft = 0;
    int64_t rounds = 0;

private:
    /// A projection as the window gemm reads it: BF16 rows, Q8 planes or NVFP4 planes (`scale` its FP32 multiplier).
    struct Mat {
        const uint8_t* w = nullptr;
        const float* scale = nullptr;
        kernels::wgemm::Format fmt = kernels::wgemm::Format::Bf16;
    };
    struct Layer {
        Mat q, k, v, o, gate, up, down, conv_a, conv_f;
        float *attn_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *base_a = nullptr, *base_f = nullptr;
    };
    struct Ring { uint16_t *k = nullptr, *v = nullptr; };
    // many rows of a Q8 projection take q8_mma.hpp's tiles, picked from `table`
    void gemm(const Mat* const* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act, int T,
              const kernels::wgemm::Workspace& ws, cudaStream_t s,
              kernels::q8mma::Table table = kernels::q8mma::Table::Split) const;
    void* dev(size_t bytes, bool& ok);
    /// One pass of draft_batch: its sessions are slots out0 .. out0 + count - 1 of the call.
    bool draft_pass(const int* sess, const int32_t* anchor, const int64_t* pos, int count, int out0, cudaStream_t s,
                    std::string& err, const kernels::CandidateDraw* draws = nullptr, int out_bank = 0);
    bool emit_draft_pass(const int* sess, const int64_t* pos, int count, int out0, bool use_pos_dev, cudaStream_t s, std::string& err);
    bool retire_scratch(std::string& err);
    void destroy_batch_graphs();
    void pre_attn(int l, cudaStream_t s);    // layer l from its input up to q, k and v
    void post_attn(int l, cudaStream_t s);   // layer l from its attention's output to its output
    void head_pick(cudaStream_t s, const kernels::CandidateDraw* draw_in);   // the head's candidates and the path through them
    void part(int k, cudaStream_t s, const kernels::CandidateDraw* draw_in = nullptr);
    void run_part(int k, cudaStream_t s);

    Dflash2Config c_;
    int64_t n_embd_ = 0, n_vocab_ = 0, cap_ = 0;
    std::vector<void*> allocs_;
    uint8_t* w_ = nullptr;   // the section's bytes on the device
    Mat fc_, sel_h_;
    const uint16_t *pred_ = nullptr, *succ_ = nullptr;   // the selector's codebooks on the device, or their listed rows
    // with a draft vocabulary: token id's row of pred_ / succ_ (-1: read from the whole tables in mapped host memory)
    const int32_t* col_of_ = nullptr;
    const uint16_t *pred_all_ = nullptr, *succ_all_ = nullptr;   // the whole tables' device view
    void *pred_host_ = nullptr, *succ_host_ = nullptr;           // pinned
    void* lane1_taps_host_ = nullptr;   // mapped pinned host taps for lane 1
    bool map_selector_codebooks(const uint16_t* pred, const uint16_t* succ, size_t bytes);
    bool shortlist_selector(const uint16_t* pred, const uint16_t* succ, const std::vector<int32_t>& listed,
                            std::string& err);
    float *hidden_norm_ = nullptr, *norm_ = nullptr;
    std::vector<Layer> L_;
    std::vector<std::vector<Ring>> rings_;   // [session][layer]
    Dflash2Floors floors_;               // [session] the lowest position its rings hold of its conversation
    Dflash2TargetView target_;   // the bound head and embedding (the model's view at bind)
    bool target_bound_ = false;  // bind reached this far; the drafts refuse without it
    // scratch: a lane's taps and commit buffers, lane 0's also the draft's
    struct Lane {
        int rows = 0;          // tap rows capacity
        int scratch_rows = 0;  // per-call scratch rows (chunked when < rows)
        int kv_rows = 0;   // rows of kb and vb
        float* taps = nullptr;
        void* act = nullptr;   // bf16 rows for the window gemm: `rows` x (targets * n_embd), lane 0's also a draft's rows
        float *ctx = nullptr, *kb = nullptr, *vb = nullptr;   // kb / vb: the K and V rows of kv_layers' layers at once
        int32_t* pos3 = nullptr;
        int32_t* h_pos = nullptr;   // pinned, a ring of kStages * scratch_rows rows
        int64_t at = 0;
        kernels::wgemm::Workspace ws;
    };
    static constexpr int kStages = 4;
    Lane lane_[2];
    int kv_layers(const Lane& ln, int T) const;
    void kv_project(Lane& ln, int T, int l0, int l1, cudaStream_t s) const;
    cudaStream_t own_ = nullptr;   // lane 1's stream
    cudaStream_t early_ = nullptr;   // commit_after's
    cudaEvent_t early_done_ = nullptr;
    void* act_ = nullptr;
    void head_logits(const void* x_q8_1, int rows, cudaStream_t s);
    float *xn_ = nullptr, *kb_ = nullptr, *vb_ = nullptr;
    float *x_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *qo_ = nullptr, *tmp_ = nullptr;
    float *g_ = nullptr, *u_ = nullptr, *att_scr_ = nullptr, *logits_ = nullptr, *lp_ = nullptr, *lp_scr_ = nullptr;
    float* selh_ = nullptr;
    float* mask_x_ = nullptr;   // the mask token's embedding, rows 1 .. block - 1 of every solo draft's input
    bool mask_x_set_ = false;   // mask_x_ holds the bound embedding's rows (load and bind clear it)
    float* pairs_ = nullptr;    // candidate_path's pair scores
    void* hq_ = nullptr;
    void* topk_scr_ = nullptr;   // the int8 head's top-k scratch (head_topk.hpp; a pack with the head_i8 section)
    const uint8_t* i8_planes_ = nullptr;   // the int8 head as bit planes (the bound view's i8_planes)
    const float* i8_scales_ = nullptr;
    // the draft vocabulary: position p of the head's list is token map[p]: the base list, the context rows (a ring), -1 padding
    FileRange vocab_;
    Dflash2VocabMap vocab_map_;
    static constexpr int kOutBanks = 2;
    bool mapped_shared_ = false;
    void* solo_ids_host_ = nullptr;
    void* ids_host_[kOutBanks] = {};
    void* q_ids_host_[kOutBanks] = {};
    void* q_p_host_[kOutBanks] = {};
    int32_t* ids_bank_[kOutBanks] = {};
    int32_t* q_ids_bank_[kOutBanks] = {};
    float* q_p_bank_[kOutBanks] = {};
    cudaEvent_t lane0_ev_ = nullptr;
    bool lane0_ev_recorded_ = false;
    int32_t *tok_ = nullptr, *picks_ = nullptr, *ids_ = nullptr;
    int32_t* solo_ids_ = nullptr;
    int32_t* q_ids_ = nullptr;   // [physical slots + solo][block-1][top_k]
    float* q_p_ = nullptr;
    kernels::CandidateDraw* d_draws_ = nullptr;   // [kBatchSlots] per-slot CandidateDraw on device
    kernels::CandidateDraw* h_draws_ = nullptr;   // pinned host staging for d_draws_
    int64_t sel_rows_ = 0;
    float* conf_ = nullptr;
    int32_t *h_meta_ = nullptr, *h_ids_ = nullptr;   // pinned
    float* h_conf_ = nullptr;
    int64_t att_cells_ = 0;
    int rows_max_ = 0;          // the rows the draft scratch holds (block x batch slots)
    int blk_ = 0;               // the block of the batch draft in flight (batch_block), its drafts blk_ - 1 a slot
    int batch_window_rows_ = 0; // the rows a full batch window takes; a batch draft sizes its block to a slot's share
    uint64_t launch_gen_ = 0;
    int batch_count_ = 0;
    bool batch_synced_ = true, batch_failed_ = false, scratch_in_flight_ = false;
    cudaStream_t scratch_stream_ = nullptr;
    // per-slot-set CUDA graph capture for draft_batch (--exp df_batch_graph=1, default on)
    bool df_batch_graph_on_ = true;
    bool batch_warmed_ = false;
    struct BatchGraph {
        std::vector<int> key;   // [out0, sess[0..count-1]]
        cudaGraphExec_t exec = nullptr;
        bool tried = false;
    };
    std::vector<BatchGraph> batch_graphs_;
    std::vector<cudaGraphExec_t> parts_;   // a draft's parts between its attention calls, as graphs
    bool graphs_ = true;
};

}  // namespace basalt::core
