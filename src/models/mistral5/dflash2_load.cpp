// src/models/mistral5/dflash2_load.cpp - a Mistral 5 pack's dflash2 section: the shared DFlash 2 core's parse against
// the model's geometry, its byte plan, the tensors to the main card, and (--drafter dflash2) its head and embedding view.
#include "models/mistral5/model.hpp"

#include "basalt/dflash2/dflash2.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"

#include <algorithm>

namespace basalt::models::mistral5 {
namespace {

// The embedding gather has no context pointer: bind sets the table and width for the kernel callback.
const uint16_t* g_embed_table = nullptr;
int64_t g_embed_width = 0;

// The drafter's logits callback: this model's MXFP8 head (type 46) over q8_1 activations.
void dflash2_head_logits(const core::Dflash2TargetView& h, const void* x_q8_1, float* out, int n_in, int n_out, int rows,
                         void* stream) {
    basalt::kernels::native_mxfp8_mmvq(h.weights, x_q8_1, out, n_in, n_out, rows, stream);
}

void dflash2_embed_rows(const int32_t* tokens, int64_t n_tok, float* out, void* stream) {
    embed_rows(g_embed_table, tokens, (int) n_tok, (int) g_embed_width, out, stream);
}

}  // namespace

bool Mistral5Model::load_dflash2(int window_rows, int batch_window_rows, std::string& err) {
    const Geometry& g = pack_.geo;
    // n_layers counts the mixers, not the blocks: meta.dflash2's target_layers index the mixers (the converter
    // counts them the same way) and dflash2_target_ok checks every id against it, x < n_layers - 1. The pack's
    // block_count is every sublayer (72); the mixers are 40 of them. Pass n_mixers + 1 so the last mixer
    // (n_mixers - 1) is accepted and id n_mixers is refused.
    int n_mixers = 0;
    for (const Block& b : g.blocks)
        if (b.kind == Kind::Gdp || b.kind == Kind::Sdsa) ++n_mixers;
    const core::Dflash2TargetShape shape{g.n_embd, n_mixers + 1};

    core::Dflash2Config c;
    if (!core::Dflash2Config::from_meta(pack_.file.meta(), shape, pack_.dflash2.bytes, c, err)) return false;

    // the sessions the start runs (--drafter dflash2), else the one session the MTP path loaded with
    const int sessions = dflash2_active_ ? std::max(1, flags_.sessions) : 1;
    // the bytes the load places: a session's ring set and a batch window per session, the lanes sized by the window's
    // rows (the model's real batch rows or a session window's), and the head's scratch bind plans for this MXFP8 head
    // (the logits and their log-prob scratch; plan_bytes's head_bytes term is the int8 top-k form, which this head is not)
    const uint64_t bind = dflash2_active_ ? core::Dflash2Drafter::bind_bytes(c, core::FileRange{}, g.n_embd, sessions,
                                                                              false, g.n_vocab)
                                          : 0;
    const uint64_t planned = core::Dflash2Drafter::plan_bytes(c, shape, sessions, window_rows, pack_.dflash2.bytes, 0, false) + bind;
    // This model never reads the drafter's own lane tap buffers: it always passes the session's taps as taps_override.
    if (!dflash2_.load(pack_.dflash2, core::FileRange{}, pack_.file.meta(), shape, sessions, window_rows, batch_window_rows,
                       err, false, false))
        return false;
    basalt::log::info("basalt mistral5", "block drafter: %d layers, %.0f MiB of the section, %.0f MiB planned on the device",
                      c.layers, (double) pack_.dflash2.bytes / 1048576.0, (double) planned / 1048576.0);
    return !dflash2_active_ || bind_dflash2(err);
}

// The target head (MXFP8) and embedding (BF16 table, mapped host memory or VRAM), as the drafter's view reads them.
bool Mistral5Model::bind_dflash2(std::string& err) {
    const Geometry& g = pack_.geo;
    if (!dflash2_.on()) {
        err = "dflash2: the pack's dflash2 section is not loaded";
        return false;
    }
    g_embed_table = embd_dev_;
    g_embed_width = g.n_embd;
    core::Dflash2TargetView v;
    v.loaded = head_.w != nullptr && head_.rows == g.n_vocab && head_.K == g.n_embd;
    v.weights = head_.w;
    v.type = kTypeMxfp8;
    v.planes = false;
    v.logits = &dflash2_head_logits;
    v.gather = embd_dev_ != nullptr ? &dflash2_embed_rows : nullptr;
    return dflash2_.bind(v, g.n_vocab, err);
}

}  // namespace basalt::models::mistral5
