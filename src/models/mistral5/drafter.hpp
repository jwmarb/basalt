// src/models/mistral5/drafter.hpp - the --drafter flag's choice for Mistral 5 and its checks: free of the runtime, so a
// host test can check the parse and the refusals without a GPU or a pack file.
#pragma once

#include <string>
#include <algorithm>

namespace basalt::models::mistral5 {

/// The drafter --drafter selects. Mtp is the default and today's path; Dflash2 picks the pack's dflash2 section.
enum class Drafter { Mtp, Dflash2 };

/// The verify window without --spec: the MTP block's anchor and three drafts.
inline constexpr int kMtpSpec = 4;
/// The verify window without --spec when --drafter dflash2 is given: the anchor and two drafts, the fastest window measured
/// on the chat prompt.
inline constexpr int kDflash2Spec = 3;

/// The most drafts a dflash2 window verifies: the drafter's block offers 15 (its 16 rows less the anchor) and one
/// anchor row plus these fit a decode window's kRows (16) rows. Static-asserted against kRows - 1 in model.cpp.
inline constexpr int kMaxDflash2Drafts = 15;

/// The drafts a dflash2 window offers for --spec: --spec minus the anchor row, capped at the drafter's own drafts (its
/// block less the anchor row) and at a decode window's draft rows (kMaxDflash2Drafts). 0 when --spec turns drafting off.
inline int dflash2_drafts_for_spec(int spec, int drafter_drafts) {
    const int cap = std::min(drafter_drafts, kMaxDflash2Drafts);
    return spec >= 2 && cap > 0 ? std::min(spec - 1, cap) : 0;
}


/// Whether --drafter dflash2 runs the block drafter: --spec 2 or more, as the MTP block needs.
inline bool dflash2_runs(Drafter mode, int spec) { return mode == Drafter::Dflash2 && spec >= 2; }

/// Whether the pack's MTP block loads: --spec 2 or more, and no active dflash2 drafter beside it.
inline bool mtp_runs(int mtp_layers, int spec, bool dflash2_active) { return mtp_layers > 0 && spec >= 2 && !dflash2_active; }
/// The mode a --drafter word selects: "" (unset) and "mtp" are Mtp, "dflash2" is Dflash2. False with `err` for any
/// other word ("dmtp" is Qwen4's; Mistral 5 has no dmtp section).
inline bool parse_drafter(const std::string& word, Drafter& mode, std::string& err) {
    if (word.empty() || word == "mtp") {
        mode = Drafter::Mtp;
        return true;
    }
    if (word == "dflash2") {
        mode = Drafter::Dflash2;
        return true;
    }
    if (word == "dmtp") {
        err = "--drafter dmtp: Mistral 5 has no dmtp drafter (use mtp or dflash2)";
        return false;
    }
    err = "--drafter " + word + ": Mistral 5 takes mtp or dflash2";
    return false;
}

/// The --drafter checks that need no pack: --draft-vocab and the cards. `gpu_mode` is --gpu-mode as given (empty: one
/// card). Empty return: accepted; otherwise the error line.
inline std::string check_drafter_flags(Drafter mode, bool draft_vocab_given, const std::string& gpu_mode) {
    if (mode != Drafter::Dflash2) return {};
    if (draft_vocab_given)
        return "--drafter dflash2: --draft-vocab does not apply (the DFlash 2 head scores the whole vocabulary)";
    const std::string::size_type b = gpu_mode.find_first_not_of(" \t");
    if (b != std::string::npos)
        return "--drafter dflash2: the dflash2 drafter runs on one card only (no --gpu-mode peer, split or tensor)";
    return {};
}

/// The verify window --spec defaults to when not given.
inline int default_spec(Drafter mode) { return mode == Drafter::Dflash2 ? kDflash2Spec : kMtpSpec; }

/// The --drafter checks against the pack's sections (Mistral5Model::plan). `word` is --drafter as given (empty: unset,
/// which keeps today's behaviour with or without an MTP block); `pack` names the model file in the error.
inline std::string check_drafter_pack(const std::string& word, int mtp_layers, bool has_dflash2, const std::string& pack) {
    if (word == "dflash2")
        return has_dflash2 ? std::string()
                           : "--drafter dflash2: " + pack + " has no dflash2 section; add one with convert.py --drafter DIR --into PACK";
    if (word == "mtp" && mtp_layers <= 0) return "--drafter mtp: " + pack + " has no MTP block";
    return {};
}

}  // namespace basalt::models::mistral5
