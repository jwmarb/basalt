// tests/models/mistral5/dflash2_flags_test.cpp - Mistral 5's --drafter flag (mtp or dflash2): the parse, the refusals
// (dmtp, --draft-vocab beside dflash2, a non-single-card gpu mode, a pack without the dflash2 section and one without
// an MTP block), and the --spec default (4 with MTP, 3 with dflash2). The checks live in models/mistral5/drafter.hpp so
// this runs on the host with no GPU and no pack file.
#include "models/mistral5/drafter.hpp"

#include <cstdio>
#include <string>

using namespace basalt::models::mistral5;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    std::string err;
    Drafter mode = Drafter::Dflash2;

    // the parse: unset and mtp both take today's path, dflash2 the block drafter; dmtp is Qwen4's
    check(parse_drafter("", mode, err) && mode == Drafter::Mtp, "unset --drafter is mtp");
    check(parse_drafter("mtp", mode, err) && mode == Drafter::Mtp, "mtp parses");
    check(parse_drafter("dflash2", mode, err) && mode == Drafter::Dflash2, "dflash2 parses");
    err.clear();
    check(!parse_drafter("dmtp", mode, err) && err.find("dmtp") != std::string::npos, "dmtp is refused, naming it");
    err.clear();
    check(!parse_drafter("bogus", mode, err) && err.find("mtp or dflash2") != std::string::npos, "an unknown word is refused");

    // the --spec default: 4 with MTP, 3 (two drafts) with the block drafter
    check(default_spec(Drafter::Mtp) == 4, "mtp default --spec is 4");
    check(default_spec(Drafter::Dflash2) == 3, "dflash2 default --spec is 3");

    // flag checks: mtp passes all; dflash2 rejects --draft-vocab and every non-single-card gpu mode
    check(check_drafter_flags(Drafter::Mtp, true, "peer").empty(), "mtp with draft-vocab and a peer is accepted");
    check(check_drafter_flags(Drafter::Dflash2, false, "").empty(), "dflash2 on one card is accepted");
    check(check_drafter_flags(Drafter::Dflash2, false, "  ").empty(), "dflash2 with a blank gpu mode is one card");
    check(check_drafter_flags(Drafter::Dflash2, true, "").find("--draft-vocab") != std::string::npos,
          "dflash2 with --draft-vocab is refused");
    check(check_drafter_flags(Drafter::Dflash2, false, "peer").find("one card only") != std::string::npos,
          "dflash2 with --gpu-mode peer is refused");
    check(check_drafter_flags(Drafter::Dflash2, false, "split").find("one card only") != std::string::npos,
          "dflash2 with --gpu-mode split is refused");
    check(check_drafter_flags(Drafter::Dflash2, false, "tensor").find("one card only") != std::string::npos,
          "dflash2 with --gpu-mode tensor is refused");

    // pack checks: the dflash2 section, the MTP block, and an unset flag leaving today's behaviour alone
    const std::string pack = "/models/test.basalt";
    check(check_drafter_pack("dflash2", 1, true, pack).empty(), "dflash2 accepted when the pack has the section");
    const std::string absent = check_drafter_pack("dflash2", 1, false, pack);
    check(absent.find("no dflash2 section") != std::string::npos &&
              absent.find("convert.py --drafter DIR --into PACK") != std::string::npos,
          "dflash2 refused when the section is absent, naming the converter");
    check(check_drafter_pack("mtp", 1, false, pack).empty(), "mtp accepted when the pack has the MTP block");
    check(check_drafter_pack("mtp", 0, false, pack).find("no MTP block") != std::string::npos,
          "mtp refused when the pack has no MTP block");
    check(check_drafter_pack("", 0, false, pack).empty(), "unset is accepted with no MTP block (today's behaviour)");
    check(check_drafter_pack("", 1, false, pack).empty(), "unset is accepted with an MTP block");
    // --drafter dflash2 drafts per window: --spec minus the anchor, capped at the drafter's block (16 rows -> 15 drafts)
    check(dflash2_drafts_for_spec(0, 15) == 0, "dflash2 --spec 0 makes no drafts");
    check(dflash2_drafts_for_spec(1, 15) == 0, "dflash2 --spec 1 makes no drafts");
    check(dflash2_drafts_for_spec(2, 15) == 1, "dflash2 --spec 2 drafts one row");
    check(dflash2_drafts_for_spec(8, 15) == 7, "dflash2 --spec 8 drafts seven rows");
    check(dflash2_drafts_for_spec(16, 15) == 15, "dflash2 --spec 16 takes the whole block's 15 drafts");
    check(dflash2_drafts_for_spec(17, 15) == 15, "dflash2 --spec 17 caps at the drafter's block");
    check(dflash2_drafts_for_spec(8, 4) == 4, "a smaller drafter's block caps the drafts");
    check(dflash2_drafts_for_spec(40, 40) == kMaxDflash2Drafts, "the draft cap fits a decode window's kRows rows");

    // C1/W1: --drafter dflash2 runs only with --spec 2 or more, and the MTP block never loads beside an active dflash2
    check(!dflash2_runs(Drafter::Dflash2, 0) && !dflash2_runs(Drafter::Dflash2, 1), "dflash2 with --spec 0 or 1 loads nothing");
    check(dflash2_runs(Drafter::Dflash2, 2) && dflash2_runs(Drafter::Dflash2, 8), "dflash2 runs with --spec 2 or more");
    check(!dflash2_runs(Drafter::Mtp, 8), "the mtp mode never activates dflash2");
    check(!mtp_runs(1, 4, true), "the MTP block does not load beside an active dflash2 drafter");
    check(mtp_runs(1, 4, false) && mtp_runs(1, 2, false), "the MTP block loads with --spec 2 or more when dflash2 is off");
    check(!mtp_runs(0, 4, false) && !mtp_runs(1, 1, false), "the MTP block needs its layer and --spec 2 or more");

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
