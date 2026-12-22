// tests/models/mistral5/dflash2_load_test.cpp - the Mistral 5 pack's dflash2 section through the shared core's parse:
// this model's drafter's geometry from a synthetic meta.dflash2 (the record dflash2_attach.py writes for the release's
// drafter config), the target ids indexing the 40 mixers rather than the 72 blocks, and a meta without the key taking
// no drafter path. Host only, no pack file.
#include "basalt/dflash2/dflash2.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

using namespace basalt::core;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

static Json entry(const std::string& text) {
    Json j;
    std::string err;
    if (!parse_json(text.data(), text.size(), j, err)) std::printf("FAIL   parse %s: %s\n", text.c_str(), err.c_str());
    return j;
}

// The Mistral 5 drafter (the release's config.json): 5 layers, 24 heads of 128, 8 kv heads, head_dim 128, ff the
// drafter's intermediate_size (the record's `ff`), conv groups of 16, 5 taps, window 2048 non-causal, selector rank
// 256, top-k 16, theta 10000, eps 1e-5, mask token 999. The model is 3072 wide with 40 mixer sublayers; the target
// shape passes 41 (n_mixers + 1) because dflash2_target_ok checks x < n_layers - 1 and the ids index the mixers, so the
// last mixer (id 39) is a valid target.
static const char* kRecord =
    "{\"dflash2\": {\"section\": \"dflash2\", \"format\": \"tensors\","
    " \"layers\": 5, \"block\": 16, \"mask_token_id\": 999,"
    " \"target_layers\": [4, 12, 20, 28, 36], \"window\": 2048, \"causal\": false,"
    " \"heads\": 24, \"kv_heads\": 8, \"head_dim\": 128, \"ff\": 8192,"
    " \"rope_theta\": 10000.0, \"eps\": 1e-5,"
    " \"conv_group\": 16, \"rank\": 256, \"top_k\": 16,"
    " \"tensors\": {}}}";

// A section holding every projection at the narrowest type the pack stores them in (dflash2_shapes_fit's bound)
static constexpr uint64_t kSectionBytes = 512ull << 20;
// The load's window rows (the model's kRows): any positive count serves the plan's lanes.
static constexpr int kPlanWindowRows = 16;

int main() {
    const Json meta = entry(kRecord);
    const Dflash2TargetShape shape{3072, 41};
    Dflash2Config c;
    std::string err;
    check(Dflash2Config::from_meta(meta, shape, kSectionBytes, c, err), "the record parses against the model's shape");
    check(c.layers == 5 && c.block == 16, "5 layers, a block of 16");
    check(c.targets.size() == 5 && c.targets[0] == 4 && c.targets[1] == 12 && c.targets[2] == 20 && c.targets[3] == 28 &&
              c.targets[4] == 36,
          "the taps are the mixers 4, 12, 20, 28 and 36");
    check(c.window == 2048 && !c.causal, "a 2048 window, non-causal");
    check(c.n_head == 24 && c.n_kv == 8 && c.head_dim == 128, "24 heads over 8 kv heads of 128");
    check(c.ff == 8192, "ff is the drafter's intermediate_size (the record's `ff`)");
    check(c.conv_group == 16 && c.rank == 256 && c.top_k == 16, "conv groups of 16, selector rank 256, top-k 16");
    check(c.theta == 10000.0f && c.eps == 1e-5f, "theta 10000, eps 1e-5");
    check(c.mask_id == 999, "the mask token is 999");
    // C2: a negative mask token is refused at parse time, and bind requires it inside the target's vocabulary
    const Json neg_mask = entry("{\"dflash2\": {\"layers\": 5, \"block\": 16, \"mask_token_id\": -1,"
                                " \"target_layers\": [4], \"window\": 2048, \"causal\": false,"
                                " \"heads\": 24, \"kv_heads\": 8, \"head_dim\": 128, \"ff\": 8192,"
                                " \"rope_theta\": 10000.0, \"eps\": 1e-5,"
                                " \"conv_group\": 16, \"rank\": 256, \"top_k\": 16, \"tensors\": {}}}");
    Dflash2Config bad;
    err.clear();
    check(!Dflash2Config::from_meta(neg_mask, shape, kSectionBytes, bad, err) && err.find("mask_token_id") != std::string::npos,
          "a negative mask_token_id is refused");
    check(dflash2_mask_in_vocab(999, 1000) && !dflash2_mask_in_vocab(1000, 1000) && !dflash2_mask_in_vocab(-1, 1000),
          "the mask token is bounded by the target's vocabulary");

    // the ids index the mixers, not the blocks: an id past the 40th mixer (40) is outside the model, while the last
    // mixer (39) is inside; the same id 45 is inside the 72 blocks (which is why load_dflash2 passes the mixers + 1,
    // not block_count)
    auto target_record = [](int id) {
        return entry("{\"dflash2\": {\"layers\": 5, \"block\": 16, \"mask_token_id\": 999,"
                     " \"target_layers\": [" + std::to_string(id) + "], \"window\": 2048, \"causal\": false,"
                     " \"heads\": 24, \"kv_heads\": 8, \"head_dim\": 128, \"ff\": 8192,"
                     " \"rope_theta\": 10000.0, \"eps\": 1e-5,"
                     " \"conv_group\": 16, \"rank\": 256, \"top_k\": 16, \"tensors\": {}}}");
    };
    Dflash2Config cl, co;
    check(Dflash2Config::from_meta(target_record(39), shape, kSectionBytes, cl, err),
          "the last of the 40 mixers (id 39) is a valid target");
    check(!Dflash2Config::from_meta(target_record(40), shape, kSectionBytes, co, err) && !err.empty(),
          "id 40 past the 40 mixers is refused");
    const Json wide = target_record(45);
    Dflash2Config cw;
    check(!Dflash2Config::from_meta(wide, shape, kSectionBytes, cw, err) && !err.empty(),
          "a target past the 40 mixers is outside the model");
    check(Dflash2Config::from_meta(wide, {3072, 72}, kSectionBytes, cw, err), "the same id is inside the 72 blocks");

    // W3: a drafter that always supplies its own taps plans fewer bytes than one owning both lanes' tap buffers
    const uint64_t taps_owned = Dflash2Drafter::plan_bytes(c, shape, 1, kPlanWindowRows, kSectionBytes, 0, true);
    const uint64_t taps_none = Dflash2Drafter::plan_bytes(c, shape, 1, kPlanWindowRows, kSectionBytes, 0, false);
    check(taps_none > 0 && taps_none < taps_owned, "plan_bytes without lane taps is smaller and positive");

    // a meta without the key takes no drafter path: the parse refuses and the config stays empty
    const Json plain = entry("{\"arch\": \"mistral5\"}");
    Dflash2Config none;
    check(!Dflash2Config::from_meta(plain, shape, kSectionBytes, none, err), "a meta without dflash2 has no drafter");
    check(none.layers == 0 && none.targets.empty(), "the config keeps no drafter geometry");

    // W4/W5: per-session ring floors: a restore raises the floor to the restored position (stale rings below it are
    // not attended), a fresh session's prompt gap raises it, and a commit lowers it to its first row.
    Dflash2Floors floors;
    floors.assign(2);
    check(floors.floor(0) == 0 && floors.attention_floor(0, 10) == 0, "a fresh session has no ring floor");
    floors.forget_before(0, 12);
    check(floors.floor(0) == 12 && floors.attention_floor(0, 12) == 12 && floors.attention_floor(0, 20) == 12,
          "a restore raises the floor to the restored position");
    check(!floors.window_clear(0, 30, 2048) && floors.window_clear(0, 3000, 2048),
          "a window crossing the restored position cannot use the unclamped graph path");
    floors.commit(0, 12);
    check(floors.floor(0) == 12, "a commit at the restored position keeps the floor");
    floors.skip_prompt_gap(1, 500);
    check(floors.floor(1) == 500, "a prompt gap raises a fresh session's floor to its tail");
    floors.assign(2);
    floors.forget_before(0, -5);
    check(floors.floor(0) == 0, "a negative restored position clamps the floor to 0");

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}