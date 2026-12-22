// tests/models/mistral5/dflash2_batch_test.cpp - host tests for a batch draft's peer routing: a slot whose readiness
// check asks for no drafts (want 0) takes no row, and the live slots order canonically by session id so the batch pass's
// graph key depends only on the active slot set, not on the round's order. Host only: no GPU, no runtime.
#include "models/mistral5/dflash2_taps.hpp"

#include <cstdio>

using namespace basalt::models::mistral5;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    // peers in the round's order: slots 5, 2 (wants none), 0 and 7; their wants after draft_ready.
    {
        const int sess[4] = {5, 2, 0, 7};
        const int want[4] = {3, 0, 2, 1};
        int order[4] = {}, row_of_peer[4] = {};
        const int n = dflash2_batch_order(sess, want, 4, order, row_of_peer);
        check(n == 3, "the peer that asks for no drafts stays out of the pass");
        check(order[0] == 2 && order[1] == 0 && order[2] == 3, "the live rows are ordered by session id (0, 5, 7)");
        check(row_of_peer[2] == 0 && row_of_peer[0] == 1 && row_of_peer[3] == 2 && row_of_peer[1] == -1,
              "each live peer maps to its compact row and the idle one to -1");
    }
    // the same slots in another round order give the same live execution order and the same compact rows per slot
    {
        const int sess[4] = {7, 0, 5, 2};
        const int want[4] = {1, 2, 3, 0};
        int order[4] = {}, row_of_peer[4] = {};
        const int n = dflash2_batch_order(sess, want, 4, order, row_of_peer);
        check(n == 3, "a reordered round keeps the same live count");
        check(sess[order[0]] == 0 && sess[order[1]] == 5 && sess[order[2]] == 7,
              "the same live slots come out in the same order (the batch key is the active set)");
        check(row_of_peer[1] == 0 && row_of_peer[2] == 1 && row_of_peer[0] == 2 && row_of_peer[3] == -1,
              "compact rows follow the canonical order, not the peer indices");
    }
    // no live peers: no pass
    {
        const int sess[2] = {1, 0};
        const int want[2] = {0, 0};
        int order[2] = {}, row_of_peer[2] = {};
        check(dflash2_batch_order(sess, want, 2, order, row_of_peer) == 0, "all slots asking for none returns 0 rows");
        check(row_of_peer[0] == -1 && row_of_peer[1] == -1, "no peer has a compact row");
    }
    // one live peer, mixed with idle ones
    {
        const int sess[3] = {4, 3, 9};
        const int want[3] = {0, 1, 0};
        int order[3] = {}, row_of_peer[3] = {};
        const int n = dflash2_batch_order(sess, want, 3, order, row_of_peer);
        check(n == 1 && order[0] == 1 && row_of_peer[1] == 0 && row_of_peer[0] == -1 && row_of_peer[2] == -1,
              "a lone live peer is row 0 whatever its peer index");
    }
    // already sorted peers stay in place
    {
        const int sess[3] = {0, 1, 2};
        const int want[3] = {1, 1, 1};
        int order[3] = {}, row_of_peer[3] = {};
        check(dflash2_batch_order(sess, want, 3, order, row_of_peer) == 3 && order[0] == 0 && order[1] == 1 &&
                  order[2] == 2 && row_of_peer[0] == 0 && row_of_peer[1] == 1 && row_of_peer[2] == 2,
              "sorted session ids keep their peer order");
    }
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
