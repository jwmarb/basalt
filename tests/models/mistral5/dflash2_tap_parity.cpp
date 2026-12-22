// tests/models/mistral5/dflash2_tap_parity.cpp - GPU parity of the DFlash 2 post-block tap: the bf16-rounded mean of
// the three residual streams (streams_mean) at the real width, into the drafter's [row][slot][n_embd] fp32 tap layout
// (lane 0 window, lane 1 prompt chunk keeping its last rows) at the block dflash2_tap_block names.
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/dflash2_taps.hpp"
#include "models/mistral5/kernels/kernel_test.hpp"
#include "models/mistral5/pack.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace basalt::models::mistral5;
using namespace basalt::models::mistral5::kernel_test;

int g_fail = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++g_fail;
    }
}

constexpr int kW = 3072;   // the model width

Geometry real_geometry() {
    Geometry g;
    g.pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    g.n_embd = kW;
    int n_moe = 0;
    std::string err;
    expect(parse_pattern(g.pattern, g.blocks, n_moe, err), "the real mistral5 pattern parses");
    return g;
}

// Captures `R` rows into `slot` of `lane` (the prompt lane keeping its last min(R, kTapPromptRows) rows) and checks
// every element against the CPU bf16-rounded mean, with the other slots and lane rows untouched.
void run_case(const char* label, Geometry& g, int lane, int slot, int R) {
    constexpr int kSlots = 5;
    const int64_t ld = dflash2_tap_ld(g, kSlots);
    const auto src = seeded_uniform((size_t) R * kStreams * kW, -2.f, 2.f, 41 + (unsigned) (lane * 7 + R));
    float* d_src = dev(src);
    float* taps = zeros<float>((size_t) dflash2_tap_floats(g, kSlots));
    const int r0 = dflash2_tap_first_row(lane, R);
    float* dst = dflash2_tap_slot_ptr(taps, ld, lane, slot, kW);
    streams_mean(d_src + (size_t) r0 * kStreams * kW, R - r0, kW, dst, ld, 0, nullptr);
    expect(cudaStreamSynchronize(nullptr) == cudaSuccess, "streams_mean");
    const auto h = host(taps, (size_t) dflash2_tap_floats(g, kSlots));
    const size_t lane_row0 = lane == 1 ? (size_t) kTapWindowRows : 0;
    bool ok = true;
    const int kept_n = R - r0;
    for (int d = 0; d < kept_n; ++d) {
        const int r = d + r0;
        for (int s = 0; s < kSlots; ++s)
            for (int i = 0; i < kW; ++i) {
                float want = 0.f;
                if (s == slot) {
                    const float* x = src.data() + ((size_t) r * kStreams) * kW + i;
                    want = bf16_round((x[0] + x[kW] + x[2 * kW]) * (1.f / 3.f));
                }
                const float got = h[(lane_row0 + (size_t) d) * (size_t) ld + (size_t) s * kW + i];
                if (got != want) ok = false;
            }
    }
    for (size_t i = 0; i < h.size(); ++i) {
        const size_t row = i / (size_t) ld;
        if (row >= lane_row0 && row < lane_row0 + (size_t) kept_n) continue;
        if (h[i] != 0.f) ok = false;
    }
    char msg[160];
    std::snprintf(msg, sizeof(msg), "%s: bf16 mean rows land at lane %d slot %d (r0=%d)", label, lane, slot, r0);
    expect(ok, msg);
    cudaFree(d_src);
    cudaFree(taps);
}

// An S>1 prompt pass: chunks of `R` rows of `total` rows, each captured for the same block into its lane-1 slice
// (dflash2_tap_prompt_slice) from its own chunk buffer, as the block-outer loop's per-chunk body calls do.
void run_pass_case(const char* label, Geometry& g, int total, int R, int slot) {
    constexpr int kSlots = 5;
    const int64_t ld = dflash2_tap_ld(g, kSlots);
    const auto pass_src = seeded_uniform((size_t) total * kStreams * kW, -2.f, 2.f, 97 + (unsigned) total);
    float* d_pass = dev(pass_src);
    float* taps = zeros<float>((size_t) dflash2_tap_floats(g, kSlots));
    bool ok = true;
    for (int s = 0; s * R < total; ++s) {
        const TapSlice sl = dflash2_tap_prompt_slice(total, R, s);
        if (sl.count <= 0) continue;
        const float* chunk = d_pass + (size_t) s * R * kStreams * kW;
        float* dst = dflash2_tap_slot_ptr(taps, ld, 1, slot, kW) + (int64_t) sl.dst * ld;
        streams_mean(chunk + (size_t) sl.first * kStreams * kW, sl.count, kW, dst, ld, 0, nullptr);
        if (cudaStreamSynchronize(nullptr) != cudaSuccess) ok = false;
    }
    const auto h = host(taps, (size_t) dflash2_tap_floats(g, kSlots));
    const size_t lane_row0 = (size_t) kTapWindowRows;
    const int take = std::min(total, kTapPromptRows);
    const int tail0 = total - take;
    for (int d = 0; d < take && ok; ++d) {
        const int r = tail0 + d;
        for (int k = 0; k < kSlots && ok; ++k)
            for (int i = 0; i < kW; ++i) {
                float want = 0.f;
                if (k == slot) {
                    const float* x = pass_src.data() + ((size_t) r * kStreams) * kW + i;
                    want = bf16_round((x[0] + x[kW] + x[2 * kW]) * (1.f / 3.f));
                }
                if (h[(lane_row0 + (size_t) d) * (size_t) ld + (size_t) k * kW + i] != want) {
                    ok = false;
                    break;
                }
            }
    }
    for (size_t i = 0; i < h.size() && ok; ++i) {
        const size_t row = i / (size_t) ld;
        if (row >= lane_row0 && row < lane_row0 + (size_t) take) continue;
        if (h[i] != 0.f) ok = false;
    }
    char msg[160];
    std::snprintf(msg, sizeof(msg), "%s: chunks of %d rows fill lane 1's last %d rows", label, R, take);
    expect(ok, msg);
    cudaFree(d_pass);
    cudaFree(taps);
}


}  // namespace

int main() {
    Geometry g = real_geometry();
    const int targets[5] = {4, 12, 20, 28, 36};
    const int want_block[5] = {6, 14, 22, 30, 38};
    for (int k = 0; k < 5; ++k) {
        const int block = dflash2_tap_block(g, targets[k]);
        char msg[128];
        std::snprintf(msg, sizeof(msg), "helper places target %d at block %d", targets[k], want_block[k]);
        expect(block == want_block[k], msg);
    }
    run_case("decode window", g, 0, 0, 4);
    run_case("window slot 3", g, 0, 3, 16);
    run_case("prompt chunk", g, 1, 2, 5);
    run_case("prompt wide chunk", g, 1, 4, kTapPromptRows + 3);
    run_pass_case("prompt pass S=3", g, 260, 96, 1);
    run_pass_case("prompt pass clipped tail", g, 2600, 512, 2);
    if (g_fail > 0) {
        std::printf("mistral5_dflash2_tap_parity: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("mistral5_dflash2_tap_parity: all passed\n");
    return 0;
}
