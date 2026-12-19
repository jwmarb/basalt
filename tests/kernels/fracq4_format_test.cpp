// tests/kernels/fracq4_format_test.cpp - the FRACQ4 block layout and the reference dequantizers on the host (no
// device).
//
//     build/fracq4_format_test
//
// `pack_fracq4_block` and the dequantizers are each other's inverse: a packed block dequantizes back to within half
// a code step of the values it was packed from, the low nibble is the even column, and the BF16 / FP16 outputs are
// the FP32 reference rounded.  The constants agree with the documented 132-byte-per-256-values layout.
#include "basalt/kernels/fracq4.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {

int fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++fails;
    }
}

}  // namespace

int main() {
    check(k::kFracQ4Group == 256, "the group is 256 values");
    check(k::kFracQ4BlockBytes == 2 + 2 + k::kFracQ4Group / 2, "the block is 132 bytes");
    check(k::kFracQ4TypeId == 47, "the type id is 47");

    // a hand-computed block: scale 1.0, offset 0.0, one code byte 0x21 - column 0 is code 1, column 1 is code 2
    {
        uint8_t block[k::kFracQ4BlockBytes] = {};
        block[0] = 0x00;
        block[1] = 0x3C;   // fp16 1.0
        block[4] = 0x21;
        float out[k::kFracQ4Group];
        k::dequantize_fracq4_block(block, out);
        check(out[0] == 1.0f && out[1] == 2.0f, "the low nibble is the even column");
        check(out[2] == 0.0f && out[255] == 0.0f, "the empty codes dequantize to the offset");
    }

    std::mt19937 rng(7);

    // exact recovery: values on the (code + offset) * scale grid pack back to their codes and dequantize bit for
    // bit (the scales and offsets here are exactly representable in FP16, so the pack's storage loses nothing)
    {
        std::uniform_int_distribution<int> code(0, 15);
        for (int trial = 0; trial < 64; ++trial) {
            const float scale = std::ldexp(1.0f, (trial % 9) - 4);   // 2^-4 .. 2^4
            const float offset = (float) (trial % 7) - 3.0f;
            std::vector<float> v(k::kFracQ4Group);
            std::vector<int> codes(k::kFracQ4Group);
            for (int i = 0; i < k::kFracQ4Group; ++i) {
                codes[i] = code(rng);
                v[i] = ((float) codes[i] + offset) * scale;
            }
            std::vector<uint8_t> block(k::kFracQ4BlockBytes);
            k::pack_fracq4_block(v.data(), scale, offset, block.data());
            std::vector<float> out(k::kFracQ4Group);
            k::dequantize_fracq4_block(block.data(), out.data());
            bool exact = true;
            for (int i = 0; i < k::kFracQ4Group && exact; ++i) exact = out[i] == v[i];
            check(exact, "grid values pack and dequantize back exactly");
        }
    }

    // arbitrary values inside the block's range pack to within half a code step, and the BF16 / FP16 outputs are
    // the FP32 reference rounded
    for (int trial = 0; trial < 64; ++trial) {
        const float scale = std::ldexp(1.0f, trial % 3);    // 1, 2, 4
        const float offset = (float) (4 * (trial % 4));     // 0, 4, 8, 12
        std::uniform_real_distribution<float> vdist(offset * scale, (offset + 15.0f) * scale);
        std::vector<float> v(k::kFracQ4Group);
        for (float& x : v) x = vdist(rng);
        std::vector<uint8_t> block(k::kFracQ4BlockBytes);
        k::pack_fracq4_block(v.data(), scale, offset, block.data());
        check(k::fracq4_block_scale(block.data()) == scale, "the scale round-trips through FP16");
        check(k::fracq4_block_offset(block.data()) == offset, "the offset round-trips through FP16");

        std::vector<float> out(k::kFracQ4Group);
        k::dequantize_fracq4_block(block.data(), out.data());
        bool close = true;
        for (int i = 0; i < k::kFracQ4Group && close; ++i)
            if (std::fabs(out[i] - v[i]) > 0.501f * scale) close = false;
        check(close, "the dequantized block is within half a code step of the values");

        std::vector<uint16_t> b16(k::kFracQ4Group), h16(k::kFracQ4Group);
        k::dequantize_fracq4_block_bf16(block.data(), b16.data());
        k::dequantize_fracq4_block_f16(block.data(), h16.data());
        bool types_ok = true;
        for (int i = 0; i < k::kFracQ4Group && types_ok; ++i)
            if (b16[i] != k::bf16_from_f32(out[i]) || h16[i] != k::f16_from_f32(out[i])) types_ok = false;
        check(types_ok, "the BF16 and FP16 outputs are the FP32 reference rounded");
    }

    if (fails != 0) {
        std::printf("fracq4_format_test: %d failure(s)\n", fails);
        return 1;
    }
    std::printf("fracq4_format_test: PASS\n");
    return 0;
}