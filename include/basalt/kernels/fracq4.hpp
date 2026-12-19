// include/basalt/kernels/fracq4.hpp - FRACQ4 (Muse Glimmer INT4): a 4-bit block-float weight format and its
// tensor-core products.
//
// The format packs 256 values ("a group") into one 132-byte block:
//
//     bytes 0-1    the group's scale,  FP16 bits, little endian
//     bytes 2-3    the group's offset, FP16 bits, little endian
//     bytes 4-131  128 code bytes: byte i holds column 2i in its LOW nibble and column 2i+1 in its HIGH nibble
//
// A value dequantizes as `dequant = (code + offset) * scale` in FP32, then rounded to BF16 or FP16 - the two output
// types the format ships; `dequantize_fracq4_block*` below are that reference, host and device.  A matrix of
// `rows` x `cols` values (cols a multiple of 256) is `rows` rows of `cols / 256` blocks in that order.
//
// The GPU entry points take the packed matrix and FP32 activations x [T][n_in] and write y [T][n_out] in FP32.  All
// of them quantize each token's activations per 256-value group, symmetrically (scale max|x| / 7 for the s4 path,
// / 127 for the s8 path, 1.0 when the group is all zero, codes clamped and rounded to nearest even), so a token's
// result depends on that token alone - the batch size and the other rows never enter it.  The unsigned codes enter
// the integer paths as `code - 8` (each nibble XORed with 0x8), so the group's offset term is `(offset + 8)` times
// the activation group sum, and every group's epilogue computes `(int_dot + (offset + 8) * asum) * act_scale *
// weight_scale`.
//
//     fracq4_gemm_s4  W4A4 on the s4 tensor cores (`mma.sync.aligned.m16n8k32.row.col.s32.s4.s4.s32`, an sm_75..sm_89
//                     instruction; a scalar path stands in on newer architectures), signed-4-bit activations
//     fracq4_gemm_s8  W4A8: the same weights unpacked in registers to signed int8, per-token int8 activations,
//                     `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`
//     fracq4_gemm_f16 the baseline: the weights dequantized to a temporary FP16 buffer and a plain FP16 tensor-core
//                     product; `fracq4_dequant_f16` exposes the dequantize alone so a benchmark can time it apart
#pragma once

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <cmath>
#include <cstdint>

namespace basalt::kernels {

constexpr int kFracQ4Group = 256;        ///< values per block
constexpr int kFracQ4BlockBytes = 132;   ///< 2 (scale) + 2 (offset) + 128 (codes)
constexpr int kFracQ4TypeId = 47;        ///< the format's id in the type registry

/// One block's FP16 scale and offset as FP32 (the conversion is exact).
BF16_HD inline float fracq4_block_scale(const uint8_t* block) {
    return f32_from_f16((uint16_t) ((uint32_t) block[0] | ((uint32_t) block[1] << 8)));
}

BF16_HD inline float fracq4_block_offset(const uint8_t* block) {
    return f32_from_f16((uint16_t) ((uint32_t) block[2] | ((uint32_t) block[3] << 8)));
}

/// The block's 256 values in FP32: `(code + offset) * scale`, the low nibble the even column.
BF16_HD inline void dequantize_fracq4_block(const uint8_t* block, float* out) {
    const float s = fracq4_block_scale(block), o = fracq4_block_offset(block);
    const uint8_t* q = block + 4;
    for (int i = 0; i < kFracQ4Group / 2; ++i) {
        out[2 * i] = ((float) (q[i] & 0xF) + o) * s;
        out[2 * i + 1] = ((float) (q[i] >> 4) + o) * s;
    }
}

/// The same rounded to the format's two output types (round-to-nearest-even, as the bits headers specify).
BF16_HD inline void dequantize_fracq4_block_bf16(const uint8_t* block, uint16_t* out) {
    float v[kFracQ4Group];
    dequantize_fracq4_block(block, v);
    for (int i = 0; i < kFracQ4Group; ++i) out[i] = bf16_from_f32(v[i]);
}

BF16_HD inline void dequantize_fracq4_block_f16(const uint8_t* block, uint16_t* out) {
    float v[kFracQ4Group];
    dequantize_fracq4_block(block, v);
    for (int i = 0; i < kFracQ4Group; ++i) out[i] = f16_from_f32(v[i]);
}

/// The inverse of the dequantizers above, for a test or a quantizer: the nearest code in [0, 15] of
/// `v / scale - offset`, clamped, with the scale and offset stored as FP16.
BF16_HD inline void pack_fracq4_block(const float* v, float scale, float offset, uint8_t* block) {
    const uint16_t s = f16_from_f32(scale), o = f16_from_f32(offset);
    block[0] = (uint8_t) (s & 0xFF);
    block[1] = (uint8_t) (s >> 8);
    block[2] = (uint8_t) (o & 0xFF);
    block[3] = (uint8_t) (o >> 8);
    const float sd = f32_from_f16(s), od = f32_from_f16(o);
    for (int i = 0; i < kFracQ4Group / 2; ++i) {
        int c0 = (int) std::nearbyintf(v[2 * i] / sd - od);
        int c1 = (int) std::nearbyintf(v[2 * i + 1] / sd - od);
        c0 = c0 < 0 ? 0 : (c0 > 15 ? 15 : c0);
        c1 = c1 < 0 ? 0 : (c1 > 15 ? 15 : c1);
        block[4 + i] = (uint8_t) (c0 | (c1 << 4));
    }
}

/// Dequantizes `rows` x `cols` packed FRACQ4 (cols a multiple of 256) to FP16 bits [rows][cols], row by row.
/// `out` must be 4-byte aligned (any cudaMalloc buffer is).
void fracq4_dequant_f16(const void* w, int64_t rows, int64_t cols, uint16_t* out, void* stream);

/// y[t][n] = sum_k dequant(W)[n][k] * x[t][k] for t < T, n < n_out: the W4A4 product on the s4 tensor cores.
/// `n_in` a multiple of 256; any T >= 1 and n_out >= 1 (rows and columns need not be multiples of a tile).
void fracq4_gemm_s4(const void* w, const float* x, int T, int n_out, int n_in, float* y, void* stream);

/// The same product W4A8: the weights unpacked to signed int8 in registers, int8 activations, s8 tensor cores.
void fracq4_gemm_s8(const void* w, const float* x, int T, int n_out, int n_in, float* y, void* stream);

/// The same product through the FP16 baseline: dequantize to a temporary buffer, then an FP16 tensor-core product.
void fracq4_gemm_f16(const void* w, const float* x, int T, int n_out, int n_in, float* y, void* stream);

}  // namespace basalt::kernels