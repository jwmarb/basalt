// src/kernels/cuda/fracq4.cu - see include/basalt/kernels/fracq4.hpp.
//
// The mma fragment layouts follow the PTX ISA for the three instructions below (lane gid = lane >> 2,
// tid = lane & 3):
//
//   mma.sync.aligned.m16n8k32.row.col.s32.s4.s4.s32   A a0 = row gid, the 8 columns tid*8..+7, a1 the row gid+8,
//       same 8 columns (8 s4 per b32, low nibble first); B b0 = output row gid, the same 8 k; C d0/d1 = row gid,
//       columns tid*2 and tid*2+1, d2/d3 the row gid+8, same columns.  Verified on sm_86 by a spike.
//   mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32   A four b32 (rows gid / gid+8, columns tid*4..+3 and
//       tid*4+16..+19); B two b32 (columns tid*4..+3 and tid*4+16..+19 of output row gid); C as the s4 above.
//   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32  A a0..a3 (rows gid / gid+8, columns tid*2..+1 and +8..+9);
//       B b0/b1 (rows tid*2..+1 and +8..+9 of output row gid); C d0..d3 as above.  From mma_f16.cuh.
//
// The unsigned weight codes enter the integer paths as `code - 8` (each nibble XORed with 0x8), so a group's offset
// term is `(offset + 8)` times the activation group sum, and every group's epilogue computes
// `(int_dot + (offset + 8) * asum) * act_scale * weight_scale` in FP32.  The s4 mma is an sm_75..sm_89 instruction;
// on newer architectures the s4 product falls back to a scalar path (BASALT_CUDA_CC picks one at compile time -
// this fork builds for sm_86, where the mma runs).
//
// Scratch (the quantized activations, the temporary FP16 buffer) is stream-ordered memory (cudaMallocAsync) freed
// on the same stream after the last kernel, so a call allocates nothing globally and is safe to interleave with
// other work on the stream.
#include "basalt/kernels/fracq4.hpp"

#include "basalt/kernels/mma_f16.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int kGroup = kFracQ4Group;
constexpr int kBlockBytes = kFracQ4BlockBytes;
constexpr int kMPerBlock = 64;      // tokens per block: 4 mma m-tiles of 16
constexpr int kRowsPerBlock = 32;   // output rows per block: 4 warps of 8
constexpr int kThreads = 128;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "fracq4: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void check_shape(const char* who, int T, int n_out, int n_in) {
    if (T < 1 || n_out < 1 || n_in < kGroup || n_in % kGroup != 0) {
        basalt::log::error("basalt", "%s: T %d n_out %d n_in %d: need T >= 1, n_out >= 1 and n_in a multiple of %d",
                           who, T, n_out, n_in, kGroup);
        std::exit(1);
    }
}

size_t align256(size_t n) { return (n + 255) & ~(size_t) 255; }

// ---- activation quantizing: one warp per (token, group) ----
//
// The group's 256 FP32 values become 256 codes packed two per byte (low nibble the even column, as the format
// packs; the s8 path one code per byte), the group's symmetric scale, and the sum of its codes.  QMAX is 7 for the
// s4 path, 127 for the s8; an all-zero group (or a scale that underflows) takes the identity scale 1.0.
template <int QMAX, bool PACK4>
__global__ void fracq4_quant_kernel(const float* __restrict__ x, int T, int n_in, int G, void* __restrict__ qa,
                                    float* __restrict__ ascale, int* __restrict__ asum) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= T * G) return;
    const int t = warp / G, g = warp % G;
    const float* xr = x + (int64_t) t * n_in + (int64_t) g * kGroup + lane * 8;
    float v[8], m = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = xr[j];
        m = fmaxf(m, fabsf(v[j]));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float scale = m / (float) QMAX;
    if (!(scale > 0.0f)) scale = 1.0f;
    int qsum = 0;
    unsigned packed4 = 0;
    uint64_t packed8 = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int q = __float2int_rn(v[j] / scale);
        q = q < -QMAX ? -QMAX : (q > QMAX ? QMAX : q);
        if (PACK4) {
            packed4 |= (unsigned) (q & 0xF) << (4 * j);
        } else {
            packed8 |= (uint64_t) (uint8_t) q << (8 * j);
        }
        qsum += q;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
    if (lane == 0) {
        ascale[(int64_t) t * G + g] = scale;
        asum[(int64_t) t * G + g] = qsum;
    }
    if (PACK4) {
        *(uint32_t*) ((uint8_t*) qa + (int64_t) t * (n_in / 2) + (int64_t) g * (kGroup / 2) + lane * 4) = packed4;
    } else {
        *(uint64_t*) ((int8_t*) qa + (int64_t) t * n_in + (int64_t) g * kGroup + lane * 8) = packed8;
    }
}

// ---- dequantizing: one thread per 32 values ----
//
// The group's FP16 scale and offset, 16 code bytes in, 32 FP16 bits out - the public fracq4_dequant_f16 and the
// FP16 baseline's temporary buffer share it.
__global__ void fracq4_dequant_kernel(const uint8_t* __restrict__ w, int64_t rows, int G, int64_t rowbytes,
                                      int n_in, uint16_t* __restrict__ out) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t per_row = (int64_t) G * 8;
    if (idx >= rows * per_row) return;
    const int64_t row = idx / per_row;
    const int rem = (int) (idx % per_row);
    const int g = rem / 8, sub = rem % 8;
    const uint8_t* b = w + row * rowbytes + (int64_t) g * kBlockBytes;
    const float s = fracq4_block_scale(b), o = fracq4_block_offset(b);
    const uint32_t* q = (const uint32_t*) (b + 4 + sub * 16);
    uint32_t* o32 = (uint32_t*) (out + row * n_in + (int64_t) g * kGroup + sub * 32);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t word = q[i];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float v0 = ((float) ((word >> (8 * m)) & 0xF) + o) * s;
            const float v1 = ((float) ((word >> (8 * m + 4)) & 0xF) + o) * s;
            o32[4 * i + m] = (uint32_t) f16_from_f32(v0) | ((uint32_t) f16_from_f32(v1) << 16);
        }
    }
}

// Four FP32 activations to four FP16 bits, one thread per four values (the baseline's activation side).
__global__ void fracq4_x_f16_kernel(const float* __restrict__ x, int64_t total4, uint16_t* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total4) return;
    const int64_t at = 4 * i;
    const uint32_t lo = (uint32_t) f16_from_f32(x[at]) | ((uint32_t) f16_from_f32(x[at + 1]) << 16);
    const uint32_t hi = (uint32_t) f16_from_f32(x[at + 2]) | ((uint32_t) f16_from_f32(x[at + 3]) << 16);
    *(uint2*) (out + at) = make_uint2(lo, hi);
}

// ---- the s4 product ----

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 900
__device__ __forceinline__ void mma_s4(int (&c)[4], unsigned a0, unsigned a1, unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}
#define FRACQ4_NATIVE_S4 1
#endif

#if defined(FRACQ4_NATIVE_S4)
// One block: kRowsPerBlock output rows x up to kMPerBlock tokens; one warp: 8 output rows x 16 tokens per m-tile.
// Per group the integer dot accumulates over the group's 8 k-tiles of 32, then the epilogue applies that group's
// weight scale and offset term and folds it into the FP32 accumulator, which is written to y once at the end.
__global__ void fracq4_s4_gemm_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ qa,
                                      const float* __restrict__ ascale, const int* __restrict__ asum, int T,
                                      int n_out, int G, float* __restrict__ y) {
    const int n_in = G * kGroup;
    const int64_t rowbytes = (int64_t) G * kBlockBytes;
    const int t0 = (int) blockIdx.y * kMPerBlock;
    const int n0w = (int) blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5) * 8;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid = lane & 3;
    const int n_mt = min((T - t0 + 15) / 16, kMPerBlock / 16);
    // this lane's four outputs: tokens t0+gid and t0+gid+8 x output rows n0w+2*tid and +1
    const int n_a = n0w + 2 * tid, n_b = n_a + 1;
    float acc[4][4] = {};
    // the B fragment's weight row (output row n0w+gid) and the A fragment's activation rows
    const uint8_t* brow = w + (int64_t) (n0w + gid) * rowbytes;
    const bool brow_ok = n0w + gid < n_out;
    const uint8_t* qrow = qa + (int64_t) (t0 + gid) * (n_in / 2);
    const int64_t qstep16 = (int64_t) 16 * (n_in / 2), qstep8 = (int64_t) 8 * (n_in / 2);
    for (int g = 0; g < G; ++g) {
        int iacc[4][4] = {};
        const int64_t goff = (int64_t) g * (kGroup / 2);   // the group's 128 code bytes within a row
        for (int kt = 0; kt < kGroup / 32; ++kt) {
            unsigned b0 = 0u;
            if (brow_ok) b0 = *(const uint32_t*) (brow + (int64_t) g * kBlockBytes + 4 + kt * 16 + tid * 4) ^ 0x88888888u;
#pragma unroll
            for (int mt = 0; mt < kMPerBlock / 16; ++mt) {
                if (mt >= n_mt) break;
                unsigned a0 = 0u, a1 = 0u;
                if (t0 + mt * 16 + gid < T) a0 = *(const uint32_t*) (qrow + mt * qstep16 + goff + kt * 16 + tid * 4);
                if (t0 + mt * 16 + gid + 8 < T) a1 = *(const uint32_t*) (qrow + mt * qstep16 + qstep8 + goff + kt * 16 + tid * 4);
                mma_s4(iacc[mt], a0, a1, b0);
            }
        }
        // the group's epilogue: (int_dot + (offset + 8) * asum) * act_scale * weight_scale
#pragma unroll
        for (int mt = 0; mt < kMPerBlock / 16; ++mt) {
            if (mt >= n_mt) break;
            const int r0 = t0 + mt * 16 + gid, r1 = r0 + 8;
            float wsc_a = 0.0f, woff_a = 0.0f, wsc_b = 0.0f, woff_b = 0.0f;
            if (n_a < n_out) {
                const uint32_t so = *(const uint32_t*) (w + (int64_t) n_a * rowbytes + (int64_t) g * kBlockBytes);
                wsc_a = f32_from_f16((uint16_t) so);
                woff_a = f32_from_f16((uint16_t) (so >> 16));
            }
            if (n_b < n_out) {
                const uint32_t so = *(const uint32_t*) (w + (int64_t) n_b * rowbytes + (int64_t) g * kBlockBytes);
                wsc_b = f32_from_f16((uint16_t) so);
                woff_b = f32_from_f16((uint16_t) (so >> 16));
            }
            float asc0 = 0.0f, asum0 = 0.0f, asc1 = 0.0f, asum1 = 0.0f;
            if (r0 < T) {
                asc0 = ascale[(int64_t) r0 * G + g];
                asum0 = (float) asum[(int64_t) r0 * G + g];
            }
            if (r1 < T) {
                asc1 = ascale[(int64_t) r1 * G + g];
                asum1 = (float) asum[(int64_t) r1 * G + g];
            }
            if (r0 < T && n_a < n_out) acc[mt][0] += ((float) iacc[mt][0] + (woff_a + 8.0f) * asum0) * asc0 * wsc_a;
            if (r0 < T && n_b < n_out) acc[mt][1] += ((float) iacc[mt][1] + (woff_b + 8.0f) * asum0) * asc0 * wsc_b;
            if (r1 < T && n_a < n_out) acc[mt][2] += ((float) iacc[mt][2] + (woff_a + 8.0f) * asum1) * asc1 * wsc_a;
            if (r1 < T && n_b < n_out) acc[mt][3] += ((float) iacc[mt][3] + (woff_b + 8.0f) * asum1) * asc1 * wsc_b;
        }
    }
    // the block's share of y, written once
#pragma unroll
    for (int mt = 0; mt < kMPerBlock / 16; ++mt) {
        if (mt >= n_mt) break;
        const int r0 = t0 + mt * 16 + gid, r1 = r0 + 8;
        if (r0 < T && n_a < n_out) y[(int64_t) r0 * n_out + n_a] = acc[mt][0];
        if (r0 < T && n_b < n_out) y[(int64_t) r0 * n_out + n_b] = acc[mt][1];
        if (r1 < T && n_a < n_out) y[(int64_t) r1 * n_out + n_a] = acc[mt][2];
        if (r1 < T && n_b < n_out) y[(int64_t) r1 * n_out + n_b] = acc[mt][3];
    }
}
#else
// Architectures without the s4 mma (sm_90 and later dropped it): the same product one output per thread, the
// integer dot exact in int32 per group.  Correct, not fast - this fork builds for sm_86, where the mma above runs.
__global__ void fracq4_s4_gemm_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ qa,
                                      const float* __restrict__ ascale, const int* __restrict__ asum, int T,
                                      int n_out, int G, float* __restrict__ y) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (n >= n_out) return;
    const int n_in = G * kGroup;
    const int64_t rowbytes = (int64_t) G * kBlockBytes;
    const uint8_t* wr = w + (int64_t) n * rowbytes;
    const int64_t qrow = (int64_t) t * (n_in / 2);
    float acc = 0.0f;
    for (int g = 0; g < G; ++g) {
        int idot = 0;
        for (int i = 0; i < kGroup / 2; ++i) {
            const unsigned qb = qa[qrow + (int64_t) g * (kGroup / 2) + i];
            const unsigned wb = (unsigned) wr[(int64_t) g * kBlockBytes + 4 + i] ^ 0x88u;
            int q0 = (int) (qb & 0xF);
            if (q0 > 7) q0 -= 16;
            int q1 = (int) ((qb >> 4) & 0xF);
            if (q1 > 7) q1 -= 16;
            int w0 = (int) (wb & 0xF);
            if (w0 > 7) w0 -= 16;
            int w1 = (int) ((wb >> 4) & 0xF);
            if (w1 > 7) w1 -= 16;
            idot += q0 * w0 + q1 * w1;
        }
        const uint32_t so = *(const uint32_t*) (wr + (int64_t) g * kBlockBytes);
        const float wsc = f32_from_f16((uint16_t) so), woff = f32_from_f16((uint16_t) (so >> 16));
        acc += ((float) idot + (woff + 8.0f) * (float) asum[(int64_t) t * G + g]) * ascale[(int64_t) t * G + g] * wsc;
    }
    y[(int64_t) t * n_out + n] = acc;
}
#endif

// ---- the s8 product (W4A8) ----
//
// The same tiling and epilogue as the s4 product; the weights unpack in registers to signed int8 (`code - 8`) and
// the activations are int8, so the dot is over 32-value k-tiles on the s8 mma.
__device__ __forceinline__ unsigned fracq4_unpack_s4x4(uint16_t h) {
    unsigned r = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int s = (int) ((h >> (4 * j)) & 0xF) - 8;
        r |= (unsigned) (uint8_t) s << (8 * j);
    }
    return r;
}

__device__ __forceinline__ void mma_s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                       unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ void fracq4_s8_gemm_kernel(const uint8_t* __restrict__ w, const int8_t* __restrict__ qa,
                                      const float* __restrict__ ascale, const int* __restrict__ asum, int T,
                                      int n_out, int G, float* __restrict__ y) {
    const int n_in = G * kGroup;
    const int64_t rowbytes = (int64_t) G * kBlockBytes;
    const int t0 = (int) blockIdx.y * kMPerBlock;
    const int n0w = (int) blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5) * 8;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid = lane & 3;
    const int n_mt = min((T - t0 + 15) / 16, kMPerBlock / 16);
    const int n_a = n0w + 2 * tid, n_b = n_a + 1;
    float acc[4][4] = {};
    const uint8_t* brow = w + (int64_t) (n0w + gid) * rowbytes;
    const bool brow_ok = n0w + gid < n_out;
    const int8_t* qrow = qa + (int64_t) (t0 + gid) * n_in;
    const int64_t qstep16 = (int64_t) 16 * n_in, qstep8 = (int64_t) 8 * n_in;
    for (int g = 0; g < G; ++g) {
        int iacc[4][4] = {};
        for (int kt = 0; kt < kGroup / 32; ++kt) {
            unsigned b0 = 0u, b1 = 0u;
            if (brow_ok) {
                const uint16_t* p = (const uint16_t*) (brow + (int64_t) g * kBlockBytes + 4 + kt * 16 + tid * 2);
                b0 = fracq4_unpack_s4x4(p[0]);
                b1 = fracq4_unpack_s4x4(p[4]);
            }
#pragma unroll
            for (int mt = 0; mt < kMPerBlock / 16; ++mt) {
                if (mt >= n_mt) break;
                unsigned a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                const int64_t ko = (int64_t) g * kGroup + kt * 32 + tid * 4;
                if (t0 + mt * 16 + gid < T) {
                    a0 = *(const uint32_t*) (qrow + mt * qstep16 + ko);
                    a2 = *(const uint32_t*) (qrow + mt * qstep16 + ko + 16);
                }
                if (t0 + mt * 16 + gid + 8 < T) {
                    a1 = *(const uint32_t*) (qrow + mt * qstep16 + qstep8 + ko);
                    a3 = *(const uint32_t*) (qrow + mt * qstep16 + qstep8 + ko + 16);
                }
                mma_s8(iacc[mt], a0, a1, a2, a3, b0, b1);
            }
        }
        // the group's epilogue, as the s4 product's
#pragma unroll
        for (int mt = 0; mt < kMPerBlock / 16; ++mt) {
            if (mt >= n_mt) break;
            const int r0 = t0 + mt * 16 + gid, r1 = r0 + 8;
            float wsc_a = 0.0f, woff_a = 0.0f, wsc_b = 0.0f, woff_b = 0.0f;
            if (n_a < n_out) {
                const uint32_t so = *(const uint32_t*) (w + (int64_t) n_a * rowbytes + (int64_t) g * kBlockBytes);
                wsc_a = f32_from_f16((uint16_t) so);
                woff_a = f32_from_f16((uint16_t) (so >> 16));
            }
            if (n_b < n_out) {
                const uint32_t so = *(const uint32_t*) (w + (int64_t) n_b * rowbytes + (int64_t) g * kBlockBytes);
                wsc_b = f32_from_f16((uint16_t) so);
                woff_b = f32_from_f16((uint16_t) (so >> 16));
            }
            float asc0 = 0.0f, asum0 = 0.0f, asc1 = 0.0f, asum1 = 0.0f;
            if (r0 < T) {
                asc0 = ascale[(int64_t) r0 * G + g];
                asum0 = (float) asum[(int64_t) r0 * G + g];
            }
            if (r1 < T) {
                asc1 = ascale[(int64_t) r1 * G + g];
                asum1 = (float) asum[(int64_t) r1 * G + g];
            }
            if (r0 < T && n_a < n_out) acc[mt][0] += ((float) iacc[mt][0] + (woff_a + 8.0f) * asum0) * asc0 * wsc_a;
            if (r0 < T && n_b < n_out) acc[mt][1] += ((float) iacc[mt][1] + (woff_b + 8.0f) * asum0) * asc0 * wsc_b;
            if (r1 < T && n_a < n_out) acc[mt][2] += ((float) iacc[mt][2] + (woff_a + 8.0f) * asum1) * asc1 * wsc_a;
            if (r1 < T && n_b < n_out) acc[mt][3] += ((float) iacc[mt][3] + (woff_b + 8.0f) * asum1) * asc1 * wsc_b;
        }
    }
#pragma unroll
    for (int mt = 0; mt < kMPerBlock / 16; ++mt) {
        if (mt >= n_mt) break;
        const int r0 = t0 + mt * 16 + gid, r1 = r0 + 8;
        if (r0 < T && n_a < n_out) y[(int64_t) r0 * n_out + n_a] = acc[mt][0];
        if (r0 < T && n_b < n_out) y[(int64_t) r0 * n_out + n_b] = acc[mt][1];
        if (r1 < T && n_a < n_out) y[(int64_t) r1 * n_out + n_a] = acc[mt][2];
        if (r1 < T && n_b < n_out) y[(int64_t) r1 * n_out + n_b] = acc[mt][3];
    }
}

// ---- the FP16 baseline ----
//
// The dequantized weights and the FP16 activations over the plain FP16 tensor-core product, accumulated in FP32
// over all of K (no per-group scales left to apply: the dequantizer folded them in).
__global__ void fracq4_f16_gemm_kernel(const uint16_t* __restrict__ w16, const uint16_t* __restrict__ x16, int T,
                                       int n_out, int n_in, float* __restrict__ y) {
    const int t0 = (int) blockIdx.y * kMPerBlock;
    const int n0w = (int) blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5) * 8;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid = lane & 3;
    const int n_mt = min((T - t0 + 15) / 16, kMPerBlock / 16);
    const int n_a = n0w + 2 * tid, n_b = n_a + 1;
    float acc[4][4] = {};
    const uint16_t* wrow = w16 + (int64_t) (n0w + gid) * n_in;
    const bool wrow_ok = n0w + gid < n_out;
    const uint16_t* xrow = x16 + (int64_t) (t0 + gid) * n_in;
    const int64_t xstep16 = (int64_t) 16 * n_in, xstep8 = (int64_t) 8 * n_in;
    for (int kt = 0; kt < n_in / 16; ++kt) {
        const int k0 = kt * 16 + tid * 2;
        unsigned b0 = 0u, b1 = 0u;
        if (wrow_ok) {
            b0 = *(const uint32_t*) (wrow + k0);
            b1 = *(const uint32_t*) (wrow + k0 + 8);
        }
#pragma unroll
        for (int mt = 0; mt < kMPerBlock / 16; ++mt) {
            if (mt >= n_mt) break;
            unsigned a[4] = {0u, 0u, 0u, 0u};
            if (t0 + mt * 16 + gid < T) {
                a[0] = *(const uint32_t*) (xrow + mt * xstep16 + k0);
                a[2] = *(const uint32_t*) (xrow + mt * xstep16 + k0 + 8);
            }
            if (t0 + mt * 16 + gid + 8 < T) {
                a[1] = *(const uint32_t*) (xrow + mt * xstep16 + xstep8 + k0);
                a[3] = *(const uint32_t*) (xrow + mt * xstep16 + xstep8 + k0 + 8);
            }
            mma_f16::mma16816h(acc[mt], a, b0, b1);
        }
    }
#pragma unroll
    for (int mt = 0; mt < kMPerBlock / 16; ++mt) {
        if (mt >= n_mt) break;
        const int r0 = t0 + mt * 16 + gid, r1 = r0 + 8;
        if (r0 < T && n_a < n_out) y[(int64_t) r0 * n_out + n_a] = acc[mt][0];
        if (r0 < T && n_b < n_out) y[(int64_t) r0 * n_out + n_b] = acc[mt][1];
        if (r1 < T && n_a < n_out) y[(int64_t) r1 * n_out + n_a] = acc[mt][2];
        if (r1 < T && n_b < n_out) y[(int64_t) r1 * n_out + n_b] = acc[mt][3];
    }
}

// The mma tiling's grid: kRowsPerBlock output rows and kMPerBlock tokens per block.
dim3 mma_grid(int n_out, int T) {
    return dim3((unsigned) ((n_out + kRowsPerBlock - 1) / kRowsPerBlock), (unsigned) ((T + kMPerBlock - 1) / kMPerBlock));
}

}  // namespace

void fracq4_dequant_f16(const void* w, int64_t rows, int64_t cols, uint16_t* out, void* stream) {
    if (rows < 0 || cols < 0 || cols % kGroup != 0) {
        basalt::log::error("basalt", "fracq4_dequant_f16: rows %lld cols %lld: need non-negative rows and cols a "
                                     "multiple of %d",
                           (long long) rows, (long long) cols, kGroup);
        std::exit(1);
    }
    if (rows == 0 || cols == 0) return;
    const int64_t G = cols / kGroup;
    const int64_t rowbytes = G * kBlockBytes;
    const int64_t total = rows * G * 8;
    const int block = 256;
    fracq4_dequant_kernel<<<(unsigned) ((total + block - 1) / block), block, 0, (cudaStream_t) stream>>>(
        (const uint8_t*) w, rows, (int) G, rowbytes, (int) cols, out);
    ck(cudaGetLastError(), "fracq4_dequant_f16 launch");
}

void fracq4_gemm_s4(const void* w, const float* x, int T, int n_out, int n_in, float* y, void* stream) {
    check_shape("fracq4_gemm_s4", T, n_out, n_in);
    cudaStream_t s = (cudaStream_t) stream;
    const int G = n_in / kGroup;
    const size_t qa_bytes = align256((size_t) T * (n_in / 2));
    const size_t scale_bytes = align256((size_t) T * G * sizeof(float));
    void* scratch = nullptr;
    ck(cudaMallocAsync(&scratch, qa_bytes + 2 * scale_bytes, s), "fracq4_gemm_s4: scratch");
    uint8_t* qa = (uint8_t*) scratch;
    float* ascale = (float*) ((uint8_t*) scratch + qa_bytes);
    int* asum = (int*) ((uint8_t*) scratch + qa_bytes + scale_bytes);
    const int warps = T * G;
    fracq4_quant_kernel<7, true><<<(warps + 7) / 8, 256, 0, s>>>(x, T, n_in, G, qa, ascale, asum);
    ck(cudaGetLastError(), "fracq4_gemm_s4: quantize");
#if defined(BASALT_CUDA_CC) && BASALT_CUDA_CC >= 90
    // the scalar fallback (see the kernel): one output per thread
    fracq4_s4_gemm_kernel<<<dim3((unsigned) ((n_out + 255) / 256), (unsigned) T), 256, 0, s>>>(
        (const uint8_t*) w, qa, ascale, asum, T, n_out, G, y);
#else
    fracq4_s4_gemm_kernel<<<mma_grid(n_out, T), kThreads, 0, s>>>(
        (const uint8_t*) w, qa, ascale, asum, T, n_out, G, y);
#endif
    ck(cudaGetLastError(), "fracq4_gemm_s4: gemm");
    ck(cudaFreeAsync(scratch, s), "fracq4_gemm_s4: free");
}

void fracq4_gemm_s8(const void* w, const float* x, int T, int n_out, int n_in, float* y, void* stream) {
    check_shape("fracq4_gemm_s8", T, n_out, n_in);
    cudaStream_t s = (cudaStream_t) stream;
    const int G = n_in / kGroup;
    const size_t qa_bytes = align256((size_t) T * n_in);
    const size_t scale_bytes = align256((size_t) T * G * sizeof(float));
    void* scratch = nullptr;
    ck(cudaMallocAsync(&scratch, qa_bytes + 2 * scale_bytes, s), "fracq4_gemm_s8: scratch");
    int8_t* qa = (int8_t*) scratch;
    float* ascale = (float*) ((uint8_t*) scratch + qa_bytes);
    int* asum = (int*) ((uint8_t*) scratch + qa_bytes + scale_bytes);
    const int warps = T * G;
    fracq4_quant_kernel<127, false><<<(warps + 7) / 8, 256, 0, s>>>(x, T, n_in, G, qa, ascale, asum);
    ck(cudaGetLastError(), "fracq4_gemm_s8: quantize");
    fracq4_s8_gemm_kernel<<<mma_grid(n_out, T), kThreads, 0, s>>>(
        (const uint8_t*) w, qa, ascale, asum, T, n_out, G, y);
    ck(cudaGetLastError(), "fracq4_gemm_s8: gemm");
    ck(cudaFreeAsync(scratch, s), "fracq4_gemm_s8: free");
}

void fracq4_gemm_f16(const void* w, const float* x, int T, int n_out, int n_in, float* y, void* stream) {
    check_shape("fracq4_gemm_f16", T, n_out, n_in);
    cudaStream_t s = (cudaStream_t) stream;
    const int G = n_in / kGroup;
    const int64_t rowbytes = (int64_t) G * kBlockBytes;
    const size_t w16_bytes = align256((size_t) n_out * n_in * sizeof(uint16_t));
    const size_t x16_bytes = align256((size_t) T * n_in * sizeof(uint16_t));
    void* scratch = nullptr;
    ck(cudaMallocAsync(&scratch, w16_bytes + x16_bytes, s), "fracq4_gemm_f16: scratch");
    uint16_t* w16 = (uint16_t*) scratch;
    uint16_t* x16 = (uint16_t*) ((uint8_t*) scratch + w16_bytes);
    const int64_t total = (int64_t) n_out * G * 8;
    fracq4_dequant_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, s>>>((const uint8_t*) w, n_out, G, rowbytes,
                                                                            n_in, w16);
    ck(cudaGetLastError(), "fracq4_gemm_f16: dequantize");
    const int64_t total4 = (int64_t) T * n_in / 4;
    fracq4_x_f16_kernel<<<(unsigned) ((total4 + 255) / 256), 256, 0, s>>>(x, total4, x16);
    ck(cudaGetLastError(), "fracq4_gemm_f16: activations");
    fracq4_f16_gemm_kernel<<<mma_grid(n_out, T), kThreads, 0, s>>>(w16, x16, T, n_out, n_in, y);
    ck(cudaGetLastError(), "fracq4_gemm_f16: gemm");
    ck(cudaFreeAsync(scratch, s), "fracq4_gemm_f16: free");
}

}  // namespace basalt::kernels