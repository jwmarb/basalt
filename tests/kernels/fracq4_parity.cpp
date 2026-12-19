// tests/kernels/fracq4_parity.cpp - the FRACQ4 kernels (include/basalt/kernels/fracq4.hpp) against a double-precision
// reference.
//
//     build/fracq4_parity     parity at small and odd shapes, batch and tiling independence, the model shapes' bench
//
// The reference dequantizes the packed weights in double and dots them with the activations, quantized by the same
// rule each kernel applies (per token, per 256-value group: symmetric, scale max|x| / 7 for the s4 path and / 127
// for the s8, codes rounded to nearest even and clamped, the identity scale 1.0 for an all-zero group); the FP16
// baseline's reference rounds the dequantized weights and the activations to FP16 first, exactly the conversions
// the kernels apply, so its parity is accumulation order alone.  The integer paths' dots are exact, so a token's
// result is bit for bit the same at any batch size and under any output-row tiling - both are checked here.
// Exit 77 without an sm_86-or-later Ampere device (the s4 tensor-core path's family; this fork builds for sm_86).
#include "basalt/kernels/fracq4.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {

#define CK(x)                                                        \
    do {                                                             \
        if ((x) != cudaSuccess) {                                    \
            std::fprintf(stderr, "cuda: %s: %s\n", #x,               \
                         cudaGetErrorString(cudaGetLastError()));    \
            std::exit(1);                                            \
        }                                                            \
    } while (0)

constexpr int kGroup = k::kFracQ4Group;
constexpr int kBlock = k::kFracQ4BlockBytes;

enum class Path { kS4, kS8, kF16 };
const char* path_name(Path p) { return p == Path::kS4 ? "s4" : p == Path::kS8 ? "s8" : "f16"; }

// ---- the fixture ----

// A packed FRACQ4 matrix: n_out rows of G groups of 256 values, 132 bytes a group.
struct Weights {
    int n_out = 0, G = 0;
    std::vector<uint8_t> bytes;
};

Weights make_weights(int n_out, int G, std::mt19937& rng) {
    Weights w;
    w.n_out = n_out;
    w.G = G;
    w.bytes.resize((size_t) n_out * G * kBlock);
    std::uniform_int_distribution<int> code(0, 15);
    std::uniform_real_distribution<float> scale(1.0f / 256.0f, 1.0f / 16.0f);   // positive, FP16-safe
    std::uniform_real_distribution<float> offset(-4.0f, 4.0f);
    for (int n = 0; n < n_out; ++n)
        for (int g = 0; g < G; ++g) {
            uint8_t* b = &w.bytes[((size_t) n * G + g) * kBlock];
            const uint16_t s = k::f16_from_f32(scale(rng)), o = k::f16_from_f32(offset(rng));
            b[0] = (uint8_t) (s & 0xFF);
            b[1] = (uint8_t) (s >> 8);
            b[2] = (uint8_t) (o & 0xFF);
            b[3] = (uint8_t) (o >> 8);
            for (int i = 0; i < kGroup / 2; ++i) b[4 + i] = (uint8_t) (code(rng) | (code(rng) << 4));
        }
    return w;
}

std::vector<float> make_x(int T, int n_in, std::mt19937& rng) {
    std::vector<float> x((size_t) T * n_in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < x.size(); ++i) x[i] = nd(rng);
    // an all-zero group (the identity-scale path) in token 0 and an all-zero token at the end
    if (n_in >= 2 * kGroup)
        std::fill(x.begin() + kGroup, x.begin() + 2 * kGroup, 0.0f);
    if (T >= 2)
        std::fill(x.end() - n_in, x.end(), 0.0f);
    return x;
}

template <class T>
T* up(const std::vector<T>& v) {
    T* d = nullptr;
    CK(cudaMalloc(&d, v.size() * sizeof(T)));
    CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <class T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> v(n);
    CK(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

// ---- the reference ----

// The activation quantization one kernel applies to a token's group, in the same FP32 operations (the clamp before
// the round keeps the cast in range; for the values that occur it is the kernel's round-then-clamp exactly).
struct TokenQ {
    std::vector<int> q;        // [T][n_in] codes
    std::vector<float> scale;  // [T][G]
    std::vector<int> sum;      // [T][G]
};

TokenQ quantize_ref(const std::vector<float>& x, int T, int n_in, int qmax) {
    const int G = n_in / kGroup;
    TokenQ tq;
    tq.q.resize((size_t) T * n_in);
    tq.scale.resize((size_t) T * G);
    tq.sum.resize((size_t) T * G);
    for (int t = 0; t < T; ++t)
        for (int g = 0; g < G; ++g) {
            const float* xg = &x[(size_t) t * n_in + (size_t) g * kGroup];
            float m = 0.0f;
            for (int i = 0; i < kGroup; ++i) m = fmaxf(m, fabsf(xg[i]));
            float scale = m / (float) qmax;
            if (!(scale > 0.0f)) scale = 1.0f;
            int sum = 0;
            for (int i = 0; i < kGroup; ++i) {
                const float clamped = fminf(fmaxf(xg[i] / scale, -(float) qmax), (float) qmax);
                const int q = (int) std::nearbyintf(clamped);
                tq.q[(size_t) t * n_in + (size_t) g * kGroup + i] = q;
                sum += q;
            }
            tq.scale[(size_t) t * G + g] = scale;
            tq.sum[(size_t) t * G + g] = sum;
        }
    return tq;
}

// One output in double.  The integer paths: the exact integer dot of the signed weight codes with the quantized
// activations, plus the (offset + 8) * activation-sum term, scaled by the group's scales.  The FP16 baseline: the
// dequantized weight and the activation, each rounded to FP16 exactly as the kernels round them, dotted in double.
double ref_out(const Weights& w, const std::vector<float>& x, Path p, const TokenQ* tq, int t, int n) {
    const int n_in = w.G * kGroup;
    const uint8_t* wr = &w.bytes[(size_t) n * w.G * kBlock];
    double s = 0.0;
    for (int g = 0; g < w.G; ++g) {
        const uint8_t* b = wr + (size_t) g * kBlock;
        const float wsc = k::fracq4_block_scale(b), woff = k::fracq4_block_offset(b);
        if (p == Path::kF16) {
            for (int i = 0; i < kGroup; ++i) {
                const int code = (i & 1) ? (b[4 + (i >> 1)] >> 4) : (b[4 + (i >> 1)] & 0xF);
                const float v = ((float) code + woff) * wsc;
                const double wd = (double) k::f32_from_f16(k::f16_from_f32(v));
                const double xd = (double) k::f32_from_f16(k::f16_from_f32(x[(size_t) t * n_in + (size_t) g * kGroup + i]));
                s += wd * xd;
            }
        } else {
            const int* q = &tq->q[(size_t) t * n_in + (size_t) g * kGroup];
            const float asc = tq->scale[(size_t) t * w.G + g];
            const double asum = (double) tq->sum[(size_t) t * w.G + g];
            long long idot = 0;
            for (int i = 0; i < kGroup; ++i) {
                const int code = (i & 1) ? (b[4 + (i >> 1)] >> 4) : (b[4 + (i >> 1)] & 0xF);
                idot += (long long) (code - 8) * q[i];
            }
            s += ((double) idot + (double) (woff + 8.0f) * asum) * (double) asc * (double) wsc;
        }
    }
    return s;
}

std::vector<double> ref_y(const Weights& w, const std::vector<float>& x, Path p, const TokenQ* tq, int T,
                          int n_out) {
    std::vector<double> y((size_t) T * n_out);
    for (int t = 0; t < T; ++t)
        for (int n = 0; n < n_out; ++n) y[(size_t) t * n_out + n] = ref_out(w, x, p, tq, t, n);
    return y;
}

// ---- comparison ----

// max abs, the aggregate L1 ratio, and the largest per-element ratio with the reference floored at 5% of its mean
// magnitude; a non-finite result counts apart (and fails)
struct Err {
    double max_abs = 0, rel = 0, max_rel = 0;
    size_t nonfinite = 0;
};
Err err_of(const std::vector<float>& a, const std::vector<double>& b) {
    Err e;
    double n = 0, d = 0;
    for (size_t i = 0; i < b.size(); ++i) d += std::fabs(b[i]);
    const double floor_ = 0.05 * d / (double) b.size() + 1e-30;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i])) {
            ++e.nonfinite;
            continue;
        }
        const double x = std::fabs((double) a[i] - b[i]);
        e.max_abs = std::max(e.max_abs, x);
        e.max_rel = std::max(e.max_rel, x / std::max(std::fabs(b[i]), floor_));
        n += x;
    }
    e.rel = n / (d + 1e-30);
    return e;
}
constexpr double kRelTol = 1e-4, kMaxRelTol = 1e-3;
bool err_ok(const Err& e) { return e.nonfinite == 0 && e.rel < kRelTol && e.max_rel < kMaxRelTol; }

bool bitwise_same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// ---- running the kernels ----

void run_gemm(Path p, const uint8_t* dw, const float* dx, int T, int n_out, int n_in, float* dy) {
    switch (p) {
        case Path::kS4: k::fracq4_gemm_s4(dw, dx, T, n_out, n_in, dy, nullptr); break;
        case Path::kS8: k::fracq4_gemm_s8(dw, dx, T, n_out, n_in, dy, nullptr); break;
        case Path::kF16: k::fracq4_gemm_f16(dw, dx, T, n_out, n_in, dy, nullptr); break;
    }
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
}

std::vector<float> gemm(Path p, const Weights& w, const std::vector<float>& x, int T, int n_out) {
    uint8_t* dw = up(w.bytes);
    float* dx = up(x);
    float* dy = nullptr;
    CK(cudaMalloc(&dy, (size_t) T * n_out * sizeof(float)));
    run_gemm(p, dw, dx, T, n_out, w.G * kGroup, dy);
    std::vector<float> y = down(dy, (size_t) T * n_out);
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dy);
    return y;
}

// ---- the benchmark ----

template <class F>
double time_us(F&& f, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) f();
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) f();
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return (double) ms * 1000.0 / iters;
}

void bench(int& fails) {
    struct BShape {
        int n_out, n_in;
    };
    const BShape shapes[] = {{19968, 6656}, {6656, 19968}, {6656, 6656}};
    const int Ts[] = {1, 16, 64};
    std::mt19937 rng(2026);
    std::printf("\nbenchmark: us per call, GB/s over FRACQ4 bytes (n_out * G * 132), TFLOP/s = 2*T*n_out*n_in\n");
    for (const BShape& s : shapes) {
        const int G = s.n_in / kGroup;
        const double wbytes = (double) s.n_out * G * kBlock;
        Weights w = make_weights(s.n_out, G, rng);
        uint8_t* dw = up(w.bytes);
        std::printf("[%d x %d]  FRACQ4 %.1f MB\n", s.n_out, s.n_in, wbytes / (1024.0 * 1024.0));
        uint16_t* d16 = nullptr;
        CK(cudaMalloc(&d16, (size_t) s.n_out * s.n_in * sizeof(uint16_t)));
        for (const int T : Ts) {
            std::vector<float> x = make_x(T, s.n_in, rng);
            float* dx = up(x);
            float* dy = nullptr;
            CK(cudaMalloc(&dy, (size_t) T * s.n_out * sizeof(float)));
            const double flops = 2.0 * T * s.n_out * s.n_in;
            // a spot check at the real shape: 32 random outputs of token 0 against the double reference
            {
                std::vector<float> y = gemm(Path::kS4, w, x, 1, s.n_out);
                const TokenQ tq = quantize_ref(x, 1, s.n_in, 7);
                std::vector<double> ref(32);
                std::vector<float> got(32);
                std::uniform_int_distribution<int> col(0, s.n_out - 1);
                for (int i = 0; i < 32; ++i) {
                    const int n = col(rng);
                    got[i] = y[(size_t) n];
                    ref[i] = ref_out(w, x, Path::kS4, &tq, 0, n);
                }
                const Err e = err_of(got, ref);
                if (!err_ok(e)) {
                    std::printf("  SPOT CHECK FAILED at [%d x %d] T=1 s4: max_abs %.3e max_rel %.3e\n", s.n_out,
                                s.n_in, e.max_abs, e.max_rel);
                    ++fails;
                }
            }
            const double t_s4 = time_us([&] { k::fracq4_gemm_s4(dw, dx, T, s.n_out, s.n_in, dy, nullptr); }, 3, 20);
            const double t_s8 = time_us([&] { k::fracq4_gemm_s8(dw, dx, T, s.n_out, s.n_in, dy, nullptr); }, 3, 20);
            const double t_dq = time_us(
                [&] { k::fracq4_dequant_f16(dw, s.n_out, s.n_in, d16, nullptr); }, 3,
                s.n_out * s.n_in > (1 << 28) ? 5 : 20);
            const double t_f16 = time_us([&] { k::fracq4_gemm_f16(dw, dx, T, s.n_out, s.n_in, dy, nullptr); }, 3,
                                         s.n_out * s.n_in > (1 << 28) ? 5 : 20);
            std::printf("  T=%-3d s4  %10.1f us  %8.1f GB/s  %7.2f TFLOP/s\n", T, t_s4, wbytes / (t_s4 * 1e-6) / 1e9,
                        flops / (t_s4 * 1e6));
            std::printf("       s8  %10.1f us  %8.1f GB/s  %7.2f TFLOP/s\n", t_s8, wbytes / (t_s8 * 1e-6) / 1e9,
                        flops / (t_s8 * 1e6));
            std::printf("       f16 %10.1f us  %8.1f GB/s  %7.2f TFLOP/s   (dequant %8.1f us, %6.1f GB/s)\n", t_f16,
                        wbytes / (t_f16 * 1e-6) / 1e9, flops / (t_f16 * 1e6), t_dq, wbytes / (t_dq * 1e-6) / 1e9);
            cudaFree(dx);
            cudaFree(dy);
        }
        cudaFree(d16);
        cudaFree(dw);
    }
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return 77;
    if (prop.major != 8 || prop.minor < 6) {
        std::fprintf(stderr,
                     "fracq4_parity: needs an sm_86-or-later Ampere device (this one is sm_%d%d), skipping\n",
                     prop.major, prop.minor);
        return 77;
    }
    std::printf("device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    int fails = 0;
    std::mt19937 rng(11);

    // ---- parity at small and odd shapes: partial row tiles, partial token tiles, one group, several ----
    struct Shape {
        int n_out, n_in, T;
    };
    const Shape shapes[] = {{64, 256, 1}, {997, 512, 7}, {2048, 1024, 16}, {33, 768, 5}};
    for (const Shape& s : shapes) {
        const int G = s.n_in / kGroup;
        Weights w = make_weights(s.n_out, G, rng);
        std::vector<float> x = make_x(s.T, s.n_in, rng);
        const TokenQ tq4 = quantize_ref(x, s.T, s.n_in, 7);
        const TokenQ tq8 = quantize_ref(x, s.T, s.n_in, 127);
        for (const Path p : {Path::kS4, Path::kS8, Path::kF16}) {
            const std::vector<float> y = gemm(p, w, x, s.T, s.n_out);
            const std::vector<double> ref = ref_y(w, x, p, p == Path::kF16 ? nullptr : (p == Path::kS4 ? &tq4 : &tq8),
                                                  s.T, s.n_out);
            const Err e = err_of(y, ref);
            std::printf("parity [%d x %d] T=%d %s: max_abs %.3e  rel %.3e  max_rel %.3e%s\n", s.n_out, s.n_in, s.T,
                        path_name(p), e.max_abs, e.rel, e.max_rel, err_ok(e) ? "" : "  FAIL");
            if (!err_ok(e)) ++fails;
        }
    }

    // ---- a token's result does not depend on the batch: T=1, 5 and 17, bit for bit ----
    {
        const int n_out = 2048, n_in = 1024;
        Weights w = make_weights(n_out, n_in / kGroup, rng);
        std::vector<float> x5 = make_x(5, n_in, rng);
        std::vector<float> x17 = make_x(17, n_in, rng);
        const std::vector<float> x1(x5.begin(), x5.begin() + n_in);   // the batch of one: token 0 alone
        std::copy(x5.begin(), x5.end(), x17.begin());   // the first five tokens of the wider batch are the same
        for (const Path p : {Path::kS4, Path::kS8, Path::kF16}) {
            const std::vector<float> y1 = gemm(p, w, x1, 1, n_out);
            const std::vector<float> y5 = gemm(p, w, x5, 5, n_out);
            const std::vector<float> y17 = gemm(p, w, x17, 17, n_out);
            const bool same5 = bitwise_same(y1, std::vector<float>(y5.begin(), y5.begin() + n_out));
            const bool same17 = bitwise_same(y1, std::vector<float>(y17.begin(), y17.begin() + n_out));
            std::printf("batch independence [%d x %d] %s: T=1 vs T=5 %s, T=1 vs T=17 %s\n", n_out, n_in,
                        path_name(p), same5 ? "bitwise" : "FAIL", same17 ? "bitwise" : "FAIL");
            if (!same5 || !same17) ++fails;
        }
    }

    // ---- the output rows' tiling: padded n_out, the first n_out columns bit for bit the same ----
    {
        const int n_out = 2048, n_pad = 2061, n_in = 1024, T = 5;
        Weights w = make_weights(n_pad, n_in / kGroup, rng);
        std::vector<float> x = make_x(T, n_in, rng);
        for (const Path p : {Path::kS4, Path::kS8, Path::kF16}) {
            const std::vector<float> y = gemm(p, w, x, T, n_out);
            const std::vector<float> yp = gemm(p, w, x, T, n_pad);
            bool same = true;
            for (int t = 0; t < T && same; ++t)
                for (int n = 0; n < n_out; ++n)
                    if (y[(size_t) t * n_out + n] != yp[(size_t) t * n_pad + n]) {
                        same = false;
                        break;
                    }
            std::printf("row tiling [%d + 13 pad x %d] %s: %s\n", n_out, n_in, path_name(p),
                        same ? "bitwise" : "FAIL");
            if (!same) ++fails;
        }
    }

    bench(fails);

    if (fails != 0) {
        std::printf("fracq4_parity: %d failure(s)\n", fails);
        return 1;
    }
    std::printf("fracq4_parity: PASS\n");
    return 0;
}