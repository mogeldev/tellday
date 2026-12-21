// arch/asr4all/linear_i8.cpp - per-output-channel int8 linear.
//
// Why this exists is on LinearI8 in asr4all.h. The scheme is XNNPACK's
// qd8-f32-qc8w: weights int8 with one scale per output channel, activations
// quantized per token (per column of the [K, T] input) to uint8 = round(x/sx)
// + OFF, int32 accumulation over all of K with VPDPBUSD (u8 x s8), then one
// epilogue per output: y = (acc - OFF*colsum) * sx * sw + bias.
//
// Kernel tiers. x86 chooses at compile time (these TUs get -march=native under
// GGML_NATIVE, see src/CMakeLists.txt; the wheel lanes build per SIMD level):
//   AVX-512 VNNI+BW : 16-column panels, zmm accumulators, RN = 8 tokens/tile
//   AVX2 (+AVX-VNNI): 8-column panels, ymm, RN = 8. Without VNNI the u8*s8
//                     pair-sum goes through VPMADDUBSW, which saturates at
//                     int16, so activations use 7 bits (|q| <= 63, OFF 64)
//                     on that path only — 2*63*127 < 32767.
//   otherwise       : scalar, same layout.
// arm64 chooses at LOAD time: one Android binary is built for baseline armv8-a
// and must run on a Cortex-A76 (dotprod) and a Cortex-X4 (dotprod + i8mm)
// alike, so the SDOT and SMMLA tiles carry per-function target attributes and
// asr4all_pack_i8_linears picks one from the CPU's HWCAP bits. A CPU with
// neither packs nothing (see select_tier).
// Packed layout: [panel][K/4][PW][4] so one vector load yields PW columns x 4
// consecutive k, matching VPDPBUSD's 4-way dot per lane.

#include "asr4all.h"
#include "ggml-backend.h"
#include "transcribe-log.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__AVX2__)
#    include <immintrin.h>
#endif
#if defined(__aarch64__) && !defined(_MSC_VER)
#    define ASR4ALL_ARM64 1
#    include <arm_neon.h>
#    if defined(__linux__)  // Android included
#        include <asm/hwcap.h>
#        include <sys/auxv.h>
#    elif defined(__APPLE__)
#        include <sys/sysctl.h>
#    endif
#else
#    define ASR4ALL_ARM64 0
#endif

namespace transcribe::asr4all {

namespace {

#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512F__)
constexpr int  PW      = 16;
constexpr int  RN      = 8;  // measured on Zen 4: RN 8 ~= 12 < 4 << 16 (16 zmm accumulators spill)
constexpr int  Q_MAX   = 127;
constexpr int  OFF     = 128;
constexpr char KTIER[] = "avx512-vnni";
#elif defined(__AVX2__)
constexpr int PW = 8;
constexpr int RN = 8;
#    if defined(__AVXVNNI__) || defined(__AVX512VNNI__)
constexpr int  Q_MAX   = 127;
constexpr int  OFF     = 128;
constexpr char KTIER[] = "avx-vnni";
#    else
constexpr int  Q_MAX   = 63;
constexpr int  OFF     = 64;
constexpr char KTIER[] = "avx2-maddubs";
#    endif
#elif ASR4ALL_ARM64
// ARM. Both NEON tiles share the panel geometry and the activation format;
// they differ only in the k-group of the packed layout, which is therefore a
// per-LinearI8 field (KG) rather than a constant here.
//   dotprod: SDOT is s8 x s8, so activations are SYMMETRIC int8 rather than
//            the uint8-plus-offset x86 needs for VPDPBUSD. That drops the
//            colsum correction entirely; the weights and their per-channel
//            scales are identical either way, so the two paths differ only in
//            the last bit of the activation rounding. KG = 4.
//   i8mm:    SMMLA does a 2x8 by 8x2 int8 matrix product into a 2x2 int32
//            block, 32 MACs per instruction against SDOT's 16. Weights are
//            packed in 8-wide k groups holding two columns each (KG = 8), and
//            activations are consumed in token PAIRS to match.
// 16 columns x 4 tokens, measured on both a Cortex-X4 (Pixel 10) and a
// Cortex-A76 (Pixel 4): +4-6% at c512r8 and +7-10% at c16r4 over 8x8, while
// 16x8 REGRESSES 7-11% because 32 int32x4 accumulators spill. PW and RN are
// build-overridable so the blocking can be swept on a real device.
#    ifndef ASR4ALL_NEON_PW
#        define ASR4ALL_NEON_PW 16
#    endif
#    ifndef ASR4ALL_NEON_RN
#        define ASR4ALL_NEON_RN 4
#    endif
constexpr int PW     = ASR4ALL_NEON_PW;
constexpr int RN     = ASR4ALL_NEON_RN;
constexpr int Q_MAX  = 127;
constexpr int OFF    = 0;  // symmetric: no zero point
constexpr int KG_DOT = 4;  // k per packed group, SDOT layout
constexpr int KG_MM  = 8;  // k per packed group, SMMLA layout
static_assert(PW % 4 == 0 && RN % 2 == 0, "the NEON tiles want 4-column vectors and token pairs");
// The tiles are compiled for their ISA regardless of the TU's -march, so a
// baseline armv8-a build still contains them; the dispatcher only calls the
// one the CPU reports. When the TU already has the feature the attribute is
// redundant and harmless. ("+feat" is the spelling both clang and GCC take.)
#    if defined(__ARM_FEATURE_DOTPROD)
#        define ASR4ALL_TARGET_DOTPROD
#    else
#        define ASR4ALL_TARGET_DOTPROD __attribute__((target("+dotprod")))
#    endif
#    if defined(__ARM_FEATURE_MATMUL_INT8)
#        define ASR4ALL_TARGET_I8MM
#    else
#        define ASR4ALL_TARGET_I8MM __attribute__((target("+i8mm")))
#    endif
#else
constexpr int  PW      = 8;
constexpr int  RN      = 4;
constexpr int  Q_MAX   = 127;
constexpr int  OFF     = 128;
constexpr char KTIER[] = "scalar";
#endif
// Which kernel this process gets. Without a vectorized one the repack is a
// LOSS, not a win: on a Pixel 10 the scalar fallback measured 4.7 RTFx at
// c16r4 against 25.7 for ggml's own Q8_0 mul_mat (which on ARM is a real
// SDOT/i8mm kernel, unlike x86's tinyBLAS Q0 path). So a CPU with no kernel
// gets I8_TIER_NONE and every linear stays with ggml.
// ASR4ALL_I8_TIER=none|dotprod|i8mm (arm64, diagnostic) caps the choice — it
// can only take a tier the CPU actually has, so it cannot produce a SIGILL.
const char * tier_name(int tier) {
    switch (tier) {
        case I8_TIER_X86:
#if !ASR4ALL_ARM64
            return KTIER;
#else
            return "x86";
#endif
        case I8_TIER_NEON_DOTPROD:
            return "neon-dotprod";
        case I8_TIER_NEON_I8MM:
            return "neon-i8mm";
        default:
            return "none";
    }
}

#if ASR4ALL_ARM64
struct ArmFeatures {
    bool dotprod = false;
    bool i8mm    = false;
};

ArmFeatures detect_arm_features() {
    ArmFeatures f;
#    if defined(__linux__)
#        ifndef HWCAP_ASIMDDP
#            define HWCAP_ASIMDDP (1UL << 20)
#        endif
#        ifndef HWCAP2_I8MM
#            define HWCAP2_I8MM (1UL << 13)
#        endif
    const unsigned long hw  = getauxval(AT_HWCAP);
    const unsigned long hw2 = getauxval(AT_HWCAP2);
    f.dotprod               = (hw & HWCAP_ASIMDDP) != 0;
    f.i8mm                  = (hw2 & HWCAP2_I8MM) != 0;
#    elif defined(__APPLE__)
    int    v  = 0;
    size_t sz = sizeof(v);
    if (sysctlbyname("hw.optional.arm.FEAT_DotProd", &v, &sz, nullptr, 0) == 0) {
        f.dotprod = v != 0;
    }
    v  = 0;
    sz = sizeof(v);
    if (sysctlbyname("hw.optional.arm.FEAT_I8MM", &v, &sz, nullptr, 0) == 0) {
        f.i8mm = v != 0;
    }
#    endif
    // No probe on other OSes. Everywhere, a build that already assumes the
    // feature would fault elsewhere without it, so take it as given.
#    if defined(__ARM_FEATURE_DOTPROD)
    f.dotprod = true;
#    endif
#    if defined(__ARM_FEATURE_MATMUL_INT8)
    f.i8mm = true;
#    endif
    return f;
}
#endif

int select_tier() {
#if ASR4ALL_ARM64
    const ArmFeatures f    = detect_arm_features();
    int               tier = f.i8mm ? I8_TIER_NEON_I8MM : f.dotprod ? I8_TIER_NEON_DOTPROD : I8_TIER_NONE;
    if (const char * want = std::getenv("ASR4ALL_I8_TIER"); want != nullptr && *want != '\0') {
        int cap = -1;
        if (std::strcmp(want, "none") == 0) {
            cap = I8_TIER_NONE;
        } else if (std::strcmp(want, "dotprod") == 0) {
            cap = I8_TIER_NEON_DOTPROD;
        } else if (std::strcmp(want, "i8mm") == 0) {
            cap = I8_TIER_NEON_I8MM;
        }
        if (cap < 0) {
            log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "asr4all: ASR4ALL_I8_TIER=%s is not none|dotprod|i8mm; ignored", want);
        } else if (cap > tier) {
            log_msg(TRANSCRIBE_LOG_LEVEL_WARN,
                    "asr4all: ASR4ALL_I8_TIER=%s asked for a kernel this CPU lacks; using %s", want, tier_name(tier));
        } else {
            tier = cap;
        }
    }
    return tier;
#elif defined(__AVX2__) || (defined(__AVX512VNNI__) && defined(__AVX512BW__))
    return I8_TIER_X86;
#else
    return I8_TIER_NONE;
#endif
}

// The activation type is the ISA's: VPDPBUSD wants unsigned, SDOT wants signed.
#if ASR4ALL_ARM64
using ActT           = int8_t;
constexpr int kActLo = -127;
constexpr int kActHi = 127;
#else
using ActT           = uint8_t;
constexpr int kActLo = 0;
constexpr int kActHi = 255;
#endif

// ── Activation quantization: x [K, T] F32 -> ActT [T][K] + per-token scale ──
// Rows of xq are Kp long; the K..Kp tail is the offset value (a zero after
// the colsum correction, since the padded weights are zero).
void quant_tokens(const float * x, int K, int Kp, int t0, int t1, ActT * xq, float * sx) {
    for (int t = t0; t < t1; ++t) {
        const float * col  = x + static_cast<size_t>(t) * K;
        ActT *        out  = xq + static_cast<size_t>(t - t0) * Kp;
        float         amax = 0.0f;
        int           k    = 0;
#if defined(__AVX2__)
        __m256 mx = _mm256_setzero_ps();
        for (; k + 8 <= K; k += 8) {
            mx = _mm256_max_ps(mx, _mm256_andnot_ps(_mm256_set1_ps(-0.0f), _mm256_loadu_ps(col + k)));
        }
        float tmp[8];
        _mm256_storeu_ps(tmp, mx);
        for (float v : tmp) {
            amax = std::max(amax, v);
        }
#elif ASR4ALL_ARM64
        float32x4_t mxv = vdupq_n_f32(0.0f);
        for (; k + 4 <= K; k += 4) {
            mxv = vmaxq_f32(mxv, vabsq_f32(vld1q_f32(col + k)));
        }
        amax = std::max(amax, vmaxvq_f32(mxv));
#endif
        for (; k < K; ++k) {
            amax = std::max(amax, std::fabs(col[k]));
        }
        const float s   = amax / static_cast<float>(Q_MAX);
        const float inv = s > 0.0f ? 1.0f / s : 0.0f;
        sx[t - t0]      = s;
        k               = 0;
#if defined(__AVX2__)
        const __m256  vinv = _mm256_set1_ps(inv);
        const __m256i voff = _mm256_set1_epi32(OFF);
        for (; k + 8 <= K; k += 8) {
            __m256i vi = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(col + k), vinv));  // round-to-nearest-even
            vi         = _mm256_add_epi32(vi, voff);
            const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(vi), _mm256_extracti128_si256(vi, 1));
            _mm_storel_epi64((__m128i *) (out + k), _mm_packus_epi16(p16, p16));
        }
#endif
#if ASR4ALL_ARM64
        const float32x4_t vinv_n = vdupq_n_f32(inv);
        for (; k + 16 <= K; k += 16) {
            int32x4_t       q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(col + k + 0), vinv_n));
            int32x4_t       q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(col + k + 4), vinv_n));
            int32x4_t       q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(col + k + 8), vinv_n));
            int32x4_t       q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(col + k + 12), vinv_n));
            const int16x8_t s0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            const int16x8_t s1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            vst1q_s8(out + k, vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1)));
        }
#endif
        for (; k < K; ++k) {
            const int v = static_cast<int>(std::nearbyint(col[k] * inv)) + OFF;
            out[k]      = static_cast<ActT>(std::clamp(v, kActLo, kActHi));
        }
        for (; k < Kp; ++k) {
            out[k] = static_cast<ActT>(OFF);  // pad contributes 0 (x86 via colsum, ARM by being 0)
        }
    }
}

// ── Tiles ────────────────────────────────────────────────────────────────────
// One panel (PW output channels) x rn tokens. acc[j] lane c = sum_k u8 * s8.
// y is [T][M] row-major from the custom op's point of view (ggml [M, T]).
// Portable tile, also the odd-token tail for the pairwise i8mm kernel.
template <int rn>
void tile_scalar(const LinearI8 & W,
                 int              panel,
                 const ActT *     xq,
                 const float *    sx,
                 const float *    bias,
                 float *          y,
                 int              M) {
    const int      K    = W.Kp;
    const int8_t * wp   = W.q.data() + static_cast<size_t>(panel) * K * PW;
    const int      c0   = panel * PW;
    const int      cols = std::min(PW, M - c0);
    const int      kg   = W.KG;  // the packed layout's k-group (4, or 8 for i8mm)
    for (int j = 0; j < rn; ++j) {
        int32_t acc[PW] = {};
        for (int k = 0; k < K; k += kg) {
            const int8_t * wk = wp + static_cast<size_t>(k) * PW;
            for (int c = 0; c < PW; ++c) {
                for (int u = 0; u < kg; ++u) {
                    acc[c] += static_cast<int32_t>(xq[static_cast<size_t>(j) * K + k + u]) * wk[c * kg + u];
                }
            }
        }
        for (int c = 0; c < cols; ++c) {
            const float v = static_cast<float>(acc[c] - OFF * W.colsum[static_cast<size_t>(c0 + c)]) * sx[j] *
                            W.scale[static_cast<size_t>(c0 + c)];
            y[static_cast<size_t>(j) * M + c0 + c] = v + (bias != nullptr ? bias[c0 + c] : 0.0f);
        }
    }
}

#if ASR4ALL_ARM64
// The two NEON tiles. Each carries its ISA as a function attribute so a
// baseline armv8-a TU still compiles them; the compiler will not inline either
// into the (baseline) dispatcher, which is exactly what keeps SDOT/SMMLA out
// of the code a dotprod-less CPU executes.
template <int rn>
ASR4ALL_TARGET_I8MM void tile_mm(const LinearI8 & W,
                                 int              panel,
                                 const ActT *     xq,  // [rn][K] for tokens t0..t0+rn (already offset)
                                 const float *    sx,  // [rn]
                                 const float *    bias,
                                 float *          y,   // -> row t0
                                 int              M) {
    const int      K    = W.Kp;                        // padded: xq rows and packed panels are both Kp long
    const int8_t * wp   = W.q.data() + static_cast<size_t>(panel) * K * PW;
    const int      c0   = panel * PW;
    const int      cols = std::min(PW, M - c0);
    // SMMLA(r, a, b): r[2x2] += a[2x8] * b[8x2]^T. Feed `a` a TOKEN pair's 8 k
    // (two 64-bit loads combined; the activation buffer stays row-major, shared
    // with the SDOT path) and `b` a COLUMN pair's 8 k, which is what the KG=8
    // packing already holds contiguously. Result lanes are then
    // [t0.c0, t0.c1, t1.c0, t1.c1] — 32 MACs per instruction.
    if constexpr (rn % 2 != 0) {  // the pairwise kernel cannot do an odd tile
        tile_scalar<rn>(W, panel, xq, sx, bias, y, M);
        return;
    } else {
        constexpr int NP = PW / 2;  // column pairs per panel
        int32x4_t     acc[rn / 2][NP];
        for (int j = 0; j < rn / 2; ++j) {
            for (int c = 0; c < NP; ++c) {
                acc[j][c] = vdupq_n_s32(0);
            }
        }
        // The four column-pair vectors are invariant across the token loop, so they
        // are loaded ONCE per k-group. Written the other way round (loads inside the
        // j loop) the same kernel measured only +11% over SDOT instead of +38%:
        // 16 live accumulators leave the compiler no registers to hoist them into.
        for (int k = 0; k < K; k += 8) {
            const int8_t * wk = wp + static_cast<size_t>(k) * PW;
            int8x16_t      w[NP];
            for (int c = 0; c < NP; ++c) {
                w[c] = vld1q_s8(wk + c * 16);
            }
            for (int j = 0; j < rn / 2; ++j) {
                const int8_t *  a0 = xq + static_cast<size_t>(2 * j) * K + k;
                const int8x16_t av = vcombine_s8(vld1_s8(a0), vld1_s8(a0 + K));
                for (int c = 0; c < NP; ++c) {
                    acc[j][c] = vmmlaq_s32(acc[j][c], av, w[c]);
                }
            }
        }
        // Lane 0/1 of each column-pair belong to the even token, 2/3 to the odd one.
        float btmp[PW] = {};
        if (bias != nullptr) {
            std::memcpy(btmp, bias + c0, sizeof(float) * static_cast<size_t>(cols));
        }
        for (int j = 0; j < rn / 2; ++j) {
            for (int half = 0; half < 2; ++half) {
                const float32x4_t sx_j = vdupq_n_f32(sx[2 * j + half]);
                float             tmp[PW];
                float *           dstp = y + static_cast<size_t>(2 * j + half) * M + c0;
                // lanes 0,1 of a column-pair accumulator belong to the even token of
                // the pair and 2,3 to the odd one, so two pairs make one float32x4.
                for (int v = 0; v < NP / 2; ++v) {
                    const int32x4_t g =
                        half ? vcombine_s32(vget_high_s32(acc[j][2 * v]), vget_high_s32(acc[j][2 * v + 1])) :
                               vcombine_s32(vget_low_s32(acc[j][2 * v]), vget_low_s32(acc[j][2 * v + 1]));
                    const float32x4_t f = vmlaq_f32(vld1q_f32(btmp + v * 4), vcvtq_f32_s32(g),
                                                    vmulq_f32(vld1q_f32(W.scale.data() + c0 + v * 4), sx_j));
                    vst1q_f32((cols == PW ? dstp : tmp) + v * 4, f);
                }
                if (cols != PW) {
                    std::memcpy(dstp, tmp, sizeof(float) * static_cast<size_t>(cols));
                }
            }
        }
    }
}

template <int rn>
ASR4ALL_TARGET_DOTPROD void tile_dot(const LinearI8 & W,
                                     int              panel,
                                     const ActT *     xq,  // [rn][K] for tokens t0..t0+rn (already offset)
                                     const float *    sx,  // [rn]
                                     const float *    bias,
                                     float *          y,   // -> row t0
                                     int              M) {
    const int      K    = W.Kp;                            // padded: xq rows and packed panels are both Kp long
    const int8_t * wp   = W.q.data() + static_cast<size_t>(panel) * K * PW;
    const int      c0   = panel * PW;
    const int      cols = std::min(PW, M - c0);
    // SDOT: each 32-bit lane accumulates a 4-way s8 dot product, so one
    // vld1q_s8 of the packed panel covers 4 columns x 4 k, and the activation's
    // 4 bytes for those k are broadcast into every lane. Same [k/4][PW][4]
    // layout the x86 paths use; PW = 8 means two accumulators per token.
    constexpr int  NV   = PW / 4;  // int32x4 accumulators per token
    int32x4_t      acc[rn][NV];
    for (int j = 0; j < rn; ++j) {
        for (int v = 0; v < NV; ++v) {
            acc[j][v] = vdupq_n_s32(0);
        }
    }
    for (int k = 0; k < K; k += 4) {
        const int8_t * wk = wp + static_cast<size_t>(k) * PW;
        int8x16_t      w[NV];
        for (int v = 0; v < NV; ++v) {
            w[v] = vld1q_s8(wk + v * 16);
        }
        for (int j = 0; j < rn; ++j) {
            int32_t a;
            std::memcpy(&a, xq + static_cast<size_t>(j) * K + k, 4);
            const int8x16_t av = vreinterpretq_s8_s32(vdupq_n_s32(a));
            for (int v = 0; v < NV; ++v) {
                acc[j][v] = vdotq_s32(acc[j][v], w[v], av);
            }
        }
    }
    // Symmetric activations, so no zero-point term: y = acc * (sw * sx) + bias.
    float btmp[PW] = {};
    if (bias != nullptr) {
        std::memcpy(btmp, bias + c0, sizeof(float) * static_cast<size_t>(cols));
    }
    for (int j = 0; j < rn; ++j) {
        const float32x4_t sx_j = vdupq_n_f32(sx[j]);
        float             tmp[PW];
        for (int v = 0; v < NV; ++v) {
            const float32x4_t f = vmlaq_f32(vld1q_f32(btmp + v * 4), vcvtq_f32_s32(acc[j][v]),
                                            vmulq_f32(vld1q_f32(W.scale.data() + c0 + v * 4), sx_j));
            vst1q_f32((cols == PW ? y + static_cast<size_t>(j) * M + c0 : tmp) + v * 4, f);
        }
        if (cols != PW) {
            std::memcpy(y + static_cast<size_t>(j) * M + c0, tmp, sizeof(float) * static_cast<size_t>(cols));
        }
    }
}
#endif

template <int rn>
void tile(const LinearI8 & W,
          int              panel,
          const ActT *     xq,  // [rn][K] for tokens t0..t0+rn (already offset)
          const float *    sx,  // [rn]
          const float *    bias,
          float *          y,   // -> row t0
          int              M) {
#if ASR4ALL_ARM64
    switch (W.tier) {  // fixed at pack time, see asr4all_pack_i8_linears
        case I8_TIER_NEON_I8MM:
            tile_mm<rn>(W, panel, xq, sx, bias, y, M);
            break;
        case I8_TIER_NEON_DOTPROD:
            tile_dot<rn>(W, panel, xq, sx, bias, y, M);
            break;
        default:
            tile_scalar<rn>(W, panel, xq, sx, bias, y, M);
            break;
    }
#else
    const int      K    = W.Kp;  // padded: xq rows and packed panels are both Kp long
    const int8_t * wp   = W.q.data() + static_cast<size_t>(panel) * K * PW;
    const int      c0   = panel * PW;
    const int      cols = std::min(PW, M - c0);
#    if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512F__)
    __m512i acc[rn];
    for (int j = 0; j < rn; ++j) {
        acc[j] = _mm512_setzero_si512();
    }
    for (int k = 0; k < K; k += 4) {
        const __m512i wv = _mm512_loadu_si512((const void *) (wp + static_cast<size_t>(k) * PW));
        for (int j = 0; j < rn; ++j) {
            int32_t a;
            std::memcpy(&a, xq + static_cast<size_t>(j) * K + k, 4);
            acc[j] = _mm512_dpbusd_epi32(acc[j], _mm512_set1_epi32(a), wv);
        }
    }
    static_assert(OFF == 128, "the shift below is the OFF multiply");
    const __m512i cs = _mm512_slli_epi32(_mm512_loadu_si512((const void *) (W.colsum.data() + c0)), 7);  // *OFF
    const __m512  sw = _mm512_loadu_ps(W.scale.data() + c0);
    const __m512  bv = bias != nullptr ? _mm512_maskz_loadu_ps(static_cast<__mmask16>((1u << cols) - 1u), bias + c0) :
                                         _mm512_setzero_ps();
    for (int j = 0; j < rn; ++j) {
        const __m512 f = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(acc[j], cs)),
                                         _mm512_mul_ps(sw, _mm512_set1_ps(sx[j])), bv);
        _mm512_mask_storeu_ps(y + static_cast<size_t>(j) * M + c0, static_cast<__mmask16>((1u << cols) - 1u), f);
    }
#    elif defined(__AVX2__)
    __m256i acc[rn];
    for (int j = 0; j < rn; ++j) {
        acc[j] = _mm256_setzero_si256();
    }
    for (int k = 0; k < K; k += 4) {
        const __m256i wv = _mm256_loadu_si256((const __m256i *) (wp + static_cast<size_t>(k) * PW));
        for (int j = 0; j < rn; ++j) {
            int32_t a;
            std::memcpy(&a, xq + static_cast<size_t>(j) * K + k, 4);
            const __m256i av = _mm256_set1_epi32(a);
#        if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            acc[j] = _mm256_dpbusd_epi32(acc[j], av, wv);
#        elif defined(__AVXVNNI__)
            acc[j] = _mm256_dpbusd_avx_epi32(acc[j], av, wv);
#        else
            acc[j] = _mm256_add_epi32(acc[j], _mm256_madd_epi16(_mm256_set1_epi16(1), _mm256_maddubs_epi16(av, wv)));
#        endif
        }
    }
    const __m256i cs =
        _mm256_mullo_epi32(_mm256_loadu_si256((const __m256i *) (W.colsum.data() + c0)), _mm256_set1_epi32(OFF));
    const __m256 sw       = _mm256_loadu_ps(W.scale.data() + c0);
    float        btmp[PW] = {};
    if (bias != nullptr) {
        std::memcpy(btmp, bias + c0, sizeof(float) * static_cast<size_t>(cols));
    }
    const __m256 bv = _mm256_loadu_ps(btmp);
    for (int j = 0; j < rn; ++j) {
        const __m256 f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(acc[j], cs)),
                                         _mm256_mul_ps(sw, _mm256_set1_ps(sx[j])), bv);
        if (cols == PW) {
            _mm256_storeu_ps(y + static_cast<size_t>(j) * M + c0, f);
        } else {
            float tmp[PW];
            _mm256_storeu_ps(tmp, f);
            std::memcpy(y + static_cast<size_t>(j) * M + c0, tmp, sizeof(float) * static_cast<size_t>(cols));
        }
    }
#    else
    tile_scalar<rn>(W, panel, xq, sx, bias, y, M);
#    endif
#endif
}

// SiLU over one row, bit-identical to ggml's GGML_UNARY_OP_SILU: this is
// ggml_vec_silu_f32 (ggml-cpu/vec.h, its expf adapted from Arm's optimized
// routines) transcribed per ISA. We cannot call ggml's copy: it has no GGML_API
// and the library builds with hidden visibility, so it is unreachable as soon
// as ggml-cpu is a separate shared object (Android, GGML_BACKEND_DL). A plain
// x/(1+expf(-x)) loop was tried instead and moved a c16r4 argmax on the
// Pixel 10 while costing a few percent at c512r8 — the fused epilogue has to
// produce exactly what the ggml_silu node it replaced produced.
#if ASR4ALL_ARM64
inline float32x4_t v_expf(float32x4_t x) {
    const float32x4_t r = vdupq_n_f32(0x1.8p23f);
    const float32x4_t z = vfmaq_f32(r, x, vdupq_n_f32(0x1.715476p+0f));
    const float32x4_t n = vsubq_f32(z, r);
    const float32x4_t b = vfmsq_f32(vfmsq_f32(x, n, vdupq_n_f32(0x1.62e4p-1f)), n, vdupq_n_f32(0x1.7f7d1cp-20f));
    const uint32x4_t  e = vshlq_n_u32(vreinterpretq_u32_f32(z), 23);
    const float32x4_t k = vreinterpretq_f32_u32(vaddq_u32(e, vreinterpretq_u32_f32(vdupq_n_f32(1))));
    const uint32x4_t  c = vcagtq_f32(n, vdupq_n_f32(126));
    const float32x4_t u = vmulq_f32(b, b);
    const float32x4_t j =
        vfmaq_f32(vmulq_f32(vdupq_n_f32(0x1.ffffecp-1f), b),
                  vfmaq_f32(vfmaq_f32(vdupq_n_f32(0x1.fffdb6p-2f), vdupq_n_f32(0x1.555e66p-3f), b),
                            vfmaq_f32(vdupq_n_f32(0x1.573e2ep-5f), vdupq_n_f32(0x1.0e4020p-7f), b), u),
                  u);
    if (!vpaddd_u64(vreinterpretq_u64_u32(c))) {
        return vfmaq_f32(k, j, k);
    }
    const uint32x4_t  d  = vandq_u32(vclezq_f32(n), vdupq_n_u32(0x82000000));
    const float32x4_t s1 = vreinterpretq_f32_u32(vaddq_u32(d, vdupq_n_u32(0x7f000000)));
    const float32x4_t s2 = vreinterpretq_f32_u32(vsubq_u32(e, d));
    return vbslq_f32(vcagtq_f32(n, vdupq_n_f32(192)), vmulq_f32(s1, s1),
                     vbslq_f32(c, vmulq_f32(vfmaq_f32(s2, s2, j), s1), vfmaq_f32(k, k, j)));
}

inline float32x4_t v_silu(float32x4_t x) {
    const float32x4_t one   = vdupq_n_f32(1.0f);
    const float32x4_t neg_x = vsubq_f32(vdupq_n_f32(0.0f), x);
    return vdivq_f32(x, vaddq_f32(one, v_expf(neg_x)));
}
#elif defined(__AVX512F__) && defined(__AVX512DQ__)
inline __m512 v_expf(__m512 x) {
    const __m512 r = _mm512_set1_ps(0x1.8p23f);
    const __m512 z = _mm512_fmadd_ps(x, _mm512_set1_ps(0x1.715476p+0f), r);
    const __m512 n = _mm512_sub_ps(z, r);
    const __m512 b =
        _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.7f7d1cp-20f), _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.62e4p-1f), x));
    const __mmask16 d = _mm512_cmp_ps_mask(_mm512_abs_ps(n), _mm512_set1_ps(192), _CMP_GT_OQ);
    const __m512    u = _mm512_mul_ps(b, b);
    const __m512    j = _mm512_fmadd_ps(
        _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_set1_ps(0x1.0e4020p-7f), b, _mm512_set1_ps(0x1.573e2ep-5f)), u,
                        _mm512_fmadd_ps(_mm512_set1_ps(0x1.555e66p-3f), b, _mm512_set1_ps(0x1.fffdb6p-2f))),
        u, _mm512_fmadd_ps(_mm512_set1_ps(0x1.ffffecp-1f), b, _mm512_set1_ps(1.0F)));
    const __m512 res = _mm512_scalef_ps(j, n);
    if (_mm512_kortestz(d, d)) {
        return res;
    }
    const __m512 zero = _mm512_setzero_ps();
    const __m512 alt  = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(n, zero, _CMP_LE_OQ), _mm512_set1_ps(INFINITY), zero);
    return _mm512_mask_blend_ps(d, res, alt);
}

inline __m512 v_silu(__m512 x) {
    const __m512 neg_x = _mm512_sub_ps(_mm512_setzero_ps(), x);
    return _mm512_div_ps(x, _mm512_add_ps(_mm512_set1_ps(1), v_expf(neg_x)));
}
#elif defined(__AVX2__) && defined(__FMA__)
inline __m256 v_expf(__m256 x) {
    const __m256 r = _mm256_set1_ps(0x1.8p23f);
    const __m256 z = _mm256_fmadd_ps(x, _mm256_set1_ps(0x1.715476p+0f), r);
    const __m256 n = _mm256_sub_ps(z, r);
    const __m256 b =
        _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.7f7d1cp-20f), _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.62e4p-1f), x));
    const __m256i e = _mm256_slli_epi32(_mm256_castps_si256(z), 23);
    const __m256  k = _mm256_castsi256_ps(_mm256_add_epi32(e, _mm256_castps_si256(_mm256_set1_ps(1))));
    const __m256i c =
        _mm256_castps_si256(_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n), _mm256_set1_ps(126), _CMP_GT_OQ));
    const __m256 u = _mm256_mul_ps(b, b);
    const __m256 j = _mm256_fmadd_ps(
        _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(0x1.0e4020p-7f), b, _mm256_set1_ps(0x1.573e2ep-5f)), u,
                        _mm256_fmadd_ps(_mm256_set1_ps(0x1.555e66p-3f), b, _mm256_set1_ps(0x1.fffdb6p-2f))),
        u, _mm256_mul_ps(_mm256_set1_ps(0x1.ffffecp-1f), b));
    if (!_mm256_movemask_ps(_mm256_castsi256_ps(c))) {
        return _mm256_fmadd_ps(j, k, k);
    }
    const __m256i g  = _mm256_and_si256(_mm256_castps_si256(_mm256_cmp_ps(n, _mm256_setzero_ps(), _CMP_LE_OQ)),
                                        _mm256_set1_epi32(0x82000000u));
    const __m256  s1 = _mm256_castsi256_ps(_mm256_add_epi32(g, _mm256_set1_epi32(0x7f000000u)));
    const __m256  s2 = _mm256_castsi256_ps(_mm256_sub_epi32(e, g));
    const __m256i d =
        _mm256_castps_si256(_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n), _mm256_set1_ps(192), _CMP_GT_OQ));
    return _mm256_or_ps(
        _mm256_and_ps(_mm256_castsi256_ps(d), _mm256_mul_ps(s1, s1)),
        _mm256_andnot_ps(
            _mm256_castsi256_ps(d),
            _mm256_or_ps(_mm256_and_ps(_mm256_castsi256_ps(c), _mm256_mul_ps(_mm256_fmadd_ps(s2, j, s2), s1)),
                         _mm256_andnot_ps(_mm256_castsi256_ps(c), _mm256_fmadd_ps(k, j, k)))));
}

inline __m256 v_silu(__m256 x) {
    const __m256 neg_x = _mm256_sub_ps(_mm256_setzero_ps(), x);
    return _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1), v_expf(neg_x)));
}
#endif

void silu_row(float * row, int M) {
    int i = 0;
#if ASR4ALL_ARM64
    for (; i + 3 < M; i += 4) {
        vst1q_f32(row + i, v_silu(vld1q_f32(row + i)));
    }
#elif defined(__AVX512F__) && defined(__AVX512DQ__)
    for (; i + 15 < M; i += 16) {
        _mm512_storeu_ps(row + i, v_silu(_mm512_loadu_ps(row + i)));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; i + 7 < M; i += 8) {
        _mm256_storeu_ps(row + i, v_silu(_mm256_loadu_ps(row + i)));
    }
#endif
    for (; i < M; ++i) {  // ggml_silu_f32, the same scalar tail ggml uses
        row[i] = row[i] / (1.0f + expf(-row[i]));
    }
}

// Activation epilogue over one output row of M contiguous floats. Bit-identical
// to the ggml unary node it replaces (see Asr4allAct).
void act_row(int act, float * row, int M) {
    switch (act) {
        case ACT_RELU:
            for (int i = 0; i < M; ++i) {
                row[i] = (row[i] > 0.0f) ? row[i] : 0.0f;
            }
            break;
        case ACT_SIGMOID:
            for (int i = 0; i < M; ++i) {
                row[i] = 1.0f / (1.0f + std::exp(-row[i]));
            }
            break;
        case ACT_SILU:
            silu_row(row, M);
            break;
        default:
            break;
    }
}

// The custom op. dst [M, T] F32; src[0] x [K, T] F32 contiguous; src[1] bias
// [M] or absent. userdata -> LinearI8, whose `act` field carries the fused
// activation (set once by asr4all_lin_i8; a weight is only ever used with one).
// Threads split the tokens: each quantizes its own range into thread-local
// scratch, then sweeps every panel over it (a panel is at most K*PW = 18 KB,
// so the whole weight stays in L2), then applies the activation to its rows
// while they are still in cache.
void lin_i8_custom(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const LinearI8 & W   = *reinterpret_cast<const LinearI8 *>(userdata);
    const int        act = W.act;
    const float *    x   = static_cast<const float *>(dst->src[0]->data);
    GGML_ASSERT(dst->src[1] == nullptr || dst->src[1]->type == GGML_TYPE_F32);
    const float * bias = dst->src[1] != nullptr ? static_cast<const float *>(dst->src[1]->data) : nullptr;
    float *       y    = static_cast<float *>(dst->data);
    const int     M    = static_cast<int>(dst->ne[0]);
    const int     T    = static_cast<int>(dst->ne[1]);
    const int     K    = W.Kp;  // stride of the quantized rows
    const int     t0   = static_cast<int>((static_cast<int64_t>(T) * ith) / nth);
    const int     t1   = static_cast<int>((static_cast<int64_t>(T) * (ith + 1)) / nth);
    if (t1 <= t0) {
        return;
    }
    static thread_local std::vector<ActT>  xq;
    static thread_local std::vector<float> sx;
    xq.resize(static_cast<size_t>(t1 - t0) * K);
    sx.resize(static_cast<size_t>(t1 - t0));
    quant_tokens(x, W.K, W.Kp, t0, t1, xq.data(), sx.data());

    const int panels = W.Mp / PW;
    for (int p = 0; p < panels; ++p) {
        int t = t0;
        for (; t + RN <= t1; t += RN) {
            tile<RN>(W, p, xq.data() + static_cast<size_t>(t - t0) * K, sx.data() + (t - t0), bias,
                     y + static_cast<size_t>(t) * M, M);
        }
        for (; t + 4 <= t1; t += 4) {
            tile<4>(W, p, xq.data() + static_cast<size_t>(t - t0) * K, sx.data() + (t - t0), bias,
                    y + static_cast<size_t>(t) * M, M);
        }
        // the i8mm tile is pairwise, so take pairs before falling to the single-token tail
        for (; t + 2 <= t1; t += 2) {
            tile<2>(W, p, xq.data() + static_cast<size_t>(t - t0) * K, sx.data() + (t - t0), bias,
                    y + static_cast<size_t>(t) * M, M);
        }
        for (; t < t1; ++t) {
            tile<1>(W, p, xq.data() + static_cast<size_t>(t - t0) * K, sx.data() + (t - t0), bias,
                    y + static_cast<size_t>(t) * M, M);
        }
    }
    if (act != ACT_NONE) {
        for (int t = t0; t < t1; ++t) {
            act_row(act, y + static_cast<size_t>(t) * M, M);
        }
    }
}

// Dequantize one weight row-major [M][K] (ggml [K, M]) and pack it for the
// layout out.KG / out.tier already name. kg is a template parameter so the
// per-element index math below stays shifts and masks: with a runtime k-group
// the load of asr4all-m measured ~40 ms slower on a Pixel 10.
template <int kg> bool pack_one_kg(const ggml_tensor * t, LinearI8 & out) {
    const int K  = static_cast<int>(t->ne[0]);
    const int M  = static_cast<int>(t->ne[1]);
    const int Kp = (K + kg - 1) / kg * kg;
    if (K <= 0 || M <= 0) {
        return false;
    }
    const ggml_type_traits * tr = ggml_get_type_traits(t->type);
    if (t->type != GGML_TYPE_F32 && (tr == nullptr || tr->to_float == nullptr)) {
        return false;
    }
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    out.K  = K;
    out.Kp = Kp;
    out.M  = M;
    out.Mp = (M + PW - 1) / PW * PW;
    out.q.assign(static_cast<size_t>(out.Mp) * Kp, 0);
    out.scale.assign(static_cast<size_t>(out.Mp), 0.0f);
    out.colsum.assign(static_cast<size_t>(out.Mp), 0);
    std::vector<float> row(static_cast<size_t>(K));
    for (int m = 0; m < M; ++m) {
        if (t->type == GGML_TYPE_F32) {  // F32 has no to_float trait (identity)
            std::memcpy(row.data(), raw.data() + static_cast<size_t>(m) * t->nb[1],
                        sizeof(float) * static_cast<size_t>(K));
        } else {
            tr->to_float(raw.data() + static_cast<size_t>(m) * t->nb[1], row.data(), K);
        }
        float amax = 0.0f;
        for (float v : row) {
            amax = std::max(amax, std::fabs(v));
        }
        const float s                     = amax / 127.0f;
        const float inv                   = s > 0.0f ? 1.0f / s : 0.0f;
        out.scale[static_cast<size_t>(m)] = s;
        int32_t   cs                      = 0;
        const int panel                   = m / PW;
        const int col                     = m % PW;
        for (int k = 0; k < K; ++k) {
            const int v = std::clamp(static_cast<int>(std::nearbyint(row[static_cast<size_t>(k)] * inv)), -127, 127);
            out.q[(static_cast<size_t>(panel) * Kp + static_cast<size_t>(k / kg) * kg) * PW +
                  static_cast<size_t>(col) * kg + static_cast<size_t>(k % kg)] = static_cast<int8_t>(v);
            cs += v;
        }
        out.colsum[static_cast<size_t>(m)] = cs;
    }
    return true;
}

bool pack_one(const ggml_tensor * t, LinearI8 & out) {
    switch (out.KG) {
        case 4:
            return pack_one_kg<4>(t, out);
        case 8:
            return pack_one_kg<8>(t, out);
        default:
            return false;
    }
}

}  // namespace

transcribe_status asr4all_pack_i8_linears(Asr4allModel & m) {
    auto & w = m.weights;
    w.i8.clear();
    if (std::getenv("ASR4ALL_I8_LEGACY") != nullptr) {
        return TRANSCRIBE_OK;
    }
    // Every quantized 2-D tensor is a linear weight: the quant policy
    // (tools/transcribe-quantize/policy.cpp) quantizes nothing else.
    // ASR4ALL_I8_FROM_F32=1 (diagnostic): also pack the F32 2-D tensors of an
    // F32 file, i.e. per-channel int8 straight from fp32 with no Q8_0 step in
    // between — separates the block-quant error from the per-channel one.
    // (Non-linear 2-D F32 tensors get packed too; nothing ever looks them up.)
    const int tier = select_tier();
    if (tier == I8_TIER_NONE) {
        log_msg(TRANSCRIBE_LOG_LEVEL_INFO,
                "asr4all: no int8 SIMD kernel for this CPU in this build; leaving the linears to ggml, "
                "whose own quantized mul_mat is faster than this scalar fallback");
        return TRANSCRIBE_OK;
    }
#if ASR4ALL_ARM64
    const int kg = tier == I8_TIER_NEON_I8MM ? KG_MM : KG_DOT;
#else
    const int kg = 4;  // every x86 tile is a 4-way dot per 32-bit lane
#endif
    const bool from_f32 = std::getenv("ASR4ALL_I8_FROM_F32") != nullptr;
    size_t     n_bytes  = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(m.ctx_meta); t != nullptr; t = ggml_get_next_tensor(m.ctx_meta, t)) {
        if (ggml_n_dims(t) != 2 || t->data == nullptr) {
            continue;
        }
        // Only what the quant policy chose to block-quantize. The F16 2-D
        // tensors are deliberate policy decisions (enc.cond_proj: a softmax
        // -> embedding projection the policy keeps at F16), and packing them
        // per-channel int8 measurably cost trunk accuracy for no speed —
        // cond_proj is one small mul_mat per window.
        if (!ggml_is_quantized(t->type) && !(from_f32 && t->type == GGML_TYPE_F32)) {
            continue;
        }
        LinearI8 p;
        p.KG   = kg;
        p.tier = tier;
        if (!pack_one(t, p)) {
            continue;
        }
        n_bytes += p.q.size();
        w.i8.emplace(t, std::move(p));
    }
    if (!w.i8.empty() || from_f32) {
        log_msg(TRANSCRIBE_LOG_LEVEL_INFO, "asr4all: %zu linears repacked to per-channel int8 (%s kernel, %.1f MB)",
                w.i8.size(), tier_name(tier), static_cast<double>(n_bytes) / 1e6);
    }
    return TRANSCRIBE_OK;
}

const LinearI8 * asr4all_i8_for(const Asr4allWeights & w, const ggml_tensor * t) {
    if (t == nullptr || w.i8.empty()) {
        return nullptr;
    }
    const auto it = w.i8.find(t);
    return it == w.i8.end() ? nullptr : &it->second;
}

ggml_tensor * asr4all_lin_i8(ggml_context * ctx, const LinearI8 * p, ggml_tensor * b, ggml_tensor * x, int act) {
    GGML_ASSERT(p != nullptr && x->type == GGML_TYPE_F32 && x->ne[0] == p->K);
    GGML_ASSERT(act == ACT_NONE || act == ACT_RELU || act == ACT_SIGMOID || act == ACT_SILU);
    if (p->act != act && p->act != -1) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                "asr4all: mismatched activation on the same weight, had %d, now writing %d!", p->act, act);
        GGML_ASSERT(false);
    }
    p->act = act;

    if (!ggml_is_contiguous(x)) {
        x = ggml_cont(ctx, x);
    }
    ggml_tensor * args[2] = { x, b };
    void *        ud      = (void *) p;
    ggml_tensor * y       = ggml_custom_4d(ctx, GGML_TYPE_F32, p->M, x->ne[1], 1, 1, args, b != nullptr ? 2 : 1,
                                           lin_i8_custom, GGML_N_TASKS_MAX, ud);
    ggml_set_name(y, act == ACT_NONE ? "lin_i8" : "lin_i8+act");
    return y;
}

bool asr4all_is_lin_i8_op(const ggml_tensor * t) {
    if (t->op != GGML_OP_CUSTOM) {
        return false;
    }
    void * fn = nullptr;  // ggml_custom_4d stores the fn pointer first in op_params (as prof_bucket reads it)
    std::memcpy(&fn, t->op_params, sizeof(fn));
    return fn == reinterpret_cast<void *>(&lin_i8_custom);
}

}  // namespace transcribe::asr4all
