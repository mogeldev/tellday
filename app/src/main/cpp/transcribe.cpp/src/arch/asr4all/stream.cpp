// arch/asr4all/stream.cpp - asr4all streaming session (cached chunk inference).
//
// Mirrors the Python StreamingEncoder (modeling_asr4all.py): a fixed commit
// window (commit_chunk + lookahead 25-Hz frames) is processed per step, with
// the left context for every layer supplied by a per-window cache instead of
// in-window padding. Caches carried across windows:
//   stem   : the last stem_left 50-Hz input_proj frames
//   fir    : the last (l*dil) frames of the down-projected m per ConvBlock
//   se     : the last (se_window-1) frames of the up-projected y per ConvBlock
//   ldsa   : the last ldsa_left to_v frames per superblock
//   mhsa   : the last mhsa_left projected k/v frames per superblock (sliding)
// plus two real-frame counters (mhsa_valid, se_valid) that cap the zero-cache
// frames at stream start. Committed frames are bit-exact vs the offline
// sliding-window forward; the committed slice is greedy-CTC decoded and
// appended to the stable committed text (committed text never changes once
// emitted). See the Python _stem/_se_causal/_convblock/_ldsa/_mhsa_sliding.

#include "asr4all.h"

#if defined(__ARM_NEON)
#    include <arm_neon.h>
#endif
#include "conformer/conformer.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "transcribe-backend.h"
#include "transcribe-debug.h"
#include "transcribe-log.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
#if defined(__AVX2__)
#    include <immintrin.h>
#endif

namespace transcribe::asr4all {

namespace conf = transcribe::conformer;

void stream_threadpool_detach_free(const Asr4allModel & m, ggml_threadpool_t & pool) {
    if (pool == nullptr) {
        return;
    }
    if (!m.plan.scheduler_list.empty() && ggml_backend_is_cpu(m.plan.scheduler_list[0])) {
        ggml_backend_cpu_set_threadpool(m.plan.scheduler_list[0], nullptr);
    }
    ggml_threadpool_free(pool);
    pool = nullptr;
}

namespace {

// ── Fused activations ──────────────────────────────────────────────────────
// ggml's hardswish and sigmoid are scalar loops (ggml-cpu/vec.h), and every
// UNARY node is a separate sweep over the tensor. Applying the activation in
// the epilogue of the op that produced the values removes the node and the
// pass. Formulas are ggml's own, term for term (hardswish keeps the /6.0f
// division rather than *(1/6)), so a fused result is bit-identical to the
// unfused UNARY on finite inputs.
// Activation codes live in asr4all.h (Asr4allAct) so the int8 linear, the FIR
// op and the BN-affine op all speak the same ones.

static inline float act_scalar(float x, int act) {
    if (act == ACT_HARDSWISH) {
        return x * std::fmin(1.0f, std::fmax(0.0f, (x + 3.0f) * (1.0f / 6.0f)));
    }
    return x;
}

#if defined(__ARM_NEON)
// The x86 act_vec's twin. Same *(1/6) form as act_scalar, so a vectorized
// lane and a tail lane round identically.
static inline float32x4_t act_vec_neon(float32x4_t v, int act) {
    if (act == ACT_HARDSWISH) {
        const float32x4_t t = vmulq_n_f32(vaddq_f32(v, vdupq_n_f32(3.0f)), 1.0f / 6.0f);
        return vmulq_f32(v, vminq_f32(vdupq_n_f32(1.0f), vmaxq_f32(vdupq_n_f32(0.0f), t)));
    }
    return v;
}
#endif

#if defined(__AVX2__)
static inline __m256 act_vec(__m256 v, int act) {
    if (act == ACT_HARDSWISH) {
        const __m256 t = _mm256_mul_ps(_mm256_add_ps(v, _mm256_set1_ps(3.0f)), _mm256_set1_ps(1.0f / 6.0f));
        return _mm256_mul_ps(v, _mm256_min_ps(_mm256_set1_ps(1.0f), _mm256_max_ps(_mm256_setzero_ps(), t)));
    }
    return v;
}
#endif

// ── Op-time profiler (ASR4ALL_OP_PROFILE) ──────────────────────────────────
// The scheduler calls back once per node after it is computed; the delta from
// the previous callback is that node's wall time (1 thread, node-by-node, so
// the attribution is faithful up to per-node dispatch, which is itself a real
// cost of this graph shape). Custom ops are named by function pointer.
static void s_affine_custom(ggml_tensor * dst, int ith, int nth, void * userdata);
static void s_fir_dw_custom(ggml_tensor * dst, int ith, int nth, void * userdata);
static void s_se_tail_custom(ggml_tensor * dst, int ith, int nth, void * userdata);
static void s_ldsa_sum_custom(ggml_tensor * dst, int ith, int nth, void * userdata);

static const char * prof_bucket(const ggml_tensor * t) {
    if (t->op == GGML_OP_CUSTOM) {
        void * fn = nullptr;
        std::memcpy(&fn, t->op_params, sizeof(fn));
        if (asr4all_is_lin_i8_op(t)) {
            return "mul_mat:linear(int8)";
        }
        if (fn == (void *) &s_affine_custom) {
            if (std::strncmp(t->name, "affine_hs", 9) == 0) {
                return "custom:affine+hardswish";
            }
            if (std::strncmp(t->name, "affine_prehs", 12) == 0) {
                return "custom:affine(pre-hs tensor)";
            }
            return "custom:affine";
        }
        if (fn == (void *) &s_fir_dw_custom) {
            return "custom:fir_dw";
        }
        if (fn == (void *) &s_se_tail_custom) {
            return "custom:se_tail";
        }
        if (fn == (void *) &s_ldsa_sum_custom) {
            return "custom:ldsa_sum";
        }
        return "custom:other";
    }
    if (t->op == GGML_OP_MUL_MAT) {
        if (std::strncmp(t->name, "attn_kq", 7) == 0) {
            return "mul_mat:attn_kq";
        }
        if (std::strncmp(t->name, "attn_o", 6) == 0) {
            return "mul_mat:attn_o";
        }
        return "mul_mat:linear";
    }
    return ggml_op_name(t->op);
}

static void prof_add(Asr4allSession::StreamState & st, const char * bucket, int64_t us) {
    auto & e = st.prof[bucket];
    e.first += us;
    e.second += 1;
}

static bool prof_eval_cb(ggml_tensor * t, bool ask, void * ud) {
    if (ask) {
        return true;
    }
    auto &        st  = *static_cast<Asr4allSession::StreamState *>(ud);
    const int64_t now = ggml_time_us();
    prof_add(st, prof_bucket(t), now - st.prof_last_us);
    st.prof_last_us = now;
    return true;
}

// ── Small primitives (mirror encoder.cpp) ─────────────────────────────────
// A quantized weight that the loader repacked (see LinearI8) runs as the
// per-channel int8 custom op with the bias in its epilogue; everything else
// (F32/F16 files, ASR4ALL_I8_LEGACY=1) is ggml_mul_mat (+ add).
// Fresh constant-leaf context for a graph build (see StreamState::s_const_ctx).
transcribe_status stream_const_ctx_reset(Asr4allSession & s) {
    auto & st = s.st;
    if (st.s_const_buf != nullptr) {
        transcribe::safe_buffer_free(st.s_const_buf);
        st.s_const_buf = nullptr;
    }
    if (st.s_const_ctx != nullptr) {
        ggml_free(st.s_const_ctx);
        st.s_const_ctx = nullptr;
    }
    // (sfills / fir_kt_host / s_fir_kt_in are cleared by stream_const_ctx_reset)
    ggml_init_params ip{};
    ip.mem_size    = 4 * 1024 * 1024;  // metadata only (no_alloc), a few hundred leaves
    ip.no_alloc    = true;
    st.s_const_ctx = ggml_init(ip);
    return st.s_const_ctx != nullptr ? TRANSCRIBE_OK : TRANSCRIBE_ERR_OOM;
}

// Give the constant leaves a buffer of their own and fill them once.
transcribe_status stream_const_ctx_upload(Asr4allSession & s, const Asr4allModel & m) {
    auto & st      = s.st;
    st.s_const_buf = ggml_backend_alloc_ctx_tensors(st.s_const_ctx, m.plan.primary);
    if (st.s_const_buf == nullptr) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all stream: constant-leaf buffer allocation failed");
        return TRANSCRIBE_ERR_OOM;
    }
    for (size_t i = 0; i < st.s_fir_kt_in.size(); ++i) {
        ggml_backend_tensor_set(st.s_fir_kt_in[i], st.fir_kt_host[i].data(), 0,
                                st.fir_kt_host[i].size() * sizeof(float));
    }
    for (const auto & f : st.sfills) {
        ggml_backend_tensor_set(f.t, f.data, 0, f.n * sizeof(float));
    }
    return TRANSCRIBE_OK;
}

ggml_tensor * s_lin(ggml_context *   ctx,
                    Asr4allSession & s,
                    ggml_tensor *    w,
                    ggml_tensor *    b,
                    ggml_tensor *    x,
                    int              act = ACT_NONE) {
    if (const LinearI8 * p = asr4all_i8_for(static_cast<const Asr4allModel *>(s.model)->weights, w)) {
        return asr4all_lin_i8(ctx, p, b, x, act);  // activation in the op's epilogue
    }
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    if (b != nullptr) {
        y = ggml_add(ctx, y, ggml_reshape_2d(ctx, b, b->ne[0], 1));
    }
    switch (act) {
        case ACT_RELU:
            return ggml_relu(ctx, y);
        case ACT_SIGMOID:
            return ggml_sigmoid(ctx, y);
        case ACT_SILU:
            return ggml_silu(ctx, y);
        default:
            return y;
    }
}

// Linear with the output rows split at the largest multiple of 4. tinyBLAS
// declines a GEMM whose m is not 4-aligned and ggml falls back to a scalar
// vec_dot per row; the 257-way CTC and aux heads were on that path.
ggml_tensor * s_lin_split4(ggml_context * ctx, Asr4allSession & s, ggml_tensor * w, ggml_tensor * b, ggml_tensor * x) {
    const int64_t m = w->ne[1];
    if (m % 4 == 0 || m < 8 ||
        asr4all_i8_for(static_cast<const Asr4allModel *>(s.model)->weights, w) != nullptr) {  // int8 pads m itself
        return s_lin(ctx, s, w, b, x);
    }
    const int64_t m4 = m - (m % 4);
    ggml_tensor * w0 = ggml_view_2d(ctx, w, w->ne[0], m4, w->nb[1], 0);
    ggml_tensor * w1 = ggml_view_2d(ctx, w, w->ne[0], m - m4, w->nb[1], static_cast<size_t>(m4) * w->nb[1]);
    ggml_tensor * y  = ggml_concat(ctx, ggml_mul_mat(ctx, w0, x), ggml_mul_mat(ctx, w1, x), /*dim=*/0);
    if (b != nullptr) {
        y = ggml_add(ctx, y, ggml_reshape_2d(ctx, b, b->ne[0], 1));
    }
    return y;
}

static void s_affine_custom(ggml_tensor * dst, int ith, int nth, void * userdata);

ggml_tensor * s_apply_bn(ggml_context *   ctx,
                         ggml_tensor *    x,
                         const FusedBN &  bn,
                         int              C,
                         Asr4allSession & s,
                         int              act = ACT_NONE) {
    if (!bn.valid) {  // folded into the adjacent linear by the converter (stt.asr4all.bn_folded)
        return act == ACT_HARDSWISH ? ggml_hardswish(ctx, x) : x;
    }
    ggml_tensor * scale_t = ggml_new_tensor_1d(s.st.s_const_ctx, GGML_TYPE_F32, C);
    ggml_tensor * bias_t  = ggml_new_tensor_1d(s.st.s_const_ctx, GGML_TYPE_F32, C);
    ggml_set_input(scale_t);
    ggml_set_input(bias_t);
    s.st.sfills.push_back({ scale_t, bn.scale.data(), static_cast<size_t>(C) });
    s.st.sfills.push_back({ bias_t, bn.bias.data(), static_cast<size_t>(C) });
    // Fast path: contiguous F32 [C, T] input -> one fused custom op (affine +
    // optional activation) instead of mul + add [+ unary], each of which is a
    // separate sweep and thread-barrier group.
    if (getenv("TRANSCRIBE_BN_LEGACY") == nullptr && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
        x->nb[0] == sizeof(float)) {
        // ASR4ALL_NO_FUSE_HS=1: diagnostic — affine without the activation, then a
        // separate ggml hardswish node, to attribute cost between the two.
        const bool    unfuse  = act != ACT_NONE && getenv("ASR4ALL_NO_FUSE_HS") != nullptr;
        const int     act_in  = unfuse ? ACT_NONE : act;
        ggml_tensor * args[3] = { x, scale_t, bias_t };
        ggml_tensor * r = ggml_custom_4d(ctx, GGML_TYPE_F32, C, x->ne[1], 1, 1, args, 3, s_affine_custom,
                                         GGML_N_TASKS_MAX, reinterpret_cast<void *>(static_cast<intptr_t>(act_in)));
        ggml_set_name(r, act_in == ACT_NONE ? (act == ACT_NONE ? "affine" : "affine_prehs") : "affine_hs");
        if (unfuse) {
            r = ggml_hardswish(ctx, r);
        }
        return r;
    }
    ggml_tensor * y = ggml_mul(ctx, x, ggml_reshape_2d(ctx, scale_t, C, 1));
    y               = ggml_add(ctx, y, ggml_reshape_2d(ctx, bias_t, C, 1));
    if (act == ACT_HARDSWISH) {
        y = ggml_hardswish(ctx, y);
    }
    return y;
}

ggml_tensor * s_hardswish(ggml_context * ctx, ggml_tensor * x) {
    return ggml_hardswish(ctx, x);
}

// Depthwise FIR over channel-major [C, T] with explicit asymmetric padding
// (left_pre past / right_pre future). Mirrors encoder.cpp::dw_fir.
//
// Computed as a per-tap shift-multiply-accumulate rather than the
// im2col + dense matmul route: the depthwise kernel matrix [C*K, C] is
// one-hot per channel, so the dense matmul does C*K^2 FLOP per output
// frame where the FIR needs only C*K. Per tap k, the contribution is an
// elementwise multiply of a strided time view by the tap's C channel
// weights, accumulated over taps. Numerically identical up to floating-
//point summation order (verified against the im2col reference in the
// Stage-4 streaming tensor contract).
// Dequantize a (possibly F16) ggml tensor to a host F32 vector (K-fastest native
// order). Mirrors weights.cpp::readback_f32.
static bool dequant_f32(const ggml_tensor * t, std::vector<float> & out) {
    if (t == nullptr) {
        return false;
    }
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    out.assign(n, 0.0f);
    if (n == 0) {
        return true;
    }
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, n * sizeof(float));
        return true;
    }
    const auto * tt = ggml_get_type_traits(t->type);
    if (tt == nullptr || tt->to_float == nullptr) {
        return false;
    }
    const size_t         nbytes = ggml_nbytes(t);
    std::vector<uint8_t> raw(nbytes);
    ggml_backend_tensor_get(t, raw.data(), 0, nbytes);
    tt->to_float(raw.data(), out.data(), static_cast<int64_t>(n));
    return true;
}

// Streaming depthwise FIR (Python _fir / nn.Conv1d depthwise). x [C, T] channel-major;
// kernel [K, 1, C] (K fastest). Produces [C, out_T]:
//   out[c, t] = sum_k W[k, c] * x[c, t*stride + k*dilation - left_pre]
// with `right_pre` future taps zero-padded.
//
// The kernel is host-transposed ONCE (at graph build) into a C-fastest F32 leaf input so
// each tap's [C] weights are a contiguous block. The FIR itself runs as ONE
// GGML_OP_CUSTOM node (s_fir_dw_custom) instead of K muls + (K-1) adds + pad/cont:
// the old chain was ~2K+2 compute nodes per call and ~48% of the graph's compute
// nodes (each one a thread-barrier group); the custom op is one node and one pass.
// Numerics match the old chain: per tap, round(w*v) accumulated in tap order.
static void s_fir_dw_custom(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const auto &        p     = *static_cast<const Asr4allSession::StreamFirParams *>(userdata);
    const ggml_tensor * x     = dst->src[0];  // [C, T] F32, channel-major (nb[0]=4)
    const ggml_tensor * kt    = dst->src[1];  // [C, K] F32, C-fastest (tap k a contiguous [C] block)
    const int64_t       C     = dst->ne[0];
    const int64_t       T     = x->ne[1];
    const int64_t       K     = kt->ne[1];
    const int64_t       out_T = dst->ne[1];
    const size_t        xb1   = x->nb[1] / sizeof(float);  // time stride in floats
    const float *       xd    = (const float *) x->data;
    const float *       kd    = (const float *) kt->data;
    float *             od    = (float *) dst->data;
    // Split channels across threads.
    const int64_t       c0    = (C * ith) / nth;
    const int64_t       c1    = (C * (ith + 1)) / nth;
    if (c1 <= c0) {
        return;
    }
    const int64_t span = c1 - c0;

    // TAP-OUTER, CHANNEL-INNER, over a per-output accumulator.
    //
    // The obvious nest is (t, c, k): for each output channel run a K-tap dot
    // product. It is also the wrong one. `si = t*stride + k*dilation -
    // left_pre` and its in-bounds test do not depend on c, so that nest
    // recomputes three integer ops and a branch once per 8-channel group —
    // C/8 = 32 times more often than necessary on a 256-channel block. Those
    // scalar ops, not the arithmetic, were most of the op: this kernel showed
    // 14.7% of instructions on the c512r8 streaming path for 0.63% of the
    // model's multiply-adds (callgrind, 1 thread), i.e. ~23x the instructions
    // per MAC of the GEMM path.
    //
    // Hoisting the tap loop outward computes the index math K times per
    // output frame instead of K*C/8, and makes BOTH operand loads contiguous
    // (a fixed tap is a contiguous [C] block of the kernel; a fixed time index
    // is a contiguous [C] block of the input).
    //
    // BIT-IDENTICAL, not merely equivalent: for a given channel the taps still
    // accumulate in k = 0..K-1 order into the same running sum, so every
    // partial sum and every rounding is what the (t, c, k) nest produced. The
    // mul-and-add is likewise kept separate rather than fused — an FMA would
    // be more accurate and would still pass the enc.sb*.out tolerances, but
    // that is a numerics change and this one is not.
    std::vector<float> accbuf(static_cast<size_t>(span));
    float *            acc = accbuf.data();

    for (int64_t t = 0; t < out_T; ++t) {
        std::fill(acc, acc + span, 0.0f);
        for (int64_t k = 0; k < K; ++k) {
            const int64_t si = t * p.stride + k * p.dilation - p.left_pre;
            if (si < 0 || si >= T) {
                continue;  // zero pad: contributes nothing to any channel
            }
            const float * wk = kd + static_cast<size_t>(k) * C + c0;
            const float * vk = xd + static_cast<size_t>(si) * xb1 + c0;
            int64_t       c  = 0;
#if defined(__AVX2__)
            for (; c + 8 <= span; c += 8) {
                const __m256 a = _mm256_loadu_ps(acc + c);
                const __m256 w = _mm256_loadu_ps(wk + c);
                const __m256 v = _mm256_loadu_ps(vk + c);
                _mm256_storeu_ps(acc + c, _mm256_add_ps(a, _mm256_mul_ps(w, v)));
            }
#elif defined(__ARM_NEON)
            // vaddq(vmulq(..)) rather than vfmaq: the separate mul and add are
            // what the scalar and AVX2 paths do, and an FMA here would change
            // the result (see the note above).
            for (; c + 4 <= span; c += 4) {
                vst1q_f32(acc + c, vaddq_f32(vld1q_f32(acc + c), vmulq_f32(vld1q_f32(wk + c), vld1q_f32(vk + c))));
            }
#endif
            for (; c < span; ++c) {
                acc[c] = acc[c] + wk[c] * vk[c];
            }
        }
        // Fused epilogue (same rounding as the separate add/mul/add nodes):
        // out = fir + bias_add; out = out*gamma + beta.
        float * ocol = od + static_cast<size_t>(t) * C + c0;
        int64_t c    = 0;
#if defined(__AVX2__)
        for (; c + 8 <= span; c += 8) {
            __m256 r = _mm256_loadu_ps(acc + c);
            if (p.bias_add) {
                r = _mm256_add_ps(r, _mm256_loadu_ps(p.bias_add + c0 + c));
            }
            if (p.gamma) {
                const __m256 g = _mm256_loadu_ps(p.gamma + c0 + c);
                const __m256 b = _mm256_loadu_ps(p.beta + c0 + c);
                r              = _mm256_add_ps(_mm256_mul_ps(r, g), b);
            }
            _mm256_storeu_ps(ocol + c, act_vec(r, p.act));
        }
#elif defined(__ARM_NEON)
        for (; c + 4 <= span; c += 4) {
            float32x4_t r = vld1q_f32(acc + c);
            if (p.bias_add) {
                r = vaddq_f32(r, vld1q_f32(p.bias_add + c0 + c));
            }
            if (p.gamma) {
                r = vaddq_f32(vmulq_f32(r, vld1q_f32(p.gamma + c0 + c)), vld1q_f32(p.beta + c0 + c));
            }
            vst1q_f32(ocol + c, act_vec_neon(r, p.act));
        }
#endif
        for (; c < span; ++c) {
            float r = acc[c];
            if (p.bias_add) {
                r += p.bias_add[c0 + c];
            }
            if (p.gamma) {
                r = r * p.gamma[c0 + c] + p.beta[c0 + c];
            }
            ocol[c] = act_scalar(r, p.act);
        }
    }
}

static void s_affine_custom(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const int           act = static_cast<int>(reinterpret_cast<intptr_t>(userdata));
    const ggml_tensor * x   = dst->src[0];                        // [C, T] F32 contiguous
    const float *       g   = (const float *) dst->src[1]->data;  // [C]
    const float *       b   = (const float *) dst->src[2]->data;  // [C]
    const int64_t       C   = dst->ne[0];
    const int64_t       T   = dst->ne[1];
    const float *       xd  = (const float *) x->data;
    float *             od  = (float *) dst->data;
    // Split rows (t) across threads; each row is C contiguous floats.
    const int64_t       t0  = (T * ith) / nth;
    const int64_t       t1  = (T * (ith + 1)) / nth;
    for (int64_t t = t0; t < t1; ++t) {
        const float * xr   = xd + static_cast<size_t>(t) * C;
        float *       orow = od + static_cast<size_t>(t) * C;
        int64_t       c    = 0;
#if defined(__AVX2__)
        for (; c + 8 <= C; c += 8) {
            const __m256 v =
                _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(xr + c), _mm256_loadu_ps(g + c)), _mm256_loadu_ps(b + c));
            _mm256_storeu_ps(orow + c, act_vec(v, act));
        }
#elif defined(__ARM_NEON)
        for (; c + 4 <= C; c += 4) {
            const float32x4_t v = vaddq_f32(vmulq_f32(vld1q_f32(xr + c), vld1q_f32(g + c)), vld1q_f32(b + c));
            vst1q_f32(orow + c, act_vec_neon(v, act));
        }
#endif
        for (; c < C; ++c) {
            orow[c] = act_scalar(xr[c] * g[c] + b[c], act);
        }
    }
}

// LDSA windowed weighted sum as one custom op (replaces the w muls + (w-1)
// adds over [dh, h, T] views). vp [dh, h, left+T], a3 [w, h, T] (softmax
// weights, window fastest). out[dh, h, t] = sum_k vp[dh, h, t+k]*a3[k, h, t].
// Bit-identical to the mul/add chain: per k, round(vp*a) then round(acc+term)
// in k order (k=0 term added to zero, which is exact).
static void s_ldsa_sum_custom(ggml_tensor * dst, int ith, int nth, void * userdata) {
    (void) userdata;
    const ggml_tensor * vp  = dst->src[0];  // [dh, h, left+T] F32 contiguous
    const ggml_tensor * a3  = dst->src[1];  // [w, h, T] F32 contiguous
    const int64_t       dh  = dst->ne[0];
    const int64_t       h   = dst->ne[1];
    const int64_t       T   = dst->ne[2];
    const int64_t       w   = a3->ne[0];
    const float *       vpd = (const float *) vp->data;
    const float *       a3d = (const float *) a3->data;
    float *             od  = (float *) dst->data;
    // Split (hh, t) pairs across threads.
    const int64_t       nh  = h * T;
    const int64_t       n0  = (nh * ith) / nth;
    const int64_t       n1  = (nh * (ith + 1)) / nth;
    const int64_t       dh8 =
#if defined(__AVX2__)
        (dh / 8) * 8;
#elif defined(__ARM_NEON)
        (dh / 4) * 4;
#else
        0;
#endif
    for (int64_t idx = n0; idx < n1; ++idx) {
        const int64_t t  = idx % T;
        const int64_t hh = idx / T;
#if defined(__AVX2__)
        for (int64_t d = 0; d < dh8; d += 8) {
            __m256 acc = _mm256_setzero_ps();
            for (int64_t k = 0; k < w; ++k) {
                const __m256 v = _mm256_loadu_ps(vpd + d + hh * dh + (t + k) * dh * h);
                const __m256 a = _mm256_set1_ps(a3d[k + hh * w + t * (w * h)]);
                acc            = _mm256_add_ps(acc, _mm256_mul_ps(v, a));
            }
            _mm256_storeu_ps(od + d + hh * dh + t * (dh * h), acc);
        }
#endif
#if defined(__ARM_NEON) && !defined(__AVX2__)
        for (int64_t d = 0; d < dh8; d += 4) {
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (int64_t k = 0; k < w; ++k) {
                const float32x4_t v = vld1q_f32(vpd + d + hh * dh + (t + k) * dh * h);
                acc                 = vaddq_f32(acc, vmulq_n_f32(v, a3d[k + hh * w + t * (w * h)]));
            }
            vst1q_f32(od + d + hh * dh + t * (dh * h), acc);
        }
#endif
        for (int64_t d = dh8; d < dh; ++d) {
            float acc = 0.0f;
            for (int64_t k = 0; k < w; ++k) {
                const float v = vpd[d + hh * dh + (t + k) * dh * h];
                const float a = a3d[k + hh * w + t * (w * h)];
                acc           = acc + v * a;
            }
            od[d + hh * dh + t * (dh * h)] = acc;
        }
    }
}

// SE causal trailing-mean as one custom op (replaces the transpose+cumsum+
// transpose+pad+views+sub+arange+add+clamp+div chain). Inputs: yc [D, (cf-1)+T]
// (= [cache | y]), se_valid scalar. Output: h [D, T].
// Bit-identical to the original cumsum-difference chain: per channel the same
// sequential prefix sum (same order as ggml_cumsum over ne[0]), the same
// s = p[t+cf] - p[t] difference, the same clamp and division.
static void s_se_tail_custom(ggml_tensor * dst, int ith, int nth, void * userdata) {
    (void) userdata;
    const ggml_tensor * yc   = dst->src[0];  // [D, Tyc] F32 contiguous, D fastest
    const ggml_tensor * sv_t = dst->src[1];  // [1] se_valid
    const int           D    = static_cast<int>(dst->ne[0]);
    const int           T    = static_cast<int>(dst->ne[1]);
    const int           Tyc  = static_cast<int>(yc->ne[1]);
    const int           cf   = Tyc - T + 1;  // se_chunk
    const float         sv   = ((const float *) ggml_get_data(sv_t))[0];
    const size_t        yb1  = yc->nb[1] / sizeof(float);
    const size_t        ob1  = dst->nb[1] / sizeof(float);
    const float *       ycd  = (const float *) yc->data;
    float *             hd   = (float *) dst->data;
    // Split channels across threads; this thread owns [c0, c1).
    const int           c0   = (D * ith) / nth;
    const int           c1   = (D * (ith + 1)) / nth;
    const int           span = c1 - c0;
    if (span <= 0) {
        return;
    }
    // h[t] = (sum_{j<t+cf} y[j] - sum_{j<t} y[j]) / cnt(t): a trailing cf-frame
    // mean. The obvious nest is channel-outer with a per-channel prefix sum,
    // but [D, T] is D-fastest, so that walks time at a stride of D floats — a
    // gather that touched a new cache line per read and ran at ~0.4 Gelem/s.
    //
    // Time-outer instead, over two running row-sums: hi accumulates rows
    // < t+cf, lo accumulates rows < t, and both advance one contiguous row per
    // step. For every channel the additions still happen in ascending time
    // order into the same partial sums the prefix-sum formulation produced, so
    // hi[c] == p[t+cf], lo[c] == p[t] bit for bit and the output is unchanged.
    std::vector<float> hi(static_cast<size_t>(span), 0.0f);
    std::vector<float> lo(static_cast<size_t>(span), 0.0f);
    float * const      hip = hi.data();
    float * const      lop = lo.data();
    // warm-up: hi covers rows [0, cf-1)
    for (int j = 0; j < cf - 1 && j < Tyc; ++j) {
        const float * row = ycd + static_cast<size_t>(j) * yb1 + c0;
        for (int c = 0; c < span; ++c) {
            hi[c] += row[c];
        }
    }
    for (int t = 0; t < T; ++t) {
        // add row t+cf-1 to hi (rows [0, t+cf) now covered)
        {
            const float * row = ycd + static_cast<size_t>(t + cf - 1) * yb1 + c0;
            int           c   = 0;
#if defined(__ARM_NEON)
            for (; c + 4 <= span; c += 4) {
                vst1q_f32(hip + c, vaddq_f32(vld1q_f32(hip + c), vld1q_f32(row + c)));
            }
#endif
            for (; c < span; ++c) {
                hi[c] += row[c];
            }
        }
        const float cnt  = std::min(std::max(t + 1.0f + sv, 0.0f), static_cast<float>(cf));
        float *     orow = hd + static_cast<size_t>(t) * ob1 + c0;
        int         c    = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
        for (; c + 4 <= span; c += 4) {
            // divide rather than multiply by the reciprocal would differ in the
            // last bit; vdivq keeps the scalar path's result.
            vst1q_f32(orow + c, vdivq_f32(vsubq_f32(vld1q_f32(hip + c), vld1q_f32(lop + c)), vdupq_n_f32(cnt)));
        }
#endif
        for (; c < span; ++c) {
            orow[c] = (hi[c] - lo[c]) / cnt;
        }
        // rows [0, t+1) into lo for the next step
        {
            const float * row = ycd + static_cast<size_t>(t) * yb1 + c0;
            int           c   = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
            for (; c + 4 <= span; c += 4) {
                vst1q_f32(lop + c, vaddq_f32(vld1q_f32(lop + c), vld1q_f32(row + c)));
            }
#endif
            for (; c < span; ++c) {
                lo[c] += row[c];
            }
        }
    }
}

}  // namespace

bool asr4all_fir_kernel_ct(const ggml_tensor * kernel, int C, std::vector<float> & kt) {
    const int64_t      K = kernel->ne[0];
    std::vector<float> kbuf;  // kbuf[k + c*K] = W[k, c] (native K-fastest)
    if (!dequant_f32(kernel, kbuf) || kbuf.size() != static_cast<size_t>(C) * K) {
        return false;
    }
    kt.assign(static_cast<size_t>(C) * K, 0.0f);
    for (int64_t k = 0; k < K; ++k) {
        for (int c = 0; c < C; ++c) {
            kt[static_cast<size_t>(c) + static_cast<size_t>(k) * C] =
                kbuf[static_cast<size_t>(k) + static_cast<size_t>(c) * K];
        }
    }
    return true;
}

ggml_tensor * asr4all_fir_dw_op(ggml_context *                          ctx,
                                ggml_tensor *                           x,
                                ggml_tensor *                           kernT,
                                int                                     out_T,
                                const Asr4allSession::StreamFirParams * p) {
    ggml_tensor * args[2] = { x, kernT };
    ggml_tensor * y       = ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], out_T, 1, 1, args, 2, s_fir_dw_custom,
                                           GGML_N_TASKS_MAX, const_cast<Asr4allSession::StreamFirParams *>(p));
    ggml_set_name(y, "fir_dw");
    return y;
}

namespace {

ggml_tensor * s_dw_fir(ggml_context *   ctx,
                       ggml_tensor *    x,
                       ggml_tensor *    kernel,
                       int              C,
                       int              T,
                       int              stride,
                       int              dilation,
                       int              left_pre,
                       int              right_pre,
                       int              out_T,
                       Asr4allSession & s,
                       const FusedBN *  bn       = nullptr,
                       const float *    bias_add = nullptr) {
    (void) T;
    const int64_t      K = kernel->ne[0];
    // Host-transpose the kernel to C-fastest: kt[c + k*C] = W[k, c] (tap k contiguous).
    std::vector<float> kbuf;  // kbuf[k + c*K] = W[k, c] (native K-fastest)
    if (!dequant_f32(kernel, kbuf)) {
        return nullptr;
    }
    std::vector<float> kt(static_cast<size_t>(C) * K);
    for (int64_t k = 0; k < K; ++k) {
        for (int c = 0; c < C; ++c) {
            kt[static_cast<size_t>(c) + static_cast<size_t>(k) * C] =
                kbuf[static_cast<size_t>(k) + static_cast<size_t>(c) * K];
        }
    }
    s.st.fir_kt_host.push_back(std::move(kt));
    ggml_tensor * kernT = ggml_new_tensor_2d(s.st.s_const_ctx, GGML_TYPE_F32, C, K);  // [C, K] C-fastest, constant
    ggml_set_input(kernT);
    s.st.s_fir_kt_in.push_back(kernT);

    // Legacy mul/add chain (kept for A/B regression checks): K muls + (K-1) adds
    // over shifted views of a zero-padded copy of x, then the epilogue nodes.
    if (getenv("TRANSCRIBE_FIR_LEGACY")) {
        ggml_tensor * x3 = ggml_reshape_3d(ctx, x, x->ne[0], x->ne[1], 1);  // [C, T, 1]
        if (left_pre > 0 || right_pre > 0) {
            x3 = ggml_cont(ctx, ggml_pad_ext(ctx, x3, 0, 0, left_pre, right_pre, 0, 0, 0, 0));
        }
        ggml_tensor * acc = nullptr;
        for (int64_t k = 0; k < K; ++k) {
            ggml_tensor * vk = ggml_view_2d(ctx, x3, x3->ne[0], out_T, stride * x3->nb[1],
                                            static_cast<size_t>(k * dilation) * x3->nb[1]);
            ggml_tensor * wk =
                ggml_reshape_2d(ctx, ggml_view_1d(ctx, kernT, C, static_cast<size_t>(k) * C * kernT->nb[0]), C, 1);
            ggml_tensor * term = ggml_mul(ctx, vk, wk);
            acc                = (acc == nullptr) ? term : ggml_add(ctx, acc, term);
        }
        if (bias_add) {
            ggml_tensor * bt = ggml_new_tensor_1d(s.st.s_const_ctx, GGML_TYPE_F32, C);
            ggml_set_input(bt);
            s.st.sfills.push_back({ bt, bias_add, static_cast<size_t>(C) });
            acc = ggml_add(ctx, acc, ggml_reshape_2d(ctx, bt, C, 1));
        }
        if (bn) {
            acc = s_apply_bn(ctx, acc, *bn, C, s);
        }
        return ggml_cont(ctx, acc);
    }

    // x [C, T] channel-major (nb[0]=4); zero-padded conceptually by left_pre (left)
    // and right_pre (right) — the custom op applies the bounds check directly.
    if (s.st.s_fir_n >= 64) {
        fprintf(stderr, "asr4all: too many FIR custom ops (%d > 64)\n", s.st.s_fir_n);
        return nullptr;
    }
    s.st.s_fir_params[s.st.s_fir_n] = {
        stride, dilation, left_pre, right_pre, bias_add, bn ? bn->scale.data() : nullptr, bn ? bn->bias.data() : nullptr
    };
    void * ud = &s.st.s_fir_params[s.st.s_fir_n];
    s.st.s_fir_n++;
    ggml_tensor * args[2] = { x, kernT };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, C, out_T, 1, 1, args, 2, s_fir_dw_custom, GGML_N_TASKS_MAX, ud);
}

// Causal SE trailing-mean gate (Python _se_causal). y [D, T], cache [D, cf-1].
//   yc = [cache | y]; cs = cumsum(yc) over time; s = cs[cf-1:] - cs[:-1]
//   cnt[t] = min(t + 1 + se_valid, cf); h = s / cnt
//   gate = sigmoid(fc2(relu(fc1(h)))); return (y*gate, new_cache=yc[commit:commit+cf-1])
struct SeOut {
    ggml_tensor * y     = nullptr;  // gated [D, T]
    ggml_tensor * cache = nullptr;  // new cache [D, cf-1]
};

SeOut s_se_causal(ggml_context *         ctx,
                  Asr4allSession &       s,
                  ggml_tensor *          y,      // [D, T]
                  ggml_tensor *          cache,  // [D, cf-1]
                  const ConvBlockW &     cb,
                  const Asr4allHParams & hp,
                  int                    T,
                  int                    commit,
                  ggml_tensor *          se_valid) {
    const int D  = hp.d_model;
    const int cf = hp.se_chunk;  // 100

    // yc = [cache | y] along time -> [D, (cf-1) + T].
    ggml_tensor * yc = ggml_concat(ctx, cache, y, /*dim=*/1);  // [D, (cf-1)+T]

    ggml_tensor * h = nullptr;
    if (getenv("TRANSCRIBE_SE_LEGACY")) {
        // Legacy cumsum-difference chain (A/B regression reference).
        ggml_tensor * xt     = ggml_cont(ctx, ggml_transpose(ctx, yc));    // [Tyc, D]
        ggml_tensor * csum   = ggml_cumsum(ctx, xt);                       // [Tyc, D]
        ggml_tensor * cs     = ggml_cont(ctx, ggml_transpose(ctx, csum));  // [D, Tyc]
        ggml_tensor * cs_pad = ggml_pad_ext(ctx, cs, 0, 0, 1, 0, 0, 0, 0, 0);
        ggml_tensor * cs_lo  = ggml_view_2d(ctx, cs_pad, D, T, cs_pad->nb[1], /*offset=*/0);
        ggml_tensor * cs_hi  = ggml_view_2d(ctx, cs, D, T, cs->nb[1], static_cast<size_t>(cf - 1) * cs->nb[1]);
        ggml_tensor * s      = ggml_sub(ctx, cs_hi, cs_lo);  // [D, T]
        ggml_tensor * pos    = ggml_arange(ctx, 1.0f, static_cast<float>(T) + 1.0f, 1.0f);
        pos                  = ggml_add(ctx, pos, ggml_reshape_1d(ctx, se_valid, 1));
        pos                  = ggml_clamp(ctx, pos, 0.0f, static_cast<float>(cf));
        ggml_tensor * cnt    = ggml_reshape_2d(ctx, pos, 1, T);
        h                    = ggml_div(ctx, s, cnt);
    } else {
        // h = trailing cf-frame mean of yc (same math as the legacy chain,
        // computed in one custom op — see s_se_tail_custom).
        ggml_tensor * args[2] = { yc, se_valid };
        h = ggml_custom_4d(ctx, GGML_TYPE_F32, D, T, 1, 1, args, 2, s_se_tail_custom, GGML_N_TASKS_MAX, nullptr);
    }

    // gate = sigmoid(fc2(relu(fc1(h)))); y_gated = y * gate.
    ggml_tensor * g       = s_lin(ctx, s, cb.se_fc1_w, cb.se_fc1_b, h, ACT_RELU);
    g                     = s_lin(ctx, s, cb.se_fc2_w, cb.se_fc2_b, g, ACT_SIGMOID);
    ggml_tensor * y_gated = ggml_mul(ctx, y, g);  // [D, T]

    // new cache = yc[:, commit : commit + (cf-1)] (last cf-1 frames @ commit).
    ggml_tensor * ncache = ggml_view_2d(ctx, yc, D, cf - 1, yc->nb[1],
                                        static_cast<size_t>(commit) * yc->nb[1]);  // [D, cf-1]
    ncache               = ggml_cont(ctx, ncache);
    return { y_gated, ncache };
}

// Streaming ConvBlock (Python _convblock). x [D, T] -> (x, new_mem, new_fir, new_se).
struct CbOut {
    ggml_tensor * x     = nullptr;  // residual output [D, T]
    ggml_tensor * mem   = nullptr;  // new_mem [proj, T]
    ggml_tensor * fir_c = nullptr;  // new fir cache [proj, span]
    ggml_tensor * se_c  = nullptr;  // new se cache [D, cf-1]
};

CbOut s_convblock(ggml_context *         ctx,
                  ggml_tensor *          x,  // [D, T]
                  const ConvBlockW &     cb,
                  const Asr4allHParams & hp,
                  Asr4allSession &       s,
                  ggml_tensor *          prev_mem,
                  ggml_tensor *          fir_cache,  // [proj, span]
                  ggml_tensor *          se_cache,   // [D, cf-1]
                  int                    T,
                  int                    commit,
                  ggml_tensor *          se_valid) {
    const int D    = hp.d_model;
    const int proj = hp.proj_dim;
    const int span = cb.fir_left * cb.dilation;

    // m = hardswish(bn_down(pw_down(x)))  [proj, T]
    ggml_tensor * m = s_lin(ctx, s, cb.pw_down_w, cb.pw_down_b, x);
    m               = s_apply_bn(ctx, m, cb.bn_down, proj, s, ACT_HARDSWISH);

    // mcat = [fir_cache | m] -> [proj, span + T]; left context comes from the cache, the
    // right (future) context is padded by fir_right*dil inside the FIR.
    ggml_tensor * mcat  = ggml_concat(ctx, fir_cache, m, /*dim=*/1);  // [proj, span + T]
    const int     Tmc   = static_cast<int>(mcat->ne[1]);              // span + T
    // bn_fir is folded into the FIR custom op (same rounding order: the BN
    // mul/add ran on the FIR output, so the epilogue applies identically).
    ggml_tensor * m_fir = s_dw_fir(ctx, mcat, cb.fir_w, proj, Tmc, /*stride=*/1, cb.dilation,
                                   /*left_pre=*/0, /*right_pre=*/cb.fir_right * cb.dilation, T, s, &cb.bn_fir, nullptr);

    // DFSMN memory highway (within a conv run).
    if (!cb.group_start && prev_mem != nullptr) {
        m_fir = ggml_add(ctx, m_fir, prev_mem);
    }
    ggml_tensor * new_mem = m_fir;

    // new fir cache = mcat[:, commit : commit + span] (span frames @ commit).
    ggml_tensor * new_fir = ggml_view_2d(ctx, mcat, proj, span, mcat->nb[1], static_cast<size_t>(commit) * mcat->nb[1]);
    new_fir               = ggml_cont(ctx, new_fir);

    // y = bn_up(pw_up(m_fir)); y, new_se = se_causal(y, se_cache).
    ggml_tensor * up = s_lin(ctx, s, cb.pw_up_w, cb.pw_up_b, m_fir);  // [D, T]
    up               = s_apply_bn(ctx, up, cb.bn_up, D, s);
    SeOut         so = s_se_causal(ctx, s, up, se_cache, cb, hp, T, commit, se_valid);
    ggml_tensor * y  = so.y;

    // residual
    ggml_tensor * x_out = ggml_add(ctx, x, y);
    return { x_out, new_mem, new_fir, so.cache };
}

// Streaming LDSA (Python _ldsa). x [D, T], cache [D, left] -> (out, new_cache [D, left]).
struct LdsaOut {
    ggml_tensor * out   = nullptr;  // [D, T]
    ggml_tensor * cache = nullptr;  // [D, left]
};

LdsaOut s_ldsa(ggml_context *         ctx,
               ggml_tensor *          x,  // [D, T]
               const AttnW &          a,
               const Asr4allHParams & hp,
               Asr4allSession &       s,
               ggml_tensor *          cache,  // [D, left]
               int                    T,
               int                    commit) {
    const int D    = hp.d_model;
    const int h    = hp.n_heads;
    const int dh   = hp.head_dim();
    const int w    = hp.ldsa_window();  // left + right + 1
    const int left = hp.ldsa_left;

    ggml_tensor * xn = s_apply_bn(ctx, x, a.ldsa_norm, D, s);            // [D, T]
    ggml_tensor * v  = s_lin(ctx, s, a.ldsa_to_v_w, a.ldsa_to_v_b, xn);  // [D, T]
    ggml_tensor * a1 = s_lin(ctx, s, a.ldsa_w1_w, a.ldsa_w1_b, xn, ACT_SILU);
    a1               = s_lin(ctx, s, a.ldsa_to_w_w, a.ldsa_to_w_b, a1);  // [h*w, T]

    // a3 [w, h, T] (window fastest); softmax over the window (ne0=w).
    ggml_tensor * a3 = ggml_reshape_3d(ctx, a1, w, h, T);
    a3               = ggml_soft_max(ctx, a3);

    // v3 [dh, h, T]; vp = [cache_v3 | v3] along time -> [dh, h, left + T].
    ggml_tensor * v3  = ggml_reshape_3d(ctx, v, dh, h, T);
    ggml_tensor * cv3 = ggml_reshape_3d(ctx, cache, dh, h, left);
    ggml_tensor * vp  = ggml_concat(ctx, cv3, v3, /*dim=*/2);  // [dh, h, left + T]

    // out[dh, h, t] = sum_k vp[dh, h, t+k] * a3[k, h, t] — one custom op
    // instead of w muls + (w-1) adds (29 thread-barrier groups at w=15).
    ggml_tensor * out;
    if (getenv("TRANSCRIBE_LDSA_LEGACY")) {
        out = nullptr;
        for (int k = 0; k < w; ++k) {
            ggml_tensor * a_k3 =
                ggml_view_3d(ctx, a3, 1, h, T, a3->nb[1], a3->nb[2], static_cast<size_t>(k) * a3->nb[0]);
            ggml_tensor * vp_k =
                ggml_view_3d(ctx, vp, dh, h, T, vp->nb[1], vp->nb[2], static_cast<size_t>(k) * vp->nb[2]);
            ggml_tensor * term = ggml_mul(ctx, vp_k, a_k3);
            out                = (out == nullptr) ? term : ggml_add(ctx, out, term);
        }
    } else {
        ggml_tensor * ldsa_args[2] = { vp, a3 };
        out =
            ggml_custom_4d(ctx, GGML_TYPE_F32, dh, h, T, 1, ldsa_args, 2, s_ldsa_sum_custom, GGML_N_TASKS_MAX, nullptr);
    }
    ggml_tensor * out2d = ggml_reshape_2d(ctx, out, D, T);
    ggml_tensor * o     = s_lin(ctx, s, a.ldsa_to_out_w, a.ldsa_to_out_b, out2d);  // [D, T]

    // new cache = vp[:, :, commit : commit + left] -> [D, left].
    ggml_tensor * ncache = ggml_view_3d(ctx, vp, dh, h, left, vp->nb[1], vp->nb[2],
                                        static_cast<size_t>(commit) * vp->nb[2]);  // [dh, h, left]
    ncache               = ggml_reshape_2d(ctx, ggml_cont(ctx, ncache), D, left);
    return { o, ncache };
}

// Streaming sliding-window MHSA (Python _mhsa_sliding). x [D, T], cache [2D, left]
// -> (out, new_cache [2D, left]). The additive mask bias (leaf) is [left+T, T].
struct MhsaOut {
    ggml_tensor * out    = nullptr;  // [D, T]
    ggml_tensor * k_cpy  = nullptr;  // in-place write of this window's K into k_full (expand FIRST)
    ggml_tensor * v_cpy  = nullptr;  // in-place write of this window's V into v_full (expand FIRST)
    ggml_tensor * xn     = nullptr;  // [D, T] (after BN, for debug)
    ggml_tensor * xin    = nullptr;  // [D, T] (before BN, for debug)
    ggml_tensor * q      = nullptr;  // [dh, T, h] (after to_q + head split, for debug)
    ggml_tensor * k      = nullptr;  // [dh, Tk, h] (after to_kv + head split, for debug)
    ggml_tensor * v      = nullptr;  // [dh, Tk, h] (after to_kv + head split, for debug)
    ggml_tensor * kq     = nullptr;  // [Tk, T, h] (scores after scale+mask, for debug)
    ggml_tensor * kq_pre = nullptr;  // [Tk, T, h] (scores before mask, for debug)
    ggml_tensor * kq_raw = nullptr;  // [Tk, T, h] (scores before scale, for debug)
    ggml_tensor * attn   = nullptr;  // [Tk, T, h] (after softmax, for debug)
    ggml_tensor * o      = nullptr;  // [D, T] (after weighted sum + reshape, for debug)
};

MhsaOut s_mhsa(ggml_context *         ctx,
               ggml_tensor *          x,  // [D, T]
               const AttnW &          a,
               const Asr4allHParams & hp,
               Asr4allSession &       s,
               ggml_tensor *          k_full,  // [dh, Tk_pad, h] leaf: cache in cols [0,left), window at [left,left+T)
               ggml_tensor *          v_full,  // [Tk_pad, dh, h] leaf: same, time-fastest
               ggml_tensor *          scale_t,
               ggml_tensor *          mask_dense,               // [Tk_pad, T] (dense path only, else nullptr)
               const std::vector<ggml_tensor *> & mask_blocks,  // per query block [Kb, B] (banded path)
               int                                T) {
    const int  D      = hp.d_model;
    const int  h      = hp.n_heads;
    const int  dh     = hp.head_dim();
    const int  left   = hp.left_ctx;                      // mhsa_left
    const int  Tk     = static_cast<int>(k_full->ne[1]);  // padded key axis
    const int  Tk_raw = left + T;
    auto &     st     = s.st;
    const bool dense  = st.s_attn_dense;

    // WHY THE CACHE LIVES IN ATTENTION LAYOUT — see the commit that introduced
    // k_full/v_full: K and V are separate leaves already in the layout the two
    // GEMMs consume, this window's T columns are written in place, and the
    // next cache is a host-side slide. No concat, pad, split or V permute.
    //
    // WHY THE ATTENTION IS BANDED. A query at frame i attends keys
    // [i, i+left+right] of k_full — a band of left+right+1 columns (109 on
    // c512r8) out of Tk (646). The dense [Tk, T] score matrix therefore did
    // 5.9x the arithmetic the mask kept, and per-op timing put attn_kq +
    // soft_max + attn_o at 13% of the window on c512r8. Queries are processed
    // in blocks of B: block b's GEMMs and softmax run over only the Kb =
    // B+left+right keys it can see, with a [Kb, B] mask that carries the same
    // three conditions the dense mask did (band, real key, cache validity).
    // Numerically identical operands and reductions per query, so the result
    // matches the dense path to fp32 reassociation.
    //
    // ORDERING. ggml has no edge from "cpy into a view of k_full" to "mul_mat
    // reading k_full"; the caller expands k_cpy/v_cpy before the sink.

    const bool    dbg     = transcribe::debug::enabled();
    ggml_tensor * xin_dbg = dbg ? ggml_cont(ctx, x) : nullptr;
    ggml_tensor * xn      = s_apply_bn(ctx, x, a.attn_norm, D, s);                                        // [D, T]

    ggml_tensor * q  = s_lin(ctx, s, a.attn_to_q_w, a.attn_to_q_b, xn);                                   // [D, T]
    ggml_tensor * q3 = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, q, dh, h, T), 0, 2, 1, 3));  // [dh, T, h]

    ggml_tensor * kv    = s_lin(ctx, s, a.attn_to_kv_w, a.attn_to_kv_b, xn);                              // [2D, T]
    ggml_tensor * kv3   = ggml_reshape_3d(ctx, kv, dh, 2 * h, T);                                         // [dh, 2h, T]
    ggml_tensor * k_new = ggml_view_3d(ctx, kv3, dh, h, T, kv3->nb[1], kv3->nb[2], 0);
    ggml_tensor * v_new = ggml_view_3d(ctx, kv3, dh, h, T, kv3->nb[1], kv3->nb[2], static_cast<size_t>(h) * kv3->nb[1]);
    ggml_tensor * k_dst =
        ggml_view_3d(ctx, k_full, dh, T, h, k_full->nb[1], k_full->nb[2], static_cast<size_t>(left) * k_full->nb[1]);
    ggml_tensor * k_cpy = ggml_cpy(ctx, ggml_permute(ctx, k_new, 0, 2, 1, 3), k_dst);
    ggml_tensor * v_dst =
        ggml_view_3d(ctx, v_full, T, dh, h, v_full->nb[1], v_full->nb[2], static_cast<size_t>(left) * v_full->nb[0]);
    ggml_tensor * v_cpy = ggml_cpy(ctx, ggml_permute(ctx, v_new, 1, 2, 0, 3), v_dst);

    ggml_tensor * o      = nullptr;  // [dh, T, h]
    ggml_tensor * kq_dbg = nullptr, *kqpre_dbg = nullptr, *kqraw_dbg = nullptr, *attn_dbg = nullptr;
    if (dense) {
        ggml_tensor * kq = ggml_mul_mat(ctx, k_full, q3);  // [Tk, T, h]
        ggml_set_name(kq, "attn_kq");
        ggml_tensor * kq_raw = dbg ? ggml_cont(ctx, kq) : nullptr;
        ggml_tensor * kq_pre = nullptr;
        ggml_tensor * attn;
        if (dbg || getenv("TRANSCRIBE_SOFTMAX_LEGACY")) {
            kq     = ggml_mul(ctx, kq, ggml_reshape_1d(ctx, scale_t, 1));
            kq_pre = dbg ? ggml_cont(ctx, kq) : nullptr;
            kq     = ggml_add(ctx, kq, ggml_reshape_3d(ctx, mask_dense, Tk, T, 1));
            attn   = ggml_soft_max(ctx, kq);
        } else {
            attn = ggml_soft_max_ext(ctx, kq, mask_dense, st.s_attn_scale, 0.0f);
        }
        o = ggml_mul_mat(ctx, v_full, attn);  // [dh, T, h]
        ggml_set_name(o, "attn_o");
        if (dbg) {
            auto slice_tk = [&](ggml_tensor * t) -> ggml_tensor * {
                return t ? ggml_cont(ctx, ggml_view_3d(ctx, t, Tk_raw, T, h, t->nb[1], t->nb[2], 0)) : nullptr;
            };
            kq_dbg    = slice_tk(kq);
            kqpre_dbg = slice_tk(kq_pre);
            kqraw_dbg = slice_tk(kq_raw);
            attn_dbg  = slice_tk(attn);
        }
    } else {
        for (size_t bi = 0; bi < st.s_attn_blocks.size(); ++bi) {
            const auto &  blk = st.s_attn_blocks[bi];
            ggml_tensor * q_b =
                ggml_view_3d(ctx, q3, dh, blk.B, h, q3->nb[1], q3->nb[2], static_cast<size_t>(blk.i0) * q3->nb[1]);
            ggml_tensor * k_b  = ggml_view_3d(ctx, k_full, dh, blk.Kb, h, k_full->nb[1], k_full->nb[2],
                                              static_cast<size_t>(blk.i0) * k_full->nb[1]);
            ggml_tensor * v_b  = ggml_view_3d(ctx, v_full, blk.Kb, dh, h, v_full->nb[1], v_full->nb[2],
                                              static_cast<size_t>(blk.i0) * v_full->nb[0]);
            ggml_tensor * kq_b = ggml_mul_mat(ctx, k_b, q_b);  // [Kb, B, h]
            ggml_set_name(kq_b, "attn_kq");
            ggml_tensor * attn_b = ggml_soft_max_ext(ctx, kq_b, mask_blocks[bi], st.s_attn_scale, 0.0f);
            ggml_tensor * o_b    = ggml_mul_mat(ctx, v_b, attn_b);  // [dh, B, h]
            ggml_set_name(o_b, "attn_o");
            o = (o == nullptr) ? o_b : ggml_concat(ctx, o, o_b, /*dim=*/1);
        }
    }

    o                 = ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3));    // [dh, h, T]
    o                 = ggml_reshape_2d(ctx, o, D, T);
    ggml_tensor * out = s_lin(ctx, s, a.attn_to_out_w, a.attn_to_out_b, o);  // [D, T]

    ggml_tensor *k_dbg = nullptr, *v_dbg = nullptr;
    if (dbg) {
        k_dbg            = ggml_cont(ctx, ggml_view_3d(ctx, k_full, dh, Tk_raw, h, k_full->nb[1], k_full->nb[2], 0));
        ggml_tensor * vt = ggml_permute(ctx, v_full, 1, 0, 2, 3);  // [dh, Tk, h] (strided)
        v_dbg            = ggml_cont(ctx, ggml_view_3d(ctx, vt, dh, Tk_raw, h, vt->nb[1], vt->nb[2], 0));
    }
    return { out, k_cpy, v_cpy, xn, xin_dbg, q3, k_dbg, v_dbg, kq_dbg, kqpre_dbg, kqraw_dbg, attn_dbg, o };
}

}  // namespace

// ── Geometry ───────────────────────────────────────────────────────────────
namespace {

// Family-default geometry (the Python model.session() release deploy point).
constexpr int kDefaultCommit    = 16;  // 25-Hz frames
constexpr int kDefaultLookahead = 41;  // 25-Hz frames

// Effective default lookahead: the GGUF's deploy value when present, else the
// family constant.
static inline int default_lookahead(const Asr4allHParams & hp) {
    return hp.stream_lookahead > 0 ? hp.stream_lookahead : kDefaultLookahead;
}

// ── Resolving a caller's (commit, lookahead, right) triple ─────────────────
// LOOKAHEAD IS NOT AN INDEPENDENT KNOB. It is determined by right_ctx:
// right * n_superblocks + the trunk's FIR right span is the exactness minimum,
// and the release's six tiers are exactly the six (commit, right) pairs with
// their derived lookahead. So a caller that pins a right context and leaves
// lookahead at 0 must get the lookahead that right context needs, NOT the
// default tier's.
//
// Getting this wrong is silent: pinning right=32 (the c256r32 tier) against
// the default tier's lookahead of 18 leaves the band asking for 32 future
// frames when only 18 are in the window, so the mask clamps and the committed
// frames attend to less context than they were trained with. The output is
// plausible, slightly worse text — no error anywhere.
//
// `stream_lookahead` stays the fallback for the pre-tier lineage (asr4all-l),
// whose GGUF carries one operating point and no conv_right_span to derive from.
static inline void resolve_geometry(const Asr4allHParams & hp, int & commit, int & lookahead, int & right) {
    const bool menu = hp.has_tiers();
    if (commit == 0) {
        commit = menu ? hp.tier(hp.default_tier).commit : kDefaultCommit;
    }
    if (right == 0) {
        right = menu ? hp.tier(hp.default_tier).right : hp.right_ctx;
    }
    if (lookahead == 0) {
        lookahead = menu ? hp.lookahead_for(right) : default_lookahead(hp);
    }
}

// Window-width cap: commit + lookahead (defaults substituted for 0 fields).
// Beyond this the per-window attention workspace [Tk, T25] x heads x
// superblocks is unreasonably large for a streaming session.
constexpr int kMaxWindowT25 = 1024;  // ~41 s of audio per window

StreamGeom stream_geometry(const Asr4allHParams & hp, int commit_frames, int lookahead_frames, int right_ctx_frames) {
    StreamGeom g;
    resolve_geometry(hp, commit_frames, lookahead_frames, right_ctx_frames);
    g.commit_chunk   = commit_frames;
    g.lookahead      = lookahead_frames;
    g.right_ctx      = right_ctx_frames;
    g.r              = hp.rate_reduce;
    g.stem_win_extra = hp.stem_kernel - (hp.rate_reduce / 2) - 1;  // stem_k - stem_left - 1
    g.S50            = g.r * (g.commit_chunk + g.lookahead) + g.stem_win_extra;
    g.T25            = g.commit_chunk + g.lookahead;
    g.commit50       = g.r * g.commit_chunk;
    g.margin         = 2;
    g.spf            = 320;
    g.W              = (g.S50 + g.margin) * g.spf;
    return g;
}

}  // namespace

// ── Streaming graph build ──────────────────────────────────────────────────
namespace {

// Run one superblock's conv run (interleaved ConvBlock / ConvFFN with the
// DFSMN memory groups). Returns the running superblock state and appends the
// new FIR/SE caches (in execution order) to the session's output lists.
ggml_tensor * run_stream_conv_run(ggml_context *                     ctx,
                                  const Asr4allWeights &             w,
                                  const Asr4allHParams &             hp,
                                  Asr4allSession &                   s,
                                  ggml_tensor *                      x,
                                  int                                q,
                                  const std::vector<ggml_tensor *> & fir_c_in,
                                  const std::vector<ggml_tensor *> & se_c_in,
                                  int &                              cb_idx,
                                  int                                T25,
                                  int                                commit,
                                  ggml_tensor *                      se_valid_in) {
    const SuperblockW &           sb       = w.sbs[q];
    Asr4allSession::StreamState & st       = s.st;
    ggml_tensor *                 prev_mem = nullptr;
    for (size_t slot = 0; slot < sb.is_ffn.size(); ++slot) {
        if (sb.is_ffn[slot]) {
            const ConvFFNW & ff = sb.ffn[slot];
            ggml_tensor *    f  = s_lin(ctx, s, ff.up_w, ff.up_b, x);
            f                   = s_apply_bn(ctx, f, ff.bn1, hp.ffn_dim(), s, ACT_HARDSWISH);
            f                   = s_lin(ctx, s, ff.down_w, ff.down_b, f);
            f                   = s_apply_bn(ctx, f, ff.bn2, hp.d_model, s);
            x                   = ggml_add(ctx, x, f);
            prev_mem            = nullptr;
        } else {
            const ConvBlockW & cb = sb.conv[slot];
            CbOut              co =
                s_convblock(ctx, x, cb, hp, s, prev_mem, fir_c_in[cb_idx], se_c_in[cb_idx], T25, commit, se_valid_in);
            st.s_new_fir_c.push_back(co.fir_c);
            st.s_new_se_c.push_back(co.se_c);
            prev_mem = co.mem;
            x        = co.x;
            st.s_dump_cb.push_back(ggml_cont(ctx, x));
            ++cb_idx;
        }
    }
    return x;
}

void build_stream_graph(ggml_context * ctx, const Asr4allModel & model, Asr4allSession & s, const StreamGeom & g) {
    const Asr4allHParams &        hp = model.hparams;
    const Asr4allWeights &        w  = model.weights;
    Asr4allSession::StreamState & st = s.st;

    // Debug-only graph nodes (the tensor dumps of the numerical-validation
    // contract) are built only when the dumper is enabled. The hot path pays
    // nothing for them; validation runs set TRANSCRIBE_DUMP_DIR and get the
    // exact same graph as before.
    const bool dbg = transcribe::debug::enabled();

    st.sfills.clear();
    st.fir_kt_host.clear();
    st.s_fir_kt_in.clear();
    st.s_fir_n      = 0;
    st.sgraph       = nullptr;
    st.s_mel_in     = nullptr;
    st.s_out_logits = nullptr;
    st.s_attn_bias  = nullptr;
    st.s_new_stem_c = nullptr;
    st.s_new_fir_c.clear();
    st.s_new_se_c.clear();
    st.s_new_ldsa_c.clear();
    st.s_kv_cpy.clear();
    st.s_dump_stem   = nullptr;
    st.s_dump_hidden = nullptr;
    st.s_dump_logits = nullptr;
    st.s_dump_x50    = nullptr;
    for (auto & d : st.s_dump_sb) {
        d = nullptr;
    }
    for (int q = 0; q < 8; ++q) {
        st.s_dump_convout[q] = nullptr;
        st.s_dump_ldsa[q]    = nullptr;
        st.s_dump_mhsa[q]    = nullptr;
    }
    st.s_dump_cb.clear();

    const int D      = hp.d_model;
    const int commit = g.commit_chunk;  // 25-Hz committed frames
    const int T25    = g.T25;

    // mel input: [feat_dim, S50].
    st.s_mel_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.feat_dim, g.S50);
    ggml_set_input(st.s_mel_in);

    // stem cache input: [D, stem_left].
    const int     stem_left = hp.rate_reduce / 2;  // = 1
    ggml_tensor * stem_c_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, stem_left);
    ggml_set_input(stem_c_in);

    // input_proj -> [D, S50]; then the streaming stem (VALID conv over [cache | x]).
    ggml_tensor * x50 = s_lin(ctx, s, w.input_proj_w, w.input_proj_b, st.s_mel_in);  // [D, S50]
    st.s_dump_x50     = dbg ? ggml_cont(ctx, x50) : nullptr;
    transcribe::debug::mark_tensor_for_dump(st.s_dump_x50);
    ggml_tensor * xp    = ggml_concat(ctx, stem_c_in, x50, /*dim=*/1);  // [D, stem_left + S50]
    const int     Txp   = static_cast<int>(xp->ne[1]);
    // stem bias + stem_bn are folded into the FIR custom op epilogue (same
    // rounding order: add(bias) -> mul(gamma) -> add(beta)).
    ggml_tensor * ystem = s_dw_fir(ctx, xp, w.stem_dw_w, D, Txp, hp.rate_reduce, /*dilation=*/1,
                                   /*left_pre=*/0, /*right_pre=*/0, T25, s, &w.stem_bn, st.stem_dw_b_host.data());
    // hardswish fused into the stem FIR's epilogue (the op just registered).
    st.s_fir_params[st.s_fir_n - 1].act = ACT_HARDSWISH;
    st.s_dump_stem                      = ystem;
    transcribe::debug::mark_tensor_for_dump(ystem);

    // new stem cache = x50[:, commit50 - stem_left : commit50] -> [D, stem_left].
    ggml_tensor * new_stem =
        ggml_view_2d(ctx, x50, D, stem_left, x50->nb[1], static_cast<size_t>(g.commit50 - stem_left) * x50->nb[1]);
    st.s_new_stem_c = ggml_cont(ctx, new_stem);

    // SE validity counter input: [1].
    ggml_tensor * se_valid_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_set_input(se_valid_in);

    // Attention scale + mask bias.
    st.s_attn_scale       = 1.0f / std::sqrt(static_cast<double>(hp.head_dim()));
    ggml_tensor * scale_t = ggml_new_tensor_1d(st.s_const_ctx, GGML_TYPE_F32, 1);
    ggml_set_input(scale_t);
    st.s_attn_scale_t = scale_t;  // retained below (orphaned in the graph when dbg is off)
    st.sfills.push_back({ scale_t, &st.s_attn_scale, 1 });
    // The MHSA key time axis is padded to a multiple of 4 inside s_mhsa (see
    // there for why); the mask leaf matches the padded shape and the pad rows
    // are filled with the -inf mask constant host-side below.
    // Key axis: left cache + this window + right context (a query's band can
    // reach `right` frames past the window; those columns are zero pad and are
    // masked), rounded up to 4 for tinyBLAS.
    const int Tk_m  = (hp.left_ctx + T25 + g.right_ctx + 3) & ~3;
    st.s_Tk_pad     = Tk_m;
    st.s_attn_dense = getenv("ASR4ALL_ATTN_DENSE") != nullptr;
    st.s_attn_bias  = nullptr;
    st.s_attn_blocks.clear();
    st.s_attn_bias_blocks.clear();
    if (st.s_attn_dense) {
        st.s_attn_bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Tk_m, T25);
        ggml_set_input(st.s_attn_bias);
    } else {
        // Query blocks of B (multiple of 4 so every key offset stays aligned).
        // Block b sees keys [i0, i0 + Kb) with Kb = B + left + right rounded up,
        // clamped to the leaf; the last block may be short.
        int B = 64;
        if (const char * e = getenv("ASR4ALL_ATTN_BLOCK")) {
            B = std::max(4, (std::atoi(e) + 3) & ~3);
        }
        st.s_attn_B = B;
        for (int i0 = 0; i0 < T25; i0 += B) {
            Asr4allSession::StreamState::AttnBlock blk;
            blk.i0 = i0;
            blk.B  = std::min(B, T25 - i0);
            blk.Kb = std::min(((blk.B + hp.left_ctx + g.right_ctx) + 3) & ~3, Tk_m - i0);
            st.s_attn_blocks.push_back(blk);
            ggml_tensor * mb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, blk.Kb, blk.B);
            ggml_set_input(mb);
            st.s_attn_bias_blocks.push_back(mb);
        }
    }

    st.s_stem_c_in   = stem_c_in;
    st.s_se_valid_in = se_valid_in;

    // Per-ConvBlock FIR/SE cache inputs (leaf tensors), in execution order.
    st.s_fir_c_in.clear();
    st.s_se_c_in.clear();
    for (int q = 0; q < hp.n_superblocks; ++q) {
        const SuperblockW & sb = w.sbs[q];
        for (size_t slot = 0; slot < sb.is_ffn.size(); ++slot) {
            if (sb.is_ffn[slot]) {
                continue;
            }
            const ConvBlockW & cb   = sb.conv[slot];
            const int          span = cb.fir_left * cb.dilation;
            ggml_tensor *      fc   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.proj_dim, span);
            ggml_set_input(fc);
            st.s_fir_c_in.push_back(fc);
            ggml_tensor * sc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, hp.se_chunk - 1);
            ggml_set_input(sc);
            st.s_se_c_in.push_back(sc);
        }
    }
    int cb_idx = 0;

    // Superblocks.
    const int live_per_super = hp.conv_per_super + 1;
    st.s_ldsa_c_in.clear();
    st.s_k_full.clear();
    st.s_v_full.clear();
    ggml_tensor * x = ystem;  // running superblock state [D, T25]
    for (int q = 0; q < hp.n_superblocks; ++q) {
        const SuperblockW & sb = w.sbs[q];

        // LDSA + MHSA cache inputs (per superblock).
        ggml_tensor * ldsa_c_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, hp.ldsa_left);
        ggml_set_input(ldsa_c_in);
        st.s_ldsa_c_in.push_back(ldsa_c_in);
        // MHSA K/V leaves in attention layout (see s_mhsa). Tk_m is the padded key
        // axis computed above for the mask.
        // INPUT because the host uploads the cache slice; OUTPUT because the host
        // READS THEM BACK after compute. The second flag is not optional: the
        // graph allocator frees a leaf once its last consumer has run and hands
        // the memory to later intermediates, and only OUTPUT-flagged tensors are
        // exempt. Without it the readback returned whatever a later node left
        // there — on asr4all-m that was ~2x-growing garbage every window and the
        // transcript went blank after the first commit, while asr4all-s
        // happened to get an allocation pattern that never reused the block.
        ggml_tensor * k_full = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hp.head_dim(), Tk_m, hp.n_heads);
        ggml_set_input(k_full);
        ggml_set_output(k_full);
        st.s_k_full.push_back(k_full);
        ggml_tensor * v_full = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, Tk_m, hp.head_dim(), hp.n_heads);
        ggml_set_input(v_full);
        ggml_set_output(v_full);
        st.s_v_full.push_back(v_full);

        // Conv run (interleaved ConvBlock / ConvFFN, DFSMN memory groups).
        x = run_stream_conv_run(ctx, w, hp, s, x, q, st.s_fir_c_in, st.s_se_c_in, cb_idx, T25, commit, se_valid_in);
        if (dbg) {
            st.s_dump_convout[q] = ggml_cont(ctx, x);
            ggml_set_output(st.s_dump_convout[q]);
        }

        // LDSA (with the per-superblock left cache). Dump the DELTA (lo.out) to
        // match the ref oracle (which captures the _ldsa output, not the residual).
        LdsaOut lo = s_ldsa(ctx, x, sb.attn, hp, s, ldsa_c_in, T25, commit);
        st.s_new_ldsa_c.push_back(lo.cache);
        if (dbg) {
            st.s_dump_ldsa[q] = ggml_cont(ctx, lo.out);
            ggml_set_output(st.s_dump_ldsa[q]);
        }
        x = ggml_add(ctx, x, lo.out);

        // Sliding-window MHSA (with the per-superblock k/v cache). Dump the DELTA
        // (mo.out) to match the ref oracle (which captures the _mhsa_sliding output).
        MhsaOut mo =
            s_mhsa(ctx, x, sb.attn, hp, s, k_full, v_full, scale_t, st.s_attn_bias, st.s_attn_bias_blocks, T25);
        st.s_kv_cpy.push_back(mo.k_cpy);
        st.s_kv_cpy.push_back(mo.v_cpy);
        if (dbg) {
            st.s_dump_mhsa[q] = ggml_cont(ctx, mo.out);
            ggml_set_output(st.s_dump_mhsa[q]);
            st.s_dump_mhsa_xn[q] = ggml_cont(ctx, mo.xn);
            ggml_set_output(st.s_dump_mhsa_xn[q]);
        }
        st.s_dump_mhsa_q[q]     = mo.q;
        st.s_dump_mhsa_k[q]     = mo.k;
        st.s_dump_mhsa_v[q]     = mo.v;
        st.s_dump_mhsa_kq[q]    = mo.kq;
        st.s_dump_mhsa_kqpre[q] = mo.kq_pre;
        st.s_dump_mhsa_kqraw[q] = mo.kq_raw;
        st.s_dump_mhsa_attn[q]  = mo.attn;
        st.s_dump_mhsa_o[q]     = mo.o;
        for (ggml_tensor * t :
             { st.s_dump_mhsa_q[q], st.s_dump_mhsa_k[q], st.s_dump_mhsa_v[q], st.s_dump_mhsa_kq[q],
               st.s_dump_mhsa_kqpre[q], st.s_dump_mhsa_kqraw[q], st.s_dump_mhsa_attn[q], st.s_dump_mhsa_o[q] }) {
            if (t) {
                ggml_set_output(t);
            }
        }
        x = ggml_add(ctx, x, mo.out);

        // AttnFFN (macaron-ish: pre_norm, up, silu, down, residual, post_norm).
        ggml_tensor * ff = s_apply_bn(ctx, x, sb.attn_ffn.pre_norm, D, s);
        ff               = s_lin(ctx, s, sb.attn_ffn.up_w, sb.attn_ffn.up_b, ff, ACT_SILU);
        ff               = s_lin(ctx, s, sb.attn_ffn.down_w, sb.attn_ffn.down_b, ff);
        x                = ggml_add(ctx, x, ff);
        x                = s_apply_bn(ctx, x, sb.attn_ffn.post_norm, D, s);

        // Self-conditioning fires at exactly self_cond_layer. Fusion is
        // additive (m/l) or GIC-gated (asr4all-s); see encoder.cpp.
        if ((q + 1) * live_per_super == hp.self_cond_layer) {
            ggml_tensor * aux = s_lin_split4(ctx, s, w.aux_head_w, w.aux_head_b, x);  // [V, T25]
            aux               = ggml_soft_max(ctx, aux);                              // softmax over V (ne0)
            ggml_tensor * e   = s_lin(ctx, s, w.cond_proj_w, w.cond_proj_b, aux);     // [D, T25]
            if (hp.gic) {
                ggml_tensor * xe   = ggml_concat(ctx, x, e, 0);                       // [2D, T25]
                ggml_tensor * gate = s_lin(ctx, s, w.gic_gate_w, w.gic_gate_b, xe, ACT_SIGMOID);
                x                  = ggml_add(ctx, e, ggml_mul(ctx, gate, ggml_sub(ctx, x, e)));  // gate*x + (1-gate)*e
            } else {
                x = ggml_add(ctx, x, e);
            }
        }

        st.s_dump_sb[q] = x;
        transcribe::debug::mark_tensor_for_dump(x);
    }

    // Committed hidden: the first `commit` 25-Hz frames.
    ggml_tensor * hidden_c = ggml_view_2d(ctx, x, D, commit, x->nb[1], /*offset=*/0);
    st.s_dump_hidden       = ggml_cont(ctx, hidden_c);
    transcribe::debug::mark_tensor_for_dump(st.s_dump_hidden);

    // CTC head + log-softmax over the committed frames.
    ggml_tensor * logits_raw = s_lin_split4(ctx, s, w.ctc_head_w, w.ctc_head_b, st.s_dump_hidden);  // [V, commit]
    st.s_dump_logits         = dbg ? ggml_cont(ctx, logits_raw) : nullptr;
    transcribe::debug::mark_tensor_for_dump(st.s_dump_logits);
    // log-softmax over the vocab (ne0) per frame — same pattern as the offline encoder
    // (ggml_sum is a full-tensor scalar reduce; ggml_soft_max reduces per-column over ne0).
    ggml_tensor * sm = ggml_soft_max(ctx, logits_raw);     // softmax over V (ne0)
    st.s_out_logits  = ggml_cont(ctx, ggml_log(ctx, sm));  // [V, commit] log-softmax

    // Mark every tensor we read back after compute as a graph output so the
    // scheduler keeps its buffer (intermediates otherwise get reused/overwritten).
    // s_dump_hidden is read back for the PCEC second pass (streaming), so it
    // must be retained like s_out_logits.
    ggml_set_output(st.s_out_logits);
    ggml_set_output(st.s_dump_hidden);
    if (st.s_dump_logits) {
        ggml_set_output(st.s_dump_logits);  // retained for the debug dump
    }

    // A scalar sink that depends on every real output, so the scheduler
    // computes them all. out_logits is the tensor we read back. Each retained
    // tensor is reached through a 1-element view (an empty node — no compute,
    // no full-tensor reduction) instead of a full-tensor SUM node; the chain
    // of [1] adds is the only compute cost. (The old pattern of one SUM + one
    // ADD per tensor was ~130 barrier groups per window.)
    ggml_tensor * sink            = ggml_sum(ctx, st.s_out_logits);
    // OUTPUT MUST LAND ON THE TENSOR THAT OWNS THE MEMORY. ggml_set_output on a
    // view (reshape / view_*) flags the view, but the allocator's "outputs are
    // never freed" check runs on the tensor being freed — the view's
    // view_src. Several caches read back after compute are reshapes over a
    // cont (the LDSA cache is reshape_2d(cont(view))): flagging only the
    // reshape left the cont free-able once the sink had consumed it, its block
    // was handed to later nodes, and the host read back whatever they left
    // there. That was the source of asr4all-m's garbage at c32r8 before this
    // change, and of its blank transcripts at c16/c32/c64 after the MHSA
    // layout change moved the allocation pattern; asr4all-s was never hit only
    // by luck. Walk the chain so the owner is protected.
    auto          set_output_deep = [](ggml_tensor * t) {
        for (; t != nullptr; t = t->view_src) {
            ggml_set_output(t);
        }
    };
    set_output_deep(st.s_out_logits);
    set_output_deep(st.s_dump_hidden);
    auto retain_add = [&](ggml_tensor * o, bool set_out) -> ggml_tensor * {
        if (o == nullptr) {
            return sink;
        }
        if (set_out) {
            set_output_deep(o);
        }
        sink = ggml_add(ctx, sink, ggml_view_1d(ctx, o, 1, /*offset=*/0));
        return sink;
    };
    retain_add(st.s_attn_scale_t, false);
    retain_add(st.s_dump_logits, true);
    retain_add(st.s_dump_x50, false);
    retain_add(st.s_new_stem_c, true);
    for (ggml_tensor * o : st.s_new_fir_c) {
        retain_add(o, true);
    }
    for (ggml_tensor * o : st.s_new_se_c) {
        retain_add(o, true);
    }
    for (ggml_tensor * o : st.s_new_ldsa_c) {
        retain_add(o, true);
    }
    for (int q = 0; q < hp.n_superblocks; ++q) {
        retain_add(st.s_dump_convout[q], true);
        retain_add(st.s_dump_ldsa[q], true);
        retain_add(st.s_dump_mhsa[q], true);
        retain_add(st.s_dump_mhsa_xn[q], true);
        retain_add(st.s_dump_mhsa_q[q], false);
        retain_add(st.s_dump_mhsa_k[q], false);
        retain_add(st.s_dump_mhsa_v[q], false);
        retain_add(st.s_dump_mhsa_kq[q], false);
        retain_add(st.s_dump_mhsa_kqpre[q], false);
        retain_add(st.s_dump_mhsa_kqraw[q], false);
        retain_add(st.s_dump_mhsa_attn[q], false);
        retain_add(st.s_dump_mhsa_o[q], false);
    }
    for (ggml_tensor * o : st.s_dump_cb) {
        retain_add(o, true);
    }
    st.sgraph = ggml_new_graph_custom(ctx, 16384, false);
    // The in-place K/V writes go in FIRST so they run before the GEMMs that
    // read k_full / v_full (no graph edge expresses that dependency).
    for (ggml_tensor * c : st.s_kv_cpy) {
        ggml_build_forward_expand(st.sgraph, c);
    }
    ggml_build_forward_expand(st.sgraph, sink);
}

}  // namespace

// ── Session handlers ───────────────────────────────────────────────────────

namespace {

// Run one streaming window: build the analysis window, compute the mel,
// upload the graph leaves, compute, read back the committed log-probs + the
// refreshed caches, update the host caches + counters, and greedy-CTC decode
// the committed slice (n25 frames @ 25 Hz) into the committed pieces.
//
// Append frame ids to the committed pieces: drop blanks and repeats of the
// previous frame (carried across calls in st.prev_token).
void collapse_into(Asr4allSession::StreamState & st, const std::vector<int> & ids, int blank) {
    for (int id : ids) {
        if (id != st.prev_token && id != blank) {
            st.pieces.push_back(id);
        }
        st.prev_token = id;
    }
}

// shadow will skip committing to cache or PCEC state for tenative tail decoding
transcribe_status run_stream_window(Asr4allSession &     s,
                                    const Asr4allModel & m,
                                    const StreamGeom &   g,
                                    int                  n25,
                                    bool                 shadow = false) {
    auto &       st   = s.st;
    const auto & hp   = m.hparams;
    const bool   dump = transcribe::debug::enabled() && !shadow;

    // 1. Construct the W-sample analysis window (zero-padded at the boundaries).
    std::vector<float> window(static_cast<size_t>(g.W), 0.0f);
    const int64_t      start = (st.g - g.margin) * g.spf;
    const int64_t      lo    = std::max<int64_t>(0, start);
    const int64_t      hi    = std::min<int64_t>(st.pcm.size(), start + g.W);
    for (int64_t i = lo; i < hi; ++i) {
        window[static_cast<size_t>(i - start)] = st.pcm[static_cast<size_t>(i)];
    }

    // 2. Compute the mel (host). feat_out [T50, feat_dim].
    std::vector<float> mel_raw, mel_norm, feat_out;
    const int64_t      t_mel0 = ggml_time_us();
    const int T50 = asr4all_mel_compute(hp, m.weights, window.data(), g.W, s.n_threads, mel_raw, mel_norm, feat_out);
    if (st.prof_on) {
        prof_add(st, "host:mel", ggml_time_us() - t_mel0);
    }
    if (T50 <= 0) {
        return TRANSCRIBE_ERR_GGUF;
    }

    // 3. Fill the mel input. The s_mel_in leaf is [ne0=feat_dim, ne1=S50] (ggml: ne0 fast),
    // so the host buffer must be feature-fast: mel_in[i + j*feat_dim] = feat[j, i].
    // The [MARGIN, MARGIN+S50) slice of the 50-Hz mel.
    std::vector<float> mel_in(static_cast<size_t>(hp.feat_dim) * static_cast<size_t>(g.S50));
    for (int j = 0; j < g.S50; ++j) {
        for (int i = 0; i < hp.feat_dim; ++i) {
            mel_in[static_cast<size_t>(i) + static_cast<size_t>(j) * hp.feat_dim] =
                feat_out[static_cast<size_t>(j + g.margin) * hp.feat_dim + i];
        }
    }
    if (dump) {
        char nm[64];
        std::snprintf(nm, sizeof(nm), "mel.%d", st.dump_win);
        // Dump time-major [S50, feat_dim] (frame slow, feat fast) to match the ref oracle.
        std::vector<float> mel_t(static_cast<size_t>(g.S50) * static_cast<size_t>(hp.feat_dim));
        for (int j = 0; j < g.S50; ++j) {
            for (int i = 0; i < hp.feat_dim; ++i) {
                mel_t[static_cast<size_t>(j) * hp.feat_dim + i] =
                    mel_in[static_cast<size_t>(i) + static_cast<size_t>(j) * hp.feat_dim];
            }
        }
        const long long mel_shape[2] = { static_cast<long long>(g.S50), static_cast<long long>(hp.feat_dim) };
        transcribe::debug::dump_host_f32(nm, mel_t.data(), static_cast<long long>(mel_t.size()), mel_shape, 2,
                                         "encoder.stream.mel");
    }

    // 4. MHSA mask(s), host side. Three conditions decide whether query i (0..T)
    //    may attend key column j of k_full: the band (j >= i && j <= left+i+right),
    //    the key is real (j < left+T; beyond that are zero pad columns), and the
    //    cache column is valid (j >= left - mvalid; the first windows have fewer
    //    than `left` real frames behind them). Same constant as the reference:
    //    torch.finfo(float32).min / 2. NOTE std::numeric_limits<float>::min() is
    //    the smallest POSITIVE normal; the most-negative float is lowest().
    const int   Tk_pad = st.s_Tk_pad;
    const float neg    = std::numeric_limits<float>::lowest() / 2.0f;
    const int   left   = hp.left_ctx;
    const int   right  = g.right_ctx;
    const float mvalid = st.mhsa_valid;
    auto        keep   = [&](int i, int j) -> bool {
        return (j < left + g.T25) && (j >= i) && (j <= left + i + right) && (static_cast<float>(j) >= left - mvalid);
    };
    std::vector<float> mask;  // dense [Tk_pad, T25], key fastest
    if (st.s_attn_dense) {
        mask.assign(static_cast<size_t>(Tk_pad) * static_cast<size_t>(g.T25), neg);
        for (int i = 0; i < g.T25; ++i) {
            for (int j = 0; j < Tk_pad; ++j) {
                if (keep(i, j)) {
                    mask[static_cast<size_t>(i) * Tk_pad + j] = 0.0f;
                }
            }
        }
    }
    std::vector<std::vector<float>> mask_blocks(st.s_attn_blocks.size());
    for (size_t bi = 0; bi < st.s_attn_blocks.size(); ++bi) {
        const auto & blk = st.s_attn_blocks[bi];
        auto &       mb  = mask_blocks[bi];
        mb.assign(static_cast<size_t>(blk.Kb) * static_cast<size_t>(blk.B), neg);
        for (int qq = 0; qq < blk.B; ++qq) {
            for (int kk = 0; kk < blk.Kb; ++kk) {
                if (keep(blk.i0 + qq, blk.i0 + kk)) {
                    mb[static_cast<size_t>(qq) * blk.Kb + kk] = 0.0f;
                }
            }
        }
    }

    // 5. Reset + allocate the graph (sets the tensor buffers) before uploading inputs.
    const int64_t t_alloc0 = ggml_time_us();
    ggml_backend_sched_reset(st.s_sched);
    if (!ggml_backend_sched_alloc_graph(st.s_sched, st.sgraph)) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all stream: scheduler allocation failed — out of memory.");
        return TRANSCRIBE_ERR_OOM;
    }
    if (st.prof_on) {
        prof_add(st, "host:sched_alloc", ggml_time_us() - t_alloc0);
    }
    const int64_t t_up0 = ggml_time_us();

    // 6. Upload the graph leaves.
    ggml_backend_tensor_set(st.s_mel_in, mel_in.data(), 0, mel_in.size() * sizeof(float));
    ggml_backend_tensor_set(st.s_stem_c_in, st.stem_c.data(), 0, st.stem_c.size() * sizeof(float));
    // (the FIR kernels and the fused-BN affine pairs live in s_const_ctx and
    //  were uploaded once at graph build)
    for (size_t i = 0; i < st.s_fir_c_in.size(); ++i) {
        ggml_backend_tensor_set(st.s_fir_c_in[i], st.fir_c[i].data(), 0, st.fir_c[i].size() * sizeof(float));
    }
    for (size_t i = 0; i < st.s_se_c_in.size(); ++i) {
        ggml_backend_tensor_set(st.s_se_c_in[i], st.se_c[i].data(), 0, st.se_c[i].size() * sizeof(float));
    }
    for (size_t i = 0; i < st.s_ldsa_c_in.size(); ++i) {
        ggml_backend_tensor_set(st.s_ldsa_c_in[i], st.ldsa_c[i].data(), 0, st.ldsa_c[i].size() * sizeof(float));
    }
    for (size_t i = 0; i < st.s_k_full.size(); ++i) {
        ggml_backend_tensor_set(st.s_k_full[i], st.k_full_h[i].data(), 0, st.k_full_h[i].size() * sizeof(float));
        ggml_backend_tensor_set(st.s_v_full[i], st.v_full_h[i].data(), 0, st.v_full_h[i].size() * sizeof(float));
    }
    {
        const float sv = st.se_valid;
        ggml_backend_tensor_set(st.s_se_valid_in, &sv, 0, sizeof(float));
    }
    if (st.s_attn_dense) {
        ggml_backend_tensor_set(st.s_attn_bias, mask.data(), 0, mask.size() * sizeof(float));
    }
    for (size_t bi = 0; bi < st.s_attn_bias_blocks.size(); ++bi) {
        ggml_backend_tensor_set(st.s_attn_bias_blocks[bi], mask_blocks[bi].data(), 0,
                                mask_blocks[bi].size() * sizeof(float));
    }

    // 7. Compute the graph.
    if (st.prof_on) {
        prof_add(st, "host:upload", ggml_time_us() - t_up0);
        st.prof_last_us = ggml_time_us();
        st.prof_windows += 1;
    }
    if (ggml_backend_sched_graph_compute(st.s_sched, st.sgraph) != GGML_STATUS_SUCCESS) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all stream: graph_compute failed");
        return TRANSCRIBE_ERR_GGUF;
    }
    // 7a. Dump the gate tensors (named to match the Phase 1 reference oracle).
    {
        const char * wname = ("s_" + std::to_string(st.dump_win) + ".").c_str();
        (void) wname;
        if (dump) {
            if (st.s_dump_x50) {
                char nm[64];
                std::snprintf(nm, sizeof(nm), "x50.%d", st.dump_win);
                transcribe::debug::dump_tensor(nm, st.s_dump_x50, "encoder.stream.x50");
            }
            if (st.s_dump_stem) {
                char nm[64];
                std::snprintf(nm, sizeof(nm), "stem.out.%d", st.dump_win);
                transcribe::debug::dump_tensor(nm, st.s_dump_stem, "encoder.stream.stem");
            }
            for (int q = 0; q < hp.n_superblocks; ++q) {
                if (st.s_dump_sb[q]) {
                    char nm[64];
                    std::snprintf(nm, sizeof(nm), "sb%d.out.%d", q, st.dump_win);
                    transcribe::debug::dump_tensor(nm, st.s_dump_sb[q], "encoder.stream.sb");
                }
                if (st.s_dump_convout[q]) {
                    char nm[64];
                    std::snprintf(nm, sizeof(nm), "convout%d.%d", q, st.dump_win);
                    transcribe::debug::dump_tensor(nm, st.s_dump_convout[q], "encoder.stream.convout");
                }
                if (st.s_dump_ldsa[q]) {
                    char nm[64];
                    std::snprintf(nm, sizeof(nm), "ldsa%d.out.%d", q, st.dump_win);
                    transcribe::debug::dump_tensor(nm, st.s_dump_ldsa[q], "encoder.stream.ldsa");
                }
                if (st.s_dump_mhsa[q]) {
                    char nm[64];
                    std::snprintf(nm, sizeof(nm), "mhsa%d.out.%d", q, st.dump_win);
                    transcribe::debug::dump_tensor(nm, st.s_dump_mhsa[q], "encoder.stream.mhsa");
                }
                if (st.s_dump_mhsa_xn[q]) {
                    char nm[64];
                    std::snprintf(nm, sizeof(nm), "mhsa%d.xn.%d", q, st.dump_win);
                    transcribe::debug::dump_tensor(nm, st.s_dump_mhsa_xn[q], "encoder.stream.mhsa_xn");
                }
                if (st.s_dump_mhsa_q[q]) {
                    char nm[64];
                    std::snprintf(nm, sizeof(nm), "mhsa%d.q.%d", q, st.dump_win);
                    transcribe::debug::dump_tensor(nm, st.s_dump_mhsa_q[q], "encoder.stream.mhsa_q");
                }
                if (st.s_dump_mhsa_k[q]) {
                    char nm[64];
                    std::snprintf(nm, sizeof(nm), "mhsa%d.k.%d", q, st.dump_win);
                    transcribe::debug::dump_tensor(nm, st.s_dump_mhsa_k[q], "encoder.stream.mhsa_k");
                }
                if (st.s_dump_mhsa_v[q]) {
                    char nm[64];
                    std::snprintf(nm, sizeof(nm), "mhsa%d.v.%d", q, st.dump_win);
                    transcribe::debug::dump_tensor(nm, st.s_dump_mhsa_v[q], "encoder.stream.mhsa_v");
                }
                if (st.s_dump_mhsa_kq[q]) {
                    char nm[64];
                    std::snprintf(nm, sizeof(nm), "mhsa%d.kq.%d", q, st.dump_win);
                    transcribe::debug::dump_tensor(nm, st.s_dump_mhsa_kq[q], "encoder.stream.mhsa_kq");
                }
                if (st.s_dump_mhsa_kqpre[q]) {
                    char nm[64];
                    std::snprintf(nm, sizeof(nm), "mhsa%d.kq_pre.%d", q, st.dump_win);
                    transcribe::debug::dump_tensor(nm, st.s_dump_mhsa_kqpre[q], "encoder.stream.mhsa_kqpre");
                }
                if (st.s_dump_mhsa_kqraw[q]) {
                    char nm[64];
                    std::snprintf(nm, sizeof(nm), "mhsa%d.kq_raw.%d", q, st.dump_win);
                    transcribe::debug::dump_tensor(nm, st.s_dump_mhsa_kqraw[q], "encoder.stream.mhsa_kqraw");
                }
                if (st.s_dump_mhsa_attn[q]) {
                    char nm[64];
                    std::snprintf(nm, sizeof(nm), "mhsa%d.attn.%d", q, st.dump_win);
                    transcribe::debug::dump_tensor(nm, st.s_dump_mhsa_attn[q], "encoder.stream.mhsa_attn");
                }
                if (st.s_dump_mhsa_o[q]) {
                    char nm[64];
                    std::snprintf(nm, sizeof(nm), "mhsa%d.o.%d", q, st.dump_win);
                    transcribe::debug::dump_tensor(nm, st.s_dump_mhsa_o[q], "encoder.stream.mhsa_o");
                }
            }
            for (size_t i = 0; i < st.s_dump_cb.size(); ++i) {
                if (st.s_dump_cb[i]) {
                    char nm[64];
                    std::snprintf(nm, sizeof(nm), "cb%zu.out.%d", i, st.dump_win);
                    transcribe::debug::dump_tensor(nm, st.s_dump_cb[i], "encoder.stream.cb");
                }
            }
            if (st.s_dump_hidden) {
                char nm[64];
                std::snprintf(nm, sizeof(nm), "hidden.%d", st.dump_win);
                transcribe::debug::dump_tensor(nm, st.s_dump_hidden, "encoder.stream.hidden");
            }
            if (st.s_dump_logits) {
                char nm[64];
                std::snprintf(nm, sizeof(nm), "logits_raw.%d", st.dump_win);
                transcribe::debug::dump_tensor(nm, st.s_dump_logits, "encoder.stream.logits_raw");
            }
            if (st.s_out_logits) {
                char nm[64];
                std::snprintf(nm, sizeof(nm), "logits.%d", st.dump_win);
                transcribe::debug::dump_tensor(nm, st.s_out_logits, "encoder.stream.logits");
            }
        }
        st.dump_win += 1;
    }

    // 7. Read back the committed log-probs + the refreshed caches.
    std::vector<float> logits(static_cast<size_t>(hp.ctc_vocab) * static_cast<size_t>(g.commit_chunk));
    ggml_backend_tensor_get(st.s_out_logits, logits.data(), 0, logits.size() * sizeof(float));

    // Greedy CTC ids of the committed slice (n25 frames @ 25 Hz). s_out_logits
    // is [V, commit] (ne0=V fastest), so element (v, f) lives at f*V + v.
    std::vector<int> fids(static_cast<size_t>(n25));
    {
        const int V = hp.ctc_vocab;
        for (int f = 0; f < n25; ++f) {
            const float * row  = logits.data() + static_cast<size_t>(f) * V;
            int           best = 0;
            for (int v = 1; v < V; ++v) {
                if (row[v] > row[best]) {
                    best = v;
                }
            }
            fids[static_cast<size_t>(f)] = best;
        }
    }
    // Word spotting (personal dictionary) on committed windows only: the
    // spotter holds frames while a dictionary word could still rewrite them
    // and releases the ones now final, possibly rewritten. Everything below
    // (PCEC pooling and the collapse into pieces) consumes the released
    // frames instead of the argmax. Shadow (tail-preview) windows bypass it.
    auto &     spotter = s.wst.spotter;
    auto &     rel     = s.wst.rel;
    const bool spot    = !shadow && spotter.active();

    // 7b. PCEC accumulation: append the committed slice's hidden + CTC (first
    // n25 frames, frame-fastest) to the per-stream buffers. The PCEC runs once at
    // stream end on the full accumulated hidden + CTC. Both read-back buffers are
    // already frame-fastest (s_dump_hidden [D,commit] -> f*D+d; logits [V,commit]
    // -> f*V+v), so this is a contiguous insert of the first n25 frames. D here
    // is the encoder d_model (== the PCEC acoustic input dim, pcec.enc_dim).
    // Skipped for shadow (tail-decode) windows: their frames are not committed.
    if (!shadow) {
        const int          Denc = hp.d_model;
        const int          Vc   = hp.ctc_vocab;
        std::vector<float> hidden_c(static_cast<size_t>(Denc) * static_cast<size_t>(g.commit_chunk));
        ggml_backend_tensor_get(st.s_dump_hidden, hidden_c.data(), 0, hidden_c.size() * sizeof(float));
        // PCEC second pass. Preferred: the release's STREAMING rungs, fed one
        // committed chunk at a time (host-side collapse with a one-token carry,
        // then every whole rung of K tokens runs immediately). Fallback (GGUF
        // without a rung map, or ASR4ALL_PCEC_WHOLE=1): accumulate the
        // committed hidden + CTC and run the refiner once over the whole
        // utterance at finalize (a whole-utterance pass, not an "offline" mode —
        // these models have no offline mode; every tier is streaming).
        const bool pnc_on = (st.pnc_mode != TRANSCRIBE_PNC_MODE_OFF);
        if (pnc_on && !st.pcs.enabled && st.pcs.K == 0) {
            if (getenv("ASR4ALL_PCEC_WHOLE") != nullptr ||
                !asr4all_pcec_stream_begin(s, m, g.commit_chunk, g.right_ctx)) {
                st.pcs.K = -1;  // tried; whole-utterance pass for this session
            }
        }
        if (spot) {
            // the PCEC hidden rows travel through the hold with their frames
            spotter.feed(logits.data(), fids.data(), pnc_on ? hidden_c.data() : nullptr, n25, pnc_on ? Denc : 0, rel);
        }
        if (pnc_on && st.pcs.enabled) {
            transcribe_status pst = TRANSCRIBE_OK;
            if (spot) {
                pst = asr4all_pcec_stream_feed(s, m, rel.ids, rel.keep, rel.hidden, st.s_sched);
            } else {
                std::vector<float> hid(hidden_c.begin(), hidden_c.begin() + static_cast<size_t>(n25) * Denc);
                pst = asr4all_pcec_stream_feed(s, m, fids, {}, hid, st.s_sched);
            }
            if (pst != TRANSCRIBE_OK) {
                log_msg(TRANSCRIBE_LOG_LEVEL_WARN,
                        "asr4all streaming pcec: rung failed (%d); disabling for this session", (int) pst);
                st.pcs.enabled = false;
                st.pcs.K       = -1;
            }
        } else if (pnc_on) {
            // Whole-utterance fallback (no rung map): the host pass re-derives
            // ids from the raw CTC, so dictionary splices do not reach it.
            st.pcec_hidden_acc.insert(st.pcec_hidden_acc.end(), hidden_c.begin(),
                                      hidden_c.begin() + static_cast<size_t>(n25) * Denc);
            st.pcec_ctc_acc.insert(st.pcec_ctc_acc.end(), logits.begin(),
                                   logits.begin() + static_cast<size_t>(n25) * Vc);
        }

        // caches are skipped too (shadow only once)
        ggml_backend_tensor_get(st.s_new_stem_c, st.stem_c.data(), 0, st.stem_c.size() * sizeof(float));
        for (size_t i = 0; i < st.s_new_fir_c.size(); ++i) {
            ggml_backend_tensor_get(st.s_new_fir_c[i], st.fir_c[i].data(), 0, st.fir_c[i].size() * sizeof(float));
        }
        for (size_t i = 0; i < st.s_new_se_c.size(); ++i) {
            ggml_backend_tensor_get(st.s_new_se_c[i], st.se_c[i].data(), 0, st.se_c[i].size() * sizeof(float));
        }
        for (size_t i = 0; i < st.s_new_ldsa_c.size(); ++i) {
            ggml_backend_tensor_get(st.s_new_ldsa_c[i], st.ldsa_c[i].data(), 0, st.ldsa_c[i].size() * sizeof(float));
        }
        const int64_t t_rb0 = ggml_time_us();
        // K/V: read the full leaves back (this window's projections are now in
        // columns [left, left+T)) and slide columns [commit, commit+left) down
        // to [0, left) on the host — the next window's cache. Pad columns
        // [left+T, Tk_pad) are never written by the graph and stay zero.
        {
            const int dh     = hp.head_dim();
            const int nh     = hp.n_heads;
            const int left   = hp.left_ctx;
            const int Tk_pad = st.s_Tk_pad;
            const int commit = g.commit_chunk;
            for (size_t i = 0; i < st.s_k_full.size(); ++i) {
                float * kh = st.k_full_h[i].data();
                float * vh = st.v_full_h[i].data();
                ggml_backend_tensor_get(st.s_k_full[i], kh, 0, st.k_full_h[i].size() * sizeof(float));
                ggml_backend_tensor_get(st.s_v_full[i], vh, 0, st.v_full_h[i].size() * sizeof(float));
                // k: per head a [dh][Tk_pad] block, dh fastest -> columns are contiguous runs of dh.
                for (int hh = 0; hh < nh; ++hh) {
                    float * blk = kh + static_cast<size_t>(hh) * dh * Tk_pad;
                    std::memmove(blk, blk + static_cast<size_t>(commit) * dh,
                                 static_cast<size_t>(left) * dh * sizeof(float));
                }
                // v: per (d, head) a row of Tk_pad floats, time fastest.
                for (int r = 0; r < dh * nh; ++r) {
                    float * row = vh + static_cast<size_t>(r) * Tk_pad;
                    std::memmove(row, row + commit, static_cast<size_t>(left) * sizeof(float));
                }
            }
        }
        if (st.prof_on) {
            prof_add(st, "host:kv_readback_slide", ggml_time_us() - t_rb0);
        }
        // Streaming PCEC rungs run on the SAME scheduler and re-allocate it, so
        // they must run only after every trunk read-back above is done.
        if (pnc_on && st.pcs.enabled) {
            const transcribe_status pst = asr4all_pcec_stream_drain(s, m, st.s_sched);
            if (pst != TRANSCRIBE_OK) {
                log_msg(TRANSCRIBE_LOG_LEVEL_WARN,
                        "asr4all streaming pcec: rung failed (%d); disabling for this session", (int) pst);
                st.pcs.enabled = false;
                st.pcs.K       = -1;
            }
        }

        // 8. Update the counters (capped at their own window widths).
        st.se_valid   = std::min(st.se_valid + g.commit_chunk, static_cast<float>(hp.se_chunk - 1));
        st.mhsa_valid = std::min(st.mhsa_valid + g.commit_chunk, static_cast<float>(hp.left_ctx));
    }

    // 9. CTC collapse of the committed frames (the spotter's released frames
    //    when it is active): drop blanks and repeats of the previous frame.
    collapse_into(st, spot ? rel.ids : fids, hp.blank_id);
    return TRANSCRIBE_OK;
}

// Build the committed text from the committed pieces (strip one leading space).
std::string committed_text(const Asr4allModel & m, const std::vector<int> & pieces, size_t begin = 0) {
    if (begin >= pieces.size()) {  // also covers empty; begin == size() would index one past the end
        return {};
    }
    std::string text = m.tok.decode(pieces.data() + begin, static_cast<int>(pieces.size() - begin));
    if (!text.empty() && text.front() == ' ' && begin == 0) {
        text.erase(text.begin());
    }
    return text;
}

}  // namespace

transcribe_status asr4all_stream_tail_decode(Asr4allSession &           s,
                                             const Asr4allModel &       m,
                                             transcribe_stream_update * update);

// ── Word-spotter dictionary (session glue; the spotter itself is wordspotter.cpp) ──
// Parse s.wst.custom_words (one entry per line) and load it into the spotter,
// creating the spotter from the GGUF's vocab + merges on first use.

transcribe_status wst_rebuild_trie(Asr4allSession & s, const Asr4allModel & m) {
    auto &                   wst = s.wst;
    std::vector<std::string> entries;
    size_t                   pos = 0;
    const std::string &      cw  = wst.custom_words;
    while (pos <= cw.size()) {
        const size_t nl   = cw.find('\n', pos);
        const size_t stop = (nl == std::string::npos) ? cw.size() : nl;
        std::string  line = cw.substr(pos, stop - pos);
        if (line.find_first_not_of(" \t\v\r\f") != std::string::npos) {
            entries.push_back(std::move(line));
        }
        if (nl == std::string::npos) {
            break;
        }
        pos = nl + 1;
    }
    if (entries.empty()) {
        if (wst.spotter.ready()) {
            wst.spotter.set_dictionary({});
        }
        return TRANSCRIBE_OK;
    }
    if (static_cast<int>(entries.size()) > WordSpotter::kMaxEntries) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all wordspotter: dictionary has %zu entries, at most %d",
                entries.size(), WordSpotter::kMaxEntries);
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    const auto & hp = m.hparams;
    if (hp.bpe_merges.empty()) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                "asr4all wordspotter: this GGUF carries no BPE merge list (stt.asr4all.bpe_merges); "
                "reconvert with scripts/convert-asr4all.py --merges to use a custom dictionary");
        return TRANSCRIBE_ERR_UNSUPPORTED_VARIANT;
    }
    if (!wst.spotter.ready()) {
        std::vector<std::string> vocab;
        vocab.reserve(static_cast<size_t>(hp.bpe_vocab));
        for (int i = 0; i < hp.bpe_vocab; ++i) {
            vocab.push_back(m.tok.token(i));
        }
        std::vector<std::pair<int, int>> merges;
        for (size_t i = 0; i + 1 < hp.bpe_merges.size(); i += 2) {
            merges.emplace_back(hp.bpe_merges[i], hp.bpe_merges[i + 1]);
        }
        SpotterParams sp;
        // keep strengths (experiments; see SpotterParams)
        if (const char * v = getenv("ASR4ALL_SPOT_KEEP_CHANGED"); v != nullptr) {
            sp.keepChanged = static_cast<float>(std::atof(v));
        }
        if (const char * v = getenv("ASR4ALL_SPOT_KEEP_SAME"); v != nullptr) {
            sp.keepSame = static_cast<float>(std::atof(v));
        }
        if (!wst.spotter.init(vocab, merges, hp.blank_id, hp.ctc_vocab, sp)) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                    "asr4all wordspotter: the GGUF's BPE merge list does not fit its vocab");
            return TRANSCRIBE_ERR_GGUF;
        }
    }
    std::vector<std::string> skipped;
    const int                added = wst.spotter.set_dictionary(entries, &skipped);
    if (added < 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    log_msg(TRANSCRIBE_LOG_LEVEL_DEBUG, "asr4all wordspotter: %d of %zu dictionary entries loaded (%zu skipped)", added,
            entries.size(), skipped.size());
    return TRANSCRIBE_OK;
}

transcribe_status asr4all_stream_validate(const Asr4allModel & m,
                                          int                  commit_frames,
                                          int                  lookahead_frames,
                                          int                  right_ctx_frames) {
    (void) m;
    // 0 = family default; any non-zero field must be sane.
    if (commit_frames < 0 || lookahead_frames < 0 || right_ctx_frames < 0) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                "asr4all stream: commit_frames=%d lookahead_frames=%d right_ctx_frames=%d invalid "
                "(all >= 0; 0 = default %d/%d/%d, 25-Hz frames)",
                commit_frames, lookahead_frames, right_ctx_frames, kDefaultCommit, default_lookahead(m.hparams),
                m.hparams.right_ctx);
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    int commit = commit_frames, lookahead = lookahead_frames, right = right_ctx_frames;
    resolve_geometry(m.hparams, commit, lookahead, right);
    if (lookahead < m.hparams.lookahead_for(right) && m.hparams.has_tiers()) {
        // An EXPLICIT lookahead below what the pinned right context needs.
        // Refused rather than clamped: the clamp is invisible and costs
        // accuracy, and no caller wants it on purpose.
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                "asr4all stream: lookahead_frames=%d is below the %d frames right_ctx_frames=%d "
                "needs (right x %d superblocks + conv right span %d); committed frames would "
                "attend to less context than the model was trained with",
                lookahead, m.hparams.lookahead_for(right), right, m.hparams.n_superblocks, m.hparams.conv_right_span);
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (commit + lookahead > kMaxWindowT25) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                "asr4all stream: window width commit+lookahead=%d exceeds the %d-frame cap "
                "(25-Hz frames)",
                commit + lookahead, kMaxWindowT25);
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    return TRANSCRIBE_OK;
}

transcribe_status asr4all_stream_begin(Asr4allSession &     s,
                                       const Asr4allModel & m,
                                       int                  pnc_mode,
                                       int                  commit_frames,
                                       int                  lookahead_frames,
                                       int                  right_ctx_frames,
                                       const char *         custom_words) {
    if (const transcribe_status vst = asr4all_stream_validate(m, commit_frames, lookahead_frames, right_ctx_frames);
        vst != TRANSCRIBE_OK) {
        return vst;
    }
    const int64_t t_begin0 = ggml_time_us();
    // The dictionary, before any state is touched so a refused one leaves the
    // session as it was. Rebuilt only when the text changes; the spotter's
    // stream state is reset either way.
    {
        auto &            wst  = s.wst;
        const std::string next = (custom_words != nullptr) ? std::string(custom_words) : std::string();
        if (next != wst.custom_words || (!next.empty() && !wst.spotter.active())) {
            const std::string prev = wst.custom_words;
            wst.custom_words       = next;
            if (const transcribe_status dst = wst_rebuild_trie(s, m); dst != TRANSCRIBE_OK) {
                wst.custom_words = prev;
                return dst;
            }
        }
        wst.spotter.reset();
        wst.rel.clear();
    }
    const auto &     hp = m.hparams;
    auto &           st = s.st;
    const StreamGeom g  = stream_geometry(hp, commit_frames, lookahead_frames, right_ctx_frames);
    st.geom             = g;
    transcribe::debug::init();  // gate the streaming dumps on TRANSCRIBE_DUMP_DIR
    st.dump_win = 0;

    // Reset the per-stream state.
    st.pcm.clear();
    st.g = 0;
    st.pieces.clear();
    st.prev_token = -1;
    st.pcec_hidden_acc.clear();
    st.pcec_ctc_acc.clear();
    // The refiner's delay line is per-utterance state too, and it is set up
    // lazily on the first commit (guarded on pcs.enabled / pcs.K). Without
    // this, a SECOND stream on the same session kept the first one's pending
    // tokens and carry, so every later utterance was prefixed with all the
    // text before it — invisible in one-shot CLI runs, fatal for a batch WER
    // sweep.
    asr4all_pcec_stream_reset(s);
    st.pnc_mode   = pnc_mode;
    st.se_valid   = 0.0f;
    st.mhsa_valid = 0.0f;
    st.active     = true;

    // Allocate the per-layer caches (zero-initialized).
    const int D         = hp.d_model;
    const int proj      = hp.proj_dim;
    const int stem_left = hp.rate_reduce / 2;  // = 1
    st.stem_c.assign(static_cast<size_t>(D) * stem_left, 0.0f);
    std::vector<int> spans;
    for (const auto & sb : m.weights.sbs) {
        for (size_t slot = 0; slot < sb.is_ffn.size(); ++slot) {
            if (!sb.is_ffn[slot]) {
                spans.push_back(sb.conv[slot].fir_left * sb.conv[slot].dilation);
            }
        }
    }
    const int n_conv = static_cast<int>(spans.size());
    st.fir_c.clear();
    st.fir_c.resize(n_conv);
    for (int i = 0; i < n_conv; ++i) {
        st.fir_c[i].assign(static_cast<size_t>(proj) * static_cast<size_t>(spans[i]), 0.0f);
    }
    st.se_c.clear();
    st.se_c.resize(n_conv);
    for (int i = 0; i < n_conv; ++i) {
        st.se_c[i].assign(static_cast<size_t>(D) * (hp.se_chunk - 1), 0.0f);
    }
    st.ldsa_c.clear();
    st.ldsa_c.resize(hp.n_superblocks);
    for (int q = 0; q < hp.n_superblocks; ++q) {
        st.ldsa_c[q].assign(static_cast<size_t>(D) * hp.ldsa_left, 0.0f);
    }
    // K/V mirrors, sized for the full padded key axis of this geometry.
    st.s_Tk_pad = (hp.left_ctx + st.geom.T25 + st.geom.right_ctx + 3) & ~3;
    st.k_full_h.clear();
    st.v_full_h.clear();
    st.k_full_h.resize(hp.n_superblocks);
    st.v_full_h.resize(hp.n_superblocks);
    for (int q = 0; q < hp.n_superblocks; ++q) {
        st.k_full_h[q].assign(static_cast<size_t>(D) * st.s_Tk_pad, 0.0f);
        st.v_full_h[q].assign(static_cast<size_t>(D) * st.s_Tk_pad, 0.0f);
    }

    // Dequantize the stem depthwise bias (borrowed by the FIR custom op's
    // epilogue; stable for the session lifetime).
    st.stem_dw_b_host.clear();
    if (m.weights.stem_dw_b != nullptr) {
        if (!dequant_f32(m.weights.stem_dw_b, st.stem_dw_b_host)) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all stream: stem bias dequant failed");
            return TRANSCRIBE_ERR_GGUF;
        }
    }

    // Create the streaming compute context + scheduler and build the graph.
    if (st.s_compute_ctx != nullptr) {
        ggml_free(st.s_compute_ctx);
        st.s_compute_ctx = nullptr;
    }
    if (st.s_sched != nullptr) {
        transcribe::safe_sched_free(st.s_sched);
        st.s_sched = nullptr;
    }
    stream_threadpool_detach_free(m, st.s_threadpool);
    ggml_init_params ip{};
    ip.mem_size      = 32 * 1024 * 1024;
    ip.mem_buffer    = nullptr;
    ip.no_alloc      = true;
    st.s_compute_ctx = ggml_init(ip);
    if (st.s_compute_ctx == nullptr) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all stream: compute context allocation failed — out of memory.");
        return TRANSCRIBE_ERR_OOM;
    }
    if (const auto cst = stream_const_ctx_reset(s); cst != TRANSCRIBE_OK) {
        return cst;
    }
    build_stream_graph(st.s_compute_ctx, m, s, g);
    if (st.sgraph == nullptr || st.s_mel_in == nullptr || st.s_out_logits == nullptr) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all stream: graph build failed");
        return TRANSCRIBE_ERR_GGUF;
    }
    if (const auto cst = stream_const_ctx_upload(s, m); cst != TRANSCRIBE_OK) {
        return cst;
    }
    if (m.plan.scheduler_list.empty()) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    // The scheduler stores the backend pointers but does not mutate them.
    st.s_sched = ggml_backend_sched_new(const_cast<ggml_backend_t *>(m.plan.scheduler_list.data()), nullptr,
                                        static_cast<int>(m.plan.scheduler_list.size()),
                                        /*graph_size=*/16384, /*parallel=*/false, /*op_offload=*/true);
    st.prof_on = getenv("ASR4ALL_OP_PROFILE") != nullptr;
    if (st.prof_on) {
        ggml_backend_sched_set_eval_callback(st.s_sched, prof_eval_cb, &st);
    }

    // Honor the documented n_threads param. The CPU backend otherwise defaults to
    // GGML_DEFAULT_N_THREADS (4), which is well below this GEMM-bound graph's optimum
    // (~8 threads on a 16-core box; more than that adds small-op dispatch contention).
    // 0 keeps the factory default. This sets the shared primary backend's thread count.
    if (s.n_threads > 0 && !m.plan.scheduler_list.empty() && ggml_backend_is_cpu(m.plan.scheduler_list[0])) {
        ggml_backend_cpu_set_n_threads(m.plan.scheduler_list[0], s.n_threads);
    }
    if (st.s_sched == nullptr) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all stream: scheduler allocation failed — out of memory.");
        return TRANSCRIBE_ERR_OOM;
    }
    // Opt 1.3: persistent CPU threadpool. ggml's default (threadpool == NULL) builds
    // a *disposable* pool on every graph_compute — spawning/joining n_threads-1 worker
    // threads per streaming window. That per-window spawn/teardown plus the cold-start
    // wake latency is a measurable fraction of streaming xRT. Create one pool for the
    // whole stream and attach it to the shared primary backend so all windows reuse it.
    {
        const int ntp = (s.n_threads > 0) ? s.n_threads : 4;  // match the n_threads param (4 = factory default)
        if (st.s_threadpool == nullptr && !m.plan.scheduler_list.empty() &&
            ggml_backend_is_cpu(m.plan.scheduler_list[0])) {
            ggml_threadpool_params tpp = ggml_threadpool_params_default(ntp);
            st.s_threadpool            = ggml_threadpool_new(&tpp);
            if (st.s_threadpool != nullptr) {
                ggml_backend_cpu_set_threadpool(m.plan.scheduler_list[0], st.s_threadpool);
            }
        }
    }

    if (st.prof_on) {
        prof_add(st, "host:stream_begin", ggml_time_us() - t_begin0);
    }
    return TRANSCRIBE_OK;
}

transcribe_status asr4all_stream_feed(Asr4allSession &           s,
                                      const Asr4allModel &       m,
                                      const float *              pcm,
                                      int                        n_samples,
                                      transcribe_stream_update * update) {
    auto & st = s.st;
    if (!st.active) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    // Zero-length feed with a null pointer is the tail-decode poll (the
    // NIM decode_tail contract): decode the uncommitted residue as a
    // tentative suffix without advancing any committed state.
    if (n_samples == 0 && pcm == nullptr) {
        return asr4all_stream_tail_decode(s, m, update);
    }
    if (pcm == nullptr || n_samples <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (s.poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    st.pcm.insert(st.pcm.end(), pcm, pcm + n_samples);
    s.stream_audio_input_us += static_cast<int64_t>(n_samples) * 1000000LL / 16000;

    const StreamGeom & g           = st.geom;                // resolved in stream_begin
    const int64_t      total       = st.pcm.size() / g.spf;  // 50-Hz frames
    const size_t       prev_pieces = st.pieces.size();
    while (st.g + g.S50 <= total) {
        const transcribe_status rst = run_stream_window(s, m, g, g.commit_chunk);
        if (rst != TRANSCRIBE_OK) {
            return rst;
        }
        st.g += g.commit50;
    }

    const bool changed = (st.pieces.size() != prev_pieces);

    if (changed) {
        const bool        streaming_pcs_tail = st.pcs.enabled && st.pcs.K > 0;
        const std::string text =
            streaming_pcs_tail ?
                asr4all_pcec_render_slots(
                    m.hparams.pcec, st.pcs.forked ?
                                        asr4all_pcec_merge_slots(st.pcs.slots, st.pcs.slots_off, st.pcs.keep_all) :
                                        st.pcs.slots) :
                committed_text(m, st.pieces);
        const std::string non_pcs_tail =
            streaming_pcs_tail ? committed_text(m, st.pieces, std::max(0, st.pcs.consumed - st.pcs.la_tok)) : "";

        s.stream_committed_text            = text;
        s.full_text                        = text + non_pcs_tail;
        s.raw_text                         = s.full_text;
        s.stream_tentative_text            = non_pcs_tail;
        s.stream_raw_tentative_start_bytes = text.size();
        s.has_result                       = true;
        s.result_kind                      = TRANSCRIBE_TIMESTAMPS_TOKEN;
        s.stream_audio_committed_us        = static_cast<int64_t>(st.g) * 1000000LL / 50;
        s.stream_revision += 1;
    }

    if (update != nullptr) {
        update->result_changed     = changed;
        update->is_final           = false;
        update->revision           = s.stream_revision;
        update->input_received_ms  = s.stream_audio_input_us / 1000;
        update->audio_committed_ms = s.stream_audio_committed_us / 1000;
        update->buffered_ms        = (s.stream_audio_input_us - s.stream_audio_committed_us) / 1000;
        update->committed_changed  = changed;
        update->tentative_changed  = false;
    }
    return TRANSCRIBE_OK;
}

// Tail decode the uncommitted residue (the frame after the committed cursor
// that do not yet fill a full commit + lookahead window) into a TENTATIVE
// suffix.
transcribe_status asr4all_stream_tail_decode(Asr4allSession &           s,
                                             const Asr4allModel &       m,
                                             transcribe_stream_update * update) {
    auto & st = s.st;
    if (!st.active) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (s.poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    const StreamGeom & g                  = st.geom;                // resolved in stream_begin
    const int64_t      total              = st.pcm.size() / g.spf;  // 50-Hz frames
    const bool         streaming_pcs_tail = st.pcs.enabled && st.pcs.K > 0;
    std::string        tail;

    // Frames the spotter is still holding are uncommitted too: preview them as
    // the plain decode heard them, ahead of the residue (as the reference
    // implementation does). Restored below like the rest of the shadow state.
    const std::vector<int> & held = s.wst.spotter.held();
    if (total <= st.g && !held.empty()) {
        const int    prev_token_save = st.prev_token;
        const size_t committed_n     = st.pieces.size();
        collapse_into(st, held, m.hparams.blank_id);
        const size_t tail_begin =
            streaming_pcs_tail ? static_cast<size_t>(std::max(0, st.pcs.consumed - st.pcs.la_tok)) : committed_n;
        tail = committed_text(m, st.pieces, tail_begin);
        st.pieces.resize(committed_n);
        st.prev_token = prev_token_save;
    } else if (total <= st.g) {
        // No residue
        tail = streaming_pcs_tail ? committed_text(m, st.pieces, std::max(0, st.pcs.consumed - st.pcs.la_tok)) : "";
    } else {
        // Shadow-copy every mutable state the window pass touches.
        const int              prev_token_save = st.prev_token;
        const int64_t          g_save          = st.g;
        const size_t           committed_n     = st.pieces.size();
        // a local copy: a function-static one was shared by every session in the
        // process, so concurrent tail polls on two sessions raced on it
        const std::vector<int> pieces_save     = st.pieces;
        collapse_into(st, held, m.hparams.blank_id);

        // Run the residue windows on the shadow state (the finalize loop,
        // verbatim: partial last window, virtual cursor advance).
        int64_t           rem    = total - st.g;
        int64_t           g_tail = g_save;  // virtual committed cursor
        transcribe_status rst    = TRANSCRIBE_OK;
        if (rem > 0 && rst == TRANSCRIBE_OK) {
            const int n50 = static_cast<int>(std::min<int64_t>(g.commit50, rem));
            const int n25 = std::min(g.commit_chunk, (n50 + g.r - 1) / g.r);
            st.g          = g_tail;
            rst           = run_stream_window(s, m, g, n25, /*shadow=*/true);
            g_tail += g.commit50;
            rem -= g.commit50;
        }

        size_t tail_begin = streaming_pcs_tail ? std::max(0, st.pcs.consumed - st.pcs.la_tok) : committed_n;
        tail              = committed_text(m, st.pieces, tail_begin);

        // Restore the real state (the shadow ran in place on st.*).
        st.prev_token = prev_token_save;
        st.pieces     = pieces_save;
        st.g          = g_save;

        if (rst != TRANSCRIBE_OK) {
            return rst;  // real state already restored
        }
    }

    s.full_text                        = s.stream_committed_text + tail;
    s.raw_text                         = s.full_text;
    s.stream_tentative_text            = tail;
    s.stream_raw_tentative_start_bytes = s.stream_committed_text.size();
    s.has_result                       = true;
    s.result_kind                      = TRANSCRIBE_TIMESTAMPS_TOKEN;
    s.stream_audio_committed_us        = static_cast<int64_t>(st.g) * 1000000LL / 50;

    // result_changed / revision / committed_changed / tentative_changed are
    // re-derived by the dispatcher from the full_text delta; only the audio
    // bookkeeping is family-owned here.
    if (update != nullptr) {
        update->is_final           = false;
        update->input_received_ms  = s.stream_audio_input_us / 1000;
        update->audio_committed_ms = s.stream_audio_committed_us / 1000;
        update->buffered_ms        = (s.stream_audio_input_us - s.stream_audio_committed_us) / 1000;
    }

    return TRANSCRIBE_OK;
}

// ── Short tail window ───────────────────────────────────────────────────────
// A window's committed outputs depend on the committed frames plus `lookahead`
// future frames — that is what lookahead IS (right_ctx per attention layer plus
// the trunk's FIR right span). So the last, partial commit of a stream needs a
// window of n_real + lookahead frames, not the tier's full commit + lookahead:
// the rest of a padded full window is zeros that no committed frame ever
// attends to, and the outputs are bit-identical either way. Both references
// pad to the full width; at c512r8 on a 30 s utterance that second window is
// 56% padding and costs as much as the first.
//
// Rebuilding the graph for the tail geometry costs a few ms once per stream.
// The K/V mirrors are laid out per key axis (Tk_pad), so their cache slice
// [0, left) is repacked to the new stride; every other cache is geometry-free.
static transcribe_status rebuild_stream_graph_for(Asr4allSession &     s,
                                                  const Asr4allModel & m,
                                                  const StreamGeom &   g_new) {
    auto &                 st     = s.st;
    const Asr4allHParams & hp     = m.hparams;
    const int              D      = hp.d_model;
    const int              dh     = hp.head_dim();
    const int              nh     = hp.n_heads;
    const int              left   = hp.left_ctx;
    const int              old_tk = st.s_Tk_pad;
    const int              new_tk = (left + g_new.T25 + g_new.right_ctx + 3) & ~3;
    if (new_tk != old_tk) {
        for (size_t q = 0; q < st.k_full_h.size(); ++q) {
            std::vector<float> k2(static_cast<size_t>(D) * new_tk, 0.0f);
            std::vector<float> v2(static_cast<size_t>(D) * new_tk, 0.0f);
            const float *      k1 = st.k_full_h[q].data();
            const float *      v1 = st.v_full_h[q].data();
            // k: per head a [dh][Tk] block, dh fastest -> columns [0,left) are a contiguous dh*left run
            for (int hh = 0; hh < nh; ++hh) {
                std::memcpy(k2.data() + static_cast<size_t>(hh) * dh * new_tk,
                            k1 + static_cast<size_t>(hh) * dh * old_tk, static_cast<size_t>(dh) * left * sizeof(float));
            }
            // v: per (d, head) a row of Tk floats, time fastest
            for (int r = 0; r < dh * nh; ++r) {
                std::memcpy(v2.data() + static_cast<size_t>(r) * new_tk, v1 + static_cast<size_t>(r) * old_tk,
                            static_cast<size_t>(left) * sizeof(float));
            }
            st.k_full_h[q].swap(k2);
            st.v_full_h[q].swap(v2);
        }
    }
    if (st.s_compute_ctx != nullptr) {
        ggml_free(st.s_compute_ctx);
        st.s_compute_ctx = nullptr;
    }
    ggml_init_params ip{};
    ip.mem_size      = 32 * 1024 * 1024;
    ip.mem_buffer    = nullptr;
    ip.no_alloc      = true;
    st.s_compute_ctx = ggml_init(ip);
    if (st.s_compute_ctx == nullptr) {
        return TRANSCRIBE_ERR_OOM;
    }
    if (const auto cst = stream_const_ctx_reset(s); cst != TRANSCRIBE_OK) {
        return cst;
    }
    build_stream_graph(st.s_compute_ctx, m, s, g_new);  // sets s_Tk_pad, attention blocks, leaves
    if (st.sgraph == nullptr || st.s_mel_in == nullptr || st.s_out_logits == nullptr) {
        return TRANSCRIBE_ERR_GGUF;
    }
    return stream_const_ctx_upload(s, m);
}

transcribe_status asr4all_stream_finalize(Asr4allSession &           s,
                                          const Asr4allModel &       m,
                                          transcribe_stream_update * update) {
    auto & st = s.st;
    if (!st.active) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    const StreamGeom & g           = st.geom;                // resolved in stream_begin
    const int64_t      total       = st.pcm.size() / g.spf;  // 50-Hz frames
    const size_t       prev_pieces = st.pieces.size();
    while (st.g < total) {
        const int64_t rem = total - st.g;
        const int     n50 = static_cast<int>(std::min<int64_t>(g.commit50, rem));
        const int     n25 = std::min(g.commit_chunk, (n50 + g.r - 1) / g.r);
        if (n25 < g.commit_chunk && n25 > 0 && getenv("ASR4ALL_NO_SHORT_TAIL") == nullptr) {
            // Partial last commit: an exact window of n25 + lookahead frames
            // instead of the tier's full padded window (see rebuild_stream_graph_for).
            const StreamGeom gt  = stream_geometry(m.hparams, n25, g.lookahead, g.right_ctx);
            const int64_t    tr0 = ggml_time_us();
            if (const transcribe_status rb = rebuild_stream_graph_for(s, m, gt); rb != TRANSCRIBE_OK) {
                return rb;
            }
            if (st.prof_on) {
                prof_add(st, "host:tail_graph_rebuild", ggml_time_us() - tr0);
            }
            const transcribe_status rst = run_stream_window(s, m, gt, n25);
            if (rst != TRANSCRIBE_OK) {
                return rst;
            }
            st.g += gt.commit50;
            continue;
        }
        const transcribe_status rst = run_stream_window(s, m, g, n25);
        if (rst != TRANSCRIBE_OK) {
            return rst;
        }
        st.g += g.commit50;
    }
    // End of the utterance: release whatever the spotter still holds, into the
    // pieces and (with its hidden rows and keep marks) the PCEC pooling.
    const bool pnc_on = (st.pnc_mode != TRANSCRIBE_PNC_MODE_OFF);
    if (s.wst.spotter.active()) {
        auto & rel = s.wst.rel;
        s.wst.spotter.flush(rel);
        collapse_into(st, rel.ids, m.hparams.blank_id);
        if (pnc_on && st.pcs.enabled && !rel.ids.empty()) {
            const transcribe_status pst = asr4all_pcec_stream_feed(s, m, rel.ids, rel.keep, rel.hidden, st.s_sched);
            if (pst != TRANSCRIBE_OK) {
                return pst;
            }
        }
        if (getenv("ASR4ALL_SPOT_STATS") != nullptr && st.pcs.enabled) {
            std::fprintf(stderr, "asr4all pcec merge: forks=%d unforks=%d dual_calls=%d (before flush) of %d calls\n",
                         st.pcs.n_forks, st.pcs.n_unforks, st.pcs.n_dual, st.pcs.n_calls);
        }
        if (getenv("ASR4ALL_SPOT_STATS") != nullptr) {
            std::fprintf(stderr,
                         "asr4all wordspotter: words=%d replaced=%d inserted=%d changed=%d forced=%d max_held=%d\n",
                         s.wst.spotter.word_count(), s.wst.spotter.n_replaced(), s.wst.spotter.n_inserted(),
                         s.wst.spotter.n_changed(), s.wst.spotter.n_forced(), s.wst.spotter.max_held());
        }
    }

    const bool        changed          = (st.pieces.size() != prev_pieces);
    const std::string text             = committed_text(m, st.pieces);
    s.stream_committed_text            = text;
    s.full_text                        = text;
    s.raw_text                         = text;
    s.stream_tentative_text            = "";
    s.stream_raw_tentative_start_bytes = text.size();
    s.has_result                       = true;
    s.result_kind                      = TRANSCRIBE_TIMESTAMPS_TOKEN;
    s.stream_audio_committed_us        = s.stream_audio_input_us;
    s.stream_revision += 1;

    // PCEC second pass (streaming): if PNC is enabled (DEFAULT/ON) and we
    // accumulated the committed slices' hidden + CTC across the windows, run the
    // PCEC once on the full sequence to produce the punctuated transcript. The
    // plain committed text stays in raw_text; the punctuated text replaces
    // full_text. Reuses the streaming scheduler (the stream is done, so its
    // buffer pool is free to be reset for the refiner graph). On PCEC failure or
    // empty output, full_text stays the plain committed text.
    if (pnc_on && st.s_sched != nullptr && st.pcs.enabled) {
        std::string             pcec_text;
        const transcribe_status pc = asr4all_pcec_stream_finalize(s, m, st.s_sched, pcec_text);
        if (pc == TRANSCRIBE_OK && !pcec_text.empty()) {
            s.full_text = pcec_text;
        } else if (pc != TRANSCRIBE_OK) {  // OK + empty: nothing was said (silence, noise)
            log_msg(TRANSCRIBE_LOG_LEVEL_WARN,
                    "asr4all streaming pcec: flush failed (%d); keeping plain committed text", (int) pc);
        }
    } else if (pnc_on && st.s_sched != nullptr && !st.pcec_hidden_acc.empty() && !st.pcec_ctc_acc.empty()) {
        const int        T_tot = static_cast<int>(st.pcec_ctc_acc.size() / static_cast<size_t>(m.hparams.ctc_vocab));
        std::string      pcec_text;
        std::vector<int> pcec_tokens;
        const transcribe_status pc =
            asr4all_run_pcec_host(m, s, st.pcec_hidden_acc, st.pcec_ctc_acc, T_tot, st.s_sched, pcec_text, pcec_tokens);
        if (pc == TRANSCRIBE_OK && !pcec_text.empty()) {
            s.full_text = pcec_text;
        } else if (pc != TRANSCRIBE_OK) {
            log_msg(TRANSCRIBE_LOG_LEVEL_WARN,
                    "asr4all streaming pcec: second pass failed (%d); keeping plain committed text", (int) pc);
        }
        st.pcec_hidden_acc.clear();
        st.pcec_ctc_acc.clear();
    }

    if (update != nullptr) {
        update->result_changed     = changed || !s.has_result;
        update->is_final           = true;
        update->revision           = s.stream_revision;
        update->input_received_ms  = s.stream_audio_input_us / 1000;
        update->audio_committed_ms = s.stream_audio_committed_us / 1000;
        update->buffered_ms        = 0;
        update->committed_changed  = changed;
        update->tentative_changed  = false;
    }
    return TRANSCRIBE_OK;
}

void asr4all_stream_reset(Asr4allSession & s) {
    auto & st = s.st;
    st.pcm.clear();
    st.g = 0;
    st.pieces.clear();
    st.prev_token = -1;
    st.pcec_hidden_acc.clear();
    st.pcec_ctc_acc.clear();
    st.se_valid   = 0.0f;
    st.mhsa_valid = 0.0f;
    for (auto & v : st.stem_c) {
        v = 0.0f;
    }
    for (auto & f : st.fir_c) {
        for (auto & v : f) {
            v = 0.0f;
        }
    }
    for (auto & f : st.se_c) {
        for (auto & v : f) {
            v = 0.0f;
        }
    }
    for (auto & f : st.ldsa_c) {
        for (auto & v : f) {
            v = 0.0f;
        }
    }
    asr4all_pcec_stream_reset(s);
    s.wst.spotter.reset();  // the dictionary stays
    s.wst.rel.clear();
    for (auto & f : st.k_full_h) {
        std::fill(f.begin(), f.end(), 0.0f);
    }
    for (auto & f : st.v_full_h) {
        std::fill(f.begin(), f.end(), 0.0f);
    }
    s.stream_committed_text            = "";
    s.stream_tentative_text            = "";
    s.full_text                        = "";
    s.raw_text                         = "";
    s.stream_raw_tentative_start_bytes = 0;
    s.has_result                       = false;
    s.stream_audio_input_us            = 0;
    s.stream_audio_committed_us        = 0;
    s.stream_revision                  = 0;
}

// Exported for the streaming PCEC (pcec_stream.cpp): the fused LDSA window
// sum, out[dh, h, t] = sum_k vp[dh, h, t+k] * a3[k, h, t], one node instead of
// a w-long mul/add chain. Bit-identical to the chain (same per-k order).
ggml_tensor * asr4all_ldsa_window_sum(ggml_context * ctx, ggml_tensor * vp, ggml_tensor * a3, int dh, int h, int T) {
    ggml_tensor * args[2] = { vp, a3 };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, dh, h, T, 1, args, 2, s_ldsa_sum_custom, GGML_N_TASKS_MAX, nullptr);
}

}  // namespace transcribe::asr4all
