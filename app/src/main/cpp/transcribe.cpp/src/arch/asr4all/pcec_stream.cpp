// arch/asr4all/pcec_stream.cpp - the release's streaming PCEC rungs.
//
// WHY THIS EXISTS. The whole-utterance PCEC pass (pcec.cpp) runs the refiner once over the
// whole utterance with tier H = number of encoder frames, i.e. a lattice of
// 2*T_enc + 1 slots and a dense [T', T'] attention mask, regardless of how
// many tokens exist. Its cost therefore grows superlinearly with utterance
// length; per-op timing put it at 35-46% of the 1-thread budget where the
// XNNPACK export pays 7-11%. The export ships the refiner as two STREAMING
// rungs (pcec_c16 / pcec_c64): K tokens in, 2K lattice slots out, fixed-size
// per-layer state carried between calls, 1x recompute.
//
// TWO REFERENCES, FOLLOWED SEPARATELY.
//
//   Host side  — the ET reference decoder's `_Pcec` (release
//                executorch/asr4all_executorch.py): a sequential CTC collapse
//                over committed frames with a ONE-TOKEN CARRY. A token's span
//                (its frames plus the blanks that follow) stays open until the
//                next emission, so its pooled mean is complete when it is
//                emitted; end-of-stream closes the last one. Pooling per chunk
//                without the carry truncates the mean of the last token of
//                EVERY chunk (~25% of tokens at commit 16) with nothing raised.
//   Graph side — refiner/stream_graph.py's DELAY-LINE formulation: every layer
//                consumes n slots and emits n, offset by its own right span,
//                so every buffer is fixed-size. A call's outputs are the input
//                positions [S - lag, S - lag + n) where lag is the stacked right
//                span; the first `lag` slots of a session are pre-stream
//                warm-up and are dropped. Pre-stream positions must be ZEROED
//                (conv input, LDSA values) or MASKED (MHSA keys) per layer —
//                measured 8.7 max |dlogit| when left unhandled.
//
// State per superblock, in graph order: conv hist_j [D, left_pad_j] x5,
// LDSA v [D, L+R] / a [w, h, R] / x [D, R], MHSA k,v [D, W+R] / q [D, R] /
// x [D, R]. Mirrored on the host and uploaded per call; the chunk graph writes
// the new state to OUTPUT tensors that are read back (set_output on the owner —
// see stream.cpp for why that matters). The flush pass never writes state back,
// which is what makes it idempotent.

#include "asr4all.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "transcribe-backend.h"
#include "transcribe-log.h"

#if defined(__AVX2__)
#    include <immintrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace transcribe::asr4all {

namespace pcec_ops {
ggml_tensor * lin(ggml_context * ctx, ggml_tensor * w, ggml_tensor * b, ggml_tensor * x);
ggml_tensor * channel_ln(ggml_context * ctx,
                         ggml_tensor *  x,
                         ggml_tensor *  w,
                         ggml_tensor *  b,
                         ggml_tensor *  eps_t,
                         int            C);
std::string   render_seq(const PcecHParams & pc, const std::vector<int> & seq);
ggml_tensor * lin_split4(ggml_context * ctx, ggml_tensor * w, ggml_tensor * b, ggml_tensor * x);
ggml_tensor * lin(ggml_context *         ctx,
                  const Asr4allWeights & W,
                  ggml_tensor *          w,
                  ggml_tensor *          b,
                  ggml_tensor *          x,
                  int                    act = ACT_NONE);
ggml_tensor * lin_split4(ggml_context *         ctx,
                         const Asr4allWeights & W,
                         ggml_tensor *          w,
                         ggml_tensor *          b,
                         ggml_tensor *          x);
}  // namespace pcec_ops

namespace {

using PS = Asr4allSession::StreamState::PcecStream;

// Per-op timing inside the rung graph (same mechanism as the trunk's profiler;
// buckets are prefixed so the two graphs stay distinguishable).
bool pcec_prof_cb(ggml_tensor * t, bool ask, void * ud) {
    if (ask) {
        return true;
    }
    auto &        st  = *static_cast<Asr4allSession::StreamState *>(ud);
    const int64_t now = ggml_time_us();
    std::string   key = "pcec-op:";
    if (t->op == GGML_OP_CUSTOM) {
        key += t->name[0] != '\0' ? t->name : "custom";  // lin_i8 / fir_dw / ...
        if (t->ne[0] >= 6000) {
            key += "(head)";
        }
    } else if (t->op == GGML_OP_MUL_MAT) {
        key += (t->ne[0] >= 6000) ? "mul_mat(head)" : "mul_mat";
    } else {
        key += ggml_op_name(t->op);
    }
    auto & e = st.prof[key];
    e.first += now - st.prof_last_us;
    e.second += 1;
    st.prof_last_us = now;
    return true;
}

// ChannelLayerNorm over ne0 as ggml_norm (fused mean/variance pass) plus the
// affine: 3 nodes where the mean/sub/mul/mean/add/sqrt/div/mul/add chain was
// 9. Population variance, eps inside the sqrt, as nn.LayerNorm.
ggml_tensor * ln3(ggml_context * ctx, ggml_tensor * x, const PcecNorm & nm, int C) {
    ggml_tensor * y = ggml_norm(ctx, x, 1e-5f);
    y               = ggml_mul(ctx, y, ggml_reshape_2d(ctx, nm.w, C, 1));
    return ggml_add(ctx, y, ggml_reshape_2d(ctx, nm.b, C, 1));
}

constexpr int kPauseThr[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };

int pause_bucket(int run) {
    int b = 0;
    for (int thr : kPauseThr) {
        if (run >= thr) {
            ++b;
        }
    }
    return std::min(b, 8);
}

// Per-superblock geometry shared by the builder and the host masks.
struct Geo {
    int              D, h, dh, w, L, R, W, AR, K, hidden, n_sb;
    std::vector<int> lp;  // conv left pads (== dil*(K-1) at conv_right 0)

    int pre_conv(int q) const { return q * (R + AR); }

    int pre_mhsa(int q) const { return pre_conv(q) + R; }
};

Geo geo_of(const PcecHParams & pc) {
    Geo g;
    g.D      = pc.d_model;
    g.h      = pc.n_heads;
    g.dh     = pc.head_dim();
    g.w      = pc.ldsa_window();
    g.L      = pc.ldsa_left();
    g.R      = pc.ldsa_right();
    g.W      = pc.mhsa_left();
    g.AR     = pc.mhsa_right();
    g.K      = pc.conv_kernel;
    g.hidden = pc.d_model;
    g.n_sb   = pc.n_superblocks;
    for (int dil : pc.conv_dilations) {
        g.lp.push_back(pc.conv_pad_left(dil, pc.conv_kernel));
    }
    return g;
}

// State tensor shapes for one superblock, in order.
std::vector<std::pair<int, int>> sb_state_shapes(const Geo & g) {
    std::vector<std::pair<int, int>> v;
    for (int lp : g.lp) {
        v.push_back({ g.D, lp });      // conv hist
    }
    v.push_back({ g.D, g.L + g.R });   // ldsa v (channel-major, reshaped to [dh,h,*])
    v.push_back({ g.w * g.h, g.R });   // ldsa a  ([w, h, R] flattened)
    v.push_back({ g.D, g.R });         // ldsa x
    v.push_back({ g.D, g.W + g.AR });  // mhsa k
    v.push_back({ g.D, g.W + g.AR });  // mhsa v
    v.push_back({ g.D, g.AR });        // mhsa q
    v.push_back({ g.D, g.AR });        // mhsa x
    return v;
}

// Last `keep` columns of a [C, T] tensor as an owning tensor (state output).
ggml_tensor * tail_cols(ggml_context * ctx, ggml_tensor * t, int keep) {
    const int C = static_cast<int>(t->ne[0]);
    const int T = static_cast<int>(t->ne[1]);
    return ggml_cont(ctx, ggml_view_2d(ctx, t, C, keep, t->nb[1], static_cast<size_t>(T - keep) * t->nb[1]));
}

ggml_tensor * head_cols(ggml_context * ctx, ggml_tensor * t, int n) {
    return ggml_view_2d(ctx, t, t->ne[0], n, t->nb[1], 0);
}

void set_output_deep(ggml_tensor * t) {
    for (; t != nullptr; t = t->view_src) {
        ggml_set_output(t);
    }
}

// Build the chunk (flush=false) or flush (flush=true) graph for n slots.
bool build_graph(Asr4allSession & s, const Asr4allModel & m, int n, bool flush) {
    auto &              ps = s.st.pcs;
    const PcecHParams & pc = m.hparams.pcec;
    const PcecWeights & P  = m.weights.pcec;
    const Geo           g  = geo_of(pc);

    if (ps.ctx != nullptr) {
        ggml_free(ps.ctx);
        ps.ctx = nullptr;
    }
    ggml_init_params ip{};
    ip.mem_size   = 16 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ps.ctx        = ggml_init(ip);
    if (ps.ctx == nullptr) {
        return false;
    }
    ggml_context * ctx = ps.ctx;
    ps.state_in.clear();
    ps.state_out.clear();
    ps.live_in.clear();
    ps.kmask_in.clear();
    // FIR kernels: transposed once (the model's kernels don't change), the
    // parameter blocks re-filled per build because they are addressed by the
    // custom op through userdata and must stay put while the graph lives.
    if (ps.fir_kt_host.empty()) {
        for (const auto & sb : P.sbs) {
            for (const auto & cb : sb.conv) {
                std::vector<float> kt;
                if (!asr4all_fir_kernel_ct(cb.dw_w, g.D, kt)) {
                    log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all pcec: cannot transpose a FIR kernel");
                    return false;
                }
                ps.fir_kt_host.push_back(std::move(kt));
            }
        }
    }
    ps.fir_params.assign(ps.fir_kt_host.size(), Asr4allSession::StreamFirParams{});
    size_t fir_idx = 0;

    // The attention scale goes to soft_max_ext as a scalar parameter, so there
    // is no scale leaf: a leaf nothing consumes never gets a buffer and its
    // upload asserts ("tensor buffer not set").
    s.pcec_fills.clear();
    s.pcec_eps_ln_val = 1e-5f;
    s.pcec_scale_val  = 1.0f / std::sqrt(static_cast<double>(g.dh));

    ps.lat_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.D, n);
    ggml_set_input(ps.lat_in);

    // live mask per superblock (convs + LDSA share pre_conv(q); the MHSA's
    // pre-stream handling is in its key mask, so it needs no live leaf — and
    // an unused leaf would never get a buffer, which the upload asserts on)
    for (int q = 0; q < g.n_sb; ++q) {
        {
            ggml_tensor * lv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n);
            ggml_set_input(lv);
            ps.live_in.push_back(lv);
        }
        ggml_tensor * km = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.W + g.AR + n, n);
        ggml_set_input(km);
        ps.kmask_in.push_back(km);
    }
    // state leaves
    const auto shapes = sb_state_shapes(g);
    for (int q = 0; q < g.n_sb; ++q) {
        for (const auto & sh : shapes) {
            ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, sh.first, sh.second);
            ggml_set_input(t);
            ps.state_in.push_back(t);
        }
    }

    ggml_tensor * x   = ps.lat_in;  // [D, n]
    size_t        si  = 0;
    const int     nst = static_cast<int>(shapes.size());
    for (int q = 0; q < g.n_sb; ++q) {
        const PcecSuperblockW &    sb     = P.sbs[q];
        ggml_tensor *              live_c = ps.live_in[q];
        ggml_tensor *              kmask  = ps.kmask_in[q];
        std::vector<ggml_tensor *> outs;
        // convs
        for (size_t j = 0; j < sb.conv.size(); ++j) {
            const PcecGluConvW & cb   = sb.conv[j];
            ggml_tensor *        hist = ps.state_in[si + j];
            const int            lp   = g.lp[j];                    // dil*(K-1) left context the history carries
            ggml_tensor *        hn   = ln3(ctx, x, cb.norm, g.D);
            hn                        = ggml_mul(ctx, hn, live_c);  // pre-stream -> 0
            ggml_tensor * work        = ggml_concat(ctx, hist, hn, /*dim=*/1);  // [D, lp+n]
            // depthwise FIR over [hist | new] -> the n new slots (custom op; the
            // history already holds the lp = dil*(K-1) left context, so no pad)
            ggml_tensor * kernT = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.D, static_cast<int64_t>(cb.dw_w->ne[0]));
            ggml_set_input(kernT);
            s.pcec_fills.push_back({ kernT, ps.fir_kt_host[fir_idx].data(), ps.fir_kt_host[fir_idx].size() });
            ps.fir_params[fir_idx] = { /*stride=*/1, cb.dilation, /*left_pre=*/0, /*right_pre=*/0 };
            ggml_tensor * y        = asr4all_fir_dw_op(ctx, work, kernT, n, &ps.fir_params[fir_idx]);  // [D, n]
            ++fir_idx;
            ggml_tensor * up = pcec_ops::lin(ctx, m.weights, cb.pw_up_w, cb.pw_up_b, y);               // [2h, n]
            ggml_tensor * a  = ggml_view_2d(ctx, up, g.hidden, n, up->nb[1], 0);
            ggml_tensor * b  = ggml_view_2d(ctx, up, g.hidden, n, up->nb[1], static_cast<size_t>(g.hidden) * 4);
            y                = ggml_mul(ctx, a, ggml_sigmoid(ctx, b));
            y                = pcec_ops::lin(ctx, m.weights, cb.pw_down_w, cb.pw_down_b, y);
            x                = ggml_add(ctx, x, y);
            outs.push_back(tail_cols(ctx, work, lp));
        }
        // LDSA
        {
            const PcecLdsaW & l  = sb.ldsa;
            ggml_tensor *     vb = ps.state_in[si + g.lp.size() + 0];
            ggml_tensor *     ab = ps.state_in[si + g.lp.size() + 1];
            ggml_tensor *     xb = ps.state_in[si + g.lp.size() + 2];
            ggml_tensor *     xn = ln3(ctx, x, l.norm, g.D);
            ggml_tensor * v   = ggml_mul(ctx, pcec_ops::lin(ctx, m.weights, l.to_v_w, nullptr, xn), live_c);  // [D, n]
            ggml_tensor * a1  = pcec_ops::lin(ctx, m.weights, l.w1_w, l.w1_b, xn, ACT_SILU);
            a1                = pcec_ops::lin(ctx, m.weights, l.to_w_w, l.to_w_b, a1);      // [w*h, n]
            ggml_tensor * a3  = ggml_soft_max(ctx, ggml_reshape_3d(ctx, a1, g.w, g.h, n));  // over w
            ggml_tensor * a2  = ggml_reshape_2d(ctx, ggml_cont(ctx, a3), g.w * g.h, n);
            ggml_tensor * vw  = ggml_concat(ctx, vb, v, 1);                                 // [D, L+R+n]
            ggml_tensor * aw  = ggml_concat(ctx, ab, a2, 1);                                // [w*h, R+n]
            ggml_tensor * xw  = ggml_concat(ctx, xb, x, 1);                                 // [D, R+n]
            const int     Lv  = g.L + g.R + n;
            ggml_tensor * vw3 = ggml_reshape_3d(ctx, vw, g.dh, g.h, Lv);
            ggml_tensor * aw3 = ggml_reshape_3d(ctx, aw, g.w, g.h, g.R + n);
            // weights for the n outputs are the first n time steps of aw (aw
            // covers [S-R, S+n); outputs are positions S-R+i). One fused node
            // instead of a w-long mul/add chain; same per-k order, bit-identical.
            ggml_tensor * a3n = ggml_cont(ctx, ggml_view_3d(ctx, aw3, g.w, g.h, n, aw3->nb[1], aw3->nb[2], 0));
            ggml_tensor * out = asr4all_ldsa_window_sum(ctx, vw3, a3n, g.dh, g.h, n);
            ggml_tensor * y = pcec_ops::lin(ctx, m.weights, l.to_out_w, l.to_out_b, ggml_reshape_2d(ctx, out, g.D, n));
            x               = ggml_add(ctx, y, head_cols(ctx, xw, n));
            outs.push_back(tail_cols(ctx, vw, g.L + g.R));
            outs.push_back(tail_cols(ctx, aw, g.R));
            outs.push_back(tail_cols(ctx, xw, g.R));
        }
        // MHSA
        {
            const PcecMhsaW & mh = sb.mhsa;
            const size_t      b0 = si + g.lp.size() + 3;
            ggml_tensor *     kb = ps.state_in[b0 + 0];
            ggml_tensor *     vb = ps.state_in[b0 + 1];
            ggml_tensor *     qb = ps.state_in[b0 + 2];
            ggml_tensor *     xb = ps.state_in[b0 + 3];
            ggml_tensor *     xn = ln3(ctx, x, mh.norm, g.D);
            ggml_tensor *     q  = pcec_ops::lin(ctx, m.weights, mh.to_q_w, nullptr, xn);   // [D, n]
            ggml_tensor *     kv = pcec_ops::lin(ctx, m.weights, mh.to_kv_w, nullptr, xn);  // [2D, n]
            ggml_tensor *     kn = ggml_cont(ctx, ggml_view_2d(ctx, kv, g.D, n, kv->nb[1], 0));
            ggml_tensor * vn = ggml_cont(ctx, ggml_view_2d(ctx, kv, g.D, n, kv->nb[1], static_cast<size_t>(g.D) * 4));
            ggml_tensor * kw = ggml_concat(ctx, kb, kn, 1);  // [D, W+AR+n]
            ggml_tensor * vw = ggml_concat(ctx, vb, vn, 1);
            ggml_tensor * qw = ggml_concat(ctx, qb, q, 1);   // [D, AR+n]
            ggml_tensor * xw = ggml_concat(ctx, xb, x, 1);
            const int     Lk = g.W + g.AR + n;
            auto          heads = [&](ggml_tensor * t, int T) {
                return ggml_cont(ctx,
                                 ggml_permute(ctx, ggml_reshape_3d(ctx, t, g.dh, g.h, T), 0, 2, 1, 3));  // [dh, T, h]
            };
            ggml_tensor * k3   = heads(kw, Lk);
            ggml_tensor * q3   = heads(ggml_cont(ctx, head_cols(ctx, qw, n)), n);
            ggml_tensor * kq   = ggml_mul_mat(ctx, k3, q3);  // [Lk, n, h]
            ggml_tensor * attn = ggml_soft_max_ext(ctx, kq, kmask, s.pcec_scale_val, 0.0f);
            ggml_tensor * v_t =
                ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, vw, g.dh, g.h, Lk), 1, 2, 0, 3));  // [Lk, dh, h]
            ggml_tensor * o = ggml_mul_mat(ctx, v_t, attn);                                              // [dh, n, h]
            o               = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3)), g.D, n);
            ggml_tensor * y = pcec_ops::lin(ctx, m.weights, mh.to_out_w, mh.to_out_b, o);
            x               = ggml_add(ctx, y, head_cols(ctx, xw, n));
            outs.push_back(tail_cols(ctx, kw, g.W + g.AR));
            outs.push_back(tail_cols(ctx, vw, g.W + g.AR));
            outs.push_back(tail_cols(ctx, qw, g.AR));
            outs.push_back(tail_cols(ctx, xw, g.AR));
        }
        // AttnFFN (position-wise)
        {
            const PcecAttnFFNW & f = sb.attn_ffn;
            ggml_tensor *        y = ln3(ctx, x, f.pre_norm, g.D);
            y                      = pcec_ops::lin(ctx, m.weights, f.up_w, f.up_b, y, ACT_SILU);
            y                      = pcec_ops::lin(ctx, m.weights, f.down_w, f.down_b, y);
            x                      = ggml_add(ctx, x, y);
            x                      = ln3(ctx, x, f.post_norm, g.D);
        }
        for (ggml_tensor * o : outs) {
            ps.state_out.push_back(o);
        }
        si += static_cast<size_t>(nst);
    }
    // The head has out_vocab rows (6150 on the release), not a multiple of 4,
    // so as one GEMM it falls off tinyBLAS onto the scalar dot path — ~10x
    // slower, and it was most of the rung's time. Split the rows: the aligned
    // block runs fast, the remainder is a sliver.
    ps.logits_out = pcec_ops::lin_split4(ctx, m.weights, P.head_w, P.head_b, x);  // [V, n]
    ps.argmax_out = ggml_argmax(ctx, ps.logits_out);                              // [n] I32
    ggml_set_output(ps.argmax_out);
    if (getenv("ASR4ALL_PCEC_TRACE_LOGITS") != nullptr) {  // debug: logits read back by trace_pass
        ggml_set_output(ps.logits_out);
    }
    for (ggml_tensor * o : ps.state_out) {
        set_output_deep(o);
    }
    ps.graph = ggml_new_graph_custom(ctx, 8192, false);
    ggml_build_forward_expand(ps.graph, ps.argmax_out);
    if (!flush) {
        for (ggml_tensor * o : ps.state_out) {
            ggml_build_forward_expand(ps.graph, o);
        }
    }
    ps.graph_n     = n;
    ps.graph_flush = flush;
    ps.n_builds += 1;
    return true;
}

void ensure_input_weights(Asr4allSession & s, const Asr4allModel & m) {
    if (s.pcec_input_w_loaded) {
        return;
    }
    const auto & P   = m.weights.pcec;
    auto         get = [&](ggml_tensor * t, std::vector<float> & dst) {
        const size_t n = static_cast<size_t>(t->ne[0]) * t->ne[1];
        dst.resize(n);
        ggml_backend_tensor_get(t, dst.data(), 0, n * sizeof(float));
    };
    get(P.emb_w, s.pcec_emb_host);
    get(P.pause_emb_w, s.pcec_pause_emb_host);
    get(P.acoustic_proj_w, s.pcec_acoustic_proj_host);
    get(P.acoustic_proj_b, s.pcec_acoustic_proj_b_host);
    get(P.eps, s.pcec_eps_host);
    s.pcec_keep_vec_host.clear();
    // ASR4ALL_PCEC_NO_KEEP=1: feed keep = 0 everywhere, to measure what the
    // keep input buys.
    if (P.keep_vec != nullptr && getenv("ASR4ALL_PCEC_NO_KEEP") == nullptr) {
        get(P.keep_vec, s.pcec_keep_vec_host);
    }
    s.pcec_input_w_loaded = true;
}

// Token i (pending index) -> its input vector
// e = emb[id] + pause_emb[p] + acoustic_proj(a) [+ keep * keep_vec].
void token_input(Asr4allSession & s, const Asr4allModel & m, int i, float * out, bool no_keep) {
    const auto &  pc = m.hparams.pcec;
    const auto &  ps = s.st.pcs;
    const int     D  = pc.d_model;
    const int     E  = pc.enc_dim;
    const int     id = ps.ids[static_cast<size_t>(i)];
    const int     p  = pc.real_pause ? ps.pause[static_cast<size_t>(i)] : pc.pause_blackout;
    const float * ac = ps.acoustic.data() + static_cast<size_t>(i) * E;
    // acoustic_proj is a [D, E] matvec per token on the host (the graph only
    // sees the finished lattice). Scalar, this was most of the rung's host
    // time; the 8-lane version keeps the same left-to-right sum per lane.
    for (int d = 0; d < D; ++d) {
        const float * wrow = s.pcec_acoustic_proj_host.data() + static_cast<size_t>(d) * E;
        float         acc  = s.pcec_acoustic_proj_b_host[static_cast<size_t>(d)];
        int           e    = 0;
#if defined(__AVX2__) && defined(__FMA__)
        __m256 v0 = _mm256_setzero_ps();
        __m256 v1 = _mm256_setzero_ps();
        for (; e + 16 <= E; e += 16) {
            v0 = _mm256_fmadd_ps(_mm256_loadu_ps(wrow + e), _mm256_loadu_ps(ac + e), v0);
            v1 = _mm256_fmadd_ps(_mm256_loadu_ps(wrow + e + 8), _mm256_loadu_ps(ac + e + 8), v1);
        }
        float tmp[8];
        _mm256_storeu_ps(tmp, _mm256_add_ps(v0, v1));
        for (float v : tmp) {
            acc += v;
        }
#endif
        for (; e < E; ++e) {
            acc += wrow[e] * ac[e];
        }
        out[d] = s.pcec_emb_host[static_cast<size_t>(id) * D + d] +
                 s.pcec_pause_emb_host[static_cast<size_t>(p) * D + d] + acc;
    }
    // Keep input (e + keep * keep_vec, as in the model's refiner). keep = 0
    // adds nothing, so without a dictionary the refiner computes exactly what
    // it would without the input.
    const float k = (no_keep || ps.keep.empty()) ? 0.0f : ps.keep[static_cast<size_t>(i)];
    if (k != 0.0f && !s.pcec_keep_vec_host.empty()) {
        for (int d = 0; d < D; ++d) {
            out[d] += k * s.pcec_keep_vec_host[static_cast<size_t>(d)];
        }
    }
}

// ASR4ALL_PCEC_TRACE=<dir>: record every rung call's exact token inputs and
// its output slots, so scripts/asr4all_pcec_keep_parity.py can replay them
// through the PyTorch streaming refiner (keep input included). Debug only.
void trace_pass(Asr4allSession & s, const Asr4allModel & m, int n_real, bool flush, const std::vector<int> & out) {
    const char * dir = getenv("ASR4ALL_PCEC_TRACE");
    if (dir == nullptr || *dir == '\0') {
        return;
    }
    const auto & ps = s.st.pcs;
    const int    E  = m.hparams.pcec.enc_dim;
    const int    i  = ps.n_calls;
    char         path[1024];
    // one prefix per stream, so a batch of utterances in one process does not
    // overwrite itself: u<stream>_pass<call>.bin, streams numbered per process
    std::snprintf(path, sizeof(path), "%s/u%06d_pass%04d.bin", dir, ps.trace_stream, i);
    FILE * f = std::fopen(path, "wb");
    if (f == nullptr) {
        return;
    }
    // header: flush, n_real, K, seen (before this call for chunks), E, n_out
    const int32_t seen   = flush ? ps.seen : ps.seen - 2 * ps.K;
    const int32_t hdr[6] = { flush ? 1 : 0, n_real, ps.K, seen, E, static_cast<int32_t>(out.size()) };
    std::fwrite(hdr, sizeof(int32_t), 6, f);
    std::vector<int32_t> ids(ps.ids.begin(), ps.ids.begin() + n_real);
    std::vector<int32_t> pause(ps.pause.begin(), ps.pause.begin() + n_real);
    std::vector<float>   keep(static_cast<size_t>(n_real), 0.0f);
    for (int t = 0; t < n_real && t < static_cast<int>(ps.keep.size()); ++t) {
        keep[static_cast<size_t>(t)] = ps.keep[static_cast<size_t>(t)];
    }
    std::vector<int32_t> o(out.begin(), out.end());
    std::fwrite(ids.data(), sizeof(int32_t), ids.size(), f);
    std::fwrite(pause.data(), sizeof(int32_t), pause.size(), f);
    std::fwrite(keep.data(), sizeof(float), keep.size(), f);
    std::fwrite(ps.acoustic.data(), sizeof(float), static_cast<size_t>(n_real) * E, f);
    std::fwrite(o.data(), sizeof(int32_t), o.size(), f);
    std::fclose(f);
    if (getenv("ASR4ALL_PCEC_TRACE_LOGITS") != nullptr && ps.logits_out != nullptr) {
        // [n, V] slot-major raw head logits, next to the pass file
        std::vector<float> lg(static_cast<size_t>(ggml_nelements(ps.logits_out)));
        ggml_backend_tensor_get(ps.logits_out, lg.data(), 0, lg.size() * sizeof(float));
        std::snprintf(path, sizeof(path), "%s/u%06d_pass%04d.logits", dir, ps.trace_stream, i);
        if (FILE * lf = std::fopen(path, "wb")) {
            std::fwrite(lg.data(), sizeof(float), lg.size(), lf);
            std::fclose(lf);
        }
    }
}

// Run one graph pass: n_real tokens (chunk: n_real == K; flush: <= K). Fills
// `ids_out` with the n slot argmaxes.
transcribe_status run_pass(Asr4allSession &     s,
                           const Asr4allModel & m,
                           ggml_backend_sched_t /*unused*/,
                           int                n_real,
                           bool               flush,
                           std::vector<int> & ids_out,
                           bool               off = false) {
    // off: the keep-off stream (keep merge): keep = 0, its own state, and it
    // neither advances `seen` nor counts as a call (the keep stream does both)
    auto &              ps    = s.st.pcs;
    auto &              state = off ? ps.state_off : ps.state;
    const PcecHParams & pc    = m.hparams.pcec;
    const Geo           g     = geo_of(pc);
    const int           n     = flush ? (2 * ps.K + ps.la_slots + 1) : 2 * ps.K;
    const int64_t       t0    = ggml_time_us();
    if (ps.graph == nullptr || ps.graph_n != n || ps.graph_flush != flush) {
        if (!build_graph(s, m, n, flush)) {
            return TRANSCRIBE_ERR_OOM;
        }
    }
    ensure_input_weights(s, m);
    const int64_t t1 = ggml_time_us();
    if (s.st.prof_on) {
        auto & e = s.st.prof["pcec:build"];
        e.first += t1 - t0;
        e.second += 1;
    }

    // lattice: eps before each token; flush adds the trailing eps at 2*n_real
    // and zero beyond (pre-stream/past-end handled by the masks).
    std::vector<float> lat(static_cast<size_t>(g.D) * n, 0.0f);
    std::vector<float> e(static_cast<size_t>(g.D));
    for (int i = 0; i < n_real; ++i) {
        token_input(s, m, i, e.data(), off);
        std::memcpy(lat.data() + static_cast<size_t>(2 * i) * g.D, s.pcec_eps_host.data(), sizeof(float) * g.D);
        std::memcpy(lat.data() + static_cast<size_t>(2 * i + 1) * g.D, e.data(), sizeof(float) * g.D);
    }
    if (flush) {
        std::memcpy(lat.data() + static_cast<size_t>(2 * n_real) * g.D, s.pcec_eps_host.data(), sizeof(float) * g.D);
    }
    // masks
    const int                       seen = ps.seen;
    const int                       end  = seen + 2 * n_real;  // flush only: last real global slot
    const float                     neg  = std::numeric_limits<float>::lowest() / 2.0f;
    std::vector<std::vector<float>> live(ps.live_in.size());
    std::vector<std::vector<float>> kmask(ps.kmask_in.size());
    for (int q = 0; q < g.n_sb; ++q) {
        {
            auto & lv = live[static_cast<size_t>(q)];
            lv.assign(static_cast<size_t>(n), 0.0f);
            for (int i = 0; i < n; ++i) {
                const int gl               = i + seen - g.pre_conv(q);
                lv[static_cast<size_t>(i)] = (gl >= 0 && (!flush || gl <= end)) ? 1.0f : 0.0f;
            }
        }
        const int Lk = g.W + g.AR + n;
        auto &    km = kmask[static_cast<size_t>(q)];
        km.assign(static_cast<size_t>(Lk) * n, neg);
        const int pre = g.pre_mhsa(q);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < Lk; ++j) {
                const int  off  = j - i - g.W;
                const int  kpos = j - (g.W + g.AR) + seen - pre;  // global slot of key j
                const bool band = (off >= -g.W) && (off <= g.AR);
                const bool real = kpos >= 0 && (!flush || kpos <= end);
                if (band && real) {
                    km[static_cast<size_t>(i) * Lk + j] = 0.0f;
                }
            }
        }
    }

    const int64_t t2 = ggml_time_us();
    if (s.st.prof_on) {
        auto & e = s.st.prof["pcec:host_inputs+masks"];
        e.first += t2 - t1;
        e.second += 1;
    }
    ggml_backend_sched_t sched = ps.sched;
    ggml_backend_sched_reset(sched);
    if (!ggml_backend_sched_alloc_graph(sched, ps.graph)) {
        return TRANSCRIBE_ERR_OOM;
    }
    ggml_backend_tensor_set(ps.lat_in, lat.data(), 0, lat.size() * sizeof(float));
    for (size_t i = 0; i < ps.live_in.size(); ++i) {
        ggml_backend_tensor_set(ps.live_in[i], live[i].data(), 0, live[i].size() * sizeof(float));
    }
    for (size_t i = 0; i < ps.kmask_in.size(); ++i) {
        ggml_backend_tensor_set(ps.kmask_in[i], kmask[i].data(), 0, kmask[i].size() * sizeof(float));
    }
    for (size_t i = 0; i < ps.state_in.size(); ++i) {
        ggml_backend_tensor_set(ps.state_in[i], state[i].data(), 0, state[i].size() * sizeof(float));
    }
    for (const auto & f : s.pcec_fills) {
        ggml_backend_tensor_set(f.t, f.data, 0, f.n * sizeof(float));
    }
    const int64_t t3 = ggml_time_us();
    if (s.st.prof_on) {
        auto & e = s.st.prof["pcec:alloc+upload"];
        e.first += t3 - t2;
        e.second += 1;
    }
    s.st.prof_last_us = ggml_time_us();
    if (ggml_backend_sched_graph_compute(sched, ps.graph) != GGML_STATUS_SUCCESS) {
        return TRANSCRIBE_ERR_GGUF;
    }
    const int64_t t4 = ggml_time_us();
    if (s.st.prof_on) {
        auto & e = s.st.prof["pcec:compute"];
        e.first += t4 - t3;
        e.second += 1;
    }
    // argmax per slot (computed in the graph)
    ids_out.assign(static_cast<size_t>(n), 0);
    ggml_backend_tensor_get(ps.argmax_out, ids_out.data(), 0, static_cast<size_t>(n) * sizeof(int32_t));
    if (!flush) {
        for (size_t i = 0; i < ps.state_out.size(); ++i) {
            ggml_backend_tensor_get(ps.state_out[i], state[i].data(), 0, state[i].size() * sizeof(float));
        }
        if (!off) {
            ps.seen += n;
        }
    }
    if (s.st.prof_on) {
        auto & e = s.st.prof["pcec:readback+argmax"];
        e.first += ggml_time_us() - t4;
        e.second += 1;
    }
    ps.t_us += ggml_time_us() - t0;
    if (!off) {
        trace_pass(s, m, n_real, flush, ids_out);
        ps.n_calls += 1;
    }
    return TRANSCRIBE_OK;
}

// Drop the keep-off stream once it has converged: when its carried state is
// bit identical to the keep stream's, every layer's cache window has moved past
// the kept tokens and both streams decode identically from here on. The merged
// history is folded into `slots`; a later kept token forks again.
void maybe_unfork(Asr4allSession & s) {
    auto & ps = s.st.pcs;
    if (!ps.forked || !ps.unfork || ps.state.size() != ps.state_off.size()) {
        return;
    }
    for (size_t i = 0; i < ps.state.size(); ++i) {
        const auto & a = ps.state[i];
        const auto & b = ps.state_off[i];
        if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
            return;
        }
    }
    ps.slots  = asr4all_pcec_merge_slots(ps.slots, ps.slots_off, ps.keep_all);
    ps.forked = false;
    ps.slots_off.clear();
    ps.state_off.clear();
    ps.n_unforks += 1;
}

// Fork the keep-off stream from the keep stream's current state when the next
// call carries a kept token (n tokens from the head of the pending queue).
void maybe_fork(Asr4allSession & s, int n) {
    auto & ps = s.st.pcs;
    if (!ps.merge || ps.forked) {
        return;
    }
    for (int i = 0; i < n && i < static_cast<int>(ps.keep.size()); ++i) {
        if (ps.keep[static_cast<size_t>(i)] > 0.0f) {
            ps.state_off = ps.state;
            ps.slots_off = ps.slots;
            ps.forked    = true;
            ps.n_forks += 1;
            return;
        }
    }
}

void emit_open(Asr4allSession & s, const Asr4allModel & m) {
    auto &    ps = s.st.pcs;
    const int E  = m.hparams.pcec.enc_dim;
    if (ps.open_id < 0) {
        return;
    }
    ps.ids.push_back(ps.open_id);
    ps.pause.push_back(pause_bucket(ps.open_blanks));
    ps.keep.push_back(ps.open_keep);
    const size_t off = ps.acoustic.size();
    ps.acoustic.resize(off + static_cast<size_t>(E));
    for (int e = 0; e < E; ++e) {
        ps.acoustic[off + static_cast<size_t>(e)] =
            static_cast<float>(ps.open_sum[static_cast<size_t>(e)] / ps.open_cnt);
    }
    ps.open_id = -1;
}

transcribe_status drain(Asr4allSession & s, const Asr4allModel & m, ggml_backend_sched_t sched) {
    auto &           ps = s.st.pcs;
    const int        E  = m.hparams.pcec.enc_dim;
    std::vector<int> ids;
    std::vector<int> ids_off;
    while (static_cast<int>(ps.ids.size()) >= ps.K) {
        maybe_fork(s, ps.K);
        if (ps.forked) {  // the keep-off pass first: it reads `seen` before the keep pass advances it
            const transcribe_status st = run_pass(s, m, sched, ps.K, /*flush=*/false, ids_off, /*off=*/true);
            if (st != TRANSCRIBE_OK) {
                return st;
            }
        }
        const transcribe_status st = run_pass(s, m, sched, ps.K, /*flush=*/false, ids);
        if (st != TRANSCRIBE_OK) {
            return st;
        }
        // the delay line holds la_tok tokens: its head is warm-up until that many have gone through
        const int skip = std::min(2 * ps.K, std::max(0, 2 * ps.la_tok - 2 * ps.consumed));
        ps.slots.insert(ps.slots.end(), ids.begin() + skip, ids.end());
        if (ps.forked) {
            ps.slots_off.insert(ps.slots_off.end(), ids_off.begin() + skip, ids_off.end());
        }
        ps.keep_all.insert(ps.keep_all.end(), ps.keep.begin(), ps.keep.begin() + ps.K);
        if (ps.forked) {
            ps.n_dual += 1;
        }
        ps.ids.erase(ps.ids.begin(), ps.ids.begin() + ps.K);
        ps.pause.erase(ps.pause.begin(), ps.pause.begin() + ps.K);
        ps.keep.erase(ps.keep.begin(), ps.keep.begin() + ps.K);
        ps.acoustic.erase(ps.acoustic.begin(), ps.acoustic.begin() + static_cast<size_t>(ps.K) * E);
        ps.consumed += ps.K;
        maybe_unfork(s);
    }
    return TRANSCRIBE_OK;
}

}  // namespace

bool asr4all_pcec_stream_begin(Asr4allSession & s, const Asr4allModel & m, int commit_frames, int right_ctx_frames) {
    auto &              ps  = s.st.pcs;
    const auto &        hp  = m.hparams;
    const PcecHParams & pc  = hp.pcec;
    const int64_t       tb0 = ggml_time_us();
    asr4all_pcec_stream_reset(s);
    if (pc.rung_commit.empty() || pc.tier_rung.empty() || pc.conv_right != 0) {
        return false;  // no rung map (or a conv with right context): whole-utterance pass only
    }
    int K = -1;
    for (size_t i = 0; i < hp.tiers.size() && i < pc.tier_rung.size(); ++i) {
        if (hp.tiers[i].commit == commit_frames && hp.tiers[i].right == right_ctx_frames) {
            K = pc.rung_commit[static_cast<size_t>(pc.tier_rung[i])];
        }
    }
    if (K < 0) {
        // off-menu geometry: the release maps commit <= 32 to the 16-token rung
        K = pc.rung_commit.front();
        for (int r : pc.rung_commit) {
            if (commit_frames > 32 && r > K) {
                K = r;
            }
        }
    }
    static std::atomic<int> trace_streams{ 0 };
    ps.trace_stream = trace_streams++;
    ps.enabled      = true;
    // keep merge: on for a keep_input GGUF unless ASR4ALL_PCEC_MERGE=0
    {
        const char * mg = getenv("ASR4ALL_PCEC_MERGE");
        ps.merge        = pc.keep_input && (mg == nullptr || std::atoi(mg) != 0);
        const char * uf = getenv("ASR4ALL_PCEC_UNFORK");
        ps.unfork       = uf == nullptr || std::atoi(uf) != 0;
    }
    ps.K        = K;
    ps.la_slots = pc.lookahead_slots;
    ps.la_tok   = pc.lookahead_slots / 2;
    ps.open_sum.assign(static_cast<size_t>(pc.enc_dim), 0.0);
    const Geo  g      = geo_of(pc);
    const auto shapes = sb_state_shapes(g);
    ps.state.clear();
    for (int q = 0; q < g.n_sb; ++q) {
        for (const auto & sh : shapes) {
            ps.state.emplace_back(static_cast<size_t>(sh.first) * sh.second, 0.0f);
        }
    }
    // per-op profiler on the PCEC scheduler too (ASR4ALL_OP_PROFILE)
    ps.sched = ggml_backend_sched_new(const_cast<ggml_backend_t *>(m.plan.scheduler_list.data()), nullptr,
                                      static_cast<int>(m.plan.scheduler_list.size()),
                                      /*graph_size=*/16384, /*parallel=*/false, /*op_offload=*/true);
    if (ps.sched == nullptr) {
        ps.enabled = false;
        return false;
    }
    if (s.st.prof_on) {
        ggml_backend_sched_set_eval_callback(ps.sched, pcec_prof_cb, &s.st);
    }
    if (s.st.prof_on) {
        auto & e = s.st.prof["pcec:stream_begin"];
        e.first += ggml_time_us() - tb0;
        e.second += 1;
    }
    return true;
}

transcribe_status asr4all_pcec_stream_feed(Asr4allSession &           s,
                                           const Asr4allModel &       m,
                                           const std::vector<int> &   frame_ids,
                                           const std::vector<float> & frame_keep,
                                           const std::vector<float> & hidden,
                                           ggml_backend_sched_t       sched) {
    auto &    ps    = s.st.pcs;
    const int E     = m.hparams.pcec.enc_dim;
    const int blank = m.hparams.blank_id;
    if (!ps.enabled) {
        return TRANSCRIBE_OK;
    }
    for (size_t t = 0; t < frame_ids.size(); ++t) {
        const int     fid = frame_ids[t];
        const float * hr  = hidden.data() + t * static_cast<size_t>(E);
        // a token takes the strongest keep of the frames pooled into it
        const float   kp  = t < frame_keep.size() ? frame_keep[t] : 0.0f;
        if (fid != ps.prev_frame && fid != blank) {  // a new token starts here
            emit_open(s, m);
            ps.open_id     = fid;
            ps.open_cnt    = 1;
            ps.open_blanks = ps.blanks;
            ps.open_keep   = kp;
            for (int e = 0; e < E; ++e) {
                ps.open_sum[static_cast<size_t>(e)] = hr[e];
            }
            ps.blanks = 0;
        } else if (ps.open_id >= 0) {  // a repeat or a blank belongs to the open token
            for (int e = 0; e < E; ++e) {
                ps.open_sum[static_cast<size_t>(e)] += hr[e];
            }
            ps.open_cnt += 1;
            ps.open_keep = std::max(ps.open_keep, kp);
        }
        ps.prev_frame = fid;
        if (fid == blank) {
            ps.blanks += 1;
        }
    }
    (void) sched;
    return TRANSCRIBE_OK;
}

transcribe_status asr4all_pcec_stream_drain(Asr4allSession & s, const Asr4allModel & m, ggml_backend_sched_t sched) {
    if (!s.st.pcs.enabled) {
        return TRANSCRIBE_OK;
    }
    return drain(s, m, sched);
}

transcribe_status asr4all_pcec_stream_finalize(Asr4allSession &     s,
                                               const Asr4allModel & m,
                                               ggml_backend_sched_t sched,
                                               std::string &        out_text) {
    auto & ps = s.st.pcs;
    if (!ps.enabled) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    emit_open(s, m);  // close the carry
    transcribe_status st = drain(s, m, sched);
    if (st != TRANSCRIBE_OK) {
        return st;
    }
    // flush: the last partial commit, the slots still in the delay line, and the trailing eps
    const int        n_real = static_cast<int>(ps.ids.size());
    std::vector<int> ids, ids_off;
    maybe_fork(s, n_real);
    if (ps.forked) {
        ps.n_dual += 1;
        st = run_pass(s, m, sched, n_real, /*flush=*/true, ids_off, /*off=*/true);
        if (st != TRANSCRIBE_OK) {
            return st;
        }
    }
    st = run_pass(s, m, sched, n_real, /*flush=*/true, ids);
    if (st != TRANSCRIBE_OK) {
        return st;
    }
    const int        valid = 2 * ps.la_tok + 2 * n_real + 1;
    const int        skip  = std::max(0, 2 * ps.la_tok - 2 * ps.consumed);
    std::vector<int> all   = ps.slots;
    std::vector<int> off   = ps.slots_off;
    for (int i = skip; i < valid && i < static_cast<int>(ids.size()); ++i) {
        all.push_back(ids[static_cast<size_t>(i)]);
        if (ps.forked) {
            off.push_back(ids_off[static_cast<size_t>(i)]);
        }
    }
    std::vector<float> keep = ps.keep_all;
    keep.insert(keep.end(), ps.keep.begin(), ps.keep.end());
    out_text = asr4all_pcec_render_slots(m.hparams.pcec, ps.forked ? asr4all_pcec_merge_slots(all, off, keep) : all);
    return TRANSCRIBE_OK;
}

void asr4all_pcec_stream_reset(Asr4allSession & s) {
    auto & ps = s.st.pcs;
    if (ps.ctx != nullptr) {
        ggml_free(ps.ctx);
    }
    if (ps.sched != nullptr) {
        transcribe::safe_sched_free(ps.sched);
    }
    ps = Asr4allSession::StreamState::PcecStream{};
}

std::vector<int> asr4all_pcec_merge_slots(const std::vector<int> &   keep_run,
                                          const std::vector<int> &   off_run,
                                          const std::vector<float> & keep) {
    // eps slot g sits before token g/2; token slot g is token g/2
    std::vector<int> out  = off_run;
    const size_t     n    = std::min(keep_run.size(), off_run.size());
    auto             kept = [&](long t) {
        return t >= 0 && t < static_cast<long>(keep.size()) && keep[static_cast<size_t>(t)] > 0.0f;
    };
    for (size_t g = 0; g < n; ++g) {
        const long t   = static_cast<long>(g / 2);
        const bool use = (g % 2) ? kept(t) : (kept(t) || kept(t - 1));
        if (use) {
            out[g] = keep_run[g];
        }
    }
    for (size_t g = n; g < keep_run.size(); ++g) {
        out.push_back(keep_run[g]);
    }
    return out;
}

std::string asr4all_pcec_render_slots(const PcecHParams & pc, const std::vector<int> & slots) {
    std::vector<int> seq;
    int              prev = -1;
    for (int i : slots) {
        if (i != prev && i != pc.out_blank) {
            seq.push_back(i);
        }
        prev = i;
    }
    return pcec_ops::render_seq(pc, seq);
}

}  // namespace transcribe::asr4all
