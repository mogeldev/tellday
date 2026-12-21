// arch/asr4all/pcec.cpp - PCEC refiner second pass (offline).
//
// The PCEC is a small, non-autoregressive refiner that takes the trunk's
// committed-CTC token lattice (collapse_pool_pause glue), runs it through two
// superblocks (5 GLU convs + LDSA/windowed-MHSA attention + AttnFFN each) on an
// eps-interleaved token lattice, and renders punctuation/casing from the head
// logits with a deterministic control-token state machine. It is NOT a language
// model over the trunk 257-vocab: one forward pass + host glue + render.
//
// Activations are channel-major [C, T'] (ggml ne[0]=C fast, ne[1]=T' slow),
// matching the trunk. Norms are LayerNorm (per-channel, stateless) — the
// attention-stack norms re-zero the pad via the `valid` mask (ChannelLayerNorm)
// because a LN of an all-zero pad column yields the bias (nonzero), which would
// otherwise leak into the unmasked LDSA window.

#include "asr4all.h"
#include "conformer/conformer.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "transcribe-debug.h"
#include "transcribe-log.h"

#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace transcribe::asr4all {

namespace conf = transcribe::conformer;

namespace {

// ── host glue (port of vendored futo_asr/export/pcec_glue.py) ───────────────
//
// collapse_pool_pause: argmax the per-frame CTC log-softmax, detect emission
// frames (a change to a non-blank), assign each emission a slot (capped at
// tier=H), mean-pool the encoder hidden over the frames of each slot, and
// bucket the inter-emission blank run length.
struct Segments {
    std::vector<int> ids;    // [T] per-frame argmax ids
    std::vector<int> start;  // [H] first frame of the slot (T if dead)
    std::vector<int> cnt;    // [H] frame count of the slot
    std::vector<int> live;   // [H] 1 if the slot has >= 1 frame
    int              n_tokens = 0;
};

Segments compute_segments(const std::vector<int> & ids, int blank, int H) {
    const int T = static_cast<int>(ids.size());
    Segments  s;
    s.ids = ids;
    std::vector<int> em(T, 0);
    std::vector<int> cs1(T, 0);
    int              prev = -1, c = 0;
    for (int t = 0; t < T; ++t) {
        bool e = (ids[t] != prev) && (ids[t] != blank);
        em[t]  = e ? 1 : 0;
        c += em[t];
        cs1[t] = c;
        prev   = ids[t];
    }
    for (int t = 0; t < T; ++t) {
        if (cs1[t] > H) {
            em[t] = 0;  // cap the token count at tier=H
        }
    }
    std::vector<int> seg(T, -1);
    c = 0;
    for (int t = 0; t < T; ++t) {
        c += em[t];
        seg[t] = (c > 0) ? c - 1 : -1;
    }
    s.start.assign(H, T);
    s.cnt.assign(H, 0);
    for (int t = 0; t < T; ++t) {
        int k = seg[t];
        if (k >= 0 && k < H) {
            if (s.cnt[k] == 0) {
                s.start[k] = t;
            }
            s.cnt[k] += 1;
        }
    }
    s.live.assign(H, 0);
    for (int k = 0; k < H; ++k) {
        s.live[k] = (s.cnt[k] > 0 && s.start[k] < T) ? 1 : 0;
        s.n_tokens += s.live[k];
    }
    return s;
}

std::vector<int> ids_from(const Segments & s, int pad_in) {
    const int        T = static_cast<int>(s.ids.size());
    std::vector<int> out(s.live.size());
    for (size_t k = 0; k < out.size(); ++k) {
        int st = s.start[k];
        if (st >= T) {
            st = T - 1;
        }
        out[k] = s.live[k] ? s.ids[st] : pad_in;
    }
    return out;
}

// Mean-pool the encoder hidden [enc_dim, T] over each slot's frames.
std::vector<float> pool_from(const std::vector<float> & hidden, int D, const Segments & s) {
    const int          T = static_cast<int>(s.ids.size());
    std::vector<float> P(static_cast<size_t>(T) * D, 0.0f);
    for (int d = 0; d < D; ++d) {
        float acc = 0.0f;
        for (int t = 0; t < T; ++t) {
            acc += hidden[static_cast<size_t>(t) * D + d];
            P[static_cast<size_t>(t) * D + d] = acc;
        }
    }
    std::vector<float> out(static_cast<size_t>(s.live.size()) * D, 0.0f);
    for (size_t k = 0; k < s.live.size(); ++k) {
        if (!s.live[k]) {
            continue;
        }
        int cnt = s.cnt[k] > 0 ? s.cnt[k] : 1;
        int hi  = s.start[k] + s.cnt[k] - 1;
        if (hi < 0) {
            hi = 0;
        }
        if (hi >= T) {
            hi = T - 1;
        }
        int lo = s.start[k] - 1;
        if (lo < 0) {
            lo = 0;
        }
        float lo_scale = (s.start[k] > 0) ? 1.0f : 0.0f;
        for (int d = 0; d < D; ++d) {
            out[k * D + d] = (P[static_cast<size_t>(hi) * D + d] - P[static_cast<size_t>(lo) * D + d] * lo_scale) / cnt;
        }
    }
    return out;
}

// Bucket the inter-emission blank-run length into log2 thresholds.
std::vector<int> pause_from(const std::vector<int> & ids, const Segments & s, int blank, int blackout) {
    const int        T      = static_cast<int>(ids.size());
    const int        H      = static_cast<int>(s.live.size());
    const int        thr[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
    std::vector<int> C(T, 0);
    int              c = 0;
    for (int t = 0; t < T; ++t) {
        c += (ids[t] != blank) ? 1 : 0;
        C[t] = c;
    }
    std::vector<int> out(H, blackout);
    for (int k = 0; k < H; ++k) {
        if (!s.live[k]) {
            out[k] = blackout;
            continue;
        }
        int prev_start = (k == 0) ? 0 : s.start[k - 1];
        int st         = s.start[k];
        int hi         = st - 1;
        if (hi < 0) {
            hi = 0;
        }
        if (hi >= T) {
            hi = T - 1;
        }
        int lo = prev_start - 1;
        if (lo < 0) {
            lo = 0;
        }
        int hi_val = C[hi] * (st > 0 ? 1 : 0);
        int lo_val = C[lo] * (prev_start > 0 ? 1 : 0);
        int run    = st - prev_start - (hi_val - lo_val);
        if (run < 0) {
            run = 0;
        }
        int b = 0;
        for (int i = 0; i < 8; ++i) {
            if (run >= thr[i]) {
                ++b;
            }
        }
        if (b > 8) {
            b = 8;
        }
        out[k] = b;
    }
    return out;
}

// ── graph helpers (channel-major [C, T']) ───────────────────────────────────
// Linear (ggml convention: weight [C_in, C_out], input [C_in, T'] -> [C_out, T']).
ggml_tensor * p_lin(ggml_context * ctx, ggml_tensor * w, ggml_tensor * b, ggml_tensor * x) {
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    if (b != nullptr) {
        y = ggml_add(ctx, y, ggml_reshape_2d(ctx, b, b->ne[0], 1));
    }
    return y;
}

// LayerNorm over the channel dim (ne[0]) of [C, T']: y = (x - mean) / sqrt(var + eps) * w + b.
// Population variance over the channel dim; eps is a [1] leaf. Returns [C, T'].
ggml_tensor * p_channel_ln(ggml_context * ctx,
                           ggml_tensor *  x,
                           ggml_tensor *  w,
                           ggml_tensor *  b,
                           ggml_tensor *  eps_t,
                           int            C) {
    ggml_tensor * mean  = ggml_mean(ctx, x);                          // [1, T']
    ggml_tensor * d     = ggml_sub(ctx, x, mean);                     // [C, T']
    ggml_tensor * var   = ggml_mean(ctx, ggml_mul(ctx, d, d));        // [1, T']
    ggml_tensor * denom = ggml_sqrt(ctx, ggml_add(ctx, var, eps_t));  // [1, T']
    ggml_tensor * y     = ggml_div(ctx, d, denom);                    // [C, T']
    y                   = ggml_mul(ctx, y, ggml_reshape_2d(ctx, w, C, 1));
    y                   = ggml_add(ctx, y, ggml_reshape_2d(ctx, b, C, 1));
    return y;
}

// Symmetric depthwise FIR over channel-major [C, T']: transpose to time-major,
// conv_1d_dw_f32 (padding=0, explicit symmetric pad), transpose back. Returns
// [C, T'] (out_T == T' for symmetric pad).
ggml_tensor * p_dw_fir(ggml_context * ctx,
                       ggml_tensor *  x,
                       ggml_tensor *  kernel,
                       int            C,
                       int            T,
                       int            stride,
                       int            dilation,
                       int            left_pre,
                       int            right_pre,
                       int            out_T) {
    ggml_tensor * xt  = ggml_cont(ctx, ggml_transpose(ctx, x));                                  // [T, C] (contig)
    ggml_tensor * xt3 = ggml_reshape_3d(ctx, xt, T, C, 1);                                       // [T, C, 1]
    if (left_pre > 0 || right_pre > 0) {
        xt3 = ggml_pad_ext(ctx, xt3, left_pre, right_pre, 0, 0, 0, 0, 0, 0);                     // [T+L+R, C, 1]
    }
    ggml_tensor * c  = conf::conv_1d_dw_f32(ctx, kernel, xt3, stride, /*padding=*/0, dilation);  // [out_T, C, 1]
    ggml_tensor * ct = ggml_cont(ctx, ggml_transpose(ctx, c));  // [C, out_T, 1] (contig)
    return ggml_reshape_2d(ctx, ct, C, out_T);                  // [C, out_T]
}

// GLUConvBlock: h = LN(x) * valid; h = dw(h); h = GLU(pw_up(h)); h = pw_down(h);
// return (x + h) * valid. x [C, T'] -> [C, out_T]. The FIR pad split
// (left_pre, right_pre, lattice slots) is asymmetric when the checkpoint
// trained a right-limited receptive field (asr4all-s: conv_right = 0,
// strictly causal); out_T = T + L + R - full (full = dil*(K-1)).
ggml_tensor * p_glu_conv(ggml_context *       ctx,
                         ggml_tensor *        x,
                         const PcecGluConvW & cb,
                         ggml_tensor *        valid_t,
                         ggml_tensor *        eps_t,
                         int                  C,
                         int                  T,
                         int                  K,
                         int                  hidden,
                         int                  left_pre,
                         int                  right_pre,
                         int                  out_T) {
    ggml_tensor * h  = p_channel_ln(ctx, x, cb.norm.w, cb.norm.b, eps_t, C);  // [C, T']
    h                = ggml_mul(ctx, h, valid_t);                             // zero pad AFTER norm
    h                = p_dw_fir(ctx, h, cb.dw_w, C, T, 1, cb.dilation, left_pre, right_pre, out_T);  // [C, out_T]
    ggml_tensor * up = p_lin(ctx, cb.pw_up_w, cb.pw_up_b, h);                                        // [2*hidden, T']
    ggml_tensor * a  = ggml_view_2d(ctx, up, hidden, T, up->nb[1], /*offset=*/0);
    ggml_tensor * b  = ggml_view_2d(ctx, up, hidden, T, up->nb[1], static_cast<size_t>(hidden) * 4);
    h                = ggml_mul(ctx, a, ggml_sigmoid(ctx, b));     // GLU -> [hidden, T']
    h                = p_lin(ctx, cb.pw_down_w, cb.pw_down_b, h);  // [C, T']
    h                = ggml_add(ctx, x, h);
    h                = ggml_mul(ctx, h, valid_t);                  // keep pad zeroed
    return h;
}

// LDSA (LocalSynthAttention): symmetric window. xn = ChannelLN(x); v = to_v(xn);
// a = softmax(to_w(silu(w1(xn))), over window); vp = pad(v, left, right);
// out[t] = sum_k a_k[t] * vp[t + k]; return to_out(out). x [C, T'] -> [C, T'].
ggml_tensor * p_ldsa(ggml_context *    ctx,
                     ggml_tensor *     x,
                     const PcecLdsaW & l,
                     ggml_tensor *     valid_t,
                     ggml_tensor *     eps_t,
                     int               D,
                     int               T,
                     int               h,
                     int               dh,
                     int               wl,
                     int               left,
                     int               right) {
    ggml_tensor * xn  = p_channel_ln(ctx, x, l.norm.w, l.norm.b, eps_t, D);  // [D, T']
    xn                = ggml_mul(ctx, xn, valid_t);                          // ChannelLayerNorm
    ggml_tensor * v   = p_lin(ctx, l.to_v_w, nullptr, xn);                   // [D, T']
    ggml_tensor * a1  = p_lin(ctx, l.w1_w, l.w1_b, xn);                      // [D, T']
    a1                = ggml_silu(ctx, a1);
    a1                = p_lin(ctx, l.to_w_w, l.to_w_b, a1);                  // [h*wl, T']
    ggml_tensor * a3  = ggml_reshape_3d(ctx, a1, wl, h, T);
    a3                = ggml_soft_max(ctx, a3);                              // over the window (ne0=wl)
    ggml_tensor * v3  = ggml_reshape_3d(ctx, v, dh, h, T);
    ggml_tensor * vp  = ggml_pad_ext(ctx, v3, 0, 0, 0, 0, left, right, 0, 0);
    ggml_tensor * out = nullptr;
    for (int k = 0; k < wl; ++k) {
        ggml_tensor * a_k3   = ggml_view_3d(ctx, a3, 1, h, T, a3->nb[1], a3->nb[2], static_cast<size_t>(k) * a3->nb[0]);
        const size_t  vp_off = static_cast<size_t>(k) * vp->nb[2];
        ggml_tensor * vp_k   = ggml_view_3d(ctx, vp, dh, h, T, vp->nb[1], vp->nb[2], vp_off);
        ggml_tensor * term   = ggml_mul(ctx, vp_k, a_k3);
        out                  = (out == nullptr) ? term : ggml_add(ctx, out, term);
    }
    ggml_tensor * out2d = ggml_reshape_2d(ctx, out, D, T);
    return p_lin(ctx, l.to_out_w, l.to_out_b, out2d);
}

// MHSA (masked dot-product): xn = ChannelLN(x); q = to_q(xn); [k,v] = to_kv(xn);
// scores = q @ k^T * dh^-0.5 + mask; out = softmax(scores) @ v; return to_out(out).
ggml_tensor * p_mhsa(ggml_context *    ctx,
                     ggml_tensor *     x,
                     const PcecMhsaW & m,
                     ggml_tensor *     valid_t,
                     ggml_tensor *     eps_t,
                     ggml_tensor *     scale_t,
                     ggml_tensor *     mask_t,
                     int               D,
                     int               T,
                     int               h,
                     int               dh) {
    ggml_tensor * xn      = p_channel_ln(ctx, x, m.norm.w, m.norm.b, eps_t, D);  // [D, T']
    xn                    = ggml_mul(ctx, xn, valid_t);
    ggml_tensor * q       = p_lin(ctx, m.to_q_w, nullptr, xn);                   // [D, T']
    ggml_tensor * kv      = p_lin(ctx, m.to_kv_w, nullptr, xn);                  // [2D, T']
    ggml_tensor * k       = ggml_cont(ctx, ggml_view_2d(ctx, kv, D, T, kv->nb[1], /*offset=*/0));
    ggml_tensor * v       = ggml_cont(ctx, ggml_view_2d(ctx, kv, D, T, kv->nb[1], static_cast<size_t>(D) * 4));
    auto          to_attn = [&](ggml_tensor * t) -> ggml_tensor * {
        t = ggml_reshape_3d(ctx, t, dh, h, T);
        t = ggml_permute(ctx, t, 0, 2, 1, 3);  // [dh, T, h]
        return ggml_cont(ctx, t);
    };
    q                  = to_attn(q);
    k                  = to_attn(k);
    v                  = to_attn(v);
    ggml_tensor * kq   = ggml_mul_mat(ctx, k, q);                                   // [T, T, h]
    kq                 = ggml_mul(ctx, kq, ggml_reshape_1d(ctx, scale_t, 1));       // * dh^-0.5
    kq                 = ggml_add(ctx, kq, ggml_reshape_3d(ctx, mask_t, T, T, 1));  // + mask bias
    ggml_tensor * attn = ggml_soft_max(ctx, kq);                                    // over ne0 (key)
    ggml_tensor * v_t  = ggml_cont(ctx, ggml_permute(ctx, v, 1, 0, 2, 3));          // [T, dh, h]
    ggml_tensor * o    = ggml_mul_mat(ctx, v_t, attn);                              // [dh, T, h]
    o                  = ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3));          // [dh, h, T]
    o                  = ggml_reshape_2d(ctx, o, D, T);
    return p_lin(ctx, m.to_out_w, m.to_out_b, o);
}

// AttnFFN: f = down(silu(up(ChannelLN(x) * valid))); return ChannelLN(x + f) * valid.
ggml_tensor * p_attnffn(ggml_context *       ctx,
                        ggml_tensor *        x,
                        const PcecAttnFFNW & f,
                        ggml_tensor *        valid_t,
                        ggml_tensor *        eps_t,
                        int                  D) {
    ggml_tensor * y = p_channel_ln(ctx, x, f.pre_norm.w, f.pre_norm.b, eps_t, D);
    y               = ggml_mul(ctx, y, valid_t);
    y               = p_lin(ctx, f.up_w, f.up_b, y);
    y               = ggml_silu(ctx, y);
    y               = p_lin(ctx, f.down_w, f.down_b, y);
    x               = ggml_add(ctx, x, y);
    y               = p_channel_ln(ctx, x, f.post_norm.w, f.post_norm.b, eps_t, D);
    y               = ggml_mul(ctx, y, valid_t);
    return y;
}

// One PCEC superblock: 5 GLU convs, then LDSA + MHSA (each residual), then
// AttnFFN. x [D, T'] is updated in place. All geometry (conv pad split,
// LDSA band, MHSA band) comes from the PCEC hparams — symmetric by default,
// asymmetric when the checkpoint trained a right-limited receptive field.
void p_superblock(ggml_context *          ctx,
                  ggml_tensor *&          x,
                  const PcecSuperblockW & sb,
                  ggml_tensor *           valid_t,
                  ggml_tensor *           mask_t,
                  ggml_tensor *           eps_t,
                  ggml_tensor *           scale_t,
                  int                     D,
                  int                     T,
                  const PcecHParams &     pc) {
    const int K      = pc.conv_kernel;
    const int hidden = D;  // conv_hidden == 0 -> hidden = d_model
    const int h      = pc.n_heads;
    const int dh     = pc.head_dim();
    for (const auto & cb : sb.conv) {
        const int L    = pc.conv_pad_left(cb.dilation, K);
        const int R    = pc.conv_pad_right(cb.dilation, K);
        const int full = cb.dilation * (K - 1);
        // Conv1d output = W - dil*(K-1) with W = T + L + R (the +1 of the
        // naive formula cancels against the effective kernel's +1 tap).
        x              = p_glu_conv(ctx, x, cb, valid_t, eps_t, D, T, K, hidden, L, R, T + L + R - full);
    }
    ggml_tensor * ld =
        p_ldsa(ctx, x, sb.ldsa, valid_t, eps_t, D, T, h, dh, pc.ldsa_window(), pc.ldsa_left(), pc.ldsa_right());
    x                = ggml_add(ctx, x, ld);
    ggml_tensor * mh = p_mhsa(ctx, x, sb.mhsa, valid_t, eps_t, scale_t, mask_t, D, T, h, dh);
    x                = ggml_add(ctx, x, mh);
    x                = ggml_mul(ctx, x, valid_t);  // re-zero pad after attention
    x                = p_attnffn(ctx, x, sb.attn_ffn, valid_t, eps_t, D);
}

// ── render (port of the reference pcec_render) ─────────────────────────────
std::string render_seq_impl(const std::vector<int> &         out_seq,
                            int                              cap,
                            int                              allcaps,
                            int                              period,
                            int                              comma,
                            int                              question,
                            const std::vector<std::string> & vocab);

std::string pcec_render(const std::vector<float> &       logits,
                        int                              V,
                        int                              Tp,
                        int                              blank,
                        int                              cap,
                        int                              allcaps,
                        int                              period,
                        int                              comma,
                        int                              question,
                        const std::vector<std::string> & vocab,
                        std::vector<int> &               out_seq) {
    // slot[t] = argmax over the output vocab (first on ties).
    out_seq.clear();
    int prev = -1;
    for (int t = 0; t < Tp; ++t) {
        int   best  = 0;
        float bestv = logits[static_cast<size_t>(t) * V + 0];
        for (int v = 1; v < V; ++v) {
            float lv = logits[static_cast<size_t>(t) * V + v];
            if (lv > bestv) {
                bestv = lv;
                best  = v;
            }
        }
        if (best != prev && best != blank) {
            out_seq.push_back(best);
        }
        prev = best;
    }

    return render_seq_impl(out_seq, cap, allcaps, period, comma, question, vocab);
}

std::string render_seq_impl(const std::vector<int> &         out_seq,
                            int                              cap,
                            int                              allcaps,
                            int                              period,
                            int                              comma,
                            int                              question,
                            const std::vector<std::string> & vocab) {
    struct Word {
        std::vector<std::string> pieces;
        std::string              case_;  // "", "cap", "allcaps"
        char                     punct;  // 0, '.', ',', '?'
    };

    std::vector<Word> words_out;
    std::string       pending;
    for (int i : out_seq) {
        if (i == cap) {
            pending = "cap";
            continue;
        }
        if (i == allcaps) {
            pending = "allcaps";
            continue;
        }
        if (i == period || i == comma || i == question) {
            if (!words_out.empty()) {
                words_out.back().punct = (i == period) ? '.' : (i == comma) ? ',' : '?';
            }
            continue;
        }
        if (i >= 0 && i < static_cast<int>(vocab.size()) && !vocab[i].empty()) {
            const std::string & tok = vocab[i];
            if (tok.front() == ' ' || words_out.empty()) {
                words_out.push_back(Word{ { tok }, pending, 0 });
                pending = "";
            } else {
                words_out.back().pieces.push_back(tok);
            }
        }
    }

    std::vector<std::string> rendered;
    bool                     sentence_start = true;
    for (const auto & wd : words_out) {
        std::string w;
        for (const auto & p : wd.pieces) {
            w += p;
        }
        // strip surrounding spaces
        size_t b = w.find_first_not_of(' ');
        size_t e = w.find_last_not_of(' ');
        w        = (b == std::string::npos) ? "" : w.substr(b, e - b + 1);
        if (w.empty()) {
            continue;
        }
        if (wd.case_ == "allcaps") {
            for (auto & ch : w) {
                ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
            }
        } else if (wd.case_ == "cap" || sentence_start) {
            w[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(w[0])));
        }
        sentence_start = (wd.punct == '.' || wd.punct == '?');
        std::string r  = w;
        if (wd.punct != 0) {
            r += wd.punct;
        }
        rendered.push_back(r);
    }
    std::string out;
    for (size_t i = 0; i < rendered.size(); ++i) {
        if (i > 0) {
            out += ' ';
        }
        out += rendered[i];
    }
    return out;
}

}  // namespace

// Read the small PCEC input-stream weights (emb, pause_emb, acoustic_proj,
// eps) into the session's host buffers. Runs once (cached). Each tensor is
// contiguous in the backend buffer, so the byte order is the ggml fast->slow
// order (emb[d*in_vocab+i], acoustic_proj[e*D+d], ...).
static void pcec_ensure_input_weights(Asr4allSession & s, const Asr4allModel & m) {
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
    s.pcec_input_w_loaded = true;
}

// Host-buffer variant: the trunk hidden [enc_dim, T] and CTC log-softmax
// [ctc_vocab, T] are already on the host (row-major, frame-fastest: element
// (v, t) at t * ctc_vocab + v). Shared by the offline run (which reads the
// trunk graph tensors to host) and the streaming path (which accumulates the
// committed slices' hidden + CTC across windows and runs the PCEC once at the
// end of the stream). Populates out_text (rendered) and out_tokens (the
// collapsed refiner-output ids).
transcribe_status asr4all_run_pcec_host(const Asr4allModel &       model,
                                        Asr4allSession &           s,
                                        const std::vector<float> & hidden_host,
                                        const std::vector<float> & ctc_host,
                                        int                        T_enc,
                                        ggml_backend_sched_t       sched,
                                        std::string &              out_text,
                                        std::vector<int> &         out_tokens) {
    const int enc_dim = model.hparams.pcec.enc_dim;
    const int cv      = model.hparams.ctc_vocab;
    if (T_enc <= 0 || sched == nullptr || hidden_host.size() != static_cast<size_t>(enc_dim) * T_enc ||
        ctc_host.size() != static_cast<size_t>(cv) * T_enc) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    const auto & pc   = model.hparams.pcec;
    const auto & P    = model.weights.pcec;
    const int    D    = pc.d_model;
    const int    H    = T_enc;  // tier = number of encoder frames
    const int    Tp   = pc.lattice_len(H);
    const int    V    = pc.out_vocab;
    const int    dh   = pc.head_dim();
    s.pcec_eps_ln_val = 1e-5f;
    s.pcec_scale_val  = 1.0f / std::sqrt(static_cast<double>(dh));

    // 2. Glue: argmax -> segments -> ids / acoustic / pause.
    std::vector<int> frame_ids(T_enc);
    for (int t = 0; t < T_enc; ++t) {
        int   best  = 0;
        float bestv = ctc_host[static_cast<size_t>(t) * model.hparams.ctc_vocab + 0];
        for (int v = 1; v < model.hparams.ctc_vocab; ++v) {
            float lv = ctc_host[static_cast<size_t>(t) * model.hparams.ctc_vocab + v];
            if (lv > bestv) {
                bestv = lv;
                best  = v;
            }
        }
        frame_ids[t] = best;
    }
    Segments           seg      = compute_segments(frame_ids, model.hparams.blank_id, H);
    std::vector<int>   ids      = ids_from(seg, pc.pad_in);
    std::vector<float> acoustic = pool_from(hidden_host, enc_dim, seg);
    std::vector<int>   pause    = pause_from(frame_ids, seg, model.hparams.blank_id, pc.pause_blackout);
    if (!pc.real_pause) {
        std::fill(pause.begin(), pause.end(), pc.pause_blackout);
    }

    // Host glue buffers (for the validation dumps).
    s.pcec_ids_host.assign(ids.begin(), ids.end());
    for (auto & v : s.pcec_ids_host) {
        v = static_cast<float>(v);
    }
    s.pcec_acoustic_host = acoustic;
    s.pcec_pause_host.assign(pause.begin(), pause.end());
    for (auto & v : s.pcec_pause_host) {
        v = static_cast<float>(v);
    }

    if (transcribe::debug::enabled()) {
        const long long sH[1] = { H };
        const long long sa[2] = { H, enc_dim };
        transcribe::debug::dump_host_f32("pcec.ids", s.pcec_ids_host.data(), H, sH, 1, "pcec.glue");
        transcribe::debug::dump_host_f32("pcec.acoustic", s.pcec_acoustic_host.data(),
                                         static_cast<long long>(acoustic.size()), sa, 2, "pcec.glue");
        transcribe::debug::dump_host_f32("pcec.pause", s.pcec_pause_host.data(), H, sH, 1, "pcec.glue");
    }

    // 3. Input stream (host): emb + pause_emb + acoustic_proj.
    pcec_ensure_input_weights(s, model);
    s.pcec_emb_out.assign(static_cast<size_t>(H) * D, 0.0f);
    s.pcec_pause_emb_out.assign(static_cast<size_t>(H) * D, 0.0f);
    s.pcec_acoustic_proj_out.assign(static_cast<size_t>(H) * D, 0.0f);
    s.pcec_input_out.assign(static_cast<size_t>(H) * D, 0.0f);
    for (int t = 0; t < H; ++t) {
        int id = ids[t];
        int p  = pause[t];
        // The PCEC tensors are stored in the GGUF in the torch layout (raw copy,
        // no transpose): embeddings [vocab, D] (vocab slow, D fast), linear
        // weights [C_out, C_in] (out slow, in fast). The graph-side p_lin uses
        // ggml_mul_mat (which handles the [C_in, C_out] ggml ne); the host-side
        // lookups below use the torch layout directly.
        for (int d = 0; d < D; ++d) {
            s.pcec_emb_out[static_cast<size_t>(t) * D + d] = s.pcec_emb_host[static_cast<size_t>(id) * D + d];
            s.pcec_pause_emb_out[static_cast<size_t>(t) * D + d] =
                s.pcec_pause_emb_host[static_cast<size_t>(p) * D + d];
            float acc = s.pcec_acoustic_proj_b_host[d];
            for (int e = 0; e < enc_dim; ++e) {
                acc += s.pcec_acoustic_proj_host[static_cast<size_t>(d) * enc_dim + e] *
                       s.pcec_acoustic_host[static_cast<size_t>(t) * enc_dim + e];
            }
            s.pcec_acoustic_proj_out[static_cast<size_t>(t) * D + d] = acc;
            s.pcec_input_out[static_cast<size_t>(t) * D + d] = s.pcec_emb_out[static_cast<size_t>(t) * D + d] +
                                                               s.pcec_pause_emb_out[static_cast<size_t>(t) * D + d] +
                                                               s.pcec_acoustic_proj_out[static_cast<size_t>(t) * D + d];
        }
    }
    if (transcribe::debug::enabled()) {
        const long long sd[2] = { H, D };
        transcribe::debug::dump_host_f32("pcec.emb.out", s.pcec_emb_out.data(),
                                         static_cast<long long>(s.pcec_emb_out.size()), sd, 2, "pcec.input");
        transcribe::debug::dump_host_f32("pcec.pause_emb.out", s.pcec_pause_emb_out.data(),
                                         static_cast<long long>(s.pcec_pause_emb_out.size()), sd, 2, "pcec.input");
        transcribe::debug::dump_host_f32("pcec.acoustic_proj.out", s.pcec_acoustic_proj_out.data(),
                                         static_cast<long long>(s.pcec_acoustic_proj_out.size()), sd, 2, "pcec.input");
        transcribe::debug::dump_host_f32("pcec.input.out", s.pcec_input_out.data(),
                                         static_cast<long long>(s.pcec_input_out.size()), sd, 2, "pcec.input");
    }

    // 4. Lattice (host): eps-interleave + pad-zero. lat[t * D + d] = lattice(d, t).
    std::vector<float> lat(static_cast<size_t>(Tp) * D, 0.0f);
    const int          valid_len = 2 * seg.n_tokens + 1;
    for (int t = 0; t < valid_len; ++t) {
        for (int d = 0; d < D; ++d) {
            lat[static_cast<size_t>(t) * D + d] =
                (t % 2 == 0) ? s.pcec_eps_host[d] : s.pcec_input_out[static_cast<size_t>(t / 2) * D + d];
        }
    }
    // Valid mask: 1 for t < 2*n_tokens+1, else 0.
    std::vector<float> valid(Tp, 0.0f);
    for (int t = 0; t < valid_len; ++t) {
        valid[t] = 1.0f;
    }
    // MHSA band + valid-key bias: 0 where attend, large-negative otherwise.
    // Query i attends keys j with -mhsa_left() <= j-i <= mhsa_right() —
    // symmetric (+/-window) by default, left=window/right=attn_right when the
    // checkpoint trained an asymmetric right span.
    const int          mhl = pc.mhsa_left();
    const int          mhr = pc.mhsa_right();
    const float        neg = std::numeric_limits<float>::lowest() / 2.0f;
    std::vector<float> mask(static_cast<size_t>(Tp) * Tp, neg);
    for (int i = 0; i < Tp; ++i) {
        for (int j = 0; j < Tp; ++j) {
            const int off = j - i;
            if (valid[j] > 0.5f && off >= -mhl && off <= mhr) {
                mask[static_cast<size_t>(i) * Tp + j] = 0.0f;
            }
        }
    }

    // 5. Build the refiner graph in its own compute context.
    if (s.pcec_ctx != nullptr) {
        ggml_free(s.pcec_ctx);
        s.pcec_ctx = nullptr;
    }
    {
        ggml_init_params ip{};
        ip.mem_size   = 32 * 1024 * 1024;
        ip.mem_buffer = nullptr;
        ip.no_alloc   = true;
        s.pcec_ctx    = ggml_init(ip);
        if (s.pcec_ctx == nullptr) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all pcec: compute context allocation failed — out of memory.");
            return TRANSCRIBE_ERR_OOM;
        }
    }
    s.pcec_fills.clear();
    s.pcec_lattice_in = s.pcec_valid_in = s.pcec_mask_in = s.pcec_eps_ln_in = s.pcec_scale_in = s.pcec_out = nullptr;
    s.pcec_dump_sb_in = s.pcec_dump_sb0 = s.pcec_dump_sb1 = nullptr;

    s.pcec_lattice_in = ggml_new_tensor_2d(s.pcec_ctx, GGML_TYPE_F32, D, Tp);
    ggml_set_input(s.pcec_lattice_in);
    s.pcec_valid_in = ggml_new_tensor_2d(s.pcec_ctx, GGML_TYPE_F32, 1, Tp);
    ggml_set_input(s.pcec_valid_in);
    s.pcec_mask_in = ggml_new_tensor_2d(s.pcec_ctx, GGML_TYPE_F32, Tp, Tp);
    ggml_set_input(s.pcec_mask_in);
    s.pcec_eps_ln_in = ggml_new_tensor_1d(s.pcec_ctx, GGML_TYPE_F32, 1);
    ggml_set_input(s.pcec_eps_ln_in);
    s.pcec_scale_in = ggml_new_tensor_1d(s.pcec_ctx, GGML_TYPE_F32, 1);
    ggml_set_input(s.pcec_scale_in);
    s.pcec_fills.push_back({ s.pcec_eps_ln_in, &s.pcec_eps_ln_val, 1 });
    s.pcec_fills.push_back({ s.pcec_scale_in, &s.pcec_scale_val, 1 });

    ggml_tensor * x   = s.pcec_lattice_in;
    s.pcec_dump_sb_in = x;
    for (int q = 0; q < pc.n_superblocks; ++q) {
        p_superblock(s.pcec_ctx, x, P.sbs[q], s.pcec_valid_in, s.pcec_mask_in, s.pcec_eps_ln_in, s.pcec_scale_in, D, Tp,
                     pc);
        if (q == 0) {
            s.pcec_dump_sb0 = x;
        }
        if (q == 1) {
            s.pcec_dump_sb1 = x;
        }
    }
    s.pcec_out = p_lin(s.pcec_ctx, P.head_w, P.head_b, x);  // [V, T']

    // Mark the dump taps as outputs so the scheduler retains their buffers
    // (otherwise the memory pool reuses an intermediate's buffer during the
    // compute and the post-compute read returns the overwritten value).
    ggml_set_output(s.pcec_dump_sb_in);
    ggml_set_output(s.pcec_dump_sb0);
    ggml_set_output(s.pcec_dump_sb1);

    s.pcec_graph = ggml_new_graph_custom(s.pcec_ctx, /*size=*/8192, /*grads=*/false);
    ggml_build_forward_expand(s.pcec_graph, s.pcec_out);
    if (s.pcec_graph == nullptr) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all pcec: graph build failed");
        return TRANSCRIBE_ERR_GGUF;
    }

    // 6. Allocate + fill + compute.
    ggml_backend_sched_reset(sched);
    if (!ggml_backend_sched_alloc_graph(sched, s.pcec_graph)) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all pcec: graph allocation failed — out of memory.");
        return TRANSCRIBE_ERR_OOM;
    }
    ggml_backend_tensor_set(s.pcec_lattice_in, lat.data(), 0, lat.size() * sizeof(float));
    ggml_backend_tensor_set(s.pcec_valid_in, valid.data(), 0, valid.size() * sizeof(float));
    ggml_backend_tensor_set(s.pcec_mask_in, mask.data(), 0, mask.size() * sizeof(float));
    for (const auto & f : s.pcec_fills) {
        ggml_backend_tensor_set(f.t, f.data, 0, f.n * sizeof(float));
    }
    if (ggml_backend_sched_graph_compute(sched, s.pcec_graph) != GGML_STATUS_SUCCESS) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all pcec: graph_compute failed");
        return TRANSCRIBE_ERR_GGUF;
    }

    // 7. Dump the lattice / superblock / head tensors. The lattice/sb tensors
    // are channel-major [D, T'] (ne0=D fast); the reference expects [D, T']
    // (D slow, T' fast), so read the (contiguous, in-graph) tensor to host and
    // transpose host-side. The head logits [V, T'] (ne0=V fast) dump directly
    // as [T', V] via dump_tensor (which reverses ne).
    if (transcribe::debug::enabled()) {
        auto dump_lat = [&](const char * name, ggml_tensor * t) {
            if (t == nullptr) {
                return;
            }
            const int Cd = static_cast<int>(t->ne[0]);  // D
            const int Td = static_cast<int>(t->ne[1]);  // T'
            if (t->nb[0] != 4 || t->nb[1] != 4 * t->ne[0]) {
                log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "asr4all pcec: dump tensor %s not contiguous; skipping", name);
                return;
            }
            std::vector<float> buf(static_cast<size_t>(Cd) * Td);
            ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
            std::vector<float> out(static_cast<size_t>(Cd) * Td);
            for (int t = 0; t < Td; ++t) {
                for (int d = 0; d < Cd; ++d) {
                    out[static_cast<size_t>(d) * Td + t] = buf[static_cast<size_t>(t) * Cd + d];
                }
            }
            const long long shape[2] = { Cd, Td };
            transcribe::debug::dump_host_f32(name, out.data(), out.size(), shape, 2, "pcec.lattice");
        };
        dump_lat("pcec.sb0.input", s.pcec_dump_sb_in);
        dump_lat("pcec.sb0.out", s.pcec_dump_sb0);
        dump_lat("pcec.sb1.out", s.pcec_dump_sb1);
        transcribe::debug::dump_tensor("pcec.logits", s.pcec_out, "pcec.logits");
    }

    // 8. Read the head logits [V, T'] and render.
    std::vector<float> logits(static_cast<size_t>(V) * Tp, 0.0f);
    ggml_backend_tensor_get(s.pcec_out, logits.data(), 0, logits.size() * sizeof(float));
    out_text = pcec_render(logits, V, Tp, pc.out_blank, pc.ctrl_cap, pc.ctrl_allcaps, pc.ctrl_period, pc.ctrl_comma,
                           pc.ctrl_question, pc.vocab, out_tokens);
    return TRANSCRIBE_OK;
}

// Tensor variant (offline): read the trunk hidden + CTC log-softmax graph
// tensors to host, then run the host-buffer variant. `hidden_t` is
// [enc_dim, T_enc] (channel-major, d fast) and `ctc_t` is [ctc_vocab, T_enc]
// (v fast). Both are the trunk encoder's output tensors.
transcribe_status asr4all_run_pcec(const Asr4allModel & model,
                                   Asr4allSession &     s,
                                   ggml_tensor *        hidden_t,
                                   ggml_tensor *        ctc_t,
                                   int                  T_enc,
                                   ggml_backend_sched_t sched,
                                   std::string &        out_text,
                                   std::vector<int> &   out_tokens) {
    if (hidden_t == nullptr || ctc_t == nullptr || T_enc <= 0 || sched == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    std::vector<float> hidden_host(static_cast<size_t>(model.hparams.pcec.enc_dim) * T_enc, 0.0f);
    ggml_backend_tensor_get(hidden_t, hidden_host.data(), 0, hidden_host.size() * sizeof(float));
    std::vector<float> ctc_host(static_cast<size_t>(model.hparams.ctc_vocab) * T_enc, 0.0f);
    ggml_backend_tensor_get(ctc_t, ctc_host.data(), 0, ctc_host.size() * sizeof(float));
    return asr4all_run_pcec_host(model, s, hidden_host, ctc_host, T_enc, sched, out_text, out_tokens);
}

// ── exports for pcec_stream.cpp ─────────────────────────────────────────────
namespace pcec_ops {
ggml_tensor * lin(ggml_context * ctx, ggml_tensor * w, ggml_tensor * b, ggml_tensor * x) {
    return p_lin(ctx, w, b, x);
}

// Weight-aware variants: a linear the loader repacked per-channel int8 (see
// LinearI8) runs as that custom op, bias folded into its epilogue.
ggml_tensor * lin(ggml_context *         ctx,
                  const Asr4allWeights & W,
                  ggml_tensor *          w,
                  ggml_tensor *          b,
                  ggml_tensor *          x,
                  int                    act) {
    if (const LinearI8 * p = asr4all_i8_for(W, w)) {
        return asr4all_lin_i8(ctx, p, b, x, act);
    }
    ggml_tensor * y = p_lin(ctx, w, b, x);
    switch (act) {
        case ACT_SILU:
            return ggml_silu(ctx, y);
        case ACT_RELU:
            return ggml_relu(ctx, y);
        case ACT_SIGMOID:
            return ggml_sigmoid(ctx, y);
        default:
            return y;
    }
}

ggml_tensor * lin_split4(ggml_context * ctx, ggml_tensor * w, ggml_tensor * b, ggml_tensor * x);

ggml_tensor * lin_split4(ggml_context *         ctx,
                         const Asr4allWeights & W,
                         ggml_tensor *          w,
                         ggml_tensor *          b,
                         ggml_tensor *          x) {
    if (const LinearI8 * p = asr4all_i8_for(W, w)) {  // the int8 kernel pads m itself
        return asr4all_lin_i8(ctx, p, b, x);
    }
    return lin_split4(ctx, w, b, x);
}

ggml_tensor * channel_ln(ggml_context * ctx,
                         ggml_tensor *  x,
                         ggml_tensor *  w,
                         ggml_tensor *  b,
                         ggml_tensor *  eps_t,
                         int            C) {
    return p_channel_ln(ctx, x, w, b, eps_t, C);
}

// Linear whose output rows are split at the largest multiple of 4: tinyBLAS
// declines a GEMM whose m is not 4-aligned and ggml falls back to a scalar
// vec_dot per output row. A 6150-row head as one GEMM is ~10x slower than the
// same head as 6148 + 2 rows.
ggml_tensor * lin_split4(ggml_context * ctx, ggml_tensor * w, ggml_tensor * b, ggml_tensor * x) {
    const int64_t m = w->ne[1];
    if (m % 4 == 0 || m < 8) {
        return p_lin(ctx, w, b, x);
    }
    const int64_t m4 = m - (m % 4);
    ggml_tensor * w0 = ggml_view_2d(ctx, w, w->ne[0], m4, w->nb[1], 0);
    ggml_tensor * w1 = ggml_view_2d(ctx, w, w->ne[0], m - m4, w->nb[1], static_cast<size_t>(m4) * w->nb[1]);
    ggml_tensor * y0 = ggml_mul_mat(ctx, w0, x);  // [m4, n]
    ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x);  // [m-m4, n]
    ggml_tensor * y  = ggml_concat(ctx, y0, y1, /*dim=*/0);
    if (b != nullptr) {
        y = ggml_add(ctx, y, ggml_reshape_2d(ctx, b, b->ne[0], 1));
    }
    return y;
}

ggml_tensor * dw_fir(ggml_context * ctx, ggml_tensor * x, ggml_tensor * kernel, int C, int T, int dilation, int out_T) {
    return p_dw_fir(ctx, x, kernel, C, T, /*stride=*/1, dilation, /*left_pre=*/0, /*right_pre=*/0, out_T);
}

std::string render_seq(const PcecHParams & pc, const std::vector<int> & seq) {
    return render_seq_impl(seq, pc.ctrl_cap, pc.ctrl_allcaps, pc.ctrl_period, pc.ctrl_comma, pc.ctrl_question,
                           pc.vocab);
}
}  // namespace pcec_ops

}  // namespace transcribe::asr4all
