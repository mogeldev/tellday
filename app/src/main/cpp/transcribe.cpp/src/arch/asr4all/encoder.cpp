// arch/asr4all/encoder.cpp - ggml graph build for the asr4all encoder.
//
// The frontend (mel) is host-computed (frontend.cpp). This file builds the
// rest: input_proj -> stem -> N superblocks (DFSMN conv runs + HybridAttention
// + AttnFFN) -> optional self-conditioning -> CTC head (log-softmax).
//
// Activations are channel-major [C, T] (ggml ne[0]=C fast, ne[1]=T slow) to
// match the GGUF tensor orientation and the reference's [B, C, T] layout with
// B=1. The dilated depthwise FIR, the stem, and the SE causal pool run in
// time-major [T, C] via an explicit transpose (conv_1d_dw_f32 is time-major).
//
// Every nn.BatchNorm1d is applied as a fused scale/bias: y = x*scale + bias
// with scale = w/sqrt(rv+eps), bias = b - w*rm/sqrt(rv+eps), computed host-side
// in weights.cpp (FusedBN.scale/bias). Each apply_bn creates two small leaf
// tensors (scale [C], bias [C]) recorded in s.fills so model.cpp can fill them
// after backend alloc.

#include "asr4all.h"
#include "conformer/conformer.h"
#include "ggml.h"
#include "transcribe-debug.h"

#include <cmath>
#include <cstring>

namespace transcribe::asr4all {

namespace conf = transcribe::conformer;

namespace {

// Linear (ggml convention: weight [C_in, C_out], input [C_in, T] -> [C_out, T]).
// Bias is [C_out] and is broadcast over the time axis.
ggml_tensor * lin(ggml_context * ctx, ggml_tensor * w, ggml_tensor * b, ggml_tensor * x) {
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    if (b != nullptr) {
        y = ggml_add(ctx, y, ggml_reshape_2d(ctx, b, b->ne[0], 1));
    }
    return y;
}

// Fused BatchNorm on channel-major [C, T]: y = x * scale + bias. `bn.scale` /
// `bn.bias` are stable host vectors (set in finalize_asr4all_host_data).
ggml_tensor * apply_bn(ggml_context * ctx, ggml_tensor * x, const FusedBN & bn, int C, Asr4allSession & s) {
    if (!bn.valid) {  // folded by the converter (stt.asr4all.bn_folded)
        return x;
    }
    ggml_tensor * scale_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);
    ggml_tensor * bias_t  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);
    ggml_set_input(scale_t);
    ggml_set_input(bias_t);
    s.fills.push_back({ scale_t, bn.scale.data(), static_cast<size_t>(C) });
    s.fills.push_back({ bias_t, bn.bias.data(), static_cast<size_t>(C) });
    ggml_tensor * y = ggml_mul(ctx, x, ggml_reshape_2d(ctx, scale_t, C, 1));
    y               = ggml_add(ctx, y, ggml_reshape_2d(ctx, bias_t, C, 1));
    return y;
}

// hardswish(x) = x * relu6(x + 3) / 6 (nn.Hardswish).
ggml_tensor * hardswish(ggml_context * ctx, ggml_tensor * x) {
    return ggml_hardswish(ctx, x);
}

// Depthwise FIR over channel-major [C, T]. The kernel is the GGUF tensor
// [K, 1, C] (3D, depthwise). Asymmetric time padding is applied explicitly
// (left_pre on the past, right_pre on the future) so the conv runs valid
// (padding=0) and preserves the time length. `stride` and `dilation` are the
// conv parameters; `out_T` is the expected output time length (for the final
// transpose+reshape). Returns [C, out_T].
ggml_tensor * dw_fir(ggml_context * ctx,
                     ggml_tensor *  x,       // [C, T]
                     ggml_tensor *  kernel,  // [K, 1, C]
                     int            C,
                     int            T,
                     int            stride,
                     int            dilation,
                     int            left_pre,
                     int            right_pre,
                     int            out_T) {
    // Transposes/views are non-contiguous, and reshape_* asserts contiguity,
    // so materialize a contiguous copy before each reshape.
    ggml_tensor * xt  = ggml_cont(ctx, ggml_transpose(ctx, x));               // [T, C] (contig)
    ggml_tensor * xt3 = ggml_reshape_3d(ctx, xt, T, C, 1);                    // [T, C, 1] (time-major, B=1)
    if (left_pre > 0 || right_pre > 0) {
        xt3 = ggml_pad_ext(ctx, xt3, left_pre, right_pre, 0, 0, 0, 0, 0, 0);  // [T+L+R, C, 1]
    }
    ggml_tensor * c  = conf::conv_1d_dw_f32(ctx, kernel, xt3, stride, /*padding=*/0, dilation);  // [out_T, C, 1]
    ggml_tensor * ct = ggml_cont(ctx, ggml_transpose(ctx, c));  // [C, out_T, 1] (contig)
    return ggml_reshape_2d(ctx, ct, C, out_T);                  // [C, out_T]
}

// The stem: a single depthwise conv (K, stride=rate_reduce, symmetric pad
// rate_reduce//2) + bias + fused BN + hardswish. x is [d, T50]; returns
// [d, T_enc] where T_enc = (T50 + 2*pad - K)/stride + 1.
ggml_tensor * stem(ggml_context *         ctx,
                   ggml_tensor *          x,  // [d, T50]
                   const Asr4allWeights & w,
                   const Asr4allHParams & hp,
                   Asr4allSession &       s) {
    const int d     = hp.d_model;
    const int K     = hp.stem_kernel;
    const int r     = hp.rate_reduce;
    const int pad   = r / 2;
    const int T50   = static_cast<int>(x->ne[1]);
    const int T_enc = (T50 + 2 * pad - K) / r + 1;

    ggml_tensor * y = dw_fir(ctx, x, w.stem_dw_w, d, T50, r, /*dilation=*/1, pad, pad, T_enc);
    if (w.stem_dw_b != nullptr) {
        y = ggml_add(ctx, y, ggml_reshape_2d(ctx, w.stem_dw_b, d, 1));
    }
    y = apply_bn(ctx, y, w.stem_bn, d, s);
    return hardswish(ctx, y);
}

// SE causal pool + 2x 1x1 gate (ConvSE with se_causal=True, cf = se_chunk).
//   cnt[t] = min(t+1, cf); cs = cumsum over time; s = cs - shift(cs); h = s/cnt
//   gate = sigmoid(fc2(relu(fc1(h))));  return x * gate
// x is [D, T]; returns [D, T].
ggml_tensor * se_gate(ggml_context *         ctx,
                      ggml_tensor *          x,  // [D, T]
                      const ConvBlockW &     cb,
                      const Asr4allHParams & hp,
                      int                    T) {
    const int D  = hp.d_model;
    const int cf = hp.se_chunk;

    // Trailing sum s[c, t] = sum_{j=t-cf+1..t} x[c, j] via cumsum-difference.
    // cumsum requires ne[0]-contiguous input, so materialize the transpose.
    ggml_tensor * xt      = ggml_cont(ctx, ggml_transpose(ctx, x));     // [T, D] (contig)
    ggml_tensor * csum    = ggml_cumsum(ctx, xt);                       // [T, D] (cumsum over ne[0]=T)
    ggml_tensor * cs      = ggml_cont(ctx, ggml_transpose(ctx, csum));  // [D, T] (contig)
    // shift(cs): cf zeros prepended on time; the first T columns are cs shifted by cf.
    ggml_tensor * padded  = ggml_pad_ext(ctx, cs, 0, 0, cf, 0, 0, 0, 0, 0);                // [D, T+cf]
    ggml_tensor * shifted = ggml_view_2d(ctx, padded, D, T, padded->nb[1], /*offset=*/0);  // [D, T]
    ggml_tensor * ssum    = ggml_sub(ctx, cs, shifted);                                    // [D, T]

    // cnt = clamp(arange(1, T+1), 0, cf) -> [T]; broadcast over D as [1, T].
    ggml_tensor * cnt =
        ggml_clamp(ctx, ggml_arange(ctx, 1.0f, static_cast<float>(T) + 1.0f, 1.0f), 0.0f, static_cast<float>(cf));
    ggml_tensor * cnt2 = ggml_reshape_2d(ctx, cnt, 1, T);  // [1, T]
    ggml_tensor * h    = ggml_div(ctx, ssum, cnt2);        // [D, T]

    // gate = sigmoid(fc2(relu(fc1(h))))
    ggml_tensor * g = lin(ctx, cb.se_fc1_w, cb.se_fc1_b, h);  // [hidden, T]
    g               = ggml_relu(ctx, g);
    g               = lin(ctx, cb.se_fc2_w, cb.se_fc2_b, g);  // [D, T]
    g               = ggml_sigmoid(ctx, g);
    return ggml_mul(ctx, x, g);                               // [D, T]
}

// One ConvBlock (FIR DFSMN). x [D, T] -> (x, new_mem [proj, T]).
//   m = hardswish(bn_down(pw_down(x)))
//   m = bn_fir(fir(pad(m, l*dil, r*dil)))
//   if !group_start: m += prev_mem
//   new_mem = m
//   x = x + se(bn_up(pw_up(m)))
// On entry `prev_mem` is the previous block's new_mem (or nullptr at a group
// start). On return `prev_mem` is set to this block's new_mem.
void convblock(ggml_context *         ctx,
               ggml_tensor *&         x,
               const ConvBlockW &     cb,
               const Asr4allHParams & hp,
               Asr4allSession &       s,
               ggml_tensor *&         prev_mem,
               int                    T) {
    const int D    = hp.d_model;
    const int proj = hp.proj_dim;

    // down-project + BN + hardswish -> [proj, T]
    ggml_tensor * m = lin(ctx, cb.pw_down_w, cb.pw_down_b, x);
    m               = apply_bn(ctx, m, cb.bn_down, proj, s);
    m               = hardswish(ctx, m);

    // dilated depthwise FIR (asymmetric pad, preserves T) + BN
    m = dw_fir(ctx, m, cb.fir_w, proj, T, /*stride=*/1, cb.dilation, cb.fir_left * cb.dilation,
               cb.fir_right * cb.dilation, T);
    m = apply_bn(ctx, m, cb.bn_fir, proj, s);

    // DFSMN memory highway (within a conv run)
    if (!cb.group_start && prev_mem != nullptr) {
        m = ggml_add(ctx, m, prev_mem);
    }
    prev_mem = m;  // this block's new_mem

    // up-project + BN + SE + residual
    ggml_tensor * up = lin(ctx, cb.pw_up_w, cb.pw_up_b, m);  // [D, T]
    up               = apply_bn(ctx, up, cb.bn_up, D, s);
    up               = se_gate(ctx, up, cb, hp, T);
    x                = ggml_add(ctx, x, up);  // [D, T]
}

// One ConvFFN. x [D, T] -> x.
//   f = hardswish(bn1(up(x)))
//   f = bn2(down(f))
//   x = x + f
void convffn(ggml_context * ctx, ggml_tensor *& x, const ConvFFNW & f, const Asr4allHParams & hp, Asr4allSession & s) {
    const int D     = hp.d_model;
    const int inner = hp.ffn_dim();

    ggml_tensor * y = lin(ctx, f.up_w, f.up_b, x);  // [inner, T]
    y               = apply_bn(ctx, y, f.bn1, inner, s);
    y               = hardswish(ctx, y);
    y               = lin(ctx, f.down_w, f.down_b, y);  // [D, T]
    y               = apply_bn(ctx, y, f.bn2, D, s);
    x               = ggml_add(ctx, x, y);              // [D, T]
}

// LDSA (LocalSynthAttention): returns the non-residual output [D, T].
//   xn = norm(x);  v = to_v(xn);  a = to_w(silu(w1(xn)))   (softmax over the window)
//   vp = pad(v, left, right);  out[t] = sum_k a_k[t] * vp[t + k]
//   return to_out(out)
ggml_tensor * ldsa(ggml_context *         ctx,
                   ggml_tensor *          x,  // [D, T]
                   const AttnW &          a,
                   const Asr4allHParams & hp,
                   Asr4allSession &       s,
                   int                    T) {
    const int D     = hp.d_model;
    const int h     = hp.n_heads;
    const int dh    = hp.head_dim();
    const int w     = hp.ldsa_window();
    const int left  = hp.ldsa_left;
    const int right = hp.ldsa_right;

    ggml_tensor * xn = apply_bn(ctx, x, a.ldsa_norm, D, s);         // [D, T]
    ggml_tensor * v  = lin(ctx, a.ldsa_to_v_w, a.ldsa_to_v_b, xn);  // [D, T] (no bias)
    ggml_tensor * a1 = lin(ctx, a.ldsa_w1_w, a.ldsa_w1_b, xn);      // [D, T]
    a1               = ggml_silu(ctx, a1);
    a1               = lin(ctx, a.ldsa_to_w_w, a.ldsa_to_w_b, a1);  // [h*w, T]

    // a3 [w, h, T]: a3[k, hi, t] = a1[hi*w + k, t]. Softmax over the window (ne0=w).
    ggml_tensor * a3 = ggml_reshape_3d(ctx, a1, w, h, T);
    a3               = ggml_soft_max(ctx, a3);

    // v3 [dh, h, T] -> pad time by (left, right) -> [dh, h, T+left+right].
    ggml_tensor * v3 = ggml_reshape_3d(ctx, v, dh, h, T);
    ggml_tensor * vp = ggml_pad_ext(ctx, v3, 0, 0, 0, 0, left, right, 0, 0);

    ggml_tensor * out = nullptr;
    for (int k = 0; k < w; ++k) {
        // a_k3 = a3[k, :, :] as [1, h, T]. a3 is [w, h, T] with the WINDOW axis fastest
        // (ne0=w, nb=[4, w*4, w*h*4]); a view_2d cannot give the hi axis the slower nb[1]
        // stride it needs, so build the [1, h, T] view directly: ne0=1 (window), hi -> nb[1],
        // t -> nb[2], offset k along the window axis. The mul broadcasts ne0 (1 -> dh).
        ggml_tensor * a_k3   = ggml_view_3d(ctx, a3, 1, h, T, a3->nb[1], a3->nb[2],
                                            static_cast<size_t>(k) * a3->nb[0]);  // [1, h, T]
        // vp_k = vp[:, :, k : k+T] (time shift by k). Offset in BYTES along ne[2] (time axis).
        const size_t  vp_off = static_cast<size_t>(k) * vp->nb[2];
        ggml_tensor * vp_k   = ggml_view_3d(ctx, vp, dh, h, T, vp->nb[1], vp->nb[2], vp_off);  // [dh, h, T]
        ggml_tensor * term   = ggml_mul(ctx, vp_k, a_k3);                                      // [dh, h, T]
        out                  = (out == nullptr) ? term : ggml_add(ctx, out, term);
    }
    ggml_tensor * out2d = ggml_reshape_2d(ctx, out, D, T);     // [D, T]
    return lin(ctx, a.ldsa_to_out_w, a.ldsa_to_out_b, out2d);  // [D, T]
}

// MHSA (masked dot-product): returns the non-residual output [D, T].
//   xn = norm(x);  q = to_q(xn);  [k, v] = to_kv(xn)
//   scores = q @ k^T * dh^-0.5 + mask_bias;  out = softmax(scores, over key) @ v
//   return to_out(out)
ggml_tensor * mhsa(ggml_context *         ctx,
                   ggml_tensor *          x,  // [D, T]
                   const AttnW &          a,
                   const Asr4allHParams & hp,
                   Asr4allSession &       s,
                   ggml_tensor *          scale_t,  // [1] leaf = dh^-0.5
                   ggml_tensor *          mask_t,   // [T, T] leaf = attention-mask bias
                   int                    T) {
    const int D  = hp.d_model;
    const int h  = hp.n_heads;
    const int dh = hp.head_dim();

    ggml_tensor * xn = apply_bn(ctx, x, a.attn_norm, D, s);                                   // [D, T]
    ggml_tensor * q  = lin(ctx, a.attn_to_q_w, a.attn_to_q_b, xn);                            // [D, T] (no bias)
    ggml_tensor * kv = lin(ctx, a.attn_to_kv_w, a.attn_to_kv_b, xn);                          // [2D, T] (no bias)
    ggml_tensor * k  = ggml_cont(ctx, ggml_view_2d(ctx, kv, D, T, kv->nb[1], /*offset=*/0));  // [D, T]
    ggml_tensor * v  = ggml_cont(ctx, ggml_view_2d(ctx, kv, D, T, kv->nb[1], static_cast<size_t>(D) * 4));  // [D, T]

    // Head split: [D, T] -> [dh, h, T] -> [dh, T, h] (contig, head on ne[2]).
    // ggml_mul_mat(a, b) requires the reduction dim on ne[0] of both operands
    // (t0->ne[0] == t1->ne[0]) with result [a->ne[1], b->ne[1]]; the layout
    // below matches the proven conformer/gigaam SDPA pattern.
    auto to_attn = [&](ggml_tensor * t) -> ggml_tensor * {
        t = ggml_reshape_3d(ctx, t, dh, h, T);
        t = ggml_permute(ctx, t, 0, 2, 1, 3);  // [dh, T, h]
        return ggml_cont(ctx, t);
    };
    q = to_attn(q);
    k = to_attn(k);
    v = to_attn(v);

    // scores = k^T q -> [T_k, T_q, h] (key on ne[0]); scale; add mask;
    // soft_max over ne[0]=T_k.
    ggml_tensor * kq   = ggml_mul_mat(ctx, k, q);                                   // [T_k, T_q, h]
    kq                 = ggml_mul(ctx, kq, ggml_reshape_1d(ctx, scale_t, 1));       // * dh^-0.5
    kq                 = ggml_add(ctx, kq, ggml_reshape_3d(ctx, mask_t, T, T, 1));  // + [T_k, T_q, 1]
    ggml_tensor * attn = ggml_soft_max(ctx, kq);                                    // over ne[0]=T_k -> [T_k, T_q, h]

    // out = v^T attn -> [dh, T_q, h] -> [dh, h, T_q] -> [D, T].
    ggml_tensor * v_t = ggml_cont(ctx, ggml_permute(ctx, v, 1, 0, 2, 3));  // [T, dh, h]
    ggml_tensor * o   = ggml_mul_mat(ctx, v_t, attn);                      // [dh, T_q, h]
    o                 = ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3));  // [dh, h, T_q]
    o                 = ggml_reshape_2d(ctx, o, D, T);                     // [D, T]
    return lin(ctx, a.attn_to_out_w, a.attn_to_out_b, o);                  // [D, T]
}

// AttnFFN: f = down(silu(up(pre_norm(x))));  return post_norm(x + f).
ggml_tensor * attnffn(ggml_context *         ctx,
                      ggml_tensor *&         x,  // [D, T] (updated in place)
                      const AttnFFNW &       f,
                      const Asr4allHParams & hp,
                      Asr4allSession &       s) {
    const int     D = hp.d_model;
    ggml_tensor * y = apply_bn(ctx, x, f.pre_norm, D, s);   // [D, T]
    y               = lin(ctx, f.up_w, f.up_b, y);          // [inner, T]
    y               = ggml_silu(ctx, y);
    y               = lin(ctx, f.down_w, f.down_b, y);      // [D, T]
    x               = ggml_add(ctx, x, y);                  // [D, T]
    x               = apply_bn(ctx, x, f.post_norm, D, s);  // [D, T]
    return x;
}

// One superblock: the interleaved conv run (DFSMN memory groups), then
// HybridAttention (LDSA + MHSA, each residual), then AttnFFN.
void superblock(ggml_context *         ctx,
                ggml_tensor *&         x,  // [D, T]
                const SuperblockW &    sb,
                const Asr4allHParams & hp,
                Asr4allSession &       s,
                ggml_tensor *          scale_t,
                ggml_tensor *          mask_t,
                int                    T) {
    ggml_tensor * prev_mem = nullptr;
    for (size_t slot = 0; slot < sb.is_ffn.size(); ++slot) {
        if (sb.is_ffn[slot]) {
            convffn(ctx, x, sb.ffn[slot], hp, s);
            prev_mem = nullptr;  // each ConvFFN resets the DFSMN memory
        } else {
            convblock(ctx, x, sb.conv[slot], hp, s, prev_mem, T);
        }
    }
    // HybridAttention: ldsa residual, then mhsa residual (each a plain residual).
    ggml_tensor * ld = ldsa(ctx, x, sb.attn, hp, s, T);
    x                = ggml_add(ctx, x, ld);
    ggml_tensor * mh = mhsa(ctx, x, sb.attn, hp, s, scale_t, mask_t, T);
    x                = ggml_add(ctx, x, mh);
    // AttnFFN.
    attnffn(ctx, x, sb.attn_ffn, hp, s);
}

}  // namespace

void build_asr4all_graph(ggml_context * ctx, const Asr4allModel & model, Asr4allSession & s, int T50) {
    const Asr4allHParams & hp = model.hparams;
    const Asr4allWeights & w  = model.weights;

    s.fills.clear();
    s.T50             = T50;
    s.dump_input_proj = s.dump_stem = s.dump_aux = s.dump_gic = s.dump_hidden = s.dump_logits_raw = nullptr;
    for (auto & d : s.dump_sb) {
        d = nullptr;
    }

    // mel input: channel-major [feat_dim, T50] (m fast). This is exactly the
    // byte order the frontend emits (feat_out[j*feat_dim + m]), so model.cpp
    // memcpies feat_out straight in. The reference trunk does
    // input_proj(feat.transpose(1,2)); our [feat_dim, T50] is that transposed
    // layout, so it feeds input_proj directly.
    s.mel_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.feat_dim, T50);  // [feat_dim, T50]
    ggml_set_input(s.mel_in);

    // input_proj (1x1) -> [D, T50].
    if (transcribe::debug::enabled()) {
        transcribe::debug::dump_tensor("enc.input_proj.weight", w.input_proj_w, "encoder.weight");
    }
    ggml_tensor * x   = lin(ctx, w.input_proj_w, w.input_proj_b, s.mel_in);  // [D, T50]
    s.dump_input_proj = x;
    transcribe::debug::mark_tensor_for_dump(x);

    // stem (depthwise, stride rate_reduce) -> [D, T_enc].
    x           = stem(ctx, x, w, hp, s);  // [D, T_enc]
    s.dump_stem = x;
    transcribe::debug::mark_tensor_for_dump(x);
    const int T = static_cast<int>(x->ne[1]);
    s.T_enc     = T;

    // Sliding-window attention mask bias [T, T]: 0 where the query attends the
    // key (i - left_ctx <= j <= i + right_ctx), else a large negative.
    s.attn_mask_bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T, T);
    ggml_set_input(s.attn_mask_bias);

    // Attention scale scalar dh^-0.5 (one shared leaf, reused by every superblock).
    s.attn_scale = 1.0f / std::sqrt(static_cast<double>(hp.head_dim()));
    s.scale_t    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_set_input(s.scale_t);
    s.fills.push_back({ s.scale_t, &s.attn_scale, 1 });

    // Superblocks (DFSMN conv runs + HybridAttention + AttnFFN), with
    // self-conditioning fired after superblock q where (q+1)*live_per_super
    // == self_cond_layer.
    const int live_per_super = hp.conv_per_super + 1;
    for (int q = 0; q < hp.n_superblocks; ++q) {
        superblock(ctx, x, w.sbs[q], hp, s, s.scale_t, s.attn_mask_bias, T);

        const int gi = (q + 1) * live_per_super;
        if (gi == hp.self_cond_layer) {
            // Self-conditioning: e = cond_proj(softmax(aux_head(x))). Fusion is
            // additive (x += e) in the m/l checkpoints; the asr4all-s lineage
            // ships GIC (gated) fusion: g = sigmoid(gic_gate([x; e])) and
            // x = g*x + (1-g)*e.
            ggml_tensor * aux = lin(ctx, w.aux_head_w, w.aux_head_b, x);  // [V, T]
            s.out_aux         = aux;
            s.dump_aux        = aux;
            transcribe::debug::mark_tensor_for_dump(aux);
            aux             = ggml_soft_max(ctx, aux);                      // softmax over V (ne0)
            ggml_tensor * e = lin(ctx, w.cond_proj_w, w.cond_proj_b, aux);  // [D, T]
            if (hp.gic) {
                ggml_tensor * xe = ggml_concat(ctx, x, e, 0);               // [2D, T] (x channels first)
                ggml_tensor * g  = ggml_sigmoid(ctx, lin(ctx, w.gic_gate_w, w.gic_gate_b, xe));
                s.dump_gic       = g;
                transcribe::debug::mark_tensor_for_dump(g);
                x = ggml_add(ctx, e, ggml_mul(ctx, g, ggml_sub(ctx, x, e)));  // g*x + (1-g)*e
            } else {
                x = ggml_add(ctx, x, e);
            }
        }

        // Tap captured AFTER the self-cond (mirrors the reference, which applies
        // the self-cond before writing taps[gi]).
        if (q < 8) {
            s.dump_sb[q] = x;
            transcribe::debug::mark_tensor_for_dump(x);
        }
    }

    // Final hidden state (the KD tap) and the CTC head. Mark the hidden as an
    // output so the allocator keeps its buffer alive for the PCEC second pass
    // (read back after the encoder compute).
    s.dump_hidden = x;  // [D, T]
    ggml_set_output(x);
    transcribe::debug::mark_tensor_for_dump(x);
    ggml_tensor * raw = lin(ctx, w.ctc_head_w, w.ctc_head_b, x);  // [V, T]
    s.dump_logits_raw = raw;
    transcribe::debug::mark_tensor_for_dump(raw);
    ggml_tensor * sm = ggml_soft_max(ctx, raw);  // softmax over V (ne0)
    s.out_logits     = ggml_log(ctx, sm);        // [V, T] log-softmax

    // ~2000 nodes (5 superblocks x ~345 + trunk + head). Reserve ample room.
    s.graph = ggml_new_graph_custom(ctx, /*size=*/16384, /*grads=*/false);
    ggml_build_forward_expand(s.graph, s.out_logits);
}

}  // namespace transcribe::asr4all
