// arch/asr4all/asr4all.h - FUTO asr4all (DFSMN superblock) model types.
//
// The encoder is a stack of identical "superblocks": two DFSMN memory groups
// (each a run of dilated depthwise-FIR ConvBlocks capped by a shared ConvFFN),
// a HybridAttention block (LDSA + windowed MHSA, each residual), and an AttnFFN.
// A plain-CTC head decodes the final superblock hidden state. See
// docs/porting/families/asr4all.md and reports/porting/asr4all/forward-map.md.
//
// Activations are channel-major [C, T] (ggml ne[0]=C fast, ne[1]=T slow, batch
// folded into T for the offline single-shot path). The dilated depthwise FIR
// and the SE causal pool run in time-major [T, C] via a transpose.

#pragma once

#include "ggml-backend.h"
#include "ggml.h"
#include "transcribe-backend.h"
#include "transcribe-model.h"
#include "transcribe-session.h"
#include "transcribe-tokenizer.h"
#include "wordspotter.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace transcribe::asr4all {

// ── PCEC (post-CTC refiner) hparams (read from stt.asr4all.pcec.* KVs) ─────
// The PCEC is the offline second pass that inserts punctuation/capitalization.
// It is a 2-superblock conv transformer (GLU depthwise-FIR convs + windowed
// LDSA/MHSA + AttnFFN) over the CTC-collapsed token lattice, with a 12006-way
// head (12000 BPE + 5 ctrl + blank). All norms are ChannelLayerNorm/LayerNorm
// (no running stats). See PCEC.md and docs/porting/families/asr4all.md.
struct PcecHParams {
    int                      d_model        = 256;
    int                      n_superblocks  = 2;
    int                      n_heads        = 4;
    int                      window         = 32;   // MHSA band half-width AND LDSA half-window
    int                      in_vocab       = 258;  // input embedding rows (bpe256 + pad_in + blank)
    int                      conv_per_super = 5;
    int                      conv_kernel    = 7;
    int                      ffn_mult       = 2;
    int                      pause_buckets  = 9;      // pause_emb has pause_buckets + 1 rows (+ blackout)
    int                      enc_dim        = 512;    // acoustic_proj input width (= trunk d_model)
    int                      out_vocab      = 12006;  // head classes (bpe + ctrl + blank)
    int                      out_blank      = 12005;
    int                      pad_in         = 256;    // input pad id (== trunk CTC blank)
    int                      pause_blackout = 9;      // pause row for dead tokens / timing-unavailable
    bool                     real_pause     = false;  // false -> pause is a constant blackout
    bool                     raw_head       = false;  // false -> head emits raw logits (argmax collapse)
    // Keep input: a per-token strength in [0,1] scales a learned vector
    // (pcec.keep_vec) added to the token input. The refiner was trained to
    // leave tokens marked keep as they are, so words the spotter wrote survive
    // the second pass. keep = 0 adds nothing (the refiner without the input).
    bool                     keep_input     = false;
    // Asymmetric-receptive-field geometry (asr4all-s lineage; -1 = None, the
    // symmetric historical default in both convs and attention).
    int                      conv_right     = -1;  // GLU-conv right span in lattice slots (0 = strictly causal)
    int                      attn_right     = -1;  // MHSA/LDSA right span in lattice slots
    int                      ctrl_cap       = 12000;
    int                      ctrl_allcaps   = 12001;
    int                      ctrl_period    = 12002;
    int                      ctrl_comma     = 12003;
    int                      ctrl_question  = 12004;
    std::vector<int>         conv_dilations;  // [conv_per_super]
    std::vector<std::string> vocab;           // 12000 BPE pieces (render only)

    int head_dim() const { return d_model / n_heads; }

    int ffn_dim() const { return d_model * ffn_mult; }

    // LDSA window length (number of synthesized positions) = left + right + 1.
    // left = right = window/2, so this is window + 1 (e.g. 32 -> 33).
    // LDSA window: symmetric (window/2 each side) unless attn_right sets an
    // asymmetric right span (left = window - right).
    int ldsa_window() const { return ldsa_left() + ldsa_right() + 1; }

    int ldsa_left() const { return attn_right < 0 ? window / 2 : std::max(1, window - std::max(0, attn_right)); }

    int ldsa_right() const { return attn_right < 0 ? window - window / 2 : std::max(0, attn_right); }

    // MHSA band: query i attends keys j with -mhsa_left() <= j-i <= mhsa_right().
    // Symmetric: +/-window. Asymmetric: left = window, right = attn_right.
    int mhsa_left() const { return window; }

    int mhsa_right() const { return attn_right < 0 ? window : std::max(0, attn_right); }

    // GLU-conv FIR pad split (lattice slots) for a conv with the given dilation:
    // symmetric (full/2, full/2) unless conv_right sets a right span r
    // (left = full - r; r = 0 is strictly causal). full = dilation * (kernel-1).
    int conv_pad_left(int dilation, int kernel) const {
        const int full = dilation * (kernel - 1);
        if (conv_right < 0) {
            return full / 2;
        }
        return full - std::max(0, std::min(conv_right, full));
    }

    int conv_pad_right(int dilation, int kernel) const {
        const int full = dilation * (kernel - 1);
        if (conv_right < 0) {
            return full / 2;
        }
        return std::max(0, std::min(conv_right, full));
    }

    // ── Lattice ids and streaming rungs (s/m release; absent on -l) ────────
    // `gap_in` is a SECOND reserved input row alongside pad_in: pad_in fills a
    // slot with no token, gap_in marks a slot the collapse deliberately
    // skipped. Both are real embedding rows, which is why in_vocab is
    // bpe + 2, not bpe + 1. -1 = the KV is absent (older converters).
    int              gap_in     = -1;
    // Lattice expansion factor: 0 = one expansion slot before each token plus
    // one trailing (lattice_len = 2H + 1). up >= 2 is the CTC-Copy topology,
    // which neither the exporter nor this port streams.
    int              up         = 0;
    bool             cover_gaps = false;
    // The refiner streams at a COARSER commit than the trunk: the release
    // ships two rungs (16 and 64 tokens) and maps each trunk tier onto one,
    // because the refiner's cost is per CALL rather than per position.
    // `tier_rung[i]` indexes `rung_commit` for trunk tier i.
    std::vector<int> rung_commit;
    std::vector<int> tier_rung;
    // What the stack owes before its first real output, in lattice slots
    // ((ldsa_right + attn_right) * n_superblocks). The head of a session
    // drops this many slots. 0 = KV absent; derive() fills it in.
    int              lookahead_slots = 0;

    int lattice_len(int H) const { return 2 * H + 1; }  // eps-interleave (up == 0)

    // The stacked right span the streaming rungs owe, from the arch fields.
    // Convs owe nothing at conv_right == 0; each superblock owes its LDSA
    // right plus its MHSA right (refiner/stream_graph.lookahead_slots).
    int derived_lookahead_slots() const { return (ldsa_right() + mhsa_right()) * n_superblocks; }

    // Tokens one rung consumes per call, and the lattice slots that makes.
    int rung_slots(int rung_idx) const { return 2 * rung_commit[static_cast<size_t>(rung_idx)]; }

    // The flush pass is wider: the partial commit, the slots still in flight,
    // and the trailing expansion slot (stream_graph.RefinerStream.n).
    int rung_flush_slots(int rung_idx) const { return rung_slots(rung_idx) + lookahead_slots + 1; }
};

// ── One streaming operating point ("tier"). ────────────────────────────────
// ONE model, six deploy latencies: a tier is a (commit, right_ctx) pair plus
// the lookahead its receptive field implies, and the trained stream_points
// sampling is what lets one parameter set serve all of them. `lookahead` is
// the exactness minimum right_ctx * n_superblocks + trunk conv right span —
// below it streaming is not exact, above it is pure added latency.
struct Asr4allTier {
    int commit    = 0;  // frames committed per step (25 Hz)
    int right     = 0;  // attention right context, frames
    int lookahead = 0;  // frames the stack owes before it can emit
};

// ── HParams (read from stt.asr4all.* KVs) ──────────────────────────────────
struct Asr4allHParams {
    int                           d_model        = 512;
    int                           proj_dim       = 384;
    int                           ffn_mult       = 3;
    int                           n_heads        = 8;
    int                           n_superblocks  = 5;
    int                           conv_per_super = 5;
    int                           ldsa_left      = 14;
    int                           ldsa_right     = 0;
    int                           ctc_vocab      = 257;  // CTC classes (BPE pieces + blank)
    int                           blank_id       = 256;
    int                           bpe_vocab      = 256;  // BPE pieces (tokenizer vocab, blank excluded)
    // BPE merge list as flat (left id, right id) pairs in rank order, for the
    // word spotter's dictionary encoder. Empty: the GGUF has none.
    std::vector<int>              bpe_merges;
    int                           feat_dim         = 160;  // stacked mel channels (2 * n_mels)
    int                           n_mels           = 80;
    int                           frame_stack      = 2;
    int                           rate_reduce      = 2;
    int                           stem_kernel      = 4;
    int                           se_chunk         = 100;
    int                           se_reduction     = 4;   // SE hidden = d / se_reduction
    int                           self_cond_layer  = 24;  // global ConvBlock index (after superblock 3)
    int                           left_ctx         = 100;
    int                           right_ctx        = 5;
    int                           commit_chunk     = 100;
    // Streaming deploy lookahead (25-Hz frames) from the GGUF; 0 = KV absent
    // (pre-s converters) -> fall back to kDefaultLookahead. m/l carry 41 (the
    // release deploy point); the s lineage carries the model-derived value
    // (right_ctx * n_superblocks + trunk conv-right span, e.g. 18 for c16r4).
    int                           stream_lookahead = 0;
    // Frontend constants (asr4all-specific; not carried as KVs).
    int                           n_fft            = 512;
    int                           win_length       = 400;
    int                           hop_length       = 160;
    std::string                   se_mode          = "causal_all";
    std::string                   mask_type        = "sliding";
    bool                          use_flex_attn    = false;
    // GIC self-conditioning (asr4all-s lineage): gated fusion instead of the
    // additive residual. When set, the self-cond layer computes
    // g = sigmoid(gic_gate([x; e])) and x = g*x + (1-g)*e instead of x += e.
    bool                          gic              = false;
    std::vector<int>              fir_dilation;  // [conv_per_super]
    // ModuleList slot indices that are ConvFFNs (else ConvBlocks).
    std::vector<int>              ffn_at;  // e.g. {2, 6}
    // per-superblock FIR geometry, indexed [superblock][conv run-position]:
    std::vector<std::vector<int>> sb_fir_left;
    std::vector<std::vector<int>> sb_fir_right;

    int head_dim() const { return d_model / n_heads; }

    int ffn_dim() const { return d_model * ffn_mult; }

    int se_hidden() const { return d_model / se_reduction; }

    int n_freq() const { return n_fft / 2 + 1; }  // 257

    int ldsa_window() const { return ldsa_left + ldsa_right + 1; }

    // ── Streaming tier menu (s/m release lineage; empty on -l) ─────────────
    // Parallel KV arrays stt.asr4all.tier.{commit,right,lookahead}, in the
    // release's own order. `default_tier` indexes this vector; -1 means the
    // GGUF carries no menu and the single (commit_chunk, right_ctx,
    // stream_lookahead) point is all there is.
    std::vector<Asr4allTier> tiers;
    int                      default_tier       = -1;
    // The trunk's total FIR right span in 25-Hz frames. A caller pinning an
    // off-menu right_ctx derives its lookahead as right * n_superblocks + this.
    int                      conv_right_span    = 0;
    int                      samples_per_frame  = 640;
    // Reference cache sizes from the exporter, for a load-time cross-check
    // only — never used to size an allocation. 0 = KV absent.
    int                      filter_cache_numel = 0;
    int                      attn_cache_numel   = 0;

    // stt.asr4all.bn_folded: the converter folded bn_up / bn2 / ldsa.norm /
    // attn.norm / pre_norm into the adjacent linears (the ExecuTorch export
    // does the same). Those FusedBN slots are then absent and the graph skips
    // their affine; to_q / to_kv / to_v carry the bias the fold produced.
    bool bn_folded = false;

    bool has_tiers() const { return !tiers.empty() && default_tier >= 0; }

    const Asr4allTier & tier(int i) const { return tiers[static_cast<size_t>(i)]; }

    // Lookahead for an arbitrary (off-menu) right context.
    int lookahead_for(int right) const { return right * n_superblocks + conv_right_span; }

    PcecHParams pcec;  // PCEC refiner second-pass arch (stt.asr4all.pcec.*).
};

// ── Fused BatchNorm (precomputed host vectors: scale = w/sqrt(rv+eps),
//    bias = b - w*rm/sqrt(rv+eps), eps = 1e-5). Used for EVERY nn.BatchNorm1d
//    in the encoder: the conv-stack BNs (bn_down/bn_fir/bn_up, bn1/bn2, stem
//    BN) AND the attention-stack norms (ldsa.norm, attn.norm, attn_ffn
//    pre/post_norm). The ASRSuperblock (used by the main Encoder) keeps these
//    as BatchNorm1d (the ChannelLayerNorm swap only exists in the unused
//    RefinerSuperblock), so all are fusable in eval. ─────────────────────────
struct FusedBN {
    // Raw BN parameters (borrowed from ctx_meta; read after stream_tensor_data).
    ggml_tensor *      w  = nullptr;  // [C]
    ggml_tensor *      b  = nullptr;  // [C]
    ggml_tensor *      rm = nullptr;  // [C] running mean
    ggml_tensor *      rv = nullptr;  // [C] running var
    // Fused (precomputed host) scale = w/sqrt(rv+eps), bias = b - w*rm/sqrt(rv+eps).
    std::vector<float> scale;  // [C]
    std::vector<float> bias;   // [C]
    bool               valid = false;
};

// ── One ConvBlock (FIR DFSMN). ─────────────────────────────────────────────
struct ConvBlockW {
    // All linear weights are stored in ggml convention [C_in, C_out].
    ggml_tensor * pw_down_w = nullptr;  // [d, proj]
    ggml_tensor * pw_down_b = nullptr;  // [proj]
    FusedBN       bn_down;
    // fir: depthwise, ggml ne=[K, 1, proj] (3D, matches the GGUF).
    ggml_tensor * fir_w = nullptr;
    FusedBN       bn_fir;
    ggml_tensor * pw_up_w = nullptr;  // [proj, d]
    ggml_tensor * pw_up_b = nullptr;  // [d]
    FusedBN       bn_up;
    // SE (causal pool + 2x 1x1): fc1 [d, d/4], fc2 [d/4, d]
    ggml_tensor * se_fc1_w    = nullptr;
    ggml_tensor * se_fc1_b    = nullptr;
    ggml_tensor * se_fc2_w    = nullptr;
    ggml_tensor * se_fc2_b    = nullptr;
    // FIR geometry (per run-position)
    int           fir_left    = 0;
    int           fir_right   = 0;
    int           dilation    = 1;
    bool          group_start = true;
};

// ── One ConvFFN. ────────────────────────────────────────────────────────────
struct ConvFFNW {
    ggml_tensor * up_w = nullptr;    // [ffn_dim, d]
    ggml_tensor * up_b = nullptr;    // [ffn_dim]
    FusedBN       bn1;
    ggml_tensor * down_w = nullptr;  // [d, ffn_dim]
    ggml_tensor * down_b = nullptr;  // [d]
    FusedBN       bn2;
};

// ── HybridAttention (LDSA + MHSA). ─────────────────────────────────────────
struct AttnW {
    // LDSA
    FusedBN       ldsa_norm;                // BatchNorm1d(d), fusable in eval
    ggml_tensor * ldsa_w1_w     = nullptr;  // [d, d]
    ggml_tensor * ldsa_w1_b     = nullptr;  // [d]
    ggml_tensor * ldsa_to_w_w   = nullptr;  // [d, h*w]
    ggml_tensor * ldsa_to_w_b   = nullptr;  // [h*w]
    ggml_tensor * ldsa_to_v_w   = nullptr;  // [d, d]
    ggml_tensor * ldsa_to_v_b   = nullptr;  // [d] present only when the GGUF folded ldsa.norm into it
    ggml_tensor * ldsa_to_out_w = nullptr;  // [d, d]
    ggml_tensor * ldsa_to_out_b = nullptr;  // [d]
    // MHSA
    FusedBN       attn_norm;                // BatchNorm1d(d), fusable in eval
    ggml_tensor * attn_to_q_w   = nullptr;  // [d, d]
    ggml_tensor * attn_to_q_b   = nullptr;  // [d]  (bn_folded GGUFs)
    ggml_tensor * attn_to_kv_w  = nullptr;  // [d, 2d]
    ggml_tensor * attn_to_kv_b  = nullptr;  // [2d] (bn_folded GGUFs)
    ggml_tensor * attn_to_out_w = nullptr;  // [d, d]
    ggml_tensor * attn_to_out_b = nullptr;  // [d]
};

// ── AttnFFN (macaron-ish: pre_norm, up, down, post_norm). ──────────────────
struct AttnFFNW {
    FusedBN       pre_norm;          // BatchNorm1d(d), fusable in eval
    ggml_tensor * up_w   = nullptr;  // [d, ffn_dim]
    ggml_tensor * up_b   = nullptr;  // [ffn_dim]
    ggml_tensor * down_w = nullptr;  // [ffn_dim, d]
    ggml_tensor * down_b = nullptr;  // [d]
    FusedBN       post_norm;         // BatchNorm1d(d), fusable in eval
};

// ── One superblock: a ModuleList of interleaved ConvBlock/ConvFFN, then
//    HybridAttention + AttnFFN. `is_ffn[i]` marks ModuleList slot i as a
//    ConvFFN (else a ConvBlock). conv[i] / ffn[i] are valid accordingly. ─────
struct SuperblockW {
    std::vector<bool>       is_ffn;
    std::vector<ConvBlockW> conv;  // parallel to is_ffn (valid where !is_ffn)
    std::vector<ConvFFNW>   ffn;   // parallel to is_ffn (valid where is_ffn)
    AttnW                   attn;
    AttnFFNW                attn_ffn;
};

// ── PCEC refiner weights (ggml pointers borrowed from ctx_meta). ───────────
// All linear weights in ggml convention [C_in, C_out]. The depthwise FIR
// kernel is 3D [K, 1, C] (matching the trunk dw_fir). Norms are LayerNorm
// (weight/bias [C], no running stats) — applied by channel_ln in pcec.cpp.
struct PcecNorm {
    ggml_tensor * w = nullptr;  // [C]
    ggml_tensor * b = nullptr;  // [C]
};

// One GLU conv block: symmetric depthwise FIR + ChannelLinear GLU, LayerNorm
// pre-norm, residual. No SE. x [C, T] -> x [C, T].
struct PcecGluConvW {
    PcecNorm      norm;
    ggml_tensor * dw_w      = nullptr;  // [K, 1, C] depthwise (3D)
    ggml_tensor * pw_up_w   = nullptr;  // [C, 2*hidden]
    ggml_tensor * pw_up_b   = nullptr;  // [2*hidden]
    ggml_tensor * pw_down_w = nullptr;  // [hidden, C]
    ggml_tensor * pw_down_b = nullptr;  // [C]
    int           dilation  = 1;
};

// LDSA (LocalSynthAttention): norm, w1, to_w, to_v, to_out. Symmetric window.
struct PcecLdsaW {
    PcecNorm      norm;
    ggml_tensor * w1_w     = nullptr;  // [C, C]
    ggml_tensor * w1_b     = nullptr;  // [C]
    ggml_tensor * to_w_w   = nullptr;  // [C, h*w]
    ggml_tensor * to_w_b   = nullptr;  // [h*w]
    ggml_tensor * to_v_w   = nullptr;  // [C, C] (no bias)
    ggml_tensor * to_out_w = nullptr;  // [C, C]
    ggml_tensor * to_out_b = nullptr;  // [C]
};

// MHSA (SelfAttention): norm, to_q, to_kv, to_out.
struct PcecMhsaW {
    PcecNorm      norm;
    ggml_tensor * to_q_w   = nullptr;  // [C, C] (no bias)
    ggml_tensor * to_kv_w  = nullptr;  // [C, 2C] (no bias)
    ggml_tensor * to_out_w = nullptr;  // [C, C]
    ggml_tensor * to_out_b = nullptr;  // [C]
};

// AttnFFN: pre_norm, up_proj, down_proj, post_norm. output = post_norm(x + f).
struct PcecAttnFFNW {
    PcecNorm      pre_norm;
    PcecNorm      post_norm;
    ggml_tensor * up_w   = nullptr;  // [C, ffn_dim]
    ggml_tensor * up_b   = nullptr;  // [ffn_dim]
    ggml_tensor * down_w = nullptr;  // [ffn_dim, C]
    ggml_tensor * down_b = nullptr;  // [C]
};

// One PCEC superblock: N GLU conv blocks, then AttentionBlock (LDSA + MHSA),
// then AttnFFN.
struct PcecSuperblockW {
    std::vector<PcecGluConvW> conv;  // [conv_per_super]
    PcecLdsaW                 ldsa;
    PcecMhsaW                 mhsa;
    PcecAttnFFNW              attn_ffn;
};

// Full PCEC weight set.
struct PcecWeights {
    ggml_tensor *                emb_w           = nullptr;  // [C, in_vocab] input embedding
    ggml_tensor *                pause_emb_w     = nullptr;  // [C, pause_buckets+1]
    ggml_tensor *                eps             = nullptr;  // [C] lattice epsilon vector
    ggml_tensor *                acoustic_proj_w = nullptr;  // [enc_dim, C] (ggml ne)
    ggml_tensor *                acoustic_proj_b = nullptr;  // [C]
    ggml_tensor *                keep_vec        = nullptr;  // [C] keep vector (keep_input only)
    ggml_tensor *                head_w          = nullptr;  // [C, out_vocab]
    ggml_tensor *                head_b          = nullptr;  // [out_vocab]
    std::vector<PcecSuperblockW> sbs;                        // [n_superblocks]
};

// ── Full weight set (ggml pointers borrowed from ctx_meta). ────────────────
// Activation applied as the epilogue of a fused op (the FIR / BN-affine
// custom ops and the int8 linear all take one). The formulas match ggml's own
// unary ops bit for bit, so fusing never changes a result: RELU and SIGMOID
// are ggml's scalar op_relu / op_sigmoid, SILU calls ggml_vec_silu_f32 (what
// GGML_UNARY_OP_SILU itself calls), HARDSWISH keeps the *(1/6) form the FIR
// and BN-affine ops were validated with.
enum Asr4allAct { ACT_NONE = 0, ACT_HARDSWISH = 1, ACT_RELU = 2, ACT_SIGMOID = 3, ACT_SILU = 4 };

// ── Per-output-channel int8 linear (linear_i8.cpp) ──────────────────────────
// ggml's Q8_0 GEMM is not faster than its F32 GEMM here: the 32-element block
// scale forces an int->float convert and FMA per block, so the kernel runs at
// fp32-FMA throughput on a 4x4 tile (measured 0.9-1.4x of F32 at every
// asr4all linear shape). XNNPACK's int8 path (what the .pte export runs) is
// per-channel symmetric int8 weights x per-token dynamic uint8 activations
// with int32 VNNI accumulation over the whole K, one scale per output — about
// 3x the F32 throughput. This is that scheme: at load every quantized 2-D
// linear is dequantized once and repacked into 16- (AVX-512) or 8-column
// (AVX2) panels of int8 with one scale per output channel, and s_lin runs it
// as a custom op with the bias folded into the epilogue.
// Which int8 kernel a LinearI8 was packed for. x86 picks its tier at compile
// time (the wheel lanes already build one binary per SIMD level); arm64 picks
// at load from the CPU's HWCAP bits, because one Android binary has to run on a
// Cortex-A76 (dotprod only) and a Cortex-X4 (dotprod + i8mm) without SIGILL.
enum I8Tier : int {
    I8_TIER_NONE = 0,  // no vector kernel: nothing is packed, ggml keeps the linears
    I8_TIER_X86,       // whichever of AVX-512 VNNI / AVX-VNNI / AVX2 the TU was built for
    I8_TIER_NEON_DOTPROD,
    I8_TIER_NEON_I8MM,
};

struct LinearI8 {
    int                  K    = 0;             // in features (ggml ne0 of the weight)
    int                  Kp   = 0;             // K rounded up to the kernel's k-group (4, or 8 under i8mm)
    int                  M    = 0;             // out features (ggml ne1)
    int                  Mp   = 0;             // M rounded up to the panel width
    int                  KG   = 4;             // k-group of the packed layout (see q)
    int                  tier = I8_TIER_NONE;  // the kernel this was packed for
    // The fused epilogue's activation (ACT_NONE/RELU/SIGMOID/SILU), fixed by the
    // first asr4all_lin_i8 on this weight; -1 until then. A field rather than
    // low bits of the userdata pointer because 32-bit ARM only guarantees 4-byte
    // alignment, which leaves two bits for a code that needs three.
    mutable int          act  = -1;
    // [Mp/PW][Kp/KG][PW][KG] packed panels, KG = the kernel's k-group: 4 for
    // VPDPBUSD / SDOT (4-way dot per 32-bit lane), 8 for ARM i8mm, whose SMMLA
    // multiplies a 2x8 by an 8x2 block and therefore wants two COLUMNS' worth of
    // 8 k contiguous. The layout follows the tier chosen at pack time.
    std::vector<int8_t>  q;
    std::vector<float>   scale;   // [Mp] per output channel
    std::vector<int32_t> colsum;  // [Mp] sum_k q[m][k], for the uint8 offset correction
};

struct Asr4allWeights {
    // Frontend host buffers (copied out of GGUF after stream_tensor_data).
    std::vector<float> win;                 // [400]
    std::vector<float> mel_fb;              // [n_mels * n_freq], fb[m + f*n_mels]
    ggml_tensor *      win_t    = nullptr;  // raw [400]
    ggml_tensor *      mel_fb_t = nullptr;  // raw [n_mels, n_freq] (ggml ne=[n_mels, n_freq])

    // Quantized 2-D linears repacked per output channel (see LinearI8). Keyed
    // by the GGUF tensor so s_lin can look a weight up at graph build; empty
    // for an F32/F16 file or under ASR4ALL_I8_LEGACY=1.
    std::unordered_map<const ggml_tensor *, LinearI8> i8;

    // ── Compacted mel filterbank (the same numbers, in the order the
    //    frontend reads them) ────────────────────────────────────────────────
    // A mel filterbank is BANDED: each mel bin is a triangle over a handful of
    // adjacent FFT bins, so of the 80 x 257 entries only ~2% are non-zero.
    // Iterating the dense array multiplied by 20,560 zeros per frame, and did
    // it through a stride-80 gather (fb[m + f*n_mels] walks f), which is the
    // worst access pattern available for the loop nest that reads it.
    //
    // Compacted here at load: per mel bin, the half-open FFT-bin range that is
    // non-zero and its weights laid out contiguously. Skipping a structural
    // zero is EXACTLY a no-op in IEEE arithmetic (0*x + s == s for finite x),
    // so the log-mel is bit-identical to the dense loop — this is a pure
    // access-pattern change, not an approximation.
    std::vector<int>   mel_f_lo;   // [n_mels] first non-zero FFT bin
    std::vector<int>   mel_f_hi;   // [n_mels] one past the last
    std::vector<int>   mel_w_off;  // [n_mels] offset into mel_w
    std::vector<float> mel_w;      // concatenated [f_hi - f_lo] runs

    // Trunk (top-level). All linear weights in ggml convention [C_in, C_out].
    ggml_tensor * input_proj_w = nullptr;  // [feat_dim, d]
    ggml_tensor * input_proj_b = nullptr;  // [d]
    ggml_tensor * stem_dw_w    = nullptr;  // [K, 1, d] depthwise (3D)
    ggml_tensor * stem_dw_b    = nullptr;  // [d]
    FusedBN       stem_bn;
    ggml_tensor * aux_head_w  = nullptr;   // [d, vocab]
    ggml_tensor * aux_head_b  = nullptr;   // [vocab]
    ggml_tensor * cond_proj_w = nullptr;   // [vocab, d]
    ggml_tensor * cond_proj_b = nullptr;   // [d]
    // GIC gate (gic variant only): 1x1 conv [2d -> d] over [x; e].
    ggml_tensor * gic_gate_w  = nullptr;  // [2d, d]
    ggml_tensor * gic_gate_b  = nullptr;  // [d]
    ggml_tensor * ctc_head_w  = nullptr;  // [d, vocab]
    ggml_tensor * ctc_head_b  = nullptr;  // [vocab]

    std::vector<SuperblockW> sbs;         // [n_superblocks]

    PcecWeights pcec;                     // PCEC refiner second pass
};

// A host-constant leaf tensor to fill after backend alloc. `data` points into
// a stable host buffer (fused-BN scale/bias, the attention mask bias, scalars).
struct ConstFill {
    ggml_tensor * t    = nullptr;
    const float * data = nullptr;
    size_t        n    = 0;
};

// Per-window streaming geometry, resolved once in stream_begin from the
// transcribe_asr4all_stream_ext request (or the family defaults) and held
// for the session's lifetime; feed/finalize read it from the session.
struct StreamGeom {
    int commit_chunk   = 0;    // 25-Hz committed frames per window
    int lookahead      = 0;    // 25-Hz future frames past the commit point
    int right_ctx      = 0;    // 25-Hz future frames a committed frame attends to (MHSA mask "right")
    int r              = 0;    // rate reduction (50 Hz -> 25 Hz)
    int stem_win_extra = 0;    // stem_k - stem_left - 1
    int S50            = 0;    // 50-Hz feature frames per window
    int T25            = 0;    // 25-Hz frames per window (commit + lookahead)
    int commit50       = 0;    // 50-Hz committed frames (commit_chunk * r)
    int margin         = 2;    // mel warmup frames @ 50 Hz
    int spf            = 320;  // 16 kHz / 50 Hz
    int W              = 0;    // PCM samples per window = (S50 + margin) * spf
};

// ── Session (per transcribe_session). ──────────────────────────────────────
struct Asr4allSession final : public transcribe_session {
    ~Asr4allSession() override;

    // Per-call compute state (model/n_threads/t_* are inherited from the base).
    ggml_context *       compute_ctx = nullptr;
    ggml_backend_sched_t sched       = nullptr;
    std::vector<float>   mel_buf;  // host mel output [T50 * feat_dim]

    // Per-run graph + host-constant leaf tensors (rebuilt each run).
    ggml_cgraph *          graph          = nullptr;
    ggml_tensor *          mel_in         = nullptr;  // [feat_dim, T50] input (channel-major, m fast)
    ggml_tensor *          attn_mask_bias = nullptr;  // [T_enc, T_enc] sliding-mask bias
    ggml_tensor *          scale_t        = nullptr;  // [1] leaf = dh^-0.5 (attention scale)
    float                  attn_scale     = 0.0f;     // value for scale_t (filled host-side)
    ggml_tensor *          out_logits     = nullptr;  // [ctc_vocab, T_enc] log-softmax
    ggml_tensor *          out_aux        = nullptr;  // [ctc_vocab, T_enc] aux self-cond logits
    std::vector<ConstFill> fills;                     // BN scale/bias + scalar constants
    int                    T50   = 0;                 // feature frames @ 50 Hz
    int                    T_enc = 0;                 // encoder frames @ 25 Hz

    // Intermediate tensors captured during the graph build, for the
    // validation dumps (enc.input_proj.out, enc.stem.out, enc.sb{q}.out,
    // enc.selfcond.aux_logits, enc.hidden.out, enc.logits_raw).
    ggml_tensor * dump_input_proj = nullptr;      // [d, T50]
    ggml_tensor * dump_stem       = nullptr;      // [d, T_enc]
    ggml_tensor * dump_sb[8]      = { nullptr };  // per superblock [d, T_enc]
    ggml_tensor * dump_aux        = nullptr;      // [V, T_enc]
    ggml_tensor * dump_gic        = nullptr;      // [d, T_enc] GIC gate (gic variant only)
    ggml_tensor * dump_hidden     = nullptr;      // [d, T_enc]
    ggml_tensor * dump_logits_raw = nullptr;      // [V, T_enc]

    // Encoder output readback [ctc_vocab * T_enc].
    std::vector<float> logits_host;

    // Host buffers for the three frontend gate tensors (for dumps).
    std::vector<float> mel_raw;   // [T100 * n_mels]
    std::vector<float> mel_norm;  // [T100 * n_mels]

    // ── PCEC second-pass state (offline run) ───────────────────────────
    // The PCEC is a separate graph (built in its own compute context) that
    // consumes the trunk hidden + CTC logits (read back to host), runs the
    // collapse_pool_pause glue host-side, and renders the punctuated text.
    ggml_context *         pcec_ctx        = nullptr;
    ggml_cgraph *          pcec_graph      = nullptr;
    ggml_tensor *          pcec_lattice_in = nullptr;  // [D, T'] leaf (eps-interleaved)
    ggml_tensor *          pcec_valid_in   = nullptr;  // [1, T'] leaf (position validity)
    ggml_tensor *          pcec_mask_in    = nullptr;  // [T', T'] leaf (band + valid-key bias)
    ggml_tensor *          pcec_eps_ln_in  = nullptr;  // [1] leaf (LayerNorm eps = 1e-5)
    ggml_tensor *          pcec_scale_in   = nullptr;  // [1] leaf (attn scale = dh^-0.5)
    ggml_tensor *          pcec_out        = nullptr;  // [V, T'] head logits
    // Transposed [T', D] copies for the lattice/sb dumps (created when dumping).
    ggml_tensor *          pcec_dump_sb_in = nullptr;
    ggml_tensor *          pcec_dump_sb0   = nullptr;
    ggml_tensor *          pcec_dump_sb1   = nullptr;
    std::vector<ConstFill> pcec_fills;
    // Host glue/input-stream buffers (for dumps); owned across the graph compute.
    std::vector<float>     pcec_ids_host;           // [H] token ids (float)
    std::vector<float>     pcec_acoustic_host;      // [H, enc_dim]
    std::vector<float>     pcec_pause_host;         // [H] pause buckets (float)
    std::vector<float>     pcec_emb_out;            // [H, D]
    std::vector<float>     pcec_pause_emb_out;      // [H, D]
    std::vector<float>     pcec_acoustic_proj_out;  // [H, D]
    std::vector<float>     pcec_input_out;          // [H, D] pre-interleave stream
    // Input-stream weight host copies (read once, cached across runs).
    std::vector<float>     pcec_emb_host;              // [D, in_vocab] (d * in_vocab + i)
    std::vector<float>     pcec_pause_emb_host;        // [D, pause_rows] (d * pause_rows + i)
    std::vector<float>     pcec_acoustic_proj_host;    // [enc_dim, D] (e * D + d)
    std::vector<float>     pcec_acoustic_proj_b_host;  // [D]
    std::vector<float>     pcec_eps_host;              // [D] lattice epsilon vector
    std::vector<float>     pcec_keep_vec_host;         // [D] keep vector (empty: none)
    bool                   pcec_input_w_loaded = false;
    // PCEC scalar leaf values (filled into pcec_eps_ln_in / pcec_scale_in).
    float                  pcec_eps_ln_val     = 1e-5f;
    float                  pcec_scale_val      = 0.0f;
    int64_t                t_pcec_us           = 0;  // PCEC second-pass wall time (last run)

    // ── Streaming state (transcribe_stream_* path) ─────────────────────
    // The asr4all streaming session runs the encoder on a fixed commit window
    // (commit_chunk + lookahead 25-Hz frames) with per-layer left-context
    // caches carried across windows. The committed transcript is byte-stable
    // once emitted (greedy CTC over the committed slice). See stream.cpp.
    // Per-call parameters for the depthwise-FIR custom op (GGML_OP_CUSTOM).
    // Stable storage: the custom-op userdata pointer targets one of these
    // elements for the lifetime of the streaming graph.
    struct StreamFirParams {
        int           stride;
        int           dilation;
        int           left_pre;
        int           right_pre;
        const float * bias_add = nullptr;  // host f32 [C]: added right after the FIR sum
        const float * gamma    = nullptr;  // host f32 [C]: fused BN scale (after bias_add)
        const float * beta     = nullptr;  // host f32 [C]: fused BN bias
        int           act      = 0;        // StreamAct applied last (0 = none)
    };

    struct StreamState {
        bool                  active        = false;  // stream_begin called
        int                   dump_win      = 0;      // window counter for dump names
        // Dedicated compute context + scheduler for the streaming graph (kept
        // alive across windows; the offline run() uses the session's own).
        ggml_context *        s_compute_ctx = nullptr;
        // Constant graph leaves (the transposed FIR kernels, the fused-BN
        // affine pairs, the attention scale) live in their OWN context and
        // backend buffer, allocated and uploaded once per graph build. As
        // gallocr-managed inputs they had to be re-uploaded every window,
        // because the allocator is free to hand their bytes to another tensor
        // between calls: 1.25 MB of memcpy per window on asr4all-s, which at
        // c16r4 (47 windows per 30 s) was most of the host:upload bucket.
        ggml_context *        s_const_ctx   = nullptr;
        ggml_backend_buffer_t s_const_buf   = nullptr;
        ggml_backend_sched *  s_sched       = nullptr;
        // Persistent CPU threadpool (Opt 1.3): spawned once in stream_begin so the
        // per-window graph_compute reuses hot workers instead of building a
        // disposable pool each call. NULL when the backend is not CPU.
        ggml_threadpool_t     s_threadpool  = nullptr;
        // PCM buffer (16 kHz float), the capture-side audio history.
        std::vector<float>    pcm;
        // Committed cursor: next uncommitted global frame @ 50 Hz.
        int64_t               g = 0;
        // Greedy-CTC committed pieces (token ids) + the last emitted token.
        std::vector<int>      pieces;
        int                   prev_token = -1;

        // PCEC second-pass accumulation (streaming): the committed slices' hidden
        // [enc_dim, T_total] and CTC log-softmax [ctc_vocab, T_total], accumulated
        // across windows (frame-fastest, first n25 frames of each window appended).
        // At stream end the PCEC runs once on the full accumulated hidden + CTC to
        // produce the punctuated transcript (replacing the plain committed text).
        // ── Streaming PCEC (the release's pcec_c16 / pcec_c64 rungs) ─────────
        // Host side: the ET reference driver's sequential CTC collapse with a
        // one-token carry (a token's span stays open until the next emission,
        // so its pooled mean is complete when it is emitted). Graph side: the
        // exporter's delay-line formulation (refiner/stream_graph.py) — every
        // layer consumes n slots and emits n, offset by its right span, with
        // fixed-size per-layer state carried between calls.
        struct PcecStream {
            bool                            enabled  = false;
            int                             K        = 0;  // tokens per rung call
            int                             la_tok   = 0;  // lookahead in tokens (= lookahead_slots / 2)
            int                             la_slots = 0;
            // open-token carry (ET _Pcec.pool)
            int                             open_id  = -1;
            std::vector<double>             open_sum;            // [enc_dim]
            int                             open_cnt    = 0;
            int                             open_blanks = 0;     // leading blank run before the open token
            float                           open_keep   = 0.0f;  // max keep strength over its frames
            int                             blanks      = 0;     // current blank run
            int                             prev_frame  = -1;
            // pending tokens (not yet fed)
            std::vector<int>                ids;
            std::vector<int>                pause;
            std::vector<float>              acoustic;  // [n_pending, enc_dim]
            std::vector<float>              keep;      // [n_pending] keep strength per token
            // emitted lattice slot ids and bookkeeping
            std::vector<int>                slots;
            int                             consumed     = 0;  // tokens fed so far
            int                             trace_stream = 0;  // ASR4ALL_PCEC_TRACE file prefix
            // Keep merge. keep_vec on a few tokens perturbs the refiner across
            // its whole attention window, so a second, keep-off stream
            // decodes the same lattice and the two are merged per slot: the
            // keep stream on kept words (their token slots and the eps slots
            // inside or bordering them), the keep-off stream elsewhere. It is
            // forked lazily at the first rung call that carries a kept token
            // (before that the two streams are identical).
            bool                            merge        = false;  // enabled for this stream
            bool                            forked       = false;
            std::vector<std::vector<float>> state_off;             // keep-off stream state
            std::vector<int>                slots_off;             // keep-off stream slots
            std::vector<float>              keep_all;              // keep of every consumed token, in order
            // The off stream is dropped again once its carried state is bit
            // identical to the keep stream's: every cache window has moved past
            // the kept tokens, so from there on the two decode identically.
            bool                            unfork    = true;  // ASR4ALL_PCEC_UNFORK=0 keeps it forked (A/B)
            int                             n_forks   = 0;
            int                             n_unforks = 0;
            int                             n_dual    = 0;  // rung calls (incl. flush) that ran both streams
            int                             seen      = 0;  // lattice slots pushed so far
            // per-layer state mirrors (host), in graph order; see pcec_stream.cpp
            std::vector<std::vector<float>> state;
            std::vector<ggml_tensor *>      state_in;          // leaves (INPUT|OUTPUT)
            std::vector<ggml_tensor *>      state_out;         // new-state outputs (chunk graph)
            std::vector<ggml_tensor *>      live_in;           // [1, n] per distinct pre
            std::vector<ggml_tensor *>      kmask_in;          // [W+R+n, n] per superblock
            ggml_tensor *                   lat_in = nullptr;  // [D, n]
            // Depthwise FIR kernels transposed to [C, K] C-fastest for the trunk's
            // custom FIR op (replaces im2col + mul_mat, which was ~30% of the
            // rung's compute), one per GLU-conv block in graph order, plus the
            // per-op parameter blocks the custom op reads through userdata.
            std::vector<std::vector<float>> fir_kt_host;
            std::vector<StreamFirParams>    fir_params;
            ggml_tensor *                   ids_out     = nullptr;  // [n] argmax (as f32)
            ggml_tensor *                   logits_out  = nullptr;  // [V, n]
            ggml_tensor *                   argmax_out  = nullptr;  // [n] I32: argmax over V, in-graph (the
            // 4 MB logits readback + host loop was ~14% of a pass)
            ggml_context *                  ctx         = nullptr;
            ggml_cgraph *                   graph       = nullptr;
            // Its OWN scheduler. Sharing the trunk's meant the allocator alternated
            // between the trunk graph's buffers and this graph's much smaller ones
            // every window and re-reserved (page-faulting) them each time —
            // ~23 ms/window at c16r4, ~320 ms/window at c512r8.
            ggml_backend_sched_t            sched       = nullptr;
            int                             graph_n     = 0;  // slots the built graph consumes
            bool                            graph_flush = false;
            int64_t                         t_us        = 0;  // wall time spent in rung calls
            int                             n_calls     = 0;
            int                             n_builds    = 0;
        } pcs;

        std::vector<float>                                 pcec_hidden_acc;
        std::vector<float>                                 pcec_ctc_acc;
        int                                                pnc_mode = 0;  // transcribe_pnc_mode, set in stream_begin
        // Per-layer left-context caches (host buffers, updated per window).
        std::vector<float>                                 stem_c;  // [d, stem_left] @ 50 Hz
        std::vector<std::vector<float>>                    fir_c;   // [n_conv] each [proj, span_i] @ 25 Hz
        std::vector<std::vector<float>>                    se_c;    // [n_conv] each [d, se_window-1] @ 25 Hz
        std::vector<std::vector<float>>                    ldsa_c;  // [n_sb] each [d, ldsa_left] @ 25 Hz
        // MHSA K/V caches, kept in the layout the attention GEMMs consume so no
        // per-window relayout is needed. Each is the FULL key axis of one window
        // (left cache + this window's frames + alignment pad), mirrored on the
        // host: the cache slice lives in key columns [0, left), the graph writes
        // this window's projections into [left, left+T) in place, and after the
        // window the host slides columns [commit, commit+left) back to 0. Pad
        // columns stay zero and are masked. See s_mhsa for why this replaced a
        // concat + pad + two splits + four permute-copies per superblock.
        //   k_full_h[q]: [dh, Tk_pad, h]  (dh fastest)   idx = d + dh*(t + Tk_pad*hh)
        //   v_full_h[q]: [Tk_pad, dh, h]  (t  fastest)   idx = t + Tk_pad*(d + dh*hh)
        std::vector<std::vector<float>>                    k_full_h;          // [n_sb]
        std::vector<std::vector<float>>                    v_full_h;          // [n_sb]
        int                                                s_Tk_pad     = 0;  // left_ctx + T25, rounded up to 4
        // ASR4ALL_OP_PROFILE=1: per-op wall-time attribution for the streaming
        // graph (ggml_backend_sched eval callback) plus the host phases around
        // it. Reported once from the session destructor. Diagnostic only.
        bool                                               prof_on      = false;
        int64_t                                            prof_last_us = 0;
        int64_t                                            prof_windows = 0;
        std::map<std::string, std::pair<int64_t, int64_t>> prof;                      // bucket -> (us, count)
        float                                              mhsa_valid     = 0.0f;     // real frames in the MHSA cache
        float                                              se_valid       = 0.0f;     // real frames in the SE cache
        float                                              s_attn_scale   = 0.0f;     // 1/sqrt(head_dim), a graph leaf
        ggml_tensor *                                      s_attn_scale_t = nullptr;  // the leaf (retained in the sink)
        // Geometry, resolved in stream_begin from the transcribe_asr4all_stream_ext
        // request (family default: commit 16, lookahead 41, 25-Hz frames).
        StreamGeom                                         geom;
        // Streaming graph leaf tensors + outputs (rebuilt per window).
        ggml_cgraph *                                      sgraph       = nullptr;
        ggml_tensor *                                      s_mel_in     = nullptr;  // [feat_dim, S50]
        ggml_tensor *                                      s_dump_x50   = nullptr;  // [D, S50] input_proj out
        ggml_tensor *                                      s_out_logits = nullptr;  // [V, commit_chunk] @ 25 Hz
        ggml_tensor *                                      s_attn_bias  = nullptr;  // [mhsa_left+T25, T25]

        // Banded attention: queries are processed in blocks of s_attn_B; block b
        // covers queries [i0, i0+B) and keys [i0, i0+Kb) of k_full/v_full, with
        // its own [Kb, B] additive mask leaf. s_attn_bias (the dense [Tk, T]
        // mask) is only built when ASR4ALL_ATTN_DENSE forces the old path.
        struct AttnBlock {
            int i0 = 0, B = 0, Kb = 0;
        };

        std::vector<AttnBlock>          s_attn_blocks;
        std::vector<ggml_tensor *>      s_attn_bias_blocks;
        int                             s_attn_B     = 64;
        bool                            s_attn_dense = false;
        // Cache leaf inputs (uploaded per window).
        ggml_tensor *                   s_stem_c_in  = nullptr;  // [d, stem_left]
        std::vector<ggml_tensor *>      s_fir_c_in;              // [n_conv] each [proj, span_i]
        // Depthwise-FIR kernels, host-transposed to C-fastest F32 ([C, K] with tap k a
        // contiguous [C] block) and uploaded as per-window leaf inputs. Populated in
        // execution order by s_dw_fir (stem first, then conv blocks); set each window.
        std::vector<std::vector<float>> fir_kt_host;     // [n_fir] each C*K floats
        std::vector<ggml_tensor *>      s_fir_kt_in;     // [n_fir] each [C, K]
        std::array<StreamFirParams, 64> s_fir_params;    // [n_fir] FIR custom-op params
        int                             s_fir_n = 0;
        std::vector<float>              stem_dw_b_host;  // dequantized stem bias (FIR fold)
        std::vector<ggml_tensor *>      s_se_c_in;       // [n_conv] each [d, se_window-1]
        std::vector<ggml_tensor *>      s_ldsa_c_in;     // [n_sb] each [d, ldsa_left]
        std::vector<ggml_tensor *>      s_k_full;        // [n_sb] each [dh, Tk_pad, h] (leaf)
        std::vector<ggml_tensor *>      s_v_full;        // [n_sb] each [Tk_pad, dh, h] (leaf)
        // The in-place K/V writes. ggml has no edge from "cpy into a view of a
        // leaf" to "mul_mat reading that leaf", so these are expanded into the
        // graph FIRST, ahead of the sink, and execution order does the rest —
        // the same discipline as llama.cpp's KV cache.
        std::vector<ggml_tensor *>      s_kv_cpy;
        ggml_tensor *                   s_se_valid_in = nullptr;  // [1]
        std::vector<ConstFill>          sfills;                   // streaming leaf fills (scale_t)
        // New-cache outputs (read back after compute, stored for next window).
        ggml_tensor *                   s_new_stem_c = nullptr;
        std::vector<ggml_tensor *>      s_new_fir_c;
        std::vector<ggml_tensor *>      s_new_se_c;
        std::vector<ggml_tensor *>      s_new_ldsa_c;
        // Dump taps (first window).
        ggml_tensor *                   s_dump_stem          = nullptr;
        ggml_tensor *                   s_dump_sb[8]         = { nullptr };
        ggml_tensor *                   s_dump_hidden        = nullptr;
        ggml_tensor *                   s_dump_logits        = nullptr;
        // Intermediate superblock-stage dumps (for bisection).
        ggml_tensor *                   s_dump_convout[8]    = { nullptr };  // after conv run, before LDSA
        ggml_tensor *                   s_dump_ldsa[8]       = { nullptr };  // the LDSA delta (lo.out)
        ggml_tensor *                   s_dump_mhsa[8]       = { nullptr };  // the MHSA delta (mo.out)
        ggml_tensor *                   s_dump_mhsa_xn[8]    = { nullptr };  // the MHSA xn (after BN)
        ggml_tensor *                   s_dump_mhsa_q[8]     = { nullptr };  // [dh, T, h] after to_q+headsplit
        ggml_tensor *                   s_dump_mhsa_k[8]     = { nullptr };  // [dh, Tk, h] after to_kv+headsplit
        ggml_tensor *                   s_dump_mhsa_v[8]     = { nullptr };  // [dh, Tk, h] after to_kv+headsplit
        ggml_tensor *                   s_dump_mhsa_kq[8]    = { nullptr };  // [Tk, T, h] scores (scale+mask)
        ggml_tensor *                   s_dump_mhsa_kqpre[8] = { nullptr };  // [Tk, T, h] scores (before mask)
        ggml_tensor *                   s_dump_mhsa_kqraw[8] = { nullptr };  // [Tk, T, h] scores (before scale)
        ggml_tensor *                   s_dump_mhsa_attn[8]  = { nullptr };  // [Tk, T, h] after softmax
        ggml_tensor *                   s_dump_mhsa_o[8]     = { nullptr };  // [D, T] after weighted sum
        std::vector<ggml_tensor *>      s_dump_cb;  // per-ConvBlock outputs (full), execution order
    } st;

    // Personal dictionary (word spotting). The spotter sits between the
    // trunk's committed log-probs and both the CTC collapse and the PCEC
    // pooling; see wordspotter.h.
    struct WordSpotterState {
        std::string           custom_words;
        WordSpotter           spotter;
        WordSpotter::Released rel;  // scratch for feed / flush
    } wst;
};

struct Asr4allModel final : public transcribe_model {
    ~Asr4allModel() override;

    Asr4allHParams hparams;
    Asr4allWeights weights;
    Tokenizer      tok;

    ggml_context *          ctx_meta        = nullptr;
    ggml_backend_t          primary_backend = nullptr;
    ggml_backend_buffer_t   backend_buffer  = nullptr;
    transcribe::BackendPlan plan;
};

// Detach the session's persistent CPU threadpool from the shared primary
// backend, then free it. The backend holds a raw pool pointer and
// ggml_backend_cpu_set_threadpool() pauses the previously attached pool, so
// freeing without detaching leaves a dangling pointer that the next session's
// set_threadpool() would pause — a use-after-free on the freed pool's mutex.
// (Defined in stream.cpp, which includes ggml-cpu.h.)
void stream_threadpool_detach_free(const Asr4allModel & m, ggml_threadpool_t & pool);

// stream.cpp — the depthwise FIR custom op, exposed for the PCEC rung graph.
// kt: kernel [K, 1, C] (or [K, C]) dequantized and transposed to [C, K]
// C-fastest, as the op wants it.
bool          asr4all_fir_kernel_ct(const ggml_tensor * kernel, int C, std::vector<float> & kt);
// y[C, out_T] = FIR of x[C, T] (channel-major, nb[0] == 4) with kernT [C, K]
// C-fastest under *p (stride/dilation/left_pre/right_pre[/bias/BN/act]). `p`
// must outlive the graph.
ggml_tensor * asr4all_fir_dw_op(ggml_context *                          ctx,
                                ggml_tensor *                           x,
                                ggml_tensor *                           kernT,
                                int                                     out_T,
                                const Asr4allSession::StreamFirParams * p);

// linear_i8.cpp
// Repack every quantized 2-D linear in the model into weights.i8. Must run
// after stream_tensor_data.
transcribe_status asr4all_pack_i8_linears(Asr4allModel & m);
// The packed form of `w`, or nullptr when it should go through ggml_mul_mat.
const LinearI8 *  asr4all_i8_for(const Asr4allWeights & w, const ggml_tensor * t);
// y[M, T] = act(W^T x + b) as one custom op over the packed weight. x must be
// F32 [K, T] (made contiguous here if it is not); b may be null. `act` is
// applied in the op's epilogue, while the output rows are still in cache.
ggml_tensor *     asr4all_lin_i8(ggml_context *   ctx,
                                 const LinearI8 * p,
                                 ggml_tensor *    b,
                                 ggml_tensor *    x,
                                 int              act = ACT_NONE);
// For the op profiler: is this custom op the int8 linear?
bool              asr4all_is_lin_i8_op(const ggml_tensor * t);

// weights.cpp
transcribe_status read_asr4all_hparams(const gguf_context * gguf, Asr4allHParams & hp);
transcribe_status build_asr4all_weights(ggml_context * ctx_meta, const Asr4allHParams & hp, Asr4allWeights & weights);
// Read the small host buffers (frontend window/filterbank) and compute the
// fused BatchNorm scale/bias. Must run after stream_tensor_data (data is live
// in the primary backend buffer).
transcribe_status finalize_asr4all_host_data(Asr4allModel & m);

// stream.cpp — fused LDSA window sum (shared with pcec_stream.cpp). vp
// [dh, h, left+T] and a3 [w, h, T] contiguous F32 -> [dh, h, T].
ggml_tensor * asr4all_ldsa_window_sum(ggml_context * ctx, ggml_tensor * vp, ggml_tensor * a3, int dh, int h, int T);

// pcec_stream.cpp — the release's streaming PCEC rungs.
// Configure for the session geometry (picks the rung from the GGUF tier map;
// returns false when the GGUF carries no rung map and the whole-utterance
// refiner pass must be used instead).
bool asr4all_pcec_stream_begin(Asr4allSession & s, const Asr4allModel & m, int commit_frames, int right_ctx_frames);
// One committed chunk of trunk frames: CTC argmax ids [n] and hidden
// [n, enc_dim] (frame-slow). Pools tokens and runs every whole rung that is
// ready.
transcribe_status asr4all_pcec_stream_feed(Asr4allSession &           s,
                                           const Asr4allModel &       m,
                                           const std::vector<int> &   frame_ids,
                                           const std::vector<float> & frame_keep,
                                           const std::vector<float> & hidden,
                                           ggml_backend_sched_t       sched);
// Run every whole rung that is ready. Call AFTER the trunk window's own
// read-backs: it re-allocates the shared scheduler, which clobbers the
// trunk graph's buffers.
transcribe_status asr4all_pcec_stream_drain(Asr4allSession & s, const Asr4allModel & m, ggml_backend_sched_t sched);
// End of stream: close the carry, flush the delay line, render.
transcribe_status asr4all_pcec_stream_finalize(Asr4allSession &     s,
                                               const Asr4allModel & m,
                                               ggml_backend_sched_t sched,
                                               std::string &        out_text);
void              asr4all_pcec_stream_reset(Asr4allSession & s);
// Render lattice slot ids (ET render_slots / pcec_render word logic).
std::string       asr4all_pcec_render_slots(const PcecHParams & pc, const std::vector<int> & slots);
// Keep merge: the keep stream's slots on kept words (token slots of kept
// tokens and the eps slots inside or at the edges of a kept word), the
// keep-off stream's everywhere else. `keep` is per token, in lattice order.
std::vector<int>  asr4all_pcec_merge_slots(const std::vector<int> &   keep_run,
                                           const std::vector<int> &   off_run,
                                           const std::vector<float> & keep);

// frontend.cpp
// Compute the three host gate tensors from raw PCM. Returns the stacked
// feature frame count (T50 = T100/2). Fills mel_raw [T100*n_mels],
// mel_norm [T100*n_mels], feat_out [T50*feat_dim].
//
// `n_threads` is the caller's thread BUDGET, not a suggestion: the frontend
// used to size its own pool from hardware_concurrency() and so ran on up to 8
// cores inside a session the caller had pinned to one. That silently inflated
// every single-threaded measurement of this family, which is the measurement
// that matters on mobile. <= 1 runs the frame loop inline.
int asr4all_mel_compute(const Asr4allHParams & hp,
                        const Asr4allWeights & weights,
                        const float *          pcm,
                        int64_t                n_samples,
                        int                    n_threads,
                        std::vector<float> &   mel_raw,
                        std::vector<float> &   mel_norm,
                        std::vector<float> &   feat_out);

// encoder.cpp
// Build the full encoder graph (frontend is host-computed) from a
// [T50, feat_dim] mel input. Creates the leaf tensors (mel_in,
// attn_mask_bias, fused-BN scale/bias, scalars) and the compute graph.
// Populates s.mel_in, s.attn_mask_bias, s.out_logits, s.out_aux, s.fills,
// s.T_enc. The caller fills the leaf tensors (see ConstFill) before
// ggml_graph_compute.
void build_asr4all_graph(ggml_context * ctx, const Asr4allModel & model, Asr4allSession & s, int T50);

// pcec.cpp
// Run the PCEC second pass. The host-buffer variant (asr4all_run_pcec_host)
// takes the trunk hidden [enc_dim, T] and CTC log-softmax [ctc_vocab, T] as
// host vectors (row-major, frame-fastest), runs the collapse_pool_pause glue
// host-side, builds + computes the refiner graph (2 superblocks over the
// eps-interleaved token lattice), and renders the punctuated text (control-
// token state machine + case). It owns its compute context (s.pcec_ctx, rebuilt
// per call) and reuses `sched` (reset + alloc + compute) for the refiner graph.
// Shared by the offline run and the streaming path (which accumulates the
// committed slices' hidden + CTC across windows). Populates out_text (rendered)
// and out_tokens (collapsed refiner-output ids).
transcribe_status asr4all_run_pcec_host(const Asr4allModel &       model,
                                        Asr4allSession &           s,
                                        const std::vector<float> & hidden_host,
                                        const std::vector<float> & ctc_host,
                                        int                        T_enc,
                                        ggml_backend_sched_t       sched,
                                        std::string &              out_text,
                                        std::vector<int> &         out_tokens);

// Tensor variant (offline): read the trunk hidden + CTC log-softmax graph
// tensors (`hidden_t` [enc_dim, T_enc] d-fast, `ctc_t` [ctc_vocab, T_enc] v-fast)
// to host, then run the host-buffer variant.
transcribe_status asr4all_run_pcec(const Asr4allModel & model,
                                   Asr4allSession &     s,
                                   ggml_tensor *        hidden_t,
                                   ggml_tensor *        ctc_t,
                                   int                  T_enc,
                                   ggml_backend_sched_t sched,
                                   std::string &        out_text,
                                   std::vector<int> &   out_tokens);

// capabilities.cpp
void apply_family_invariants(transcribe_model & m);

// stream.cpp
// Streaming session: fixed commit window (commit_chunk + lookahead 25-Hz
// frames) with per-layer left-context caches carried across windows.
// stream_feed accumulates 16 kHz PCM and runs one encoder window whenever a
// full S50-frame analysis window is available; the committed slice is greedy
// CTC-decoded and appended to the stable committed text. stream_finalize
// zero-pads and flushes the tail. Returns TRANSCRIBE_OK / an error.
// The default geometry (commit_chunk=16, lookahead=41) matches the Python
// model.session() release deploy point; a transcribe_asr4all_stream_ext
// request on transcribe_stream_params::family overrides it.
// commit_frames / lookahead_frames are 25-Hz frame counts, 0 = family
// default (16 / 41); both are validated (range + window width).
transcribe_status asr4all_stream_validate(const Asr4allModel & m,
                                          int                  commit_frames,
                                          int                  lookahead_frames,
                                          int                  right_ctx_frames);
// pnc_mode: the transcribe_pnc_mode from the stream's run params (stored so the
// finalize step knows whether to run the PCEC second pass on the accumulated
// hidden + CTC). DEFAULT/ON -> punctuated; OFF -> plain committed text.
transcribe_status asr4all_stream_begin(Asr4allSession &     s,
                                       const Asr4allModel & m,
                                       int                  pnc_mode,
                                       int                  commit_frames,
                                       int                  lookahead_frames,
                                       int                  right_ctx_frames,
                                       const char *         custom_words);
transcribe_status asr4all_stream_feed(Asr4allSession &           s,
                                      const Asr4allModel &       m,
                                      const float *              pcm,
                                      int                        n_samples,
                                      transcribe_stream_update * update);
transcribe_status asr4all_stream_finalize(Asr4allSession &           s,
                                          const Asr4allModel &       m,
                                          transcribe_stream_update * update);
void              asr4all_stream_reset(Asr4allSession & s);

transcribe_status wst_rebuild_trie(Asr4allSession & s, const Asr4allModel & m);

}  // namespace transcribe::asr4all
