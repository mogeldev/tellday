// arch/asr4all/weights.cpp - read_asr4all_hparams + build_asr4all_weights +
// finalize_asr4all_host_data.
//
// Pattern follows arch/gigaam/weights.cpp: read every required KV from the
// GGUF, then validate the tensor catalog by name + shape using
// transcribe::weights::find_tensor.
//
// Layout conventions:
//   - Linear weights are stored in ggml convention [C_in, C_out] (the
//     converter transposed the torch [C_out, C_in]).
//   - Depthwise FIR / stem kernels are 3D [K, 1, C] (matches the GGUF).
//   - BatchNorm (conv stack + stem) is fusable in eval (running stats); the
//     four raw tensors are read here and folded to (scale, bias) in
//     finalize_asr4all_host_data.
//   - The attention-stack norms (ldsa/attn/attn_ffn) are ChannelLayerNorm at
//     runtime; only their (weight, bias) affine is used. The checkpoint also
//     carries leftover running_mean/running_var from the BN init, which are
//     ignored (the reference loads them into nn.LayerNorm, which has no
//     running state).
//   - The SE pool tensors (se.pool.{mean,ema,up}.weight) are NOT used on the
//     offline causal path (_causal_pool uses a cumsum), so they are not read.

#include "asr4all.h"
#include "ggml.h"
#include "gguf.h"
#include "transcribe-log.h"
#include "transcribe-meta.h"
#include "transcribe-weights-util.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace transcribe::asr4all {

namespace {

constexpr const char * kFamilyTag = "asr4all";

// Required int32-array KV reader (KvResult → status).
transcribe_status read_req_i32_array(const gguf_context * gguf, const char * key, std::vector<int32_t> & out) {
    out.clear();
    const auto r = transcribe::read_int32_array_kv(gguf, key, out);
    if (r != transcribe::KvResult::Ok) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: failed to read %s", kFamilyTag, key);
        return TRANSCRIBE_ERR_GGUF;
    }
    return TRANSCRIBE_OK;
}

// Optional int32-array KV reader: a MISSING key leaves `out` empty and
// succeeds, a malformed one fails. Used for the KVs that only the s/m release
// converter emits (the tier menu, the PCEC rung map) so an older GGUF still
// loads on its single operating point.
transcribe_status read_opt_i32_array(const gguf_context * gguf, const char * key, std::vector<int32_t> & out) {
    out.clear();
    const auto r = transcribe::read_int32_array_kv(gguf, key, out);
    if (r == transcribe::KvResult::Absent) {
        return TRANSCRIBE_OK;
    }
    if (r != transcribe::KvResult::Ok) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: failed to read %s", kFamilyTag, key);
        return TRANSCRIBE_ERR_GGUF;
    }
    return TRANSCRIBE_OK;
}

// Concatenate a fully-formed prefix ("enc.sb.q.conv.ci") with a suffix.
// Uses a small ring of thread-local buffers so that a modest depth of nested
// calls (e.g. GET_BN's cat(cat(prefix, ".bn"), ".weight")) stays valid: each
// call writes to the next slot and returns it, and the previous slot (the
// inner result) is not clobbered until 8 further calls. Every returned
// pointer must be consumed (passed to find_tensor) before the next cat().
const char * cat(const char * prefix, const char * suffix) {
    static thread_local char bufs[8][192];
    static thread_local int  idx = 0;
    idx                          = (idx + 1) & 7;
    std::snprintf(bufs[idx], sizeof(bufs[idx]), "%s%s", prefix, suffix);
    return bufs[idx];
}

// ── The streaming tier menu (stt.asr4all.tier.*) ───────────────────────────
// Three parallel arrays plus a default index. All optional as a group: a GGUF
// from a pre-tier converter (asr4all-l) carries none of them and keeps the
// single (commit_chunk, right_ctx, stream_lookahead) operating point.
//
// The per-tier lookahead is CROSS-CHECKED against the receptive field rather
// than trusted: right_ctx * n_superblocks + conv_right_span is the exactness
// minimum, and a GGUF claiming less would make streaming silently inexact —
// the failure mode is degraded transcripts, not an error, so it is checked
// here where it can still be refused.
transcribe_status read_asr4all_tiers(const gguf_context * gguf, Asr4allHParams & hp) {
    std::vector<int32_t> commit;
    std::vector<int32_t> right;
    std::vector<int32_t> lookahead;
    if (auto st = read_opt_i32_array(gguf, "stt.asr4all.tier.commit", commit); st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_opt_i32_array(gguf, "stt.asr4all.tier.right", right); st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_opt_i32_array(gguf, "stt.asr4all.tier.lookahead", lookahead); st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_optional_int32_kv(gguf, "stt.asr4all.conv_right_span", kFamilyTag, 0, hp.conv_right_span);
        st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_optional_int32_kv(gguf, "stt.asr4all.samples_per_frame", kFamilyTag, 640, hp.samples_per_frame);
        st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_optional_int32_kv(gguf, "stt.asr4all.filter_cache_numel", kFamilyTag, 0, hp.filter_cache_numel);
        st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_optional_int32_kv(gguf, "stt.asr4all.attn_cache_numel", kFamilyTag, 0, hp.attn_cache_numel);
        st != TRANSCRIBE_OK) {
        return st;
    }

    if (commit.empty() && right.empty() && lookahead.empty()) {
        hp.default_tier = -1;  // pre-tier lineage
        return TRANSCRIBE_OK;
    }
    if (commit.size() != right.size() || commit.size() != lookahead.size()) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                "asr4all: tier arrays disagree in length (commit %zu, right %zu, lookahead %zu)", commit.size(),
                right.size(), lookahead.size());
        return TRANSCRIBE_ERR_GGUF;
    }
    int32_t dflt = -1;
    if (auto st = read_optional_int32_kv(gguf, "stt.asr4all.default_tier", kFamilyTag, -1, dflt); st != TRANSCRIBE_OK) {
        return st;
    }
    if (dflt < 0 || static_cast<size_t>(dflt) >= commit.size()) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: stt.asr4all.default_tier %d out of range for %zu tiers", dflt,
                commit.size());
        return TRANSCRIBE_ERR_GGUF;
    }

    hp.tiers.resize(commit.size());
    for (size_t i = 0; i < commit.size(); ++i) {
        auto & t    = hp.tiers[i];
        t.commit    = commit[i];
        t.right     = right[i];
        t.lookahead = lookahead[i];
        if (t.commit <= 0 || t.right < 0 || t.lookahead < 0) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: tier %zu has nonsense geometry (c=%d r=%d la=%d)", i,
                    t.commit, t.right, t.lookahead);
            return TRANSCRIBE_ERR_GGUF;
        }
        const int minimum = hp.lookahead_for(t.right);
        if (t.lookahead != minimum) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                    "asr4all: tier %zu (c%dr%d) lookahead %d != receptive-field minimum %d "
                    "(right %d x %d superblocks + conv right span %d)",
                    i, t.commit, t.right, t.lookahead, minimum, t.right, hp.n_superblocks, hp.conv_right_span);
            return TRANSCRIBE_ERR_GGUF;
        }
    }
    hp.default_tier = dflt;
    return TRANSCRIBE_OK;
}

// ── PCEC lattice ids + streaming rungs (stt.asr4all.pcec.{gap_in,up,...}) ──
// Optional as a group, for the same reason as the tier menu. When the rung map
// is present it must cover every trunk tier: a tier with no rung would leave
// the refiner with no chunk size to run at.
transcribe_status read_pcec_stream_kvs(const gguf_context * gguf, Asr4allHParams & hp) {
    auto & pc = hp.pcec;
    if (auto st = read_optional_int32_kv(gguf, "stt.asr4all.pcec.gap_in", kFamilyTag, -1, pc.gap_in);
        st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_optional_int32_kv(gguf, "stt.asr4all.pcec.up", kFamilyTag, 0, pc.up); st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_optional_bool_kv(gguf, "stt.asr4all.pcec.cover_gaps", kFamilyTag, false, pc.cover_gaps);
        st != TRANSCRIBE_OK) {
        return st;
    }
    if (pc.up >= 2) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: pcec up=%d (CTC-Copy lattice) is not implemented", pc.up);
        return TRANSCRIBE_ERR_GGUF;
    }
    if (pc.gap_in >= 0 && pc.gap_in >= pc.in_vocab) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: pcec gap_in %d out of range for in_vocab %d", pc.gap_in,
                pc.in_vocab);
        return TRANSCRIBE_ERR_GGUF;
    }

    std::vector<int32_t> rungs;
    std::vector<int32_t> tier_rung;
    if (auto st = read_opt_i32_array(gguf, "stt.asr4all.pcec.rung_commit", rungs); st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_opt_i32_array(gguf, "stt.asr4all.pcec.tier_rung", tier_rung); st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_optional_int32_kv(gguf, "stt.asr4all.pcec.lookahead_slots", kFamilyTag, 0, pc.lookahead_slots);
        st != TRANSCRIBE_OK) {
        return st;
    }
    // Absent -> derive, so the streaming rungs have a span to work with even
    // on a GGUF that predates the KV.
    const int derived = pc.derived_lookahead_slots();
    if (pc.lookahead_slots == 0) {
        pc.lookahead_slots = derived;
    } else if (pc.lookahead_slots != derived) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                "asr4all: pcec lookahead_slots %d != derived %d ((ldsa_right %d + mhsa_right %d) x %d superblocks)",
                pc.lookahead_slots, derived, pc.ldsa_right(), pc.mhsa_right(), pc.n_superblocks);
        return TRANSCRIBE_ERR_GGUF;
    }

    if (rungs.empty() && tier_rung.empty()) {
        return TRANSCRIBE_OK;  // offline-only PCEC
    }
    if (rungs.empty()) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: pcec.tier_rung present without pcec.rung_commit");
        return TRANSCRIBE_ERR_GGUF;
    }
    if (tier_rung.size() != hp.tiers.size()) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: pcec.tier_rung has %zu entries for %zu trunk tiers",
                tier_rung.size(), hp.tiers.size());
        return TRANSCRIBE_ERR_GGUF;
    }
    for (size_t i = 0; i < tier_rung.size(); ++i) {
        if (tier_rung[i] < 0 || static_cast<size_t>(tier_rung[i]) >= rungs.size()) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: pcec.tier_rung[%zu] = %d out of range for %zu rungs", i,
                    tier_rung[i], rungs.size());
            return TRANSCRIBE_ERR_GGUF;
        }
    }
    for (int32_t r : rungs) {
        if (r <= 0) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: pcec rung commit %d must be > 0", r);
            return TRANSCRIBE_ERR_GGUF;
        }
    }
    pc.rung_commit.assign(rungs.begin(), rungs.end());
    pc.tier_rung.assign(tier_rung.begin(), tier_rung.end());
    return TRANSCRIBE_OK;
}

}  // namespace

// ---------------------------------------------------------------------------
// HParams
// ---------------------------------------------------------------------------
transcribe_status read_asr4all_hparams(const gguf_context * gguf, Asr4allHParams & hp) {
    if (gguf == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }

#define ASR4ALL_REQ_U32(key, field)                                                                   \
    do {                                                                                              \
        if (auto st = read_required_u32_kv(gguf, (key), kFamilyTag, hp.field); st != TRANSCRIBE_OK) { \
            return st;                                                                                \
        }                                                                                             \
    } while (0)

    ASR4ALL_REQ_U32("stt.asr4all.d_model", d_model);
    ASR4ALL_REQ_U32("stt.asr4all.proj_dim", proj_dim);
    ASR4ALL_REQ_U32("stt.asr4all.ffn_mult", ffn_mult);
    ASR4ALL_REQ_U32("stt.asr4all.n_heads", n_heads);
    ASR4ALL_REQ_U32("stt.asr4all.n_superblocks", n_superblocks);
    ASR4ALL_REQ_U32("stt.asr4all.conv_per_super", conv_per_super);
    ASR4ALL_REQ_U32("stt.asr4all.ldsa_left", ldsa_left);
    ASR4ALL_REQ_U32("stt.asr4all.ldsa_right", ldsa_right);
    ASR4ALL_REQ_U32("stt.asr4all.blank_id", blank_id);
    ASR4ALL_REQ_U32("stt.asr4all.vocab_size", bpe_vocab);
    ASR4ALL_REQ_U32("stt.asr4all.feat_dim", feat_dim);
    ASR4ALL_REQ_U32("stt.asr4all.frame_stack", frame_stack);
    ASR4ALL_REQ_U32("stt.asr4all.rate_reduce", rate_reduce);
    ASR4ALL_REQ_U32("stt.asr4all.stem_kernel", stem_kernel);
    ASR4ALL_REQ_U32("stt.asr4all.se_chunk", se_chunk);
    ASR4ALL_REQ_U32("stt.asr4all.se_reduction", se_reduction);
    ASR4ALL_REQ_U32("stt.asr4all.self_cond_layer", self_cond_layer);
    ASR4ALL_REQ_U32("stt.asr4all.left_ctx", left_ctx);
    ASR4ALL_REQ_U32("stt.asr4all.right_ctx", right_ctx);
    ASR4ALL_REQ_U32("stt.asr4all.commit_chunk", commit_chunk);
#undef ASR4ALL_REQ_U32

    if (auto st = read_required_string_kv(gguf, "stt.asr4all.se_mode", kFamilyTag, hp.se_mode); st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_required_string_kv(gguf, "stt.asr4all.mask_type", kFamilyTag, hp.mask_type);
        st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_optional_bool_kv(gguf, "stt.asr4all.use_flex_attn", kFamilyTag, false, hp.use_flex_attn);
        st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_optional_bool_kv(gguf, "stt.asr4all.gic", kFamilyTag, false, hp.gic); st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_optional_bool_kv(gguf, "stt.asr4all.bn_folded", kFamilyTag, false, hp.bn_folded);
        st != TRANSCRIBE_OK) {
        return st;
    }
    // Optional: 0 (absent) keeps the C++ family default (kDefaultLookahead).
    if (auto st = read_optional_int32_kv(gguf, "stt.asr4all.stream_lookahead", kFamilyTag, 0, hp.stream_lookahead);
        st != TRANSCRIBE_OK) {
        return st;
    }
    if (hp.stream_lookahead < 0) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: stt.asr4all.stream_lookahead %d must be >= 0",
                hp.stream_lookahead);
        return TRANSCRIBE_ERR_GGUF;
    }

    // Derived dims.
    hp.n_mels    = hp.feat_dim / hp.frame_stack;
    hp.ctc_vocab = hp.bpe_vocab + 1;  // BPE pieces + blank

    // Per-run-position FIR geometry.
    if (auto st = read_req_i32_array(gguf, "stt.asr4all.fir_dilation", hp.fir_dilation); st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_req_i32_array(gguf, "stt.asr4all.ffn_at", hp.ffn_at); st != TRANSCRIBE_OK) {
        return st;
    }
    hp.sb_fir_left.resize(hp.n_superblocks);
    hp.sb_fir_right.resize(hp.n_superblocks);
    for (int q = 0; q < hp.n_superblocks; ++q) {
        char key[64];
        std::snprintf(key, sizeof(key), "stt.asr4all.sb.%d.fir_left", q);
        if (auto st = read_req_i32_array(gguf, key, hp.sb_fir_left[q]); st != TRANSCRIBE_OK) {
            return st;
        }
        std::snprintf(key, sizeof(key), "stt.asr4all.sb.%d.fir_right", q);
        if (auto st = read_req_i32_array(gguf, key, hp.sb_fir_right[q]); st != TRANSCRIBE_OK) {
            return st;
        }
    }

    // Invariants.
    if (hp.n_heads <= 0 || hp.d_model % hp.n_heads != 0) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: d_model %% n_heads != 0 (d_model=%d, n_heads=%d)", hp.d_model,
                hp.n_heads);
        return TRANSCRIBE_ERR_GGUF;
    }
    if (hp.se_reduction <= 0 || hp.d_model % hp.se_reduction != 0) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: d_model %% se_reduction != 0 (d_model=%d, se_reduction=%d)",
                hp.d_model, hp.se_reduction);
        return TRANSCRIBE_ERR_GGUF;
    }
    if (hp.blank_id != hp.bpe_vocab) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: blank_id (%d) != bpe_vocab (%d)", hp.blank_id, hp.bpe_vocab);
        return TRANSCRIBE_ERR_GGUF;
    }
    if (static_cast<int>(hp.fir_dilation.size()) != hp.conv_per_super) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: fir_dilation size %zu != conv_per_super %d",
                hp.fir_dilation.size(), hp.conv_per_super);
        return TRANSCRIBE_ERR_GGUF;
    }
    for (int q = 0; q < hp.n_superblocks; ++q) {
        if (static_cast<int>(hp.sb_fir_left[q].size()) != hp.conv_per_super ||
            static_cast<int>(hp.sb_fir_right[q].size()) != hp.conv_per_super) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: sb.%d fir_left/right size != conv_per_super (%d)", q,
                    hp.conv_per_super);
            return TRANSCRIBE_ERR_GGUF;
        }
    }

    // ── PCEC refiner hparams (stt.asr4all.pcec.*) ──────────────────────────
    // The PCEC second pass is present in every asr4all-m GGUF (the converter
    // emits it). Read the arch + ctrl ids + the 12000-piece BPE render vocab.
    auto & pc = hp.pcec;
#define ASR4ALL_PCEC_U32(key, field)                                                                  \
    do {                                                                                              \
        if (auto st = read_required_u32_kv(gguf, (key), kFamilyTag, pc.field); st != TRANSCRIBE_OK) { \
            return st;                                                                                \
        }                                                                                             \
    } while (0)
    ASR4ALL_PCEC_U32("stt.asr4all.pcec.d_model", d_model);
    ASR4ALL_PCEC_U32("stt.asr4all.pcec.n_superblocks", n_superblocks);
    ASR4ALL_PCEC_U32("stt.asr4all.pcec.n_heads", n_heads);
    ASR4ALL_PCEC_U32("stt.asr4all.pcec.window", window);
    ASR4ALL_PCEC_U32("stt.asr4all.pcec.in_vocab", in_vocab);
    ASR4ALL_PCEC_U32("stt.asr4all.pcec.conv_per_super", conv_per_super);
    ASR4ALL_PCEC_U32("stt.asr4all.pcec.conv_kernel", conv_kernel);
    ASR4ALL_PCEC_U32("stt.asr4all.pcec.ffn_mult", ffn_mult);
    ASR4ALL_PCEC_U32("stt.asr4all.pcec.pause_buckets", pause_buckets);
    ASR4ALL_PCEC_U32("stt.asr4all.pcec.enc_dim", enc_dim);
    ASR4ALL_PCEC_U32("stt.asr4all.pcec.out_vocab", out_vocab);
    ASR4ALL_PCEC_U32("stt.asr4all.pcec.out_blank", out_blank);
    ASR4ALL_PCEC_U32("stt.asr4all.pcec.pad_in", pad_in);
    ASR4ALL_PCEC_U32("stt.asr4all.pcec.pause_blackout", pause_blackout);
    ASR4ALL_PCEC_U32("stt.asr4all.pcec.ctrl_cap", ctrl_cap);
    ASR4ALL_PCEC_U32("stt.asr4all.pcec.ctrl_allcaps", ctrl_allcaps);
    ASR4ALL_PCEC_U32("stt.asr4all.pcec.ctrl_period", ctrl_period);
    ASR4ALL_PCEC_U32("stt.asr4all.pcec.ctrl_comma", ctrl_comma);
    ASR4ALL_PCEC_U32("stt.asr4all.pcec.ctrl_question", ctrl_question);
#undef ASR4ALL_PCEC_U32
    if (auto st = read_req_i32_array(gguf, "stt.asr4all.pcec.conv_dilations", pc.conv_dilations); st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_optional_bool_kv(gguf, "stt.asr4all.pcec.real_pause", kFamilyTag, false, pc.real_pause);
        st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_optional_bool_kv(gguf, "stt.asr4all.pcec.raw_head", kFamilyTag, false, pc.raw_head);
        st != TRANSCRIBE_OK) {
        return st;
    }
    // Keep input (absent -> false: a refiner trained without it).
    if (auto st = read_optional_bool_kv(gguf, "stt.asr4all.pcec.keep_input", kFamilyTag, false, pc.keep_input);
        st != TRANSCRIBE_OK) {
        return st;
    }
    // The trunk BPE merge list, flat (left, right) id pairs in rank order. Only
    // the word spotter needs it (to tokenize dictionary entries); absent ->
    // dictionaries are refused at stream_begin.
    {
        std::vector<int32_t> merges;
        if (auto st = read_opt_i32_array(gguf, "stt.asr4all.bpe_merges", merges); st != TRANSCRIBE_OK) {
            return st;
        }
        if (merges.size() % 2 != 0) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: stt.asr4all.bpe_merges has odd length %zu", merges.size());
            return TRANSCRIBE_ERR_GGUF;
        }
        hp.bpe_merges.assign(merges.begin(), merges.end());
    }
    // Asymmetric receptive-field spans (absent -> -1 = symmetric default).
    if (auto st = read_optional_int32_kv(gguf, "stt.asr4all.pcec.conv_right", kFamilyTag, -1, pc.conv_right);
        st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_optional_int32_kv(gguf, "stt.asr4all.pcec.attn_right", kFamilyTag, -1, pc.attn_right);
        st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto r = transcribe::read_string_array_kv(gguf, "stt.asr4all.pcec.vocab", pc.vocab);
        r != transcribe::KvResult::Ok) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: failed to read stt.asr4all.pcec.vocab");
        return TRANSCRIBE_ERR_GGUF;
    }
    // PCEC invariants.
    if (pc.n_heads <= 0 || pc.d_model % pc.n_heads != 0) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: pcec d_model %% n_heads != 0 (d=%d, h=%d)", pc.d_model,
                pc.n_heads);
        return TRANSCRIBE_ERR_GGUF;
    }
    if (static_cast<int>(pc.conv_dilations.size()) != pc.conv_per_super) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: pcec conv_dilations size %zu != conv_per_super %d",
                pc.conv_dilations.size(), pc.conv_per_super);
        return TRANSCRIBE_ERR_GGUF;
    }
    if (static_cast<int>(pc.vocab.size()) + 6 != pc.out_vocab) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: pcec vocab size %zu + 6 != out_vocab %d", pc.vocab.size(),
                pc.out_vocab);
        return TRANSCRIBE_ERR_GGUF;
    }
    if (hp.use_flex_attn) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: use_flex_attn is CUDA-only and unsupported by the ggml port");
        return TRANSCRIBE_ERR_GGUF;
    }
    if (hp.se_mode != "causal_all" && hp.se_mode != "causal_stream" && hp.se_mode != "block") {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: unsupported se_mode=%s", hp.se_mode.c_str());
        return TRANSCRIBE_ERR_GGUF;
    }
    if (hp.mask_type != "sliding" && hp.mask_type != "block") {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: unsupported mask_type=%s", hp.mask_type.c_str());
        return TRANSCRIBE_ERR_GGUF;
    }

    if (auto st = read_asr4all_tiers(gguf, hp); st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_pcec_stream_kvs(gguf, hp); st != TRANSCRIBE_OK) {
        return st;
    }

    return TRANSCRIBE_OK;
}

// ---------------------------------------------------------------------------
// Tensor catalog
// ---------------------------------------------------------------------------
#define GET_LIN_W(slot, name, in_dim, out_dim)                                                                   \
    do {                                                                                                         \
        ggml_tensor * _t = transcribe::weights::find_tensor(ctx_meta, (name), { TRANSCRIBE_QUANT_LINEAR_TYPES }, \
                                                            { (in_dim), (out_dim) }, kFamilyTag);                \
        if (_t == nullptr)                                                                                       \
            return TRANSCRIBE_ERR_GGUF;                                                                          \
        (slot) = _t;                                                                                             \
    } while (0)

#define GET_LIN_B(slot, name, out_dim)                                                                        \
    do {                                                                                                      \
        ggml_tensor * _t =                                                                                    \
            transcribe::weights::find_tensor(ctx_meta, (name), { GGML_TYPE_F32 }, { (out_dim) }, kFamilyTag); \
        if (_t == nullptr)                                                                                    \
            return TRANSCRIBE_ERR_GGUF;                                                                       \
        (slot) = _t;                                                                                          \
    } while (0)

#define GET_F32_1D(slot, name, n)                                                                                      \
    do {                                                                                                               \
        ggml_tensor * _t = transcribe::weights::find_tensor(ctx_meta, (name), { GGML_TYPE_F32 }, { (n) }, kFamilyTag); \
        if (_t == nullptr)                                                                                             \
            return TRANSCRIBE_ERR_GGUF;                                                                                \
        (slot) = _t;                                                                                                   \
    } while (0)

#define GET_F32_2D(slot, name, n0, n1)                                                                         \
    do {                                                                                                       \
        ggml_tensor * _t =                                                                                     \
            transcribe::weights::find_tensor(ctx_meta, (name), { GGML_TYPE_F32 }, { (n0), (n1) }, kFamilyTag); \
        if (_t == nullptr)                                                                                     \
            return TRANSCRIBE_ERR_GGUF;                                                                        \
        (slot) = _t;                                                                                           \
    } while (0)

// Depthwise kernel [K, 1, C] (3D). The conv weights may be quantized (F32/F16).
#define GET_DW_W(slot, name, k, c)                                                                             \
    do {                                                                                                       \
        ggml_tensor * _t = transcribe::weights::find_tensor(ctx_meta, (name), { TRANSCRIBE_QUANT_CONV_TYPES }, \
                                                            { (k), 1, (c) }, kFamilyTag);                      \
        if (_t == nullptr)                                                                                     \
            return TRANSCRIBE_ERR_GGUF;                                                                        \
        (slot) = _t;                                                                                           \
    } while (0)

// BatchNorm: four [C] F32 tensors (weight, bias, running_mean, running_var).
// BatchNorm: four [C] F32 tensors (weight, bias, running_mean, running_var).
// `name` is the full base (e.g. "enc.stem.1" or cat(prefix, ".bn1")).
// The five norms a bn_folded GGUF drops (bn_up, bn2, ldsa.norm, attn.norm,
// pre_norm) are read with GET_BN_OPT: absent -> the FusedBN stays invalid and
// the graph skips its affine; present -> read like any other BN.
#define GET_BN_OPT(bn, name, c)                                           \
    do {                                                                  \
        if (ggml_get_tensor(ctx_meta, cat(name, ".weight")) != nullptr) { \
            GET_BN(bn, name, c);                                          \
        }                                                                 \
    } while (0)

#define GET_LIN_B_OPT(slot, name, out_dim)                  \
    do {                                                    \
        if (ggml_get_tensor(ctx_meta, (name)) != nullptr) { \
            GET_LIN_B(slot, name, out_dim);                 \
        }                                                   \
    } while (0)

#define GET_BN(bn, name, c)                                 \
    do {                                                    \
        GET_F32_1D((bn).w, cat(name, ".weight"), c);        \
        GET_F32_1D((bn).b, cat(name, ".bias"), c);          \
        GET_F32_1D((bn).rm, cat(name, ".running_mean"), c); \
        GET_F32_1D((bn).rv, cat(name, ".running_var"), c);  \
    } while (0)

namespace {

// Build one ConvBlock for superblock q, ModuleList slot `slot`, conv-run
// position `run_pos` (0..conv_per_super-1, used to index the per-run FIR
// geometry + dilation). The prefix "enc.sb.q.conv.slot" is derived here.
transcribe_status build_convblock(ggml_context *         ctx_meta,
                                  const Asr4allHParams & hp,
                                  int                    q,
                                  int                    slot,
                                  int                    run_pos,
                                  ConvBlockW &           cb) {
    const int d    = hp.d_model;
    const int proj = hp.proj_dim;
    const int se_h = hp.se_hidden();

    char prefix[64];
    std::snprintf(prefix, sizeof(prefix), "enc.sb.%d.conv.%d", q, slot);

    cb.fir_left  = hp.sb_fir_left[q][run_pos];
    cb.fir_right = hp.sb_fir_right[q][run_pos];
    cb.dilation  = hp.fir_dilation[run_pos];
    const int K  = cb.fir_left + cb.fir_right + 1;

    GET_LIN_W(cb.pw_down_w, cat(prefix, ".pw_down.weight"), d, proj);
    GET_LIN_B(cb.pw_down_b, cat(prefix, ".pw_down.bias"), proj);
    GET_BN(cb.bn_down, cat(prefix, ".bn_down"), proj);
    GET_DW_W(cb.fir_w, cat(prefix, ".fir.weight"), K, proj);
    GET_BN(cb.bn_fir, cat(prefix, ".bn_fir"), proj);
    GET_LIN_W(cb.pw_up_w, cat(prefix, ".pw_up.weight"), proj, d);
    GET_LIN_B(cb.pw_up_b, cat(prefix, ".pw_up.bias"), d);
    GET_BN_OPT(cb.bn_up, cat(prefix, ".bn_up"), d);
    GET_LIN_W(cb.se_fc1_w, cat(prefix, ".se.fc1.weight"), d, se_h);
    GET_LIN_B(cb.se_fc1_b, cat(prefix, ".se.fc1.bias"), se_h);
    GET_LIN_W(cb.se_fc2_w, cat(prefix, ".se.fc2.weight"), se_h, d);
    GET_LIN_B(cb.se_fc2_b, cat(prefix, ".se.fc2.bias"), d);
    return TRANSCRIBE_OK;
}

}  // namespace

transcribe_status build_asr4all_weights(ggml_context * ctx_meta, const Asr4allHParams & hp, Asr4allWeights & weights) {
    if (ctx_meta == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }

    const int d        = hp.d_model;
    const int ffn_dim  = hp.ffn_dim();
    const int feat_dim = hp.feat_dim;
    const int vocab    = hp.ctc_vocab;

    // Frontend buffers (baked into the GGUF by the converter).
    GET_F32_1D(weights.win_t, "frontend.window", hp.win_length);
    GET_F32_2D(weights.mel_fb_t, "frontend.mel_filterbank", hp.n_mels, hp.n_freq());

    // Trunk (top-level).
    GET_LIN_W(weights.input_proj_w, "enc.input_proj.weight", feat_dim, d);
    GET_LIN_B(weights.input_proj_b, "enc.input_proj.bias", d);
    GET_DW_W(weights.stem_dw_w, "enc.stem.0.weight", hp.stem_kernel, d);
    GET_LIN_B(weights.stem_dw_b, "enc.stem.0.bias", d);
    GET_BN(weights.stem_bn, "enc.stem.1", d);

    GET_LIN_W(weights.aux_head_w, "enc.aux_head.weight", d, vocab);
    GET_LIN_B(weights.aux_head_b, "enc.aux_head.bias", vocab);
    GET_LIN_W(weights.cond_proj_w, "enc.cond_proj.weight", vocab, d);
    GET_LIN_B(weights.cond_proj_b, "enc.cond_proj.bias", d);
    if (hp.gic) {
        GET_LIN_W(weights.gic_gate_w, "enc.gic_gate.weight", 2 * d, d);
        GET_LIN_B(weights.gic_gate_b, "enc.gic_gate.bias", d);
    }
    GET_LIN_W(weights.ctc_head_w, "enc.ctc_head.weight", d, vocab);
    GET_LIN_B(weights.ctc_head_b, "enc.ctc_head.bias", vocab);

    // Superblocks.
    weights.sbs.resize(hp.n_superblocks);
    for (int q = 0; q < hp.n_superblocks; ++q) {
        auto &    sb     = weights.sbs[q];
        const int nslots = hp.conv_per_super + static_cast<int>(hp.ffn_at.size());
        sb.is_ffn.assign(nslots, false);
        for (int idx : hp.ffn_at) {
            if (idx < 0 || idx >= nslots) {
                log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: sb.%d ffn_at index %d out of range", q, idx);
                return TRANSCRIBE_ERR_GGUF;
            }
            sb.is_ffn[idx] = true;
        }
        sb.conv.resize(nslots);
        sb.ffn.resize(nslots);

        // Determine which ModuleList slots are ConvBlocks and their run order.
        std::vector<int> block_slots;
        for (int s = 0; s < nslots; ++s) {
            if (!sb.is_ffn[s]) {
                block_slots.push_back(s);
            }
        }
        if (static_cast<int>(block_slots.size()) != hp.conv_per_super) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: sb.%d has %zu conv blocks, expected %d", q,
                    block_slots.size(), hp.conv_per_super);
            return TRANSCRIBE_ERR_GGUF;
        }

        // group_start: the first conv block, and each block immediately
        // following an FFN slot, starts a new DFSMN memory group.
        for (size_t bp = 0; bp < block_slots.size(); ++bp) {
            const int    slot      = block_slots[bp];
            const bool   after_ffn = (bp == 0) ? true : sb.is_ffn[slot - 1];
            ConvBlockW & cb        = sb.conv[slot];
            if (auto st = build_convblock(ctx_meta, hp, q, slot, static_cast<int>(bp), cb); st != TRANSCRIBE_OK) {
                return st;
            }
            cb.group_start = after_ffn;
        }

        // ConvFFNs.
        for (int s = 0; s < nslots; ++s) {
            if (!sb.is_ffn[s]) {
                continue;
            }
            ConvFFNW & ff = sb.ffn[s];
            char       prefix[64];
            std::snprintf(prefix, sizeof(prefix), "enc.sb.%d.conv.%d", q, s);
            GET_LIN_W(ff.up_w, cat(prefix, ".up.weight"), d, ffn_dim);
            GET_LIN_B(ff.up_b, cat(prefix, ".up.bias"), ffn_dim);
            GET_BN(ff.bn1, cat(prefix, ".bn1"), ffn_dim);
            GET_LIN_W(ff.down_w, cat(prefix, ".down.weight"), ffn_dim, d);
            GET_LIN_B(ff.down_b, cat(prefix, ".down.bias"), d);
            GET_BN_OPT(ff.bn2, cat(prefix, ".bn2"), d);
        }

        // HybridAttention: LDSA + MHSA.
        {
            AttnW &   A  = sb.attn;
            const int h  = hp.n_heads;
            const int hw = h * hp.ldsa_window();
            char      ldsa[64], attn[64];
            std::snprintf(ldsa, sizeof(ldsa), "enc.sb.%d.attn.ldsa", q);
            std::snprintf(attn, sizeof(attn), "enc.sb.%d.attn.attn", q);
            GET_BN_OPT(A.ldsa_norm, cat(ldsa, ".norm"), d);
            GET_LIN_W(A.ldsa_w1_w, cat(ldsa, ".w1.weight"), d, d);
            GET_LIN_B(A.ldsa_w1_b, cat(ldsa, ".w1.bias"), d);
            GET_LIN_W(A.ldsa_to_w_w, cat(ldsa, ".to_w.weight"), d, hw);
            GET_LIN_B(A.ldsa_to_w_b, cat(ldsa, ".to_w.bias"), hw);
            GET_LIN_W(A.ldsa_to_v_w, cat(ldsa, ".to_v.weight"), d, d);
            GET_LIN_B_OPT(A.ldsa_to_v_b, cat(ldsa, ".to_v.bias"), d);
            GET_LIN_W(A.ldsa_to_out_w, cat(ldsa, ".to_out.weight"), d, d);
            GET_LIN_B(A.ldsa_to_out_b, cat(ldsa, ".to_out.bias"), d);

            GET_BN_OPT(A.attn_norm, cat(attn, ".norm"), d);
            GET_LIN_W(A.attn_to_q_w, cat(attn, ".to_q.weight"), d, d);
            GET_LIN_B_OPT(A.attn_to_q_b, cat(attn, ".to_q.bias"), d);
            GET_LIN_W(A.attn_to_kv_w, cat(attn, ".to_kv.weight"), d, 2 * d);
            GET_LIN_B_OPT(A.attn_to_kv_b, cat(attn, ".to_kv.bias"), 2 * d);
            GET_LIN_W(A.attn_to_out_w, cat(attn, ".to_out.weight"), d, d);
            GET_LIN_B(A.attn_to_out_b, cat(attn, ".to_out.bias"), d);
        }

        // AttnFFN.
        {
            AttnFFNW & F = sb.attn_ffn;
            char       af[64];
            std::snprintf(af, sizeof(af), "enc.sb.%d.attn_ffn", q);
            GET_BN_OPT(F.pre_norm, cat(af, ".pre_norm"), d);
            GET_LIN_W(F.up_w, cat(af, ".up_proj.weight"), d, ffn_dim);
            GET_LIN_B(F.up_b, cat(af, ".up_proj.bias"), ffn_dim);
            GET_LIN_W(F.down_w, cat(af, ".down_proj.weight"), ffn_dim, d);
            GET_LIN_B(F.down_b, cat(af, ".down_proj.bias"), d);
            GET_BN(F.post_norm, cat(af, ".post_norm"), d);
        }
    }

    // PCEC refiner second pass (123 tensors). Linear weights are [C_in, C_out]
    // (ggml ne); the two embeddings are [D, vocab] (transposed from torch
    // [vocab, D]). Norms are LayerNorm (weight/bias [D], no running stats).
    {
        auto &    P      = weights.pcec;
        auto &    pc     = hp.pcec;
        const int D      = pc.d_model;
        const int hidden = D;  // conv_hidden == 0 -> hidden = d_model
        const int ffn    = D * pc.ffn_mult;
        const int h      = pc.n_heads;
        const int wl     = pc.ldsa_window();  // left + right + 1 = 33
        P.sbs.resize(pc.n_superblocks);

        GET_LIN_W(P.acoustic_proj_w, "pcec.acoustic_proj.weight", pc.enc_dim, D);
        GET_LIN_B(P.acoustic_proj_b, "pcec.acoustic_proj.bias", D);
        GET_LIN_W(P.emb_w, "pcec.emb.weight", D, pc.in_vocab);
        GET_F32_1D(P.eps, "pcec.eps", D);
        GET_LIN_W(P.head_w, "pcec.head.weight", D, pc.out_vocab);
        GET_LIN_B(P.head_b, "pcec.head.bias", pc.out_vocab);
        GET_LIN_W(P.pause_emb_w, "pcec.pause_emb.weight", D, pc.pause_buckets + 1);
        if (pc.keep_input) {
            GET_F32_1D(P.keep_vec, "pcec.keep_vec", D);
        }

        for (int q = 0; q < pc.n_superblocks; ++q) {
            auto & sb = P.sbs[q];
            sb.conv.resize(pc.conv_per_super);
            for (int i = 0; i < pc.conv_per_super; ++i) {
                char prefix[64];
                std::snprintf(prefix, sizeof(prefix), "pcec.superblocks.%d.conv.%d", q, i);
                auto & cb   = sb.conv[i];
                cb.dilation = (i < static_cast<int>(pc.conv_dilations.size())) ? pc.conv_dilations[i] : 1;
                GET_DW_W(cb.dw_w, cat(prefix, ".dw.weight"), pc.conv_kernel, D);  // raw [K,1,C]
                GET_F32_1D(cb.norm.w, cat(prefix, ".norm.weight"), D);
                GET_F32_1D(cb.norm.b, cat(prefix, ".norm.bias"), D);
                GET_LIN_W(cb.pw_up_w, cat(prefix, ".pw_up.weight"), D, 2 * hidden);
                GET_LIN_B(cb.pw_up_b, cat(prefix, ".pw_up.bias"), 2 * hidden);
                GET_LIN_W(cb.pw_down_w, cat(prefix, ".pw_down.weight"), hidden, D);
                GET_LIN_B(cb.pw_down_b, cat(prefix, ".pw_down.bias"), D);
            }
            auto & l = sb.ldsa;
            char   lp[64], ap[64], af[64];
            std::snprintf(lp, sizeof(lp), "pcec.superblocks.%d.attn.ldsa", q);
            std::snprintf(ap, sizeof(ap), "pcec.superblocks.%d.attn.attn", q);
            std::snprintf(af, sizeof(af), "pcec.superblocks.%d.attn_ffn", q);
            GET_F32_1D(l.norm.w, cat(lp, ".norm.weight"), D);
            GET_F32_1D(l.norm.b, cat(lp, ".norm.bias"), D);
            GET_LIN_W(l.w1_w, cat(lp, ".w1.weight"), D, D);
            GET_LIN_B(l.w1_b, cat(lp, ".w1.bias"), D);
            GET_LIN_W(l.to_w_w, cat(lp, ".to_w.weight"), D, h * wl);
            GET_LIN_B(l.to_w_b, cat(lp, ".to_w.bias"), h * wl);
            GET_LIN_W(l.to_v_w, cat(lp, ".to_v.weight"), D, D);
            GET_LIN_W(l.to_out_w, cat(lp, ".to_out.weight"), D, D);
            GET_LIN_B(l.to_out_b, cat(lp, ".to_out.bias"), D);

            auto & m = sb.mhsa;
            GET_F32_1D(m.norm.w, cat(ap, ".norm.weight"), D);
            GET_F32_1D(m.norm.b, cat(ap, ".norm.bias"), D);
            GET_LIN_W(m.to_q_w, cat(ap, ".to_q.weight"), D, D);
            GET_LIN_W(m.to_kv_w, cat(ap, ".to_kv.weight"), D, 2 * D);
            GET_LIN_W(m.to_out_w, cat(ap, ".to_out.weight"), D, D);
            GET_LIN_B(m.to_out_b, cat(ap, ".to_out.bias"), D);

            auto & F = sb.attn_ffn;
            GET_F32_1D(F.pre_norm.w, cat(af, ".pre_norm.weight"), D);
            GET_F32_1D(F.pre_norm.b, cat(af, ".pre_norm.bias"), D);
            GET_LIN_W(F.up_w, cat(af, ".up_proj.weight"), D, ffn);
            GET_LIN_B(F.up_b, cat(af, ".up_proj.bias"), ffn);
            GET_LIN_W(F.down_w, cat(af, ".down_proj.weight"), ffn, D);
            GET_LIN_B(F.down_b, cat(af, ".down_proj.bias"), D);
            GET_F32_1D(F.post_norm.w, cat(af, ".post_norm.weight"), D);
            GET_F32_1D(F.post_norm.b, cat(af, ".post_norm.bias"), D);
        }
    }

    return TRANSCRIBE_OK;
}

// ---------------------------------------------------------------------------
// Host-data finalization (post stream_tensor_data): copy the frontend buffers
// and fold the BatchNorms into (scale, bias).
// ---------------------------------------------------------------------------
namespace {

void readback_f32(const ggml_tensor * t, std::vector<float> & out) {
    if (t == nullptr) {
        out.clear();
        return;
    }
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    out.assign(n, 0.0f);
    if (n == 0) {
        return;
    }
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, n * sizeof(float));
        return;
    }
    const auto * tt = ggml_get_type_traits(t->type);
    if (tt == nullptr || tt->to_float == nullptr) {
        return;
    }
    const size_t         nbytes = ggml_nbytes(t);
    std::vector<uint8_t> raw(nbytes);
    ggml_backend_tensor_get(t, raw.data(), 0, nbytes);
    tt->to_float(raw.data(), out.data(), static_cast<int64_t>(n));
}

void fuse_bn(FusedBN & bn) {
    if (bn.w == nullptr || bn.b == nullptr || bn.rm == nullptr || bn.rv == nullptr) {
        bn.valid = false;  // absent (a bn_folded GGUF): the graph skips this affine
        return;
    }
    std::vector<float> w, b, rm, rv;
    readback_f32(bn.w, w);
    readback_f32(bn.b, b);
    readback_f32(bn.rm, rm);
    readback_f32(bn.rv, rv);
    const size_t n = w.size();
    bn.scale.assign(n, 0.0f);
    bn.bias.assign(n, 0.0f);
    constexpr float eps = 1e-5f;
    for (size_t i = 0; i < n; ++i) {
        const float inv = 1.0f / std::sqrt(rv[i] + eps);
        bn.scale[i]     = w[i] * inv;
        bn.bias[i]      = b[i] - rm[i] * w[i] * inv;
    }
    bn.valid = true;
}

}  // namespace

transcribe_status finalize_asr4all_host_data(Asr4allModel & m) {
    auto & w  = m.weights;
    auto & hp = m.hparams;

    if (auto st = asr4all_pack_i8_linears(m); st != TRANSCRIBE_OK) {
        return st;
    }

    // Frontend host buffers.
    readback_f32(w.win_t, w.win);
    readback_f32(w.mel_fb_t, w.mel_fb);
    if (w.win.size() != static_cast<size_t>(hp.win_length)) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: frontend.window has %zu samples, expected %d", w.win.size(),
                hp.win_length);
        return TRANSCRIBE_ERR_GGUF;
    }
    if (w.mel_fb.size() != static_cast<size_t>(hp.n_mels) * static_cast<size_t>(hp.n_freq())) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: frontend.mel_filterbank has %zu elems, expected %d",
                w.mel_fb.size(), hp.n_mels * hp.n_freq());
        return TRANSCRIBE_ERR_GGUF;
    }

    // Compact the filterbank into per-mel contiguous runs (see the comment on
    // Asr4allWeights::mel_w). The support is the CLOSED range of non-zero
    // bins: a triangular filter has no interior zeros, so a single [lo, hi)
    // run per mel bin is exact rather than an approximation of the support.
    {
        const int n_mels = hp.n_mels;
        const int n_freq = hp.n_freq();
        w.mel_f_lo.assign(static_cast<size_t>(n_mels), 0);
        w.mel_f_hi.assign(static_cast<size_t>(n_mels), 0);
        w.mel_w_off.assign(static_cast<size_t>(n_mels), 0);
        w.mel_w.clear();
        size_t nz = 0;
        for (int m = 0; m < n_mels; ++m) {
            int lo = n_freq;
            int hi = 0;
            for (int f = 0; f < n_freq; ++f) {
                if (w.mel_fb[static_cast<size_t>(m) + static_cast<size_t>(f) * n_mels] != 0.0f) {
                    if (f < lo) {
                        lo = f;
                    }
                    hi = f + 1;
                }
            }
            if (lo > hi) {  // an all-zero mel bin (possible at the band edges)
                lo = hi = 0;
            }
            w.mel_f_lo[static_cast<size_t>(m)]  = lo;
            w.mel_f_hi[static_cast<size_t>(m)]  = hi;
            w.mel_w_off[static_cast<size_t>(m)] = static_cast<int>(w.mel_w.size());
            for (int f = lo; f < hi; ++f) {
                w.mel_w.push_back(w.mel_fb[static_cast<size_t>(m) + static_cast<size_t>(f) * n_mels]);
            }
            nz += static_cast<size_t>(hi - lo);
        }
        log_msg(TRANSCRIBE_LOG_LEVEL_DEBUG, "asr4all: mel filterbank compacted to %zu of %d entries (%.1f%%)", nz,
                n_mels * n_freq, 100.0 * static_cast<double>(nz) / (n_mels * n_freq));
    }

    // Stem BN.
    fuse_bn(w.stem_bn);
    if (!w.stem_bn.valid) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: stem.1 BN fusion failed");
        return TRANSCRIBE_ERR_GGUF;
    }

    // Superblock BNs (conv stack + the attention-stack BatchNorm1d norms).
    for (auto & sb : w.sbs) {
        for (auto & cb : sb.conv) {
            fuse_bn(cb.bn_down);
            fuse_bn(cb.bn_fir);
            fuse_bn(cb.bn_up);
        }
        for (auto & ff : sb.ffn) {
            fuse_bn(ff.bn1);
            fuse_bn(ff.bn2);
        }
        fuse_bn(sb.attn.ldsa_norm);
        fuse_bn(sb.attn.attn_norm);
        fuse_bn(sb.attn_ffn.pre_norm);
        fuse_bn(sb.attn_ffn.post_norm);
        // Consistency with stt.asr4all.bn_folded: an unfolded file carries every
        // norm; a folded one has dropped bn_up/bn2, and each attention-side norm
        // is EITHER present OR replaced by the bias its fold produced (the
        // converter's --fold-input-norms). Anything else is a broken file, and
        // the graph would silently run identity affines.
        auto pair_ok = [&](const FusedBN & bn, const ggml_tensor * bias) {
            return bn.valid != (bias != nullptr);
        };
        bool ok = true;
        if (!hp.bn_folded) {
            ok = sb.attn.ldsa_norm.valid && sb.attn.attn_norm.valid && sb.attn_ffn.pre_norm.valid &&
                 sb.attn.ldsa_to_v_b == nullptr && sb.attn.attn_to_q_b == nullptr && sb.attn.attn_to_kv_b == nullptr;
        } else {
            ok = pair_ok(sb.attn.ldsa_norm, sb.attn.ldsa_to_v_b) && pair_ok(sb.attn.attn_norm, sb.attn.attn_to_q_b) &&
                 pair_ok(sb.attn.attn_norm, sb.attn.attn_to_kv_b);
        }
        if (!ok) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                    "asr4all: attention norm / folded-bias tensor set disagrees with stt.asr4all.bn_folded=%d",
                    hp.bn_folded ? 1 : 0);
            return TRANSCRIBE_ERR_GGUF;
        }
    }
    // Debug: print sb0 attn_norm scale/bias for comparison against Python.
    if (getenv("ASR4ALL_DBG_BN")) {
        auto & bn = w.sbs[0].attn.attn_norm;
        fprintf(stderr, "[dbg-bn] attn_norm scale[0:5] =");
        for (int i = 0; i < 5; ++i) {
            fprintf(stderr, " %.6f", bn.scale[i]);
        }
        fprintf(stderr, "\n[dbg-bn] attn_norm bias[0:5] =");
        for (int i = 0; i < 5; ++i) {
            fprintf(stderr, " %.6f", bn.bias[i]);
        }
        fprintf(stderr, "\n");
    }
    return TRANSCRIBE_OK;
}

}  // namespace transcribe::asr4all
