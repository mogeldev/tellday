// arch/asr4all/model.cpp - asr4all family handler.
//
// load() reads hparams, validates the tensor catalog, streams weights into a
// backend buffer, and fuses the BatchNorms + frontend host buffers. run()
// drives the host mel frontend -> encoder graph -> host CTC-greedy decode.

#include "asr4all.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"  // ggml_threadpool_free (stream persistent pool teardown)
#include "ggml.h"
#include "gguf.h"
#include "transcribe-arch.h"
#include "transcribe-backend.h"
#include "transcribe-batch-util.h"
#include "transcribe-debug.h"
#include "transcribe-load-common.h"
#include "transcribe-loader.h"
#include "transcribe-log.h"
#include "transcribe-meta.h"
#include "transcribe/asr4all.h"  // TRANSCRIBE_EXT_KIND_ASR4ALL_STREAM + stream ext

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace transcribe::asr4all {

extern const Arch arch;

static_assert(std::is_base_of_v<transcribe_model, Asr4allModel>);
static_assert(std::is_base_of_v<transcribe_session, Asr4allSession>);

Asr4allSession::~Asr4allSession() {
    if (st.prof_on && st.pcs.n_calls > 0) {
        st.prof["pcec:rung(host+graph)"] = { st.pcs.t_us, st.pcs.n_calls };
        std::fprintf(stderr, "[asr4all op profile] pcec: %d rung calls, %d graph builds, K=%d\n", st.pcs.n_calls,
                     st.pcs.n_builds, st.pcs.K);
    }
    if (st.prof_on && !st.prof.empty()) {
        int64_t total = 0;
        for (const auto & kv : st.prof) {
            total += kv.second.first;
        }
        std::vector<std::pair<std::string, std::pair<int64_t, int64_t>>> rows(st.prof.begin(), st.prof.end());
        std::sort(rows.begin(), rows.end(),
                  [](const auto & a, const auto & b) { return a.second.first > b.second.first; });
        std::fprintf(stderr, "[asr4all op profile] %lld windows, %.1f ms total\n", (long long) st.prof_windows,
                     total / 1000.0);
        std::fprintf(stderr, "  %-26s %9s %7s %8s %10s\n", "bucket", "ms", "%", "calls", "us/call");
        for (const auto & r : rows) {
            std::fprintf(stderr, "  %-26s %9.2f %6.1f%% %8lld %10.1f\n", r.first.c_str(), r.second.first / 1000.0,
                         100.0 * r.second.first / std::max<int64_t>(total, 1), (long long) r.second.second,
                         r.second.first / (double) std::max<int64_t>(r.second.second, 1));
        }
    }
    if (sched != nullptr) {
        safe_sched_free(sched);
        sched = nullptr;
    }
    if (compute_ctx != nullptr) {
        ggml_free(compute_ctx);
        compute_ctx = nullptr;
    }
    // Streaming state (created in asr4all_stream_begin). Free it here so a session
    // destroyed right after stream_begin (without a second stream_begin) doesn't
    // leak the stream scheduler / compute context / persistent threadpool.
    // The streaming PCEC has its own scheduler + graph context (~350 MB with its
    // buffers); it is otherwise freed only by the next stream_begin / reset.
    asr4all_pcec_stream_reset(*this);
    if (model != nullptr) {
        stream_threadpool_detach_free(static_cast<const Asr4allModel &>(*model), st.s_threadpool);
    } else {
        if (st.s_threadpool != nullptr) {
            ggml_threadpool_free(st.s_threadpool);
            st.s_threadpool = nullptr;
        }
    }
    if (st.s_sched != nullptr) {
        safe_sched_free(st.s_sched);
        st.s_sched = nullptr;
    }
    if (st.s_compute_ctx != nullptr) {
        ggml_free(st.s_compute_ctx);
        st.s_compute_ctx = nullptr;
    }
    if (st.s_const_buf != nullptr) {
        safe_buffer_free(st.s_const_buf);
        st.s_const_buf = nullptr;
    }
    if (st.s_const_ctx != nullptr) {
        ggml_free(st.s_const_ctx);
        st.s_const_ctx = nullptr;
    }
}

Asr4allModel::~Asr4allModel() {
    if (ctx_meta != nullptr) {
        ggml_free(ctx_meta);
        ctx_meta = nullptr;
    }
    if (backend_buffer != nullptr) {
        safe_buffer_free(backend_buffer);
        backend_buffer = nullptr;
    }
    for (auto it = plan.scheduler_list.rbegin(); it != plan.scheduler_list.rend(); ++it) {
        safe_backend_free(*it);
    }
    plan.scheduler_list.clear();
    plan.primary      = nullptr;
    plan.primary_kind = transcribe::BackendKind::Unknown;
}

namespace {

constexpr const char k_default_variant[] = "asr4all-m";

transcribe_status load(Loader & loader, const transcribe_model_load_params * params, transcribe_model ** out_model) {
    const int64_t t_load_start = ggml_time_us();

    auto m       = std::make_unique<Asr4allModel>();
    m->arch      = &arch;
    m->t_load_us = 0;

    m->variant = loader.variant().empty() ? k_default_variant : loader.variant();
    m->backend.clear();

    apply_family_invariants(*m);
    m->caps.n_languages = 0;
    m->caps.languages   = nullptr;

    if (auto st = read_capability_kv(loader.gguf(), m->caps); st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_languages_kv(loader.gguf(), *m); st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = m->tok.load(loader.gguf()); st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_asr4all_hparams(loader.gguf(), m->hparams); st != TRANSCRIBE_OK) {
        return st;
    }

    // Reopen for tensor metadata.
    gguf_init_params init_params{};
    init_params.no_alloc     = true;
    init_params.ctx          = &m->ctx_meta;
    gguf_context * gguf_data = gguf_init_from_file(loader.path().c_str(), init_params);
    if (gguf_data == nullptr) {
        return TRANSCRIBE_ERR_GGUF;
    }

    if (auto st = build_asr4all_weights(m->ctx_meta, m->hparams, m->weights); st != TRANSCRIBE_OK) {
        gguf_free(gguf_data);
        return st;
    }

    const transcribe_backend_request backend_req = (params != nullptr) ? params->backend : TRANSCRIBE_BACKEND_AUTO;
    if (auto st = transcribe::load_common::init_backends(backend_req, (params != nullptr) ? params->gpu_device : 0,
                                                         "asr4all", m->plan);
        st != TRANSCRIBE_OK) {
        gguf_free(gguf_data);
        return st;
    }
    m->backend         = ggml_backend_name(m->plan.primary);
    m->primary_backend = m->plan.primary;

    ggml_backend_buffer_t weights_buffer = ggml_backend_alloc_ctx_tensors(m->ctx_meta, m->plan.primary);
    if (weights_buffer == nullptr) {
        gguf_free(gguf_data);
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: ggml_backend_alloc_ctx_tensors failed");
        return TRANSCRIBE_ERR_GGUF;
    }
    m->backend_buffer = weights_buffer;
    ggml_backend_buffer_set_usage(weights_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    if (auto st = transcribe::load_common::stream_tensor_data(loader.path(), gguf_data, m->ctx_meta, "asr4all");
        st != TRANSCRIBE_OK) {
        gguf_free(gguf_data);
        return st;
    }
    gguf_free(gguf_data);

    // Copy the frontend host buffers and fuse the BatchNorms. Must run after
    // stream_tensor_data (data is live in the primary backend buffer).
    if (auto st = finalize_asr4all_host_data(*m); st != TRANSCRIBE_OK) {
        return st;
    }

    m->t_load_us = ggml_time_us() - t_load_start;
    *out_model   = m.release();
    return TRANSCRIBE_OK;
}

transcribe_status init_context(transcribe_model *                model,
                               const transcribe_session_params * params,
                               transcribe_session **             out_ctx) {
    if (model->arch != &arch) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }

    auto gc       = std::make_unique<Asr4allSession>();
    gc->model     = model;
    gc->n_threads = params->n_threads;
    gc->kv_type   = params->kv_type;

    *out_ctx = gc.release();
    return TRANSCRIBE_OK;
}

namespace {

// CTC greedy collapse on [V, T] log-softmax logits (ne0=V fast, ne1=T slow).
// Drop runs of the same label (including blanks), then drop blanks.
void ctc_greedy_decode(const float *      logits,
                       int                V,
                       int                T,
                       int                blank_id,
                       std::vector<int> & out_tokens,
                       std::vector<int> & out_frames) {
    out_tokens.clear();
    out_frames.clear();
    int prev = -1;
    for (int t = 0; t < T; ++t) {
        const float * row    = logits + static_cast<size_t>(t) * static_cast<size_t>(V);
        int           best   = 0;
        float         best_v = row[0];
        for (int v = 1; v < V; ++v) {
            if (row[v] > best_v) {
                best_v = row[v];
                best   = v;
            }
        }
        if (best == prev) {
            continue;  // run-length collapse
        }
        prev = best;
        if (best == blank_id) {
            continue;
        }
        out_tokens.push_back(best);
        out_frames.push_back(t);
    }
}

}  // namespace

transcribe_status run(transcribe_session *          session,
                      const float *                 pcm,
                      int                           n_samples,
                      const transcribe_run_params * params) {
    if (session == nullptr || pcm == nullptr || n_samples <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }

    auto * gc = static_cast<Asr4allSession *>(session);
    auto * gm = static_cast<Asr4allModel *>(gc->model);
    if (gm == nullptr || gm->plan.scheduler_list.empty()) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }

    if (gc->poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }

    transcribe::debug::init();

    // Frontend: mel (host). Produces feat_out [T50, feat_dim] (channel-major
    // byte order: feat_out[j*feat_dim + m]).
    const int64_t      t_mel_start = ggml_time_us();
    std::vector<float> feat_out;
    const int          T50 = asr4all_mel_compute(gm->hparams, gm->weights, pcm, n_samples, gc->n_threads, gc->mel_raw,
                                                 gc->mel_norm, feat_out);
    gc->t_mel_us           = ggml_time_us() - t_mel_start;
    if (T50 <= 0) {
        return TRANSCRIBE_ERR_GGUF;
    }

    if (transcribe::debug::enabled()) {
        const int       n_mels       = gm->hparams.n_mels;
        const int       T100         = static_cast<int>(gc->mel_raw.size() / static_cast<size_t>(n_mels));
        const long long mel_shape[2] = { T100, n_mels };
        transcribe::debug::dump_host_f32("enc.mel.raw", gc->mel_raw.data(), static_cast<long long>(gc->mel_raw.size()),
                                         mel_shape, 2, "frontend.mel");
        transcribe::debug::dump_host_f32("enc.mel.norm", gc->mel_norm.data(),
                                         static_cast<long long>(gc->mel_norm.size()), mel_shape, 2, "frontend.mel");
        const long long feat_shape[2] = { T50, gm->hparams.feat_dim };
        transcribe::debug::dump_host_f32("enc.mel.out", feat_out.data(), static_cast<long long>(feat_out.size()),
                                         feat_shape, 2, "frontend.mel");
    }

    // Reset per-call compute state.
    if (gc->compute_ctx != nullptr) {
        ggml_free(gc->compute_ctx);
        gc->compute_ctx = nullptr;
    }
    {
        ggml_init_params ip{};
        ip.mem_size     = 32 * 1024 * 1024;
        ip.mem_buffer   = nullptr;
        ip.no_alloc     = true;
        gc->compute_ctx = ggml_init(ip);
        if (gc->compute_ctx == nullptr) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all run: compute context allocation failed — out of memory.");
            return TRANSCRIBE_ERR_OOM;
        }
    }

    // Build the encoder graph (frontend is already host-computed).
    build_asr4all_graph(gc->compute_ctx, *gm, *gc, T50);
    if (gc->graph == nullptr || gc->mel_in == nullptr || gc->out_logits == nullptr) {
        return TRANSCRIBE_ERR_GGUF;
    }

    // Scheduler.
    if (gc->sched == nullptr) {
        gc->sched = ggml_backend_sched_new(gm->plan.scheduler_list.data(), nullptr,
                                           static_cast<int>(gm->plan.scheduler_list.size()),
                                           /*graph_size=*/16384, /*parallel=*/false, /*op_offload=*/true);
        if (gc->sched == nullptr) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all run: scheduler allocation failed — out of memory.");
            return TRANSCRIBE_ERR_OOM;
        }
    }
    ggml_backend_sched_reset(gc->sched);
    if (!ggml_backend_sched_alloc_graph(gc->sched, gc->graph)) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all run: encoder graph allocation failed — out of memory.");
        return TRANSCRIBE_ERR_OOM;
    }

    // Fill the mel input (channel-major [feat_dim, T50], same byte order as
    // feat_out, so a straight upload suffices).
    ggml_backend_tensor_set(gc->mel_in, feat_out.data(), 0, feat_out.size() * sizeof(float));

    // Fill the attention mask bias. The offline (plain-CTC) path processes the
    // whole utterance in one pass, i.e. the reference's force_op="full" operating
    // point: _op returns chunk=T, so the encoder takes the commit_mask(T, chunk=T,
    // right) branch, whose start[i]=i//T*T=0 for every query -> an ALL-ATTEND mask
    // (full context). The streaming sliding/commit windows only apply when the
    // utterance is actually chunked (chunk<T), which the offline path never does.
    // The graph's scores tensor is [T_k, T_q, h] (key on ne[0], query on ne[1]),
    // so the additive bias leaf is [T_k, T_q]; all zeros = attend everywhere.
    {
        const int          T = gc->T_enc;
        std::vector<float> mask(static_cast<size_t>(T) * static_cast<size_t>(T), 0.0f);
        ggml_backend_tensor_set(gc->attn_mask_bias, mask.data(), 0, mask.size() * sizeof(float));
    }

    // Fill the fused-BN scale/bias leaf tensors + the attention scale scalar.
    for (const auto & f : gc->fills) {
        ggml_backend_tensor_set(f.t, f.data, 0, f.n * sizeof(float));
    }

    // Compute.
    const int64_t t_enc_start = ggml_time_us();
    if (ggml_backend_sched_graph_compute(gc->sched, gc->graph) != GGML_STATUS_SUCCESS) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "asr4all: graph_compute failed");
        return TRANSCRIBE_ERR_GGUF;
    }
    gc->t_encode_us = ggml_time_us() - t_enc_start;

    // Dump the intermediate tensors (ggml tensors; the dumper reverses ne[]
    // to the reference's [T, C] orientation).
    if (transcribe::debug::enabled()) {
        if (gc->dump_input_proj != nullptr) {
            transcribe::debug::dump_tensor("enc.input_proj.out", gc->dump_input_proj, "encoder.input_proj");
        }
        if (gc->dump_stem != nullptr) {
            transcribe::debug::dump_tensor("enc.stem.out", gc->dump_stem, "encoder.stem");
        }
        for (int q = 0; q < gm->hparams.n_superblocks && q < 8; ++q) {
            if (gc->dump_sb[q] != nullptr) {
                char nm[16];
                std::snprintf(nm, sizeof(nm), "enc.sb%d.out", q);
                transcribe::debug::dump_tensor(nm, gc->dump_sb[q], "encoder.superblock");
            }
        }
        if (gc->dump_aux != nullptr) {
            transcribe::debug::dump_tensor("enc.selfcond.aux_logits", gc->dump_aux, "encoder.selfcond");
        }
        if (gc->dump_gic != nullptr) {
            transcribe::debug::dump_tensor("enc.selfcond.gic_gate", gc->dump_gic, "encoder.selfcond");
        }
        if (gc->dump_hidden != nullptr) {
            transcribe::debug::dump_tensor("enc.hidden.out", gc->dump_hidden, "encoder.hidden");
        }
        if (gc->dump_logits_raw != nullptr) {
            transcribe::debug::dump_tensor("enc.logits_raw", gc->dump_logits_raw, "encoder.logits");
        }
        transcribe::debug::dump_tensor("enc.logits", gc->out_logits, "encoder.logits");
    }

    // Read back the log-softmax CTC logits [V, T] and decode.
    const int64_t t_dec_start = ggml_time_us();
    {
        const int V = gm->hparams.ctc_vocab;
        const int T = gc->T_enc;
        gc->logits_host.assign(static_cast<size_t>(V) * static_cast<size_t>(T), 0.0f);
        ggml_backend_tensor_get(gc->out_logits, gc->logits_host.data(), 0, gc->logits_host.size() * sizeof(float));

        std::vector<int> tokens, frames;
        ctc_greedy_decode(gc->logits_host.data(), V, T, gm->hparams.blank_id, tokens, frames);

        std::string text = gm->tok.decode(tokens.data(), static_cast<int>(tokens.size()));
        // BPE/SentencePiece convention: the first token's leading ▁ maps to a
        // leading space; strip a single leading space.
        if (!text.empty() && text.front() == ' ') {
            text.erase(text.begin());
        }

        gc->full_text   = text;
        gc->raw_text    = text;
        gc->has_result  = true;
        gc->result_kind = TRANSCRIBE_TIMESTAMPS_TOKEN;

        // Per-token timestamps. Each encoder frame is 1/40 s (25 Hz, hop 160
        // @ 16 kHz, 2x frame stack, 2x stem).
        gc->tokens.clear();
        gc->tokens.reserve(tokens.size());
        for (size_t i = 0; i < tokens.size(); ++i) {
            transcribe_session::TokenEntry te{};
            te.id    = tokens[i];
            te.text  = gm->tok.token(tokens[i]);
            te.t0_ms = static_cast<int64_t>(frames[i]) * 40;
            te.t1_ms = te.t0_ms + 40;
            gc->tokens.push_back(te);
        }
    }
    gc->t_decode_us = ggml_time_us() - t_dec_start;

    // PCEC second pass (punctuation / casing / minor edits). DEFAULT maps to
    // pnc=on (the reference transcribe() default is punctuate=True); OFF gives
    // the plain-CTC text; ON forces on. The PCEC reuses the session scheduler
    // (reset + alloc + compute) on its own compute context and reads back the
    // trunk hidden + CTC logits (both already computed).
    bool pnc = true;
    if (params != nullptr) {
        switch (params->pnc) {
            case TRANSCRIBE_PNC_MODE_DEFAULT:
                pnc = true;
                break;
            case TRANSCRIBE_PNC_MODE_OFF:
                pnc = false;
                break;
            case TRANSCRIBE_PNC_MODE_ON:
                pnc = true;
                break;
        }
    }
    if (pnc) {
        std::string      pcec_text;
        std::vector<int> pcec_tokens;
        const int64_t    t_pcec_start = ggml_time_us();
        if (auto st = asr4all_run_pcec(*gm, *gc, gc->dump_hidden, gc->out_logits, gc->T_enc, gc->sched, pcec_text,
                                       pcec_tokens);
            st != TRANSCRIBE_OK) {
            log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "asr4all pcec: second pass failed (%d); falling back to plain CTC text",
                    (int) st);
        } else {
            gc->full_text   = pcec_text;
            gc->result_kind = TRANSCRIBE_TIMESTAMPS_TOKEN;
        }
        gc->t_pcec_us = ggml_time_us() - t_pcec_start;
    }

    return TRANSCRIBE_OK;
}

// ── Streaming adapters (dispatch the generic session API to stream.cpp) ─────
// Parse the asr4all stream-geometry extension out of stream_params (if any).
// 0/0 out = "no request" (family defaults). Writes nothing on error.
static transcribe_status stream_geom_parse(const transcribe_stream_params * sp,
                                           int *                            out_commit,
                                           int *                            out_lookahead,
                                           int *                            out_right_ctx,
                                           const char **                    out_custom_words) {
    *out_commit                     = 0;
    *out_lookahead                  = 0;
    *out_right_ctx                  = 0;
    *out_custom_words               = nullptr;
    const transcribe_ext * family   = (sp != nullptr) ? sp->family : nullptr;
    // custom_dictionary was appended later: a caller built against the older
    // header (struct ending at right_ctx_frames) is still accepted, and the
    // field is read only when its struct carries it.
    constexpr size_t       kDictOff = offsetof(struct transcribe_asr4all_stream_ext, custom_dictionary);
    if (const transcribe_status st = transcribe_ext_check(family, TRANSCRIBE_EXT_KIND_ASR4ALL_STREAM, kDictOff);
        st != TRANSCRIBE_OK) {
        return st;
    }
    if (family != nullptr) {
        const auto * ax = reinterpret_cast<const transcribe_asr4all_stream_ext *>(family);
        *out_commit     = ax->commit_frames;
        *out_lookahead  = ax->lookahead_frames;
        *out_right_ctx  = ax->right_ctx_frames;
        *out_custom_words =
            (family->size >= kDictOff + sizeof(ax->custom_dictionary)) ? ax->custom_dictionary : nullptr;
    }
    return TRANSCRIBE_OK;
}

transcribe_status stream_validate(const transcribe_session * ctx,
                                  const transcribe_run_params *,
                                  const transcribe_stream_params * stream_params) {
    if (ctx == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    auto * s = static_cast<const Asr4allSession *>(ctx);
    auto * m = static_cast<const Asr4allModel *>(s->model);
    if (m == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    int          commit = 0, lookahead = 0, right_ctx = 0;
    const char * custom_words = nullptr;
    if (const transcribe_status st = stream_geom_parse(stream_params, &commit, &lookahead, &right_ctx, &custom_words);
        st != TRANSCRIBE_OK) {
        return st;
    }
    return asr4all_stream_validate(*m, commit, lookahead, right_ctx);
}

transcribe_status stream_begin(transcribe_session *             ctx,
                               const transcribe_run_params *    params,
                               const transcribe_stream_params * stream_params) {
    if (ctx == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    auto * s = static_cast<Asr4allSession *>(ctx);
    auto * m = static_cast<Asr4allModel *>(s->model);
    if (m == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    int          commit = 0, lookahead = 0, right_ctx = 0;
    const char * custom_words = nullptr;
    if (const transcribe_status st = stream_geom_parse(stream_params, &commit, &lookahead, &right_ctx, &custom_words);
        st != TRANSCRIBE_OK) {
        return st;
    }
    // Capture the PNC toggle so the finalize step knows whether to run the PCEC
    // second pass on the accumulated hidden + CTC (DEFAULT/ON -> punctuated,
    // OFF -> plain committed text).
    const int pnc = (params != nullptr) ? static_cast<int>(params->pnc) : TRANSCRIBE_PNC_MODE_DEFAULT;
    return asr4all_stream_begin(*s, *m, pnc, commit, lookahead, right_ctx, custom_words);
}

transcribe_status stream_feed(transcribe_session *       ctx,
                              const float *              pcm,
                              int                        n_samples,
                              transcribe_stream_update * update) {
    if (ctx == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    auto * s = static_cast<Asr4allSession *>(ctx);
    auto * m = static_cast<Asr4allModel *>(s->model);
    if (m == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    return asr4all_stream_feed(*s, *m, pcm, n_samples, update);
}

transcribe_status stream_finalize(transcribe_session * ctx, transcribe_stream_update * update) {
    if (ctx == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    auto * s = static_cast<Asr4allSession *>(ctx);
    auto * m = static_cast<Asr4allModel *>(s->model);
    if (m == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    return asr4all_stream_finalize(*s, *m, update);
}

void stream_reset(transcribe_session * ctx) {
    if (ctx == nullptr) {
        return;
    }
    auto * s = static_cast<Asr4allSession *>(ctx);
    asr4all_stream_reset(*s);
}

}  // namespace

// ── Family extension surface ───────────────────────────────────────────────
// asr4all owns one extension kind: the STREAM-slot commit geometry
// (transcribe_asr4all_stream_ext, include/transcribe/asr4all.h).
bool accepts_ext_kind(const struct transcribe_model *, transcribe_ext_slot slot, uint32_t kind) {
    return slot == TRANSCRIBE_EXT_SLOT_STREAM && kind == TRANSCRIBE_EXT_KIND_ASR4ALL_STREAM;
}

const Arch arch = {
    /*.name             =*/"asr4all",
    /*.load             =*/load,
    /*.init_context     =*/init_context,
    /*.run              =*/run,
    /*.run_batch        =*/nullptr,
    /*.stream_validate  =*/stream_validate,
    /*.stream_begin     =*/stream_begin,
    /*.stream_feed      =*/stream_feed,
    /*.stream_finalize  =*/stream_finalize,
    /*.stream_reset     =*/stream_reset,
    /*.accepts_ext_kind =*/accepts_ext_kind,
};

}  // namespace transcribe::asr4all

// ── Public extension surface (include/transcribe/asr4all.h) ─────────────────
extern "C" void transcribe_asr4all_stream_ext_init(struct transcribe_asr4all_stream_ext * p) {
    if (p == nullptr) {
        return;
    }
    std::memset(p, 0, sizeof(*p));
    p->ext.size = sizeof(*p);
    p->ext.kind = TRANSCRIBE_EXT_KIND_ASR4ALL_STREAM;
}
