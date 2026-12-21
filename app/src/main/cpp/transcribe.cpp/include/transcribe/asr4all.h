/*
 * include/transcribe/asr4all.h - asr4all-family public extension surface.
 *
 * Includes transcribe.h; safe to include in C or C++ TUs. Holds:
 *   - the asr4all streaming commit-geometry extension (commit/lookahead
 *     window shape for the streaming session).
 *
 * The geometry selects the operating point of the streaming decoder:
 * how much committed audio each encoder window decodes (commit_frames)
 * and how much future audio the window carries past the commit point
 * (lookahead_frames, which IS the user-perceived latency). Bigger
 * commits amortize the per-commit work — attention over the
 * left-context band is paid once per commit, not per frame — at the
 * cost of commit cadence.
 *
 * The extension applies to the STREAM slot only; pointing it at
 * transcribe_run_params::family is rejected with
 * TRANSCRIBE_ERR_INVALID_ARG. Probe via
 * transcribe_model_accepts_ext_kind(model, TRANSCRIBE_EXT_SLOT_STREAM,
 * TRANSCRIBE_EXT_KIND_ASR4ALL_STREAM) before passing it.
 *
 * The FourCC kind is reserved in docs/extension-kinds.md.
 */

#ifndef TRANSCRIBE_ASR4ALL_H
#define TRANSCRIBE_ASR4ALL_H

#include "transcribe.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 'AS4S' little-endian = 0x53345341 */
#define TRANSCRIBE_EXT_KIND_ASR4ALL_STREAM 0x53345341u

/*
 * asr4all streaming commit geometry. Reached via
 * transcribe_stream_params::family. NULL family (or a zeroed field)
 * selects the model's DEFAULT TIER, read from the GGUF (stt.asr4all.tier.*
 * + default_tier). Units throughout are 25-Hz encoder frames; 1 frame =
 * 40 ms of 16 kHz audio.
 *
 * 0 means "default for this field", but the three fields are NOT
 * independent. lookahead_frames is DETERMINED by right_ctx_frames:
 *
 *     lookahead = right_ctx * n_superblocks + the trunk's FIR right span
 *
 * which is the exactness minimum — the number of future frames the stack
 * must hold before a committed frame's output is final. So
 * {commit_frames=256, right_ctx_frames=32, lookahead_frames=0} gets the
 * lookahead THAT right context needs (130 on asr4all-s, 162 on -m), not
 * the default tier's. Leave lookahead_frames at 0 unless you have a
 * specific reason; an explicit value below the minimum is REJECTED rather
 * than clamped, because a clamp costs accuracy invisibly.
 *
 * A tier IS a (commit_frames, right_ctx_frames) pair. To run one, set
 * those two and leave lookahead_frames zero.
 *
 * Units: 25-Hz encoder frames (the model's native frame rate).
 *   commit_frames    >= 1 audio committed per window. Commit cadence
 *                     = commit_frames * 40 ms.
 *   lookahead_frames >= 0 future frames in the band past the commit
 *                     point. Latency = lookahead_frames * 40 ms.
 *   right_ctx_frames >= 0 future frames a committed frame may attend to
 *                     directly in the MHSA mask (the reference's sliding-
 *                     mask "right" depth). This is the accuracy/latency
 *                     dial: committed word boundaries and segmentation
 *                     improve with more right context, and the lookahead
 *                     it requires — hence the latency — grows with it.
 *
 * The six release tiers (rel-2026-09-07; left context 100 frames on both
 * models). Lookahead and therefore latency depend on the model, because
 * the derivation multiplies right_ctx by the superblock count:
 *
 *   tier            commit  right   -s lookahead / latency   -m lookahead / latency
 *   stream_c16r4        16      4        18 /   720 ms            22 /   880 ms   <- default
 *   stream_c32r8        32      8        34 /  1360 ms            42 /  1680 ms
 *   stream_c64r16       64     16        66 /  2640 ms            82 /  3280 ms
 *   stream_c128r24     128     24        98 /  3920 ms           122 /  4880 ms
 *   stream_c256r32     256     32       130 /  5200 ms           162 /  6480 ms
 *   stream_c512r8      512      8        34 /  1360 ms            42 /  1680 ms
 *
 * c512r8 is the throughput tier: a large commit amortizes the per-window
 * work while a small right context keeps latency low.
 *
 * Validation (checked by transcribe_stream_begin before the session
 * mutates): a non-zero field must be in range, and the window width
 * commit_frames + lookahead_frames (with defaults substituted for
 * zero fields) must not exceed 1024 frames (~41 s of audio per
 * window) — beyond that the per-window attention workspace is
 * unreasonably large. Violations return
 * TRANSCRIBE_ERR_INVALID_ARG and leave the session untouched.
 *
 * Numerics: the geometry changes which frames share a band, what they
 * attend to, and when they commit, so the decoded text at a non-default
 * geometry is not byte-identical to the default. The default (all
 * fields 0) reproduces the validated reference numerics.
 *
 * Pointer lifetime: the library copies the fields into session state
 * before transcribe_stream_begin returns.
 */
struct transcribe_asr4all_stream_ext {
    struct transcribe_ext ext;

    int32_t commit_frames;    /* 0 = the model's default tier */
    int32_t lookahead_frames; /* 0 = derived from right_ctx_frames (preferred) */
    int32_t right_ctx_frames; /* 0 = the model's default tier */

    /* Personal dictionary for word spotting: a \n-separated list of words or
     * phrases. NULL or "" disables it, and then the decode is exactly what it
     * was. The text is copied at stream_begin, so the pointer only has to live
     * for that call; it is re-tokenized only when it changes between streams.
     *
     * The spotter scans the committed CTC log-probs against a trie of the
     * entries and, where an entry explains a stretch of frames nearly as well as
     * the argmax did, writes its pieces over those frames before the collapse.
     * On a GGUF whose refiner has the keep input (stt.asr4all.pcec.keep_input),
     * spliced tokens reach PCEC marked keep, so the second pass does not undo
     * them.
     * (Not on the whole-utterance PCEC fallback -- a GGUF without the streaming
     * rung map, or ASR4ALL_PCEC_WHOLE=1 -- which re-derives ids from the raw
     * CTC: there the punctuated text does not carry the splices; raw_text does.)
     *
     * Entries are trimmed; blank lines are ignored. An entry the trunk BPE
     * cannot spell (digits, accents), longer than 32 pieces, or a duplicate
     * after lowercasing is skipped. More than 10000 entries makes stream_begin
     * fail with TRANSCRIBE_ERR_INVALID_ARG (the session is left as it was); a
     * GGUF without stt.asr4all.bpe_merges fails a non-empty dictionary with
     * TRANSCRIBE_ERR_UNSUPPORTED_VARIANT.
     *
     * The cost is latency, not compute: frames are held while a dictionary word
     * could still rewrite them (mean ~0.1 s, bounded at 150 frames), and
     * committed text arrives that much later. A tail-decode poll previews the
     * held frames as the plain decode heard them. Defaults are tuned for 10 to
     * 1000 entries. */
    const char * custom_dictionary;
};

/*
 * Fills ext.size/kind and the family defaults (all fields 0).
 */
TRANSCRIBE_API void transcribe_asr4all_stream_ext_init(struct transcribe_asr4all_stream_ext * ext);

#ifdef __cplusplus
}
#endif

#endif /* TRANSCRIBE_ASR4ALL_H */
