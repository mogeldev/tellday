// arch/asr4all/capabilities.cpp - asr4all capability defaults.
//
// Family-default capabilities applied before transcribe::read_capability_kv
// runs. KV present in the GGUF overrides; KV absent leaves the default in
// place. See arch/gigaam/capabilities.cpp for the pattern.

#include "asr4all.h"
#include "transcribe-arch.h"

namespace transcribe::asr4all {

void apply_family_invariants(transcribe_model & model) {
    transcribe_capabilities & caps = model.caps;

    // The mel frontend is a fixed 16 kHz bank (hop 160, 16 kHz sample rate).
    // The CLI rejects non-16 kHz audio at load time.
    caps.native_sample_rate = 16000;

    // No translate head on the asr4all CTC model.
    caps.supports_translate = false;

    // The cached chunk-inference streaming session (stream.cpp) is available.
    caps.supports_streaming = true;

    // The plain-CTC head emits one label per encoder frame; greedy collapse
    // (drop repeats, drop blank) yields one token per collapsed run. The
    // finest honest timestamp resolution is per-token (25 ms per frame).
    caps.max_timestamp_kind = TRANSCRIBE_TIMESTAMPS_TOKEN;

    // Cancellation is honored at the top of each run() so callers can
    // short-circuit a long audio. No initial-prompt / temperature fallback /
    // long-form chunker; those belong to autoregressive families.
    transcribe::set_feature(&model, TRANSCRIBE_FEATURE_CANCELLATION, true);

    // PCEC second pass (punctuation / casing / minor edits) is available. The
    // offline run() applies it by default (pnc=on, matching the reference
    // transcribe(punctuate=True) default); TRANSCRIBE_PNC_MODE_OFF selects the
    // plain-CTC text.
    transcribe::set_feature(&model, TRANSCRIBE_FEATURE_PNC, true);
}

}  // namespace transcribe::asr4all
