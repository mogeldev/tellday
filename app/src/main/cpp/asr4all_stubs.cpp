// Nur arm64: Die Modellfamilie asr4all (nutzt Tellday nicht) ruft fünf ggml-cpu-Funktionen direkt auf. Dort wird ggml-cpu
// aber erst zur Laufzeit geladen, und libtranscribe.so ließe sich nicht linken. "false" schaltet diese Stellen ab.
// shortcut: asr4all-Modelle liefen so ohne eigenen Thread-Pool, bei Bedarf wie in arch/parakeet/decoder.cpp auflösen
#define HIDDEN extern "C" __attribute__((visibility("hidden")))
HIDDEN bool ggml_backend_is_cpu(void *) { return false; }
HIDDEN void ggml_backend_cpu_set_n_threads(void *, int) {}
HIDDEN void ggml_backend_cpu_set_threadpool(void *, void *) {}
HIDDEN void *ggml_threadpool_new(void *) { return nullptr; }
HIDDEN void ggml_threadpool_free(void *) {}
