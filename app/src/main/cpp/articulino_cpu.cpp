// Nur arm64: Articulino ruft ggml-cpu direkt auf. Dort wird ggml-cpu aber erst zur Laufzeit geladen (nativeInit wählt die
// schnellste Variante), also leitet diese Datei die Aufrufe an die geladene Bibliothek weiter.
#include "ggml-backend.h"
#define HIDDEN extern "C" __attribute__((visibility("hidden")))

template <class F> static F cpu(const char *name) {
    return (F) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)), name);
}
HIDDEN ggml_backend_t ggml_backend_cpu_init() { return ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr); }
HIDDEN void ggml_backend_cpu_set_n_threads(ggml_backend_t b, int n) { cpu<void (*)(ggml_backend_t, int)>("ggml_backend_set_n_threads")(b, n); }
HIDDEN void ggml_backend_cpu_set_threadpool(ggml_backend_t b, void *p) { cpu<void (*)(ggml_backend_t, void *)>("ggml_backend_cpu_set_threadpool")(b, p); }
HIDDEN void *ggml_threadpool_new(void *params) { return cpu<void *(*)(void *)>("ggml_threadpool_new")(params); }
HIDDEN void ggml_threadpool_free(void *p) { cpu<void (*)(void *)>("ggml_threadpool_free")(p); }
