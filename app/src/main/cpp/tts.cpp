// JNI-Brücke zu articulino.cpp (Apache 2.0) für app.planer.Tts.
#include <jni.h>
#include <vector>
#include "articulino.h"

static void throwIo(JNIEnv *env) {
    env->ThrowNew(env->FindClass("java/io/IOException"), articulino_last_error());
}

// Vorher muss Voice.nativeInit gelaufen sein.
extern "C" JNIEXPORT jlong JNICALL
Java_app_planer_Tts_nativeOpen(JNIEnv *env, jobject, jstring path, jint threads) {
    const char *p = env->GetStringUTFChars(path, nullptr);
    articulino_params params = articulino_default_params();
    params.n_threads = threads;
    articulino_context *ctx = articulino_load(p, &params);
    env->ReleaseStringUTFChars(path, p);
    if (!ctx) throwIo(env);
    return reinterpret_cast<jlong>(ctx);
}

extern "C" JNIEXPORT void JNICALL
Java_app_planer_Tts_nativeClose(JNIEnv *, jobject, jlong handle) {
    articulino_free(reinterpret_cast<articulino_context *>(handle));
}

extern "C" JNIEXPORT void JNICALL
Java_app_planer_Tts_nativeVoice(JNIEnv *env, jobject, jlong handle, jfloatArray pcm, jint rate) {
    std::vector<float> v(env->GetArrayLength(pcm));
    env->GetFloatArrayRegion(pcm, 0, (jsize) v.size(), v.data());
    if (articulino_set_voice(reinterpret_cast<articulino_context *>(handle), v.data(), v.size(), rate)) throwIo(env);
}

static int append(const float *samples, size_t n, const char *, void *user) {
    auto *all = static_cast<std::vector<float> *>(user);
    all->insert(all->end(), samples, samples + n);
    return 0;
}

// Text als UTF-8-Bytes: GetStringUTFChars lieferte "modified UTF-8".
extern "C" JNIEXPORT jfloatArray JNICALL
Java_app_planer_Tts_nativeSay(JNIEnv *env, jobject, jlong handle, jbyteArray utf8, jboolean english) {
    std::vector<char> text(env->GetArrayLength(utf8) + 1);
    env->GetByteArrayRegion(utf8, 0, (jsize) text.size() - 1, reinterpret_cast<jbyte *>(text.data()));
    std::vector<float> all;
    articulino_options options = articulino_default_options();
    options.language = english ? ARTICULINO_LANG_EN : ARTICULINO_LANG_DE;
    options.speed = 1.25f; // normales Tempo klingt im Gespräch zu langsam
    if (articulino_say(reinterpret_cast<articulino_context *>(handle), text.data(), &options, append, &all)) {
        throwIo(env);
        return nullptr;
    }
    jfloatArray out = env->NewFloatArray((jsize) all.size());
    env->SetFloatArrayRegion(out, 0, (jsize) all.size(), all.data());
    return out;
}
