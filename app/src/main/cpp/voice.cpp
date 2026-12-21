// JNI-Brücke zu transcribe.cpp (MIT) für app.planer.Voice.
#include <jni.h>
#include <cstring>
#include "transcribe.h"

static void throwIo(JNIEnv *env, const char *msg) {
    env->ThrowNew(env->FindClass("java/io/IOException"), msg);
}

// Einmal nach dem Laden: wählt die schnellste CPU-Variante aus dem Bibliotheks-Ordner der App.
extern "C" JNIEXPORT void JNICALL
Java_app_planer_Voice_nativeInit(JNIEnv *env, jobject, jstring libDir) {
    const char *dir = env->GetStringUTFChars(libDir, nullptr);
    transcribe_status st = transcribe_init_backends(dir);
    env->ReleaseStringUTFChars(libDir, dir);
    if (st != TRANSCRIBE_OK) throwIo(env, transcribe_status_string(st));
}

extern "C" JNIEXPORT jlong JNICALL
Java_app_planer_Voice_nativeOpen(JNIEnv *env, jobject, jstring path) {
    const char *p = env->GetStringUTFChars(path, nullptr);
    transcribe_session *s = nullptr;
    transcribe_status st = transcribe_open(p, nullptr, nullptr, &s);
    env->ReleaseStringUTFChars(path, p);
    if (st != TRANSCRIBE_OK) {
        throwIo(env, transcribe_status_string(st));
        return 0;
    }
    return reinterpret_cast<jlong>(s);
}

extern "C" JNIEXPORT void JNICALL
Java_app_planer_Voice_nativeClose(JNIEnv *, jobject, jlong handle) {
    transcribe_close(reinterpret_cast<transcribe_session *>(handle));
}

// Liefert UTF-8-Bytes statt jstring: NewStringUTF erwartet "modified UTF-8" und bricht bei 4-Byte-Zeichen.
extern "C" JNIEXPORT jbyteArray JNICALL
Java_app_planer_Voice_nativeRun(JNIEnv *env, jobject, jlong handle, jfloatArray pcm, jstring language) {
    auto *s = reinterpret_cast<transcribe_session *>(handle);
    jsize n = env->GetArrayLength(pcm);
    jfloat *samples = env->GetFloatArrayElements(pcm, nullptr);
    const char *lang = env->GetStringUTFChars(language, nullptr);

    transcribe_run_params params;
    transcribe_run_params_init(&params);
    params.language = lang; // z. B. "de,en": Erkennung nur zwischen diesen Sprachen

    transcribe_status st = transcribe_run(s, samples, n, &params);
    env->ReleaseStringUTFChars(language, lang);
    env->ReleaseFloatArrayElements(pcm, samples, JNI_ABORT);
    if (st != TRANSCRIBE_OK) {
        throwIo(env, transcribe_status_string(st));
        return nullptr;
    }
    const char *text = transcribe_full_text(s);
    jsize len = text ? (jsize) strlen(text) : 0;
    jbyteArray out = env->NewByteArray(len);
    if (len > 0) env->SetByteArrayRegion(out, 0, len, reinterpret_cast<const jbyte *>(text));
    return out;
}
