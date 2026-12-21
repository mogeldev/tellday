cmake_minimum_required(VERSION 3.22.1)
project(planer_voice)

# Nur die Bibliothek bauen, keine Beispiele/Tests; kein System-BLAS auf Android
set(TRANSCRIBE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(TRANSCRIBE_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(TRANSCRIBE_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(TRANSCRIBE_USE_SYSTEM_BLAS OFF CACHE BOOL "" FORCE)
# Handys: ggml-cpu in mehreren Varianten bauen (dotprod, i8mm, SVE …), zur Laufzeit lädt nativeInit die schnellste passende.
# x86_64 ist nur der Emulator, dort reicht eine Variante (AVX2).
if(ANDROID_ABI STREQUAL "arm64-v8a")
    set(TRANSCRIBE_BUILD_SHARED ON CACHE BOOL "" FORCE)
    set(TRANSCRIBE_GGML_BACKEND_DL ON CACHE BOOL "" FORCE)
    set(GGML_CPU_ALL_VARIANTS ON CACHE BOOL "" FORCE)
endif()
add_subdirectory(transcribe.cpp)
if(ANDROID_ABI STREQUAL "arm64-v8a")
    target_sources(transcribe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/asr4all_stubs.cpp)
endif()

add_library(planer_voice SHARED voice.cpp)
target_include_directories(planer_voice PRIVATE transcribe.cpp/include)
target_link_libraries(planer_voice transcribe log)
