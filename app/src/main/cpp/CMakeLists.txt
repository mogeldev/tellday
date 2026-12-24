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

# Sprachausgabe: articulino.cpp rechnet mit demselben ggml wie transcribe.cpp
set(ARTICULINO ${CMAKE_CURRENT_SOURCE_DIR}/articulino.cpp)
add_library(articulino STATIC
    ${ARTICULINO}/src/model.cpp ${ARTICULINO}/src/nn.cpp ${ARTICULINO}/src/audio.cpp ${ARTICULINO}/src/text.cpp
    ${ARTICULINO}/src/synth.cpp ${ARTICULINO}/src/c_api.cpp ${ARTICULINO}/src/ops_cpu.cpp)
target_include_directories(articulino PUBLIC ${ARTICULINO}/include PRIVATE ${ARTICULINO}/src ${ARTICULINO}/third_party/pocketfft)
target_compile_features(articulino PUBLIC cxx_std_17)
set_target_properties(articulino PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(articulino PUBLIC ggml)
if(ANDROID_ABI STREQUAL "arm64-v8a")
    target_sources(articulino PRIVATE articulino_cpu.cpp)
else()
    target_compile_options(articulino PRIVATE -mavx2 -mfma -mf16c) # Emulator, wie ggml
endif()

add_library(planer_voice SHARED voice.cpp tts.cpp)
target_include_directories(planer_voice PRIVATE transcribe.cpp/include)
target_link_libraries(planer_voice transcribe articulino log)
