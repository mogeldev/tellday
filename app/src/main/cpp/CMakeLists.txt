cmake_minimum_required(VERSION 3.22.1)
project(planer_voice)

# Nur die Bibliothek bauen, keine Beispiele/Tests; kein System-BLAS auf Android
set(TRANSCRIBE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(TRANSCRIBE_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(TRANSCRIBE_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(TRANSCRIBE_USE_SYSTEM_BLAS OFF CACHE BOOL "" FORCE)
add_subdirectory(transcribe.cpp)

add_library(planer_voice SHARED voice.cpp)
target_include_directories(planer_voice PRIVATE transcribe.cpp/include)
target_link_libraries(planer_voice transcribe log)
