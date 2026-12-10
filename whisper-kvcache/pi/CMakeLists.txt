cmake_minimum_required(VERSION 3.16)
project(clpkv LANGUAGES C CXX)

# whisper.cpp at d2c6f05a46dacf663e357bcf0ed40f542a72825d with patches/whisper.cpp-clpkv.patch applied
# (scripts/fetch_whisper_cpp.sh prepares it).
set(WHISPER_SRC "" CACHE PATH "patched whisper.cpp source tree")
# -mcpu for the CLP-KV NEON writer/reader: cortex-a72 (Pi 4B, what we measured) also runs on cortex-a76 (Pi 5).
set(CLPKV_ARM_CPU "cortex-a72" CACHE STRING "-mcpu for pi/src/writer.cpp and pi/src/reader.cpp on aarch64")

if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    message(FATAL_ERROR "the CLP-KV kernels are aarch64 NEON code: build on the Pi or cross-compile "
                        "(scripts/build.sh aarch64-cross)")
endif()
if(NOT EXISTS "${WHISPER_SRC}/src/whisper.cpp")
    message(FATAL_ERROR "set -DWHISPER_SRC=<patched whisper.cpp tree> (see scripts/fetch_whisper_cpp.sh)")
endif()
file(STRINGS "${WHISPER_SRC}/src/whisper.cpp" clpkv_hook REGEX "pi_s1::Window pi_cross")
if(NOT clpkv_hook)
    message(FATAL_ERROR "${WHISPER_SRC} is not patched with patches/whisper.cpp-clpkv.patch")
endif()

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_SERVER OFF CACHE BOOL "" FORCE)
add_subdirectory("${WHISPER_SRC}" whisper)

set(CLPKV_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_include_directories(whisper PRIVATE "${CLPKV_SRC}")
target_sources(whisper PRIVATE "${CLPKV_SRC}/writer.cpp" "${CLPKV_SRC}/reader.cpp")
set_source_files_properties("${CLPKV_SRC}/writer.cpp" "${CLPKV_SRC}/reader.cpp" TARGET_DIRECTORY whisper
    PROPERTIES COMPILE_OPTIONS "-O3;-mcpu=${CLPKV_ARM_CPU};-ffp-contract=off;-fno-fast-math")

add_executable(clpkv-runner "${CMAKE_CURRENT_SOURCE_DIR}/runner/clpkv-runner.cpp")
target_compile_features(clpkv-runner PRIVATE cxx_std_17)
target_link_libraries(clpkv-runner PRIVATE whisper ggml-cpu)
target_link_options(clpkv-runner PRIVATE -Wl,--gc-sections)
