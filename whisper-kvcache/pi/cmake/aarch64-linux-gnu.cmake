# Cross-compile for 64-bit Raspberry Pi OS (aarch64) from an x86-64 Linux host.
#   cmake -DCMAKE_TOOLCHAIN_FILE=pi/cmake/aarch64-linux-gnu.cmake [-DCLPKV_CROSS_ROOT=<dir>] ...
# CLPKV_CROSS_ROOT (or the environment variable of the same name) is an optional sysroot: the directory into which
# the Ubuntu cross packages were unpacked (see scripts/build.sh). Leave it empty for a system-wide cross toolchain.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

if(NOT DEFINED CLPKV_CROSS_ROOT AND DEFINED ENV{CLPKV_CROSS_ROOT})
    set(CLPKV_CROSS_ROOT "$ENV{CLPKV_CROSS_ROOT}")
endif()
set(CLPKV_CROSS_ROOT "${CLPKV_CROSS_ROOT}" CACHE PATH "optional sysroot with the aarch64 cross toolchain")
# Version suffix of the compiler executables: aarch64-linux-gnu-g++${CLPKV_CROSS_SUFFIX}.
if(NOT DEFINED CLPKV_CROSS_SUFFIX)
    set(CLPKV_CROSS_SUFFIX "-13")
endif()
list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES CLPKV_CROSS_ROOT CLPKV_CROSS_SUFFIX)
if(CLPKV_CROSS_ROOT)
    set(CMAKE_SYSROOT "${CLPKV_CROSS_ROOT}")
    set(CMAKE_C_COMPILER "${CLPKV_CROSS_ROOT}/usr/bin/aarch64-linux-gnu-gcc${CLPKV_CROSS_SUFFIX}")
    set(CMAKE_CXX_COMPILER "${CLPKV_CROSS_ROOT}/usr/bin/aarch64-linux-gnu-g++${CLPKV_CROSS_SUFFIX}")
    set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
    set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
    set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
    set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
else()
    set(CMAKE_C_COMPILER "aarch64-linux-gnu-gcc${CLPKV_CROSS_SUFFIX}")
    set(CMAKE_CXX_COMPILER "aarch64-linux-gnu-g++${CLPKV_CROSS_SUFFIX}")
endif()
