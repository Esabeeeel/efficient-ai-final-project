#!/usr/bin/env bash
# Bit-exact check of the NEON CLP-KV writer and both K readers (mac, tbl) against clpkv-packet-oracle.bin from the
# Release (written by our x86 reference codec, which is not part of this package: 20 K/V cache pairs, frames
# 1, 17, 65, 131, 1500 x widths 2, 3, 4, 16; 2,105,220 B, SHA-256 429e8bd4...).
#
#   pi/scripts/check_kernels.sh arm ORACLE.bin [--cross-root DIR] [--qemu QEMU]
#       build the aarch64 checker (natively on the Pi, or cross from x86-64) and run it on ORACLE.bin.
#       Cross builds run under qemu-aarch64(-static) -cpu cortex-a72; CLPKV_CROSS_SUFFIX picks the compiler (-13).
#   pi/scripts/check_kernels.sh run CHECKER ORACLE.bin
#       run an existing checker binary (for example the prebuilt clpkv-check from the release).
#
# The checker requires the writer's packets (codes, steps, means, coefficients) to match the oracle byte for byte,
# and every attention output of both readers to be within 8e-4 * (1 + |oracle|) of the FP64 oracle.
set -euo pipefail
pi=$(cd "$(dirname "$0")/.." && pwd)
mode=${1:?usage: check_kernels.sh arm|run ...}
shift
out_dir=${CLPKV_CHECK_DIR:-$pi/build-check}
mkdir -p "$out_dir"
map="-ffile-prefix-map=$pi/=pi/"

case $mode in
    arm)
        oracle=${1:?missing ORACLE.bin}
        shift
        cross_root=${CLPKV_CROSS_ROOT:-}
        suffix=${CLPKV_CROSS_SUFFIX:--13}
        qemu=""
        while [ $# -gt 0 ]; do
            case $1 in
                --cross-root) cross_root=$2; shift 2 ;;
                --qemu) qemu=$2; shift 2 ;;
                *) echo "unknown option $1" >&2; exit 2 ;;
            esac
        done
        flags=(-static -std=c++17 -O3 -ffp-contract=off -mcpu=cortex-a72 $map -I"$pi/src")
        srcs=("$pi/check/fixture.cpp" "$pi/src/writer.cpp" "$pi/src/reader.cpp")
        if [ "$(uname -m)" = aarch64 ]; then
            ${CXX:-c++} "${flags[@]}" "${srcs[@]}" -o "$out_dir/clpkv-check"
            "$out_dir/clpkv-check" "$oracle"
        else
            if [ -n "$cross_root" ]; then
                cxx=("$cross_root/usr/bin/aarch64-linux-gnu-g++$suffix" --sysroot="$cross_root")
                qemu=${qemu:-$cross_root/usr/bin/qemu-aarch64-static}
                export LD_LIBRARY_PATH="$cross_root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            else
                cxx=(aarch64-linux-gnu-g++$suffix)
                qemu=${qemu:-qemu-aarch64-static}
            fi
            "${cxx[@]}" "${flags[@]}" "${srcs[@]}" -o "$out_dir/clpkv-check"
            "$qemu" -cpu cortex-a72 "$out_dir/clpkv-check" "$oracle"
        fi
        sha256sum "$out_dir/clpkv-check"
        ;;
    run)
        checker=${1:?missing CHECKER}
        oracle=${2:?missing ORACLE.bin}
        "$checker" "$oracle"
        ;;
    *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
