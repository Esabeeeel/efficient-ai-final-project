#!/usr/bin/env bash
# Configure and build clpkv-runner.
#
#   pi/scripts/build.sh native          on the Raspberry Pi (aarch64): NEON CLP-KV kernels, ggml with -mcpu=native
#   pi/scripts/build.sh aarch64-cross   on x86-64 Linux: static aarch64 binary for 64-bit Raspberry Pi OS
#
# Options:
#   --whisper DIR     patched whisper.cpp tree (default pi/third_party/whisper.cpp, see fetch_whisper_cpp.sh)
#   --build DIR       build directory (default pi/build-<target>)
#   --static          link statically (default for aarch64-cross)
#   --dynamic         link dynamically (default for native)
#   --mcpu CPU        -mcpu for the CLP-KV kernels on aarch64 (default cortex-a72; cortex-a76 for a Pi 5 only build)
#   --cross-root DIR  sysroot of an unpacked aarch64 cross toolchain (aarch64-cross only)
#   --cross-suffix S  version suffix of the cross compiler, aarch64-linux-gnu-g++<S> (default -13)
#   --cmake PATH      cmake executable (default: cmake on PATH)
#   --jobs N          parallel build jobs (default: nproc)
# The binary is <build>/clpkv-runner.
set -euo pipefail
pi=$(cd "$(dirname "$0")/.." && pwd)
target=${1:?usage: build.sh native|aarch64-cross [options]}
shift
whisper=$pi/third_party/whisper.cpp
build=""
link=""
mcpu=cortex-a72
cross_root=${CLPKV_CROSS_ROOT:-}
suffix=-13
cmake=${CMAKE:-cmake}
jobs=$(nproc)
while [ $# -gt 0 ]; do
    case $1 in
        --whisper) whisper=$2; shift 2 ;;
        --build) build=$2; shift 2 ;;
        --static) link=static; shift ;;
        --dynamic) link=dynamic; shift ;;
        --mcpu) mcpu=$2; shift 2 ;;
        --cross-root) cross_root=$2; shift 2 ;;
        --cross-suffix) suffix=$2; shift 2 ;;
        --cmake) cmake=$2; shift 2 ;;
        --jobs) jobs=$2; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
whisper=$(cd "$whisper" && pwd)
build=${build:-$pi/build-$target}
mkdir -p "$build"
build=$(cd "$build" && pwd)

opts=(-DWHISPER_SRC="$whisper" -DCLPKV_ARM_CPU="$mcpu" -DCMAKE_BUILD_TYPE=Release
      -DGGML_LLAMAFILE=OFF -DGGML_BLAS=OFF -DGGML_BACKEND_DL=OFF)
case $target in
    native)
        [ "$(uname -m)" = aarch64 ] || { echo "native builds are for aarch64 hosts; use aarch64-cross" >&2; exit 2; }
        link=${link:-dynamic}
        cxx=${CXX:-c++}
        ;;
    aarch64-cross)
        link=${link:-static}
        opts+=(-DCMAKE_TOOLCHAIN_FILE="$pi/cmake/aarch64-linux-gnu.cmake" -DCLPKV_CROSS_SUFFIX="$suffix")
        if [ -n "$cross_root" ]; then
            cross_root=$(cd "$cross_root" && pwd)
            opts+=(-DCLPKV_CROSS_ROOT="$cross_root")
            cxx="$cross_root/usr/bin/aarch64-linux-gnu-g++$suffix --sysroot=$cross_root"
            # binutils unpacked from the Ubuntu .deb next to the compiler need their host libraries
            export LD_LIBRARY_PATH="$cross_root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        else
            cxx=aarch64-linux-gnu-g++$suffix
        fi
        ;;
    *) echo "unknown target $target (native or aarch64-cross)" >&2; exit 2 ;;
esac

# Keep absolute build paths out of the binary (__FILE__ in assertion messages).
map="-ffile-prefix-map=$pi/=pi/ -ffile-prefix-map=$whisper/=whisper.cpp/ -ffile-prefix-map=$build/=build/"
opts+=(-DCMAKE_C_FLAGS="$map" -DCMAKE_CXX_FLAGS="$map")
if [ "$link" = static ]; then
    # A static libgomp avoids a runtime dependency on the build host's OpenMP library.
    gomp=$($cxx -print-file-name=libgomp.a)
    opts+=(-DCMAKE_EXE_LINKER_FLAGS=-static -DOpenMP_gomp_LIBRARY="$gomp")
fi

"$cmake" -S "$pi" -B "$build" "${opts[@]}"
"$cmake" --build "$build" --parallel "$jobs" --target clpkv-runner
ls -l "$build/clpkv-runner"
if command -v file >/dev/null; then file "$build/clpkv-runner"; fi
sha256sum "$build/clpkv-runner"
