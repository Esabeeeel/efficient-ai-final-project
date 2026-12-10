#!/usr/bin/env bash
# Fetch whisper.cpp at the pinned commit from the official repository and apply the CLP-KV patch.
#
#   pi/scripts/fetch_whisper_cpp.sh [DEST]      default DEST: pi/third_party/whisper.cpp
#
# Shallow-fetches one commit (no submodules), then `git apply`s pi/patches/whisper.cpp-clpkv.patch.
# Running it again on an already patched checkout is a no-op.
set -euo pipefail
PIN=d2c6f05a46dacf663e357bcf0ed40f542a72825d
URL=${WHISPER_CPP_URL:-https://github.com/ggml-org/whisper.cpp}
pi=$(cd "$(dirname "$0")/.." && pwd)
dest=${1:-$pi/third_party/whisper.cpp}
patch=$pi/patches/whisper.cpp-clpkv.patch

if [ -d "$dest/.git" ]; then
    head=$(git -C "$dest" rev-parse HEAD)
    if [ "$head" != "$PIN" ]; then
        echo "error: $dest is at $head, expected $PIN" >&2
        exit 1
    fi
else
    if [ -e "$dest" ]; then
        echo "error: $dest exists and is not a git checkout" >&2
        exit 1
    fi
    mkdir -p "$dest"
    git -C "$dest" init -q
    git -C "$dest" remote add origin "$URL"
    git -C "$dest" fetch -q --depth 1 origin "$PIN"
    git -C "$dest" -c advice.detachedHead=false checkout -q FETCH_HEAD
fi

if git -C "$dest" apply --reverse --check "$patch" 2>/dev/null; then
    echo "patch already applied"
else
    git -C "$dest" apply --check "$patch"
    git -C "$dest" apply "$patch"
fi
echo "whisper.cpp $(git -C "$dest" rev-parse HEAD) + $(basename "$patch") in $dest"
