#!/usr/bin/env bash
# Download the CLP-KV model files (and optionally the prebuilt aarch64 binaries) from the GitHub Release of this
# private repository with the GitHub CLI, then check every file against the release's SHA256SUMS.
#
#   scripts/download_models.sh [--dest DIR] [--tiny] [--base] [--small] [--binaries] [--repo OWNER/NAME] [--tag TAG]
#
# Default: all three models (tiny 25 MB, base 46 MB, small 145 MB) into ./models. --tiny / --base / --small pick
# models (combinable); --binaries adds clpkv-runner-aarch64, clpkv-check-aarch64 and clpkv-packet-oracle.bin.
# Requires `gh` logged in with access to the repository (gh auth login). Files already present are kept and re-checked.
set -euo pipefail
repo=${CLPKV_RELEASE_REPO:-Esabeeeel/efficient-ai-final-project}
tag=${CLPKV_RELEASE_TAG:-whisper-kvcache-models-v1}
dest=models
files=()
binaries=0
while [ $# -gt 0 ]; do
    case $1 in
        --dest) dest=$2; shift 2 ;;
        --tiny) files+=(ggml-tiny-gptq-q4_0.bin); shift ;;
        --base) files+=(ggml-base-gptq-q4_0.bin); shift ;;
        --small) files+=(ggml-small-gptq-q4_0.bin); shift ;;
        --binaries) binaries=1; shift ;;
        --repo) repo=$2; shift 2 ;;
        --tag) tag=$2; shift 2 ;;
        -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
[ ${#files[@]} -gt 0 ] || files=(ggml-tiny-gptq-q4_0.bin ggml-base-gptq-q4_0.bin ggml-small-gptq-q4_0.bin)
[ $binaries = 1 ] && files+=(clpkv-runner-aarch64 clpkv-check-aarch64 clpkv-packet-oracle.bin)

command -v gh >/dev/null || { echo "error: install the GitHub CLI (https://cli.github.com) and run gh auth login" >&2; exit 1; }
if command -v sha256sum >/dev/null; then sum=(sha256sum); else sum=(shasum -a 256); fi
mkdir -p "$dest"
gh release download "$tag" --repo "$repo" --dir "$dest" --pattern SHA256SUMS --clobber
for f in "${files[@]}"; do
    if [ ! -f "$dest/$f" ]; then
        echo "downloading $f"
        gh release download "$tag" --repo "$repo" --dir "$dest" --pattern "$f"
    fi
done
cd "$dest"
for f in "${files[@]}"; do
    want=$(awk -v f="$f" '$2 == f || $2 == "*"f {print $1}' SHA256SUMS)
    [ -n "$want" ] || { echo "error: $f is not listed in SHA256SUMS" >&2; exit 1; }
    got=$("${sum[@]}" "$f" | cut -d' ' -f1)
    if [ "$got" = "$want" ]; then echo "OK $f"; else echo "SHA-256 MISMATCH $f (delete it and run again)" >&2; exit 1; fi
done
case " ${files[*]} " in *" clpkv-runner-aarch64 "*) chmod +x clpkv-runner-aarch64 clpkv-check-aarch64 ;; esac
