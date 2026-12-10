# CLP-KV: a compressed cross-attention KV cache for Whisper on the Raspberry Pi

CLP-KV (closed-loop predictive quantization of the KV cache) shrinks the cross-attention K/V cache of Whisper's
decoder to 2, 3 or 4 bits per value and computes attention directly on the compressed codes. This directory holds the
C++/NEON implementation on top of whisper.cpp, the scripts to build and run it on a Raspberry Pi, the per-model plan
files, and a PyTorch reference of the quantizer for accuracy experiments. The model files and prebuilt aarch64
binaries are attached to the GitHub Release `whisper-kvcache-models-v1`.

## How it works

For every 30 s window the encoder output is projected once per decoder layer into cross-attention keys and values
(1500 frames x heads x 64 channels); the decoder reads this cache at every generated token. Adjacent frames are
strongly correlated, so CLP-KV stores prediction residuals instead of values:

- **Write (once per window).** Each head has one scalar `a` (and an error-feedback gain `c`) from the plan file.
  Frame `t` is predicted as `a` times the *reconstruction* of frame `t-1`; only the residual is quantized, with a
  uniform per-channel step proportional to the residual's standard deviation (`kappa` sets the clipping range).
  The quantization error is fed back into the next frame. The cache keeps the 2/3/4-bit codes as bit planes plus a
  FP16 step per channel (and the FP16 channel mean for V). The loop is closed: the encoder-side state is exactly
  what the reader will reconstruct, so errors do not accumulate.
- **Read (every decoding step).** The cache is never expanded back to FP16. Because the reconstruction is a linear
  recursion, the attention score of frame `t` is `score[t] = a * score[t-1] + q . residual[t]`, and the value output
  is a weighted sum of residual codes with weights from a backward recursion over the softmax probabilities. On ARM
  there are two K readers: `mac` (NEON multiply-accumulate on unpacked codes) and `tbl` (NEON table lookup on the
  bit planes: per head and query, 16 four-channel partial-sum tables are built once and indexed by 4-bit groups).
- **FP16 mode.** A plan with 16 bits on every side (`fp16.kvp`) runs the same graph nodes with an uncompressed FP16
  cache. It is the reference point for the numbers below.

In the code CLP-KV is called S1 (`pi_s1` namespace, `s1-*.inc` files).

## Contents

| Path | What it is |
|---|---|
| `pi/src/` | CLP-KV writer (`writer.cpp`) and readers (`reader.cpp`) in C++/NEON for aarch64, the whisper.cpp graph nodes (`graph.h`), the plan loader (`clpkv-plan.h`) and the cache layout (`s1-*.inc`) |
| `pi/patches/whisper.cpp-clpkv.patch` | The patch to whisper.cpp `d2c6f05a46dacf663e357bcf0ed40f542a72825d`: replaces the cross-attention cache write and read with the CLP-KV nodes when a plan is given, skips allocating the FP16 cross cache, adds `whisper_set_audio_ctx()` and per-node clocks |
| `pi/runner/clpkv-runner.cpp` | Command-line runner: greedy decoding of raw PCM files, token trace, per-step and per-node timings, peak RSS |
| `pi/CMakeLists.txt`, `pi/cmake/` | Build of the runner against the patched whisper.cpp; aarch64 cross toolchain file |
| `pi/scripts/` | `fetch_whisper_cpp.sh`, `build.sh`, `check_kernels.sh`, `transcribe.py`, `bench.py`, `fetch_bench_audio.py`, `board_info.sh`, `clpkv_tools.py` (helpers, standard library only) |
| `pi/plans/` | Plan files (`.kvp`, a few hundred bytes each) for the three release models, and `plans.json` binding each plan to its model's SHA-256 |
| `pi/policy/en-transcribe-greedy.i32` | Decoding policy read by the runner: English, transcribe, no timestamps, greedy, at most 200 tokens, Whisper's default token suppression |
| `pi/check/fixture.cpp` | Kernel test: checks the NEON writer and both readers against `clpkv-packet-oracle.bin` from the Release |
| `pi/bench/utterances.json` | The 33 benchmark utterances we timed on the Pi: corpus, split, id, length, SHA-256 of the PCM (audio not included) |
| `eval/clpkv_torch.py` | PyTorch reference of the CLP-KV writer and reconstruction, with hooks for Hugging Face Whisper (simulated quantization for WER) |
| `eval/transcribe_hf.py` | Example: transcribe WAV files with `openai/whisper-tiny` with and without CLP-KV |
| `eval/plans/whisper-tiny/` | Plans for `openai/whisper-tiny` (fitted on its F16 conversion) |
| `scripts/download_models.sh` | Downloads the Release files with `gh` and checks their SHA-256 |

## Models (Release `whisper-kvcache-models-v1`)

| Release file | Model | Size | SHA-256 | Plans |
|---|---|---:|---|---|
| `ggml-tiny-gptq-q4_0.bin` | Whisper tiny (multilingual), 4-bit GPTQ weights with group size 32, stored in whisper.cpp's Q4_0 format (runs on the stock Q4_0 kernels) | 25,321,834 B | `ec15db16ea177f85c32341ab2767ede07237ffff77881639834e3ce75c134651` | `pi/plans/tiny-gptq-q4_0/` |
| `ggml-base-gptq-q4_0.bin` | Whisper base (multilingual), same format. **Not measured on a Raspberry Pi** (see below) | 46,471,066 B | `fddb6e5b3095467d1e943ec3459264cd1ec157473a53b34bd5b5404939b7de94` | `pi/plans/base-gptq-q4_0/` |
| `ggml-small-gptq-q4_0.bin` | Whisper small (multilingual), same format | 145,458,032 B | `4e7eff4be8240043f4d4e44142970dfe9d6381248de961eda7cbd2b5ac841263` | `pi/plans/small-gptq-q4_0/` |
| `clpkv-runner-aarch64` | Prebuilt `clpkv-runner`, static aarch64 (64-bit Raspberry Pi OS) | | see `SHA256SUMS` | |
| `clpkv-check-aarch64` | Prebuilt kernel test (`pi/check/fixture.cpp`), static aarch64 | | see `SHA256SUMS` | |
| `clpkv-packet-oracle.bin` | Expected output of the kernel test, generated by our x86 reference implementation of the codec (not part of this package) | 2,105,220 B | `429e8bd432654212ccbcbdc0fce2e972233c8b1cfef23ad97e12d24950264e6f` | |

Each model has four plans: `clpkv-2bit.kvp`, `clpkv-3bit.kvp`, `clpkv-4bit.kvp` (K and V at that width) and
`fp16.kvp`. A plan was fitted for one model file; `transcribe.py` and `bench.py` pick it by the model's SHA-256 from
`pi/plans/plans.json`. The runner itself only checks the plan's own SHA-256 and its layer/head shape.

All three models' CLP-KV plans were fitted the same way, on that model file with whisper.cpp on CPU: the per-head
coefficients `a` from 128 calibration utterances (seed 0, from our LibriSpeech train-clean-100 calibration pool),
`c = 0.5`, and `kappa` chosen from {2, 3, 4} by the smallest summed logit KL divergence against the FP16 cache on the
first 8 calibration prefixes. The chosen `kappa` is 3 at 2 bits and 4 at 3 and 4 bits for tiny, base and small.
The `fp16.kvp` plans depend only on the model's layer and head counts. The base `fp16.kvp` was generated with the
same code as the tiny and small ones, which it reproduces byte for byte.

**Whisper base was not measured on a Raspberry Pi.** Its plans and the prebuilt runner were checked functionally
under QEMU (Cortex-A72); the reference numbers below are for tiny and small only.

```bash
scripts/download_models.sh                     # all three models into ./models, about 217 MB (needs: gh auth login)
scripts/download_models.sh --base              # one model: --tiny 25 MB, --base 46 MB, --small 145 MB (combinable)
scripts/download_models.sh --tiny --binaries   # tiny model + prebuilt binaries + kernel test oracle (+ 9 MB)
```

## Running on a Raspberry Pi

Requirements: a 64-bit OS (aarch64; we used Raspberry Pi OS 12 "Bookworm"), Python 3.8+, and for source builds
`git`, `cmake` (3.16+) and a C++17 compiler (`sudo apt install git cmake g++`). Our builds used GCC 13.3; the code
also compiles with GCC 12.4 (Bookworm ships GCC 12.2), checked by cross-compiling.

**We measured on a Raspberry Pi 4 Model B** (4x Cortex-A72, 1.5 GHz). The code targets any 64-bit ARMv8-A core and
should run unchanged on a **Raspberry Pi 5** (Cortex-A76), but we have not run it there and every timing will
differ: a native build on the Pi 5 lets ggml use the A76's dot-product and FP16 instructions, so the encoder and
weight matrix products get faster, and the balance between the `mac` and `tbl` readers may move.

### Option A: prebuilt binary

```bash
scripts/download_models.sh --tiny --binaries
curl -LO https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav
python3 pi/scripts/transcribe.py --runner models/clpkv-runner-aarch64 \
    --model models/ggml-tiny-gptq-q4_0.bin --mode clpkv-2bit --reader tbl jfk.wav
```

The binary is statically linked (no runtime dependencies). It was cross-compiled from `pi/` exactly as in option C,
with CLP-KV kernels for `-mcpu=cortex-a72` and generic ARMv8-A whisper.cpp/ggml code.

### Option B: build on the Pi

```bash
pi/scripts/fetch_whisper_cpp.sh     # official whisper.cpp at d2c6f05 + pi/patches/whisper.cpp-clpkv.patch
pi/scripts/build.sh native          # -> pi/build-native/clpkv-runner  (ggml built with -mcpu=native)
pi/scripts/build.sh native --mcpu cortex-a76 --build pi/build-pi5   # optional: tune the CLP-KV kernels for a Pi 5
```

`fetch_whisper_cpp.sh` shallow-fetches the pinned commit from https://github.com/ggml-org/whisper.cpp into
`pi/third_party/whisper.cpp` and applies the patch with `git apply`; nothing else from whisper.cpp is changed.

### Option C: cross-compile on x86-64 Linux

```bash
sudo apt install g++-13-aarch64-linux-gnu qemu-user-static    # Ubuntu 24.04; any aarch64 g++ 13 works
pi/scripts/fetch_whisper_cpp.sh
pi/scripts/build.sh aarch64-cross   # -> pi/build-aarch64-cross/clpkv-runner (static)
```

Without root, the Ubuntu packages can be unpacked with `apt-get download` + `dpkg -x DEB DIR` and passed as
`--cross-root DIR`. The CLP-KV kernels are aarch64 NEON code; there is no native x86 build. On an x86-64 host the
aarch64 binary can be tried under QEMU with `transcribe.py --emulator "qemu-aarch64-static -cpu cortex-a72"`
(correct output, meaningless timings).

### Transcribe and read the timings

```bash
python3 pi/scripts/transcribe.py --runner pi/build-native/clpkv-runner \
    --model models/ggml-small-gptq-q4_0.bin --mode clpkv-2bit --reader tbl a.wav b.wav
```

Input: 16 kHz 16-bit PCM WAV (`ffmpeg -i in.mp3 -ar 16000 -ac 1 -c:a pcm_s16le out.wav`) or raw float32 PCM, at
most 30 s per file. `--mode` is `clpkv-2bit`, `clpkv-3bit`, `clpkv-4bit` or `fp16`; `--reader` is `mac` or `tbl`.
The script prints the text, the encoder and whole-utterance times, the median decoder step, the cross-attention time
per step (and its K part), the cache size and the peak RSS, and keeps the runner's raw outputs.

The runner can also be called directly:

```bash
export CLPKV_PLAN=pi/plans/tiny-gptq-q4_0/clpkv-2bit.kvp
export CLPKV_PLAN_SHA256=$(sha256sum "$CLPKV_PLAN" | cut -d' ' -f1)
export CLPKV_READER=tbl                      # mac (default) or tbl
python3 pi/scripts/clpkv_tools.py wav2f32 jfk.wav jfk.f32 && echo "$PWD/jfk.f32" > list.txt
taskset -c 0-3 clpkv-runner --free models/ggml-tiny-gptq-q4_0.bin list.txt pi/policy/en-transcribe-greedy.i32 4 \
    trace.jsonl --metrics metrics.json --single-steps steps.txt
python3 pi/scripts/clpkv_tools.py detok models/ggml-tiny-gptq-q4_0.bin trace.jsonl
```

- `THREADS` (here 4) must equal the number of CPUs the process may use (hence `taskset`), and at most 4.
- `trace.jsonl`: one line per input with the status, decoder calls, encoder positions used (`audio_ctx`), cross
  cache bytes, encoder/decoder/whole times and token ids.
- `steps.txt`: the duration of every single-token decoder call; `steps.txt.cross`: per call, the number of input
  tokens, the number of timed CLP-KV nodes, their summed wall time (us), the cross preparation time (us, encoder row)
  and the K-reader time on the last-finishing worker (ns).
- `metrics.json`: threads, CPU affinity, peak RSS (`VmHWM`), `audio_ctx` and `cross_cache_bytes`. The log line
  `CLPKV cache reader=... resident=... frames=...` gives the cache size in bytes and its number of frames.
- Without `CLPKV_PLAN` the runner falls back to unmodified whisper.cpp cross attention.

### Shorter encoder window (`--audio-ctx`)

`--audio-ctx N` (runner, `transcribe.py`, `bench.py`) is whisper.cpp's `audio_ctx`: the encoder processes only the
first `N` of its 1500 positions, 20 ms of audio each, so `N` covers `N x 20 ms`; `0` (the default) means 1500. It
lowers the encoder's work and shrinks the cross-attention cache to `N` frames, and with it the cross attention of
every decoder step.

```bash
python3 pi/scripts/transcribe.py --runner pi/build-native/clpkv-runner \
    --model models/ggml-tiny-gptq-q4_0.bin --mode clpkv-2bit --reader tbl --audio-ctx 768 jfk.wav   # first 15.36 s
```

- Whisper was trained only on full 1500-position (30 s) windows, so accuracy may drop at smaller `N`. Audio
  beyond `N x 20 ms` is cut; the runner then prints a warning on stderr.
- The CLP-KV plans (`a`, `kappa`) were fitted on full windows. The per-channel steps and means are computed from the
  frames of each window that is actually encoded, so they follow `N`.
- We have not measured the WER at a reduced `audio_ctx`; we only ran it on `jfk.wav` (11 s) under QEMU. At 768,
  tiny's FP16 cache shrinks exactly by `N/1500` (9,216,000 to 4,718,592 B) and its 2-bit CLP-KV cache from 1,196,368
  to 634,192 B (the per-channel tables do not shrink); tiny's tokens were unchanged at 600 and 768. Base at 600 already
  changes "ask" to "asked", also without a plan.
- The PyTorch reference (`eval/`) does not support it: Hugging Face Whisper requires a fixed 3000-frame mel input.
- The runner records the positions used and the cache bytes in `trace.jsonl`, `metrics.json` and its log
  (`audio_ctx=... cross_cache_bytes=...`). Without `CLPKV_PLAN` the unmodified whisper.cpp cross cache stays
  allocated for 1500 positions; only its first `N` are used.
- In the patched library the setting is `whisper_set_audio_ctx(ctx, N)` (declared in `whisper.h`; returns -1 outside
  0..1500). It also sizes the CLP-KV cache, which is allocated once for the frames actually encoded.

### Timing several configurations

```bash
python3 pi/scripts/bench.py --runner pi/build-native/clpkv-runner --model models/ggml-tiny-gptq-q4_0.bin \
    --pcm-list bench-audio/pcm.txt --rounds 3 --out bench-tiny
```

Each round runs FP16 and the six CLP-KV configurations (2/3/4 bits x `mac`/`tbl`) in separate processes, rotating
the order, and prints a table of medians (`summary.json` keeps all of it). Keep the board otherwise idle and record
`pi/scripts/board_info.sh` before and after. To time the same 33 utterances we used, rebuild them from their public
sources (the audio is not redistributed; the script checks every file against our SHA-256):

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install numpy soundfile pyarrow
python3 pi/scripts/fetch_bench_audio.py bench-audio        # LibriSpeech, TED-LIUM 3, VoxPopuli, FLEURS, AMI
python3 pi/scripts/bench.py ... --pcm-list bench-audio/pcm.txt
```

It downloads about 4 GB in total (`--corpus` limits it), from OpenSLR and Hugging Face at pinned revisions. The
corpora keep their own licences (TED-LIUM 3 is CC BY-NC-ND 3.0).

### Kernel test

```bash
models/clpkv-check-aarch64 models/clpkv-packet-oracle.bin               # prebuilt
pi/scripts/check_kernels.sh arm models/clpkv-packet-oracle.bin          # build from source and run
```

The oracle file holds the packets of our x86 reference writer and FP64 reference attention outputs for 20 caches
(1 to 1500 frames, 2/3/4/16 bits). The test requires the NEON writer's packets (codes, steps, means, coefficients)
to match them byte for byte, and both readers' attention outputs to stay within `8e-4 * (1 + |reference|)` of the
FP64 reference. Expected output on a correct build:
`packet_bytes_exact=2074500 checked_outputs=7680 mac_max_abs=1.29597e-05 lut_max_abs=1.16044e-05 ...`

## Reference numbers (Raspberry Pi 4B)

Raspberry Pi 4 Model B Rev 1.1, 4x Cortex-A72 at 1.5 GHz (no throttling during the runs), 4 GiB, Raspberry Pi OS 12
aarch64, 4 threads on cores 0-3. 28 English utterances (four from each of LibriSpeech dev-clean and dev-other,
TED-LIUM 3, VoxPopuli, FLEURS, AMI IHM and AMI SDM dev; 1.6-27.8 s, 202.7 s in total; the first 28 entries of
`pi/bench/utterances.json`), greedy decoding. Medians over the utterances. The decoder step is a single-token
decoder call (prompt excluded); the cross-attention column is the part of that step spent in the CLP-KV read nodes
(scores, softmax and values for all layers). Cache = resident bytes of the cross-attention K/V cache of all layers,
including the per-channel steps, means and layout tables. Peak RSS = the runner process's `VmHWM`. Percentages are
relative to the FP16 cache run of the same code.

**Whisper tiny, `ggml-tiny-gptq-q4_0.bin`**

| Cache | Reader | Cache size | Peak RSS | Decoder step | Cross attention / step |
|---|---|---:|---:|---:|---:|
| FP16 | | 9,216,000 B | 99.1 MiB | 8.16 ms | 2.75 ms |
| CLP-KV 2-bit | mac | 1,196,368 B (-87.0%) | 92.4 MiB (-6.7%) | 8.06 ms (-1.2%) | 2.58 ms |
| CLP-KV 2-bit | tbl | 1,196,368 B (-87.0%) | 92.5 MiB (-6.6%) | 8.01 ms (-1.8%) | 2.52 ms |
| CLP-KV 3-bit | mac | 1,772,368 B (-80.8%) | 93.0 MiB (-6.1%) | 8.30 ms (+1.7%) | 2.85 ms |
| CLP-KV 3-bit | tbl | 1,772,368 B (-80.8%) | 92.9 MiB (-6.2%) | 8.53 ms (+4.5%) | 3.07 ms |
| CLP-KV 4-bit | mac | 2,348,368 B (-74.5%) | 93.6 MiB (-5.5%) | 8.64 ms (+5.9%) | 3.17 ms |
| CLP-KV 4-bit | tbl | 2,348,368 B (-74.5%) | 93.6 MiB (-5.5%) | 9.14 ms (+12.0%) | 3.68 ms |

**Whisper small, `ggml-small-gptq-q4_0.bin`**

| Cache | Reader | Cache size | Peak RSS | Decoder step | Cross attention / step |
|---|---|---:|---:|---:|---:|
| FP16 | | 55,296,000 B | 304.1 MiB | 41.26 ms | 15.82 ms |
| CLP-KV 2-bit | mac | 7,171,824 B (-87.0%) | 259.4 MiB (-14.7%) | 36.97 ms (-10.4%) | 11.57 ms |
| CLP-KV 2-bit | tbl | 7,171,824 B (-87.0%) | 259.3 MiB (-14.7%) | 36.76 ms (-10.9%) | 11.24 ms |
| CLP-KV 3-bit | mac | 10,627,824 B (-80.8%) | 262.5 MiB (-13.7%) | 38.10 ms (-7.7%) | 12.81 ms |
| CLP-KV 3-bit | tbl | 10,627,824 B (-80.8%) | 262.6 MiB (-13.6%) | 39.26 ms (-4.8%) | 13.84 ms |
| CLP-KV 4-bit | mac | 14,083,824 B (-74.5%) | 265.9 MiB (-12.5%) | 39.67 ms (-3.9%) | 14.22 ms |
| CLP-KV 4-bit | tbl | 14,083,824 B (-74.5%) | 265.9 MiB (-12.5%) | 41.86 ms (+1.5%) | 16.49 ms |

On the Pi 4B the `tbl` reader is the faster K reader at 2 bits and `mac` at 3 and 4 bits. Writing the compressed
cache costs more than copying FP16 once per 30 s window (tiny: about 60 ms instead of 11 ms; small: about 370 ms
instead of 53 ms). The whole-utterance time is dominated by the encoder (tiny about 2.9 s of 3.1 s, small about
24.5 s of 25.4 s with the FP16 cache), so it changes little. Different K readers sum in a different floating-point
order and can occasionally pick a different token.

Source: our Pi 4B measurement of 2026-11-28/29, one run per configuration. The binary measured there was built from
the same CLP-KV sources; this package removes timing labels on the unused whisper.cpp FP16 path, renames the
environment variables to `CLPKV_*`, limits the runner to at most 4 threads, and adds `--audio-ctx` (the CLP-KV cache
is now allocated when the encoder runs, for the actual number of frames). With the default window, the prebuilt
binaries in the Release reproduce the Pi 4B token sequences of all seven tiny configurations above under QEMU
(Cortex-A72), but have not yet been run on real hardware.

## Accuracy experiments in PyTorch (`eval/`)

`eval/clpkv_torch.py` reproduces the writer's arithmetic step for step (FP64 statistics, FP32 recursion, emulated
fused multiply-adds) and returns the reconstruction the C++ readers attend to. `CrossHooks` installs it on the
cross-attention K/V projections of a `transformers` `WhisperForConditionalGeneration` (like whisper.cpp, K is scaled
by `d_head^-1/4` and rounded to FP16 first), so any generation or WER pipeline runs on the simulated CLP-KV cache.
Requirements: `torch`, `numpy`, `transformers` (tested with torch 2.11, numpy 2.5, transformers 5.21; CPU or CUDA).

```bash
python eval/transcribe_hf.py --plan eval/plans/whisper-tiny/clpkv-2bit.kvp jfk.wav
python eval/clpkv_torch.py check-oracle models/clpkv-packet-oracle.bin   # codes/steps/means vs the C++ writer
```

`check-oracle` encodes the kernel test inputs and compares the codes, steps and means with the C++ writer's packets
(all 30 compressed caches identical). For WER, feed your own references (`--refs`, one line per file; uses
`jiwer` and the Whisper English normalizer). Plans for other model sizes or weights must be fitted for them; the
plan fitting code is not part of this package.

## License

whisper.cpp is MIT-licensed (fetched from its official repository, not vendored here). The Whisper model weights
are MIT-licensed by OpenAI; the files in the Release are derived from them. The benchmark corpora are not
redistributed and keep their own licences.
