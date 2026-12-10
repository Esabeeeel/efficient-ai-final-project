"""Transcribe audio with clpkv-runner and print the text and timings.

  python3 pi/scripts/transcribe.py --runner pi/build-native/clpkv-runner \
      --model models/ggml-tiny-gptq-q4_0.bin --mode clpkv-2bit --reader tbl samples/jfk.wav

AUDIO is a 16 kHz 16-bit PCM .wav or a raw float32 .f32 file, at most 30 s each (one Whisper window).
--mode picks the plan for the model from pi/plans/plans.json (matched by the model's SHA-256):
  clpkv-2bit / clpkv-3bit / clpkv-4bit   CLP-KV cross-attention cache
  fp16                                   the same code path with an uncompressed FP16 cache
--reader chooses the K reader of CLP-KV: mac (NEON multiply-accumulate) or tbl (NEON table lookup).
--audio-ctx N encodes only the first N x 20 ms (see the README; accuracy at N < 1500 is not evaluated).
Decoding is greedy, English, no timestamps, at most 200 tokens (pi/policy/en-transcribe-greedy.i32).
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import clpkv_tools as t  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("audio", nargs="+", type=Path)
    p.add_argument("--runner", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--mode", choices=t.MODES, default="clpkv-2bit")
    p.add_argument("--reader", choices=("mac", "tbl"), default="mac")
    p.add_argument("--plan", type=Path, help="explicit .kvp plan (overrides --mode lookup)")
    p.add_argument("--plans", type=Path, default=HERE.parent / "plans/plans.json")
    p.add_argument("--policy", type=Path, default=HERE.parent / "policy/en-transcribe-greedy.i32")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--audio-ctx", type=int, metavar="N",
                   help="encode only the first N encoder positions (20 ms each, 1..1500; 0 = 1500): less encoder "
                        "work and an N-frame cross cache; audio beyond N x 20 ms is cut")
    p.add_argument("--out", type=Path, help="new directory for the runner outputs (default: a temporary one)")
    p.add_argument("--emulator", default="", help='command prefix, e.g. "qemu-aarch64-static -cpu cortex-a72" '
                                                   "to try an aarch64 build on x86 (timings are then meaningless)")
    args = p.parse_args()
    if args.audio_ctx is not None and args.audio_ctx < 0:
        p.error("--audio-ctx must be 0 or positive")

    plan, digest = (args.plan, t.sha256(args.plan)) if args.plan else t.find_plan(args.plans, args.model, args.mode)
    work = Path(tempfile.mkdtemp(prefix="clpkv-"))
    pcm = []
    for i, audio in enumerate(args.audio):
        if audio.suffix.lower() == ".wav":
            target = work / f"{i:03d}.f32"
            t.wav_to_f32(audio, target)
            pcm.append(target)
        else:
            pcm.append(audio)
    out = args.out or work / "run"
    try:
        rows, summary = t.run_runner(args.runner, args.model, pcm, args.policy, out, plan, digest, args.reader,
                                     args.threads, args.emulator.split(), args.audio_ctx)
    except RuntimeError as error:
        sys.exit(f"error: {error}")
    _, vocab = t.read_model(args.model)
    eot = t.read_policy(args.policy)["eot"]
    for audio, row in zip(args.audio, rows):
        print(f"{audio}: {t.tokens_to_text(row['tokens'], vocab, eot)}")
        print(f"  status {row['status']}, {row['decoder_calls']} decoder calls, "
              f"encoder {1000 * row['encode_s']:.1f} ms, whole utterance {1000 * row['wall_s']:.1f} ms")
    print(f"plan {plan.name} ({args.mode}, reader {summary['reader']}), audio_ctx {summary['audio_ctx']} "
          f"({summary['audio_ctx'] * 0.02:.2f} s), cross K/V cache {summary['cache_resident_B']} B, "
          f"peak RSS {summary['peak_rss_MiB']:.1f} MiB")
    key = summary["key_step_ms"]
    key = "n/a (x86 build)" if key != key else f"{key:.3f} ms"
    print(f"median decoder step {summary['decoder_step_ms']:.2f} ms, cross attention per step "
          f"{summary['cross_step_ms']:.3f} ms (K part {key})")
    print(f"runner outputs: {out}")
    (Path(out) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
