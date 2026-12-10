"""Time CLP-KV against the FP16 cache of the same code on one model and a list of utterances.

  python3 pi/scripts/bench.py --runner pi/build-native/clpkv-runner --model models/ggml-tiny-gptq-q4_0.bin \
      --pcm-list my-utterances.txt --out bench-tiny --rounds 3

--pcm-list is a text file with one raw float32 16 kHz PCM path per line (or pass .wav/.f32 files with --audio).
Each round runs every arm in a separate process, rotating the order between rounds:
  fp16, clpkv-2bit:mac, clpkv-2bit:tbl, clpkv-3bit:mac, clpkv-3bit:tbl, clpkv-4bit:mac, clpkv-4bit:tbl
(--arms selects a subset). Reported per arm: medians over utterances, then the median over rounds
(peak RSS: the maximum). Per-process outputs and summary.json are kept under --out.
--audio-ctx N is passed to every process (encoder positions, 20 ms each; see the README).
For stable numbers keep the board otherwise idle and watch the temperature (vcgencmd measure_temp).
"""
import argparse
import json
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import clpkv_tools as t  # noqa: E402

ARMS = ["fp16"] + [f"clpkv-{b}bit:{r}" for b in (2, 3, 4) for r in ("mac", "tbl")]
COLUMNS = [("sentence_ms", "utterance ms"), ("encoder_ms", "encoder ms"), ("decoder_step_ms", "decoder step ms"),
           ("cross_step_ms", "cross attn/step ms"), ("key_step_ms", "K/step ms"), ("cache_write_ms", "cache write ms"),
           ("cache_resident_B", "cross cache B"), ("peak_rss_MiB", "peak RSS MiB")]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runner", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--pcm-list", type=Path)
    p.add_argument("--audio", type=Path, nargs="*", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--plans", type=Path, default=HERE.parent / "plans/plans.json")
    p.add_argument("--policy", type=Path, default=HERE.parent / "policy/en-transcribe-greedy.i32")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--audio-ctx", type=int, metavar="N",
                   help="encode only the first N encoder positions (20 ms each, 1..1500; 0 = 1500): less encoder "
                        "work and an N-frame cross cache; audio beyond N x 20 ms is cut")
    p.add_argument("--emulator", default="", help="command prefix such as qemu-aarch64-static (functional tests only)")
    args = p.parse_args()
    if args.audio_ctx is not None and args.audio_ctx < 0:
        p.error("--audio-ctx must be 0 or positive")

    args.out.mkdir(parents=True)
    lines = args.pcm_list.read_text(encoding="utf-8").splitlines() if args.pcm_list else []
    pcm = [Path(x.strip()) for x in lines if x.strip()]
    for i, audio in enumerate(args.audio):
        if audio.suffix.lower() == ".wav":
            target = args.out / f"input-{i:03d}.f32"
            t.wav_to_f32(audio, target)
            pcm.append(target)
        else:
            pcm.append(audio)
    if not pcm:
        p.error("no input audio")
    arms = args.arms.split(",")
    results = {arm: [] for arm in arms}
    tokens = {}
    for r in range(args.rounds):
        order = arms[r % len(arms):] + arms[:r % len(arms)]
        for arm in order:
            mode, _, reader = arm.partition(":")
            plan, digest = t.find_plan(args.plans, args.model, mode)
            rows, summary = t.run_runner(args.runner, args.model, pcm, args.policy, args.out / f"round-{r}" / arm,
                                         plan, digest, reader or "mac", args.threads, args.emulator.split(),
                                         args.audio_ctx)
            results[arm].append(summary)
            tokens.setdefault(arm, [row["tokens"] for row in rows])
            print(f"round {r} {arm}: utterance {summary['sentence_ms']:.1f} ms, step {summary['decoder_step_ms']:.2f} ms,"
                  f" cross/step {summary['cross_step_ms']:.3f} ms, statuses {summary['statuses']}", flush=True)
    table = {}
    for arm, rounds in results.items():
        table[arm] = {k: (max if k == "peak_rss_MiB" else median)([x[k] for x in rounds]) for k, _ in COLUMNS}
    same = {arm: sum(a == b for a, b in zip(tokens[arm], tokens[arms[0]])) for arm in arms}
    (args.out / "summary.json").write_text(json.dumps({"model_sha256": t.sha256(args.model), "utterances": len(pcm),
                                                       "audio_ctx": results[arms[0]][0]["audio_ctx"],
                                                       "rounds": args.rounds, "arms": table,
                                                       f"same_tokens_as_{arms[0]}": same, "raw": results},
                                                      indent=2) + "\n", encoding="utf-8")
    print("| arm | " + " | ".join(h for _, h in COLUMNS) + f" | same tokens as {arms[0]} |")
    print("|---|" + "---:|" * (len(COLUMNS) + 1))
    for arm, row in table.items():
        cells = [f"{row[k]:.0f}" if k == "cache_resident_B" else f"{row[k]:.3f}" for k, _ in COLUMNS]
        print(f"| {arm} | " + " | ".join(cells) + f" | {same[arm]}/{len(pcm)} |")


if __name__ == "__main__":
    main()
