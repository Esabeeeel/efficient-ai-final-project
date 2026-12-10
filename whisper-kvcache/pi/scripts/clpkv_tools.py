"""Small helpers for running CLP-KV with clpkv-runner (Python 3.8+, standard library only).

  python3 clpkv_tools.py wav2f32 IN.wav OUT.f32       16 kHz PCM WAV (16-bit, mono or multi-channel) -> raw float32
  python3 clpkv_tools.py detok MODEL.bin TRACE.jsonl  print the text of every line of a runner trace
  python3 clpkv_tools.py plan-info PLAN.kvp           print a plan sidecar (bits, kappa, a, c per side and head)
  python3 clpkv_tools.py policy-info POLICY.i32       print the greedy decoding policy header and prompt
  python3 clpkv_tools.py model-info MODEL.bin         print the whisper.cpp model hyperparameters

The functions are imported by transcribe.py and bench.py.
"""
import array
import hashlib
import json
import struct
import sys
import wave
from pathlib import Path

SAMPLE_RATE = 16000
PLAN_MAGIC = b"WRQKVP01"
HPARAMS = ("n_vocab", "n_audio_ctx", "n_audio_state", "n_audio_head", "n_audio_layer",
           "n_text_ctx", "n_text_state", "n_text_head", "n_text_layer", "n_mels", "ftype")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _half(raw):
    return struct.unpack("<e", raw)[0]


def read_plan(path):
    """A .kvp sidecar as {"layers", "heads", "sides": [[K, V] per layer]} with side = {bits, kappa, a[], c[]}."""
    raw = Path(path).read_bytes()
    if raw[:8] != PLAN_MAGIC:
        raise ValueError(f"{path}: not a CLP-KV plan sidecar")
    layers, heads = struct.unpack_from("<HH", raw, 8)
    at = 12
    sides = []
    for _ in range(layers):
        pair = []
        for _ in range(2):
            bits = raw[at]
            kappa = _half(raw[at + 1:at + 3])
            at += 3
            a, c = [], []
            for _ in range(heads):
                a.append(_half(raw[at:at + 2]))
                c.append(_half(raw[at + 2:at + 4]))
                at += 4
            pair.append({"bits": bits, "kappa": kappa, "a": a, "c": c})
        sides.append(pair)
    if at != len(raw):
        raise ValueError(f"{path}: surplus bytes")
    return {"layers": layers, "heads": heads, "sides": sides}


def read_policy(path):
    data = array.array("i")
    data.frombytes(Path(path).read_bytes())
    if sys.byteorder != "little":
        data.byteswap()
    vocab, eot, cap, prefix = data[:4]
    mask = data[4 + prefix:]
    return {"vocab": vocab, "eot": eot, "cap": cap, "prompt": list(data[4:4 + prefix]),
            "suppressed_always": sum(1 for f in mask if f & 1),
            "suppressed_first_step": [i for i, f in enumerate(mask) if f & 2]}


def read_model(path, vocab=True):
    """whisper.cpp model header: hyperparameters and (optionally) the token byte strings."""
    with open(path, "rb") as f:
        magic, = struct.unpack("<I", f.read(4))
        if magic != 0x67676D6C:
            raise ValueError(f"{path}: not a whisper.cpp ggml model")
        hp = dict(zip(HPARAMS, struct.unpack("<11i", f.read(44))))
        if not vocab:
            return hp, None
        n_mel, n_fft = struct.unpack("<ii", f.read(8))
        f.seek(4 * n_mel * n_fft, 1)
        count, = struct.unpack("<i", f.read(4))
        tokens = []
        for _ in range(count):
            n, = struct.unpack("<I", f.read(4))
            tokens.append(f.read(n))
    return hp, tokens


def tokens_to_text(tokens, vocab, eot=50257):
    """Concatenate the byte strings of the text tokens (ids below EOT); special tokens are skipped."""
    raw = b"".join(vocab[t] for t in tokens if 0 <= t < min(eot, len(vocab)))
    return raw.decode("utf-8", errors="replace").strip()


def wav_to_f32(src, dst):
    """Write raw little-endian float32 PCM (what clpkv-runner reads). Needs 16 kHz, 16-bit PCM WAV;
    multi-channel audio is averaged to mono. Returns the number of samples."""
    with wave.open(str(src), "rb") as w:
        if w.getframerate() != SAMPLE_RATE or w.getsampwidth() != 2 or w.getcomptype() != "NONE":
            raise ValueError(f"{src}: need 16 kHz 16-bit PCM WAV (convert with: "
                             f"ffmpeg -i IN -ar 16000 -ac 1 -c:a pcm_s16le OUT.wav)")
        channels = w.getnchannels()
        pcm = array.array("h")
        pcm.frombytes(w.readframes(w.getnframes()))
    if sys.byteorder != "little":
        pcm.byteswap()
    if channels > 1:
        pcm = [sum(pcm[i:i + channels]) / channels for i in range(0, len(pcm), channels)]
    out = array.array("f", (v / 32768.0 for v in pcm))
    if len(out) > 30 * SAMPLE_RATE:
        raise ValueError(f"{src}: longer than one 30 s Whisper window ({len(out) / SAMPLE_RATE:.1f} s)")
    if sys.byteorder != "little":
        out.byteswap()
    Path(dst).write_bytes(out.tobytes())
    return len(out)


MODES = ("fp16", "clpkv-2bit", "clpkv-3bit", "clpkv-4bit")


def find_plan(plans_json, model, mode):
    """(plan path, sha256) for a model file and mode, looked up by the model's SHA-256 in plans.json."""
    index = json.loads(Path(plans_json).read_text(encoding="utf-8"))
    digest = sha256(model)
    for name, entry in index.items():
        if entry["weight_sha256"] == digest:
            if mode not in entry["plans"]:
                raise ValueError(f"no {mode} plan for {name}; modes: {sorted(entry['plans'])}")
            row = entry["plans"][mode]
            return Path(plans_json).parent / row["file"], row["sha256"]
    raise ValueError(f"{model} (sha256 {digest}) has no plans in {plans_json}; pass --plan explicitly")


def run_runner(runner, model, pcm_paths, policy, out, plan=None, plan_sha256=None, reader="mac", threads=4,
               emulator=(), audio_ctx=None):
    """Run clpkv-runner --free on a list of raw float32 PCM files; outputs go to the new directory `out`.
    The process is pinned to the first `threads` allowed CPUs (the runner requires affinity size == THREADS).
    `emulator` is an optional command prefix, e.g. ["qemu-aarch64-static", "-cpu", "cortex-a72"].
    `audio_ctx` (encoder positions, 0 = model default) is passed as --audio-ctx when not None."""
    import os
    import subprocess
    out = Path(out)
    out.mkdir(parents=True)
    listing = out / "inputs.txt"
    listing.write_text("".join(str(Path(p).resolve()) + "\n" for p in pcm_paths), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("CLPKV_")}
    env["OMP_NUM_THREADS"] = str(threads)
    if plan is not None:
        env.update(CLPKV_PLAN=str(Path(plan).resolve()), CLPKV_PLAN_SHA256=plan_sha256 or sha256(plan),
                   CLPKV_READER=reader)
    cpus = sorted(os.sched_getaffinity(0))[:threads]
    if len(cpus) != threads:
        raise ValueError(f"need {threads} CPUs, this process may use {sorted(os.sched_getaffinity(0))}")
    argv = [*emulator, str(runner), "--free", str(model), str(listing), str(policy), str(threads), str(out / "trace.jsonl"),
            "--metrics", str(out / "metrics.json"), "--single-steps", str(out / "steps.txt")]
    if audio_ctx is not None:
        argv += ["--audio-ctx", str(audio_ctx)]
    with (out / "runner.log").open("wb") as log:
        done = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env,
                              preexec_fn=lambda: os.sched_setaffinity(0, cpus))
    if done.returncode != 0:
        last = (out / "runner.log").read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:]
        raise RuntimeError(f"clpkv-runner exited with status {done.returncode}: {' '.join(last)} (log: {out / 'runner.log'})")
    return parse_run(out, layers=read_model(model, vocab=False)[0]["n_text_layer"])


def parse_run(out, layers):
    """Per-utterance rows and median timings of one runner process (all times in ms)."""
    import math
    import re
    from statistics import median
    out = Path(out)
    rows = [json.loads(line) for line in (out / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    singles = [float(x) for x in (out / "steps.txt").read_text(encoding="ascii").split()]
    clock = [tuple(map(int, line.split())) for line in (out / "steps.txt.cross").read_text().splitlines()]
    cursor = at = 0
    cross, key, write, prepare = [], [], [], []
    for row in rows:
        n = max(row["decoder_calls"] - 1, 0) - int(row["status"] == "decode_failed" and row["decoder_calls"] > 1)
        row["single_steps_s"] = singles[cursor:cursor + n]
        cursor += n
        enc, steps = clock[at], clock[at + 1:at + 1 + row["decoder_calls"]]
        at += 1 + row["decoder_calls"]
        if enc[0] != 0 or (enc[1] not in (0, 2 * layers)) or any(s[0] < 1 for s in steps):
            raise ValueError(f"unexpected node clock rows in {out}")
        write.append(enc[2] / 1000)
        prepare.append(enc[3] / 1000)
        cross += [s[2] / 1000 for s in steps[1:]]
        key += [s[4] / 1e6 for s in steps[1:]]
    if cursor != len(singles) or at != len(clock):
        raise ValueError(f"clock files do not match the trace in {out}")
    log = (out / "runner.log").read_text(encoding="utf-8", errors="replace")
    cache = re.findall(r"CLPKV cache reader=(\S+) plan=(\S+) wire=(\d+) resident=(\d+)", log)
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    flat = [x * 1000 for r in rows for x in r["single_steps_s"]]

    def med(v):
        return median(v) if v else math.nan

    summary = {
        "utterances": len(rows),
        "statuses": sorted({r["status"] for r in rows}),
        "sentence_ms": med([1000 * r["wall_s"] for r in rows]),
        "encoder_ms": med([1000 * r["encode_s"] for r in rows]),
        "decoder_step_ms": med(flat),
        "cross_step_ms": med(cross),
        "key_step_ms": med(key) if any(key) else math.nan,
        "cache_write_ms": med(write),
        "cross_prepare_ms": med(prepare),
        "reader": cache[0][0] if cache else None,
        "cache_resident_B": int(cache[0][3]) if cache else None,
        "audio_ctx": metrics.get("audio_ctx"),
        "cross_cache_B": metrics.get("cross_cache_bytes"),
        "peak_rss_MiB": metrics["peak_rss_kib"] / 1024,
        "decoder_calls": sum(r["decoder_calls"] for r in rows),
    }
    return rows, summary


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    cmd, args = argv[1], argv[2:]
    if cmd == "wav2f32":
        n = wav_to_f32(args[0], args[1])
        print(f"{args[1]}: {n} samples, {n / SAMPLE_RATE:.2f} s")
    elif cmd == "detok":
        _, vocab = read_model(args[0])
        for line in Path(args[1]).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            print(f"[{row['index']}] {tokens_to_text(row['tokens'], vocab)}")
    elif cmd == "plan-info":
        plan = read_plan(args[0])
        print(f"{args[0]}: {plan['layers']} layers x {plan['heads']} heads, sha256 {sha256(args[0])}")
        for i, (k, v) in enumerate(plan["sides"]):
            for name, s in (("K", k), ("V", v)):
                print(f"  layer {i} {name}: bits {s['bits']} kappa {s['kappa']:g} "
                      f"a {[round(x, 4) for x in s['a']]} c {[round(x, 4) for x in s['c']]}")
    elif cmd == "policy-info":
        print(json.dumps(read_policy(args[0])))
    elif cmd == "model-info":
        hp, _ = read_model(args[0], vocab=False)
        print(json.dumps(hp))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
