"""Rebuild the 33 benchmark utterances (pi/bench/utterances.json) from their public sources.

The audio itself is not distributed with this repository. This script downloads the upstream files at pinned
revisions, extracts the listed utterances, converts them exactly as our pipeline did, and checks every result
against the SHA-256 in utterances.json:

  corpus        source (pinned)                                              download
  librispeech   OpenSLR 12 dev-clean.tar.gz, dev-other.tar.gz                ~337 MB + ~314 MB
  tedlium       HF distil-whisper/tedlium-dev-test @05a6068, validation      ~198 MB
  voxpopuli     HF facebook/voxpopuli @42f0187, en/validation                ~928 MB
  fleurs        HF google/fleurs @70bb2e8, en_us dev                         ~171 MB
  ami-ihm/-sdm  HF edinburghcstr/ami @46f28f2, ihm|sdm validation shards     up to ~1.6 + ~1.4 GB (stops early)

Licences: LibriSpeech, FLEURS, AMI CC BY 4.0; VoxPopuli CC0; TED-LIUM 3 CC BY-NC-ND 3.0. Read the terms before use.

Requirements: Python 3.8+, numpy, soundfile (libsndfile with FLAC), pyarrow (parquet corpora).

  python3 pi/scripts/fetch_bench_audio.py OUT_DIR [--corpus tedlium fleurs ...] [--cache DIR]
  python3 pi/scripts/fetch_bench_audio.py OUT_DIR --from-flac ROOT   # local 16 kHz flac copies named <id>.flac

OUT_DIR receives pcm/00000.f32 ... pcm/long-04.f32 (the "file" field) and pcm.txt, a PCM list for bench.py.
"""
import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
HF = "https://huggingface.co/datasets"
SOURCES = {
    "tedlium": [("distil-whisper/tedlium-dev-test", "05a60680c25b7298dc4f789a744c2678ada09c2c",
                 ["data/validation-00000-of-00001-581fb78fa779bc59.parquet"])],
    "voxpopuli": [("facebook/voxpopuli", "42f01879c780b4a2e90ec0b4f616c2ece526e4f1",
                   ["en/validation-00000-of-00001.parquet"])],
    "ami-ihm": [("edinburghcstr/ami", "46f28f2503e2ec48f8867a84eef356c70476beab",
                 [f"ihm/validation-0000{i}-of-00005.parquet" for i in range(5)])],
    "ami-sdm": [("edinburghcstr/ami", "46f28f2503e2ec48f8867a84eef356c70476beab",
                 [f"sdm/validation-0000{i}-of-00005.parquet" for i in range(5)])],
    "fleurs": [("google/fleurs", "70bb2e84b976b7e960aa89f1c648e09c59f894dd",
                ["data/en_us/dev.tsv", "data/en_us/audio/dev.tar.gz"])],
}
LIBRISPEECH = "https://www.openslr.org/resources/12/{split}.tar.gz"
ID_FIELD = {"tedlium": "id", "voxpopuli": "audio_id", "ami-ihm": "audio_id", "ami-sdm": "audio_id"}


def download(url, dest):
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"download {url}", flush=True)
    with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
        while True:
            block = r.read(1 << 22)
            if not block:
                break
            f.write(block)
    tmp.replace(dest)
    return dest


def to_pcm(src):
    """Same steps as our data preparation: 16 kHz mono sources are re-encoded as 16-bit FLAC with soundfile (float
    sources via float32, integer sources via int16), anything else goes through ffmpeg (-ac 1 -ar 16000 s16 flac);
    the FLAC is then read back as float32."""
    import soundfile as sf
    info = sf.info(io.BytesIO(src))
    buf = io.BytesIO()
    if info.samplerate == 16000 and info.channels == 1:
        a, _ = sf.read(io.BytesIO(src), dtype="float32" if info.subtype == "FLOAT" else "int16")
        sf.write(buf, a, 16000, format="FLAC", subtype="PCM_16")
    else:
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
               "-c:a", "flac", "-f", "flac", "pipe:1"]
        buf.write(subprocess.run(cmd, input=src, check=True, stdout=subprocess.PIPE).stdout)
    buf.seek(0)
    audio, rate = sf.read(buf, dtype="float32")
    assert rate == 16000 and audio.ndim == 1
    return audio


def read_flac(raw):
    import soundfile as sf
    audio, rate = sf.read(io.BytesIO(raw), dtype="float32")
    assert rate == 16000 and audio.ndim == 1
    return audio


def from_librispeech(rows, cache):
    found = {}
    for split in sorted({r["split"] for r in rows}):
        want = {r["id"] for r in rows if r["split"] == split}
        archive = download(LIBRISPEECH.format(split=split), cache / f"librispeech-{split}.tar.gz")
        with tarfile.open(archive, "r:gz") as t:
            for m in t:
                name = Path(m.name).name
                if m.isfile() and name.endswith(".flac") and name[:-5] in want:
                    found[name[:-5]] = read_flac(t.extractfile(m).read())   # original files are used as they are
                    if want <= set(found):
                        break
    return found


def safe(name):
    """Our utterance ids are the upstream ids with every run of other characters than [A-Za-z0-9._-] replaced by
    '-' and leading/trailing '-' removed (TED-LIUM 'Al_Gore-110.68-118.30-<F0_M>' -> 'Al_Gore-110.68-118.30--F0_M')."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-")


def from_parquet(corpus, rows, cache):
    import pyarrow.parquet as pq
    want, found = {r["id"] for r in rows}, {}
    for repo, rev, files in SOURCES[corpus]:
        for name in files:
            path = download(f"{HF}/{repo}/resolve/{rev}/{name}", cache / corpus / name)
            for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=[ID_FIELD[corpus], "audio"]):
                for rec in batch.to_pylist():
                    uid = safe(rec[ID_FIELD[corpus]])
                    if uid in want:
                        found[uid] = to_pcm(rec["audio"]["bytes"])
            if want <= set(found):
                return found
    return found


def from_fleurs(rows, cache):
    repo, rev, (tsv, tar) = SOURCES["fleurs"][0]
    want = {r["id"] for r in rows}
    lines = download(f"{HF}/{repo}/resolve/{rev}/{tsv}", cache / "fleurs" / tsv).read_text(encoding="utf-8")
    files = {}
    for line in lines.splitlines():
        cols = line.split("\t")
        if len(cols) > 1 and safe(f"fleurs_{cols[0]}_{cols[1][:-4]}") in want:
            files[cols[1]] = safe(f"fleurs_{cols[0]}_{cols[1][:-4]}")
    found = {}
    with tarfile.open(download(f"{HF}/{repo}/resolve/{rev}/{tar}", cache / "fleurs" / tar), "r:gz") as t:
        for m in t:
            if m.isfile() and Path(m.name).name in files:
                found[files[Path(m.name).name]] = to_pcm(t.extractfile(m).read())
    return found


def from_local(rows, root):
    want = {f"{r['id']}.flac": r["id"] for r in rows}                    # the ids are unique across corpora
    found = {}
    for path in Path(root).rglob("*.flac"):
        if path.name in want:
            found.setdefault(want[path.name], read_flac(path.read_bytes()))
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--corpus", nargs="*", help="only these corpora (default: all)")
    p.add_argument("--cache", type=Path, help="download cache (default OUT/_downloads)")
    p.add_argument("--from-flac", type=Path, help="use local 16 kHz flac files named <id>.flac under this root")
    p.add_argument("--list", type=Path, default=HERE.parent / "bench/utterances.json")
    args = p.parse_args()
    import numpy as np

    rows = json.loads(args.list.read_text(encoding="utf-8"))["utterances"]
    if args.corpus:
        rows = [r for r in rows if r["corpus"] in args.corpus]
    cache = args.cache or args.out / "_downloads"
    audio = {}
    if args.from_flac:
        audio = from_local(rows, args.from_flac)
    else:
        for corpus in sorted({r["corpus"] for r in rows}):
            part = [r for r in rows if r["corpus"] == corpus]
            if corpus == "librispeech":
                audio.update(from_librispeech(part, cache))
            elif corpus == "fleurs":
                audio.update(from_fleurs(part, cache))
            else:
                audio.update(from_parquet(corpus, part, cache))
    good = 0
    listing = []
    for r in rows:
        if r["id"] not in audio:
            print(f"MISSING {r['corpus']} {r['id']}")
            continue
        data = np.ascontiguousarray(audio[r["id"]], dtype="<f4").tobytes()
        target = args.out / r["file"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        listing.append(str(target.resolve()))
        same = hashlib.sha256(data).hexdigest() == r["pcm_sha256"] and len(data) == 4 * r["samples"]
        good += same
        print(f"{'ok  ' if same else 'DIFF'} {r['file']} {r['corpus']} {r['id']}")
    (args.out / "pcm.txt").write_text("".join(x + "\n" for x in listing), encoding="utf-8")
    print(f"{good}/{len(rows)} utterances match the expected SHA-256")
    return 0 if good == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
