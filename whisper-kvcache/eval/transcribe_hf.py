"""Transcribe 16 kHz WAV files with Hugging Face Whisper, without and with the simulated CLP-KV cache.

  python eval/transcribe_hf.py --plan eval/plans/whisper-tiny/clpkv-2bit.kvp samples/jfk.wav [more.wav ...]
  python eval/transcribe_hf.py --plan ... --refs refs.txt a.wav b.wav     # also prints WER (needs jiwer)

Needs torch, numpy and transformers (tested with torch 2.11, transformers 5.21, numpy 2.5). Greedy decoding,
English, no timestamps, at most 200 new tokens, as on the Pi. The plans in eval/plans/whisper-tiny were fitted for
openai/whisper-tiny; other model sizes need their own plan (the shapes are checked).
--refs: a text file with one reference transcript per line, in the order of the WAV files.
"""
import argparse
import sys
import wave
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clpkv_torch import CLPKVCodec, CrossHooks, read_plan  # noqa: E402


def load_wav(path):
    with wave.open(str(path), "rb") as w:
        if w.getframerate() != 16000 or w.getsampwidth() != 2:
            raise ValueError(f"{path}: need 16 kHz 16-bit PCM WAV (ffmpeg -i IN -ar 16000 -ac 1 -c:a pcm_s16le OUT.wav)")
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").reshape(-1, w.getnchannels())
    return pcm.mean(axis=1).astype(np.float32) / 32768.0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("wav", nargs="+", type=Path)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--model", default="openai/whisper-tiny")
    p.add_argument("--revision", default="169d4a4341b33bc18d8881c4b69c2e104e1cc0af")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--refs", type=Path)
    args = p.parse_args()

    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    processor = WhisperProcessor.from_pretrained(args.model, revision=args.revision)
    model = WhisperForConditionalGeneration.from_pretrained(args.model, revision=args.revision).to(args.device).eval()
    plan = read_plan(args.plan)
    if plan["layers"] != model.config.decoder_layers or plan["heads"] != model.config.decoder_attention_heads:
        raise SystemExit(f"plan is {plan['layers']} layers x {plan['heads']} heads, model is "
                         f"{model.config.decoder_layers} x {model.config.decoder_attention_heads}")
    audio = [load_wav(w) for w in args.wav]
    features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(args.device)

    def transcribe():
        with torch.inference_mode():
            ids = model.generate(features, language="en", task="transcribe", num_beams=1, do_sample=False,
                                 max_new_tokens=200)
        return [t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True)]

    reference = transcribe()
    hooks = CrossHooks(model, CLPKVCodec(plan))
    try:
        clpkv = transcribe()
    finally:
        hooks.remove()
    for wav, a, b in zip(args.wav, reference, clpkv):
        print(f"{wav}\n  original cache: {a}\n  CLP-KV ({args.plan.name}): {b}")
    if args.refs:
        import jiwer
        norm = processor.tokenizer.normalize
        refs = [norm(x) for x in args.refs.read_text(encoding="utf-8").splitlines()][:len(args.wav)]
        for name, hyps in (("original cache", reference), ("CLP-KV", clpkv)):
            print(f"WER {name}: {jiwer.wer(refs, [norm(h) or '<empty>' for h in hyps]):.4f}")


if __name__ == "__main__":
    main()
