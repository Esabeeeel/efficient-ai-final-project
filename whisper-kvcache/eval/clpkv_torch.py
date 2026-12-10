"""CLP-KV in PyTorch: the write side and reconstruction of the cross-attention K/V cache, for simulated-quantization
accuracy (WER) studies on Hugging Face Whisper. Runs on CPU or CUDA. Needs torch and numpy.

What it computes, per 30 s window, layer, side (K or V), head h and channel:
  * mean over the 1500 frames (FP64 sum of the FP16 input, then FP32); V keeps it, K drops it (softmax is shift-free);
  * x[t] = input[t] - mean; step = FP16(2 * kappa * std(x[t] - a_h * x[t-1]) / 2^bits);
  * closed-loop prediction with error feedback, one scalar a_h and c_h per head:
        u[t]    = x[t] - a_h * s[t-1] + c_h * e[t-1]
        q[t]    = clip(floor(u[t] / step) * step + step / 2, +-(2^(bits-1) - 1/2) * step)     (the stored code)
        e[t]    = clip(u[t] - q[t], +-step)
        s[t]    = a_h * s[t-1] + q[t]                                                          (the reconstruction)
    the cache stores only the codes (bits per value) plus per-channel step (and mean for V);
  * the reader returns s[t] + mean (FP16), which is what attention sees.
The ARM and x86 C++ readers never materialize s[t]: they run the recursion on the scores (K) and on the attention
probabilities (V). This file reproduces the writer's arithmetic step for step (FP64 statistics, FP32 recursion with
fused multiply-adds emulated in FP64), so its codes and steps can be compared with the C++ writer (check-oracle below).

Library use:
    plan = read_plan("eval/plans/whisper-tiny/clpkv-2bit.kvp")
    hooks = CrossHooks(hf_whisper_model, CLPKVCodec(plan))   # every generate() now decodes from the CLP-KV cache
    hooks.remove()

Command line:
    python clpkv_torch.py plan-info PLAN.kvp
    python clpkv_torch.py check-oracle clpkv-packet-oracle.bin    # compare with the C++ writer's packets (Release)
"""
import struct
import sys
from pathlib import Path

import numpy as np
import torch

FRAMES, WIDTH = 1500, 64
PLAN_MAGIC = b"WRQKVP01"


# ------------------------------------------------------------------------------------------------------------- plans
def read_plan(path):
    """A .kvp sidecar as {"layers", "heads", "sides": [(K, V) per decoder layer]}, side = {bits, kappa, a, c}."""
    raw = Path(path).read_bytes()
    if raw[:8] != PLAN_MAGIC:
        raise ValueError(f"{path}: not a CLP-KV plan sidecar")
    layers, heads = struct.unpack_from("<HH", raw, 8)
    at, sides = 12, []
    for _ in range(layers):
        pair = []
        for _ in range(2):
            bits, kappa = struct.unpack_from("<Be", raw, at)
            at += 3
            ac = np.frombuffer(raw, dtype="<f2", count=2 * heads, offset=at).astype(np.float32).reshape(heads, 2)
            at += 4 * heads
            pair.append({"bits": bits, "kappa": float(kappa), "a": ac[:, 0].copy(), "c": ac[:, 1].copy()})
        sides.append(tuple(pair))
    if at != len(raw):
        raise ValueError(f"{path}: surplus bytes")
    return {"layers": layers, "heads": heads, "sides": sides}


# ------------------------------------------------------------------------------------------------------------- codec
def _t(value, dtype, device):
    return torch.as_tensor(np.asarray(value), device=device).to(dtype)


def clpkv_params(bits, kappa, a, c, value, frames=FRAMES, device="cpu"):
    """Tensors read by clpkv_core. bits, kappa, value: arrays of shape (...lead, 1, 1); a, c: float32 (...lead, H, 1)."""
    f32, f64 = torch.float32, torch.float64
    bits = np.asarray(bits)
    if (bits < 1).any() or (bits > 4).any():
        raise ValueError("clpkv_core takes compressed sides only (bits 1-4)")
    a = np.asarray(a, dtype=np.float32)
    c = np.asarray(c, dtype=np.float32)
    factor = np.vectorize(lambda k, b: np.float32(2 * float(k) / 2 ** int(b)), otypes=[np.float32])(kappa, bits)
    return {"count": _t(np.float64(frames), f64, device), "zero64": _t(np.float64(0), f64, device),
            "eps12": _t(np.float32(1e-12), f32, device), "one": _t(np.float32(1), f32, device),
            "half": _t(np.float32(0.5), f32, device),
            "tiny16": _t(np.nextafter(np.float16(0), np.float16(1)), torch.float16, device),
            "zero16": _t(np.float16(0), torch.float16, device),
            "a": _t(a, f32, device), "c": _t(c, f32, device), "factor": _t(factor, f32, device),
            "clipf": _t((2.0 ** (bits - 1) - 0.5).astype(np.float32), f32, device),
            "center": _t((2 ** (bits - 1)).astype(np.int16), torch.int16, device),
            "keep_mean": _t(np.asarray(value, dtype=bool), torch.bool, device)}


def clpkv_core(x, P, details=False):
    """Write side and reconstruction on x (..., H, T, C) float16, vectorized over every leading dimension.
    Returns the reconstruction (..., H, T, C) float16; with details also the codes uint8 (..., H, T, C), the step
    float16 (..., H, C) and the stored mean float16 (..., H, C) (zero for K)."""
    dev = x.device
    T = x.shape[-2]
    f32, f64 = torch.float32, torch.float64
    count = P["count"]
    mean = (x.sum(dim=-2, dtype=f64) / count).to(f32)                       # exact FP64 sum of FP16 values
    a32 = P["a"]
    s1 = torch.zeros(mean.shape, dtype=f64, device=dev)
    s2 = torch.zeros(mean.shape, dtype=f64, device=dev)
    prev = None
    for t in range(T):                                                      # residual statistics, frame order
        xt = x[..., t, :].to(f32) - mean
        r = xt if prev is None else xt - a32 * prev
        r64 = r.to(f64)
        s1 += r64
        s2 += r64 * r64
        prev = xt
    mu = s1 / count
    variance = torch.maximum(s2 / count - mu * mu, P["zero64"])
    std = torch.maximum(torch.sqrt(variance).to(f32), P["eps12"])
    step = torch.maximum((std * P["factor"]).to(torch.float16), P["tiny16"])
    c32 = P["c"]
    d = step.to(f32)
    inv = (P["one"] / d).to(f32)
    half_d = d * P["half"]
    clip = d * P["clipf"]
    center = P["center"]
    stored_mean = torch.where(P["keep_mean"], mean.to(torch.float16), P["zero16"])
    stored32 = stored_mean.to(f32)
    na64, a64, c64 = (-a32).to(f64), a32.to(f64), c32.to(f64)
    d64, hd64 = d.to(f64), half_d.to(f64)
    state = torch.zeros(mean.shape, dtype=f32, device=dev)
    eps = torch.zeros_like(state)
    decoded = torch.empty(x.shape, dtype=torch.float16, device=dev)
    codes = torch.empty(x.shape, dtype=torch.uint8, device=dev) if details else None
    for t in range(T):
        xt = x[..., t, :].to(f32) - mean
        w = (na64 * state.to(f64) + xt.to(f64)).to(f32)                     # fma32(-a, s[t-1], x[t])
        u = (c64 * eps.to(f64) + w.to(f64)).to(f32)                         # fma32(c, e[t-1], .)
        fl = torch.floor(u * inv)
        q = torch.clamp((fl.to(f64) * d64 + hd64).to(f32), min=-clip, max=clip)
        eps = torch.clamp(u - q, min=-d, max=d)
        if details:
            codes[..., t, :] = (torch.round((q - half_d) * inv).to(torch.int16) + center).to(torch.uint8)
        state = (a64 * state.to(f64) + q.to(f64)).to(f32)                   # fma32(a, s[t-1], q[t])
        decoded[..., t, :] = state + stored32
    if details:
        return decoded, codes, step, stored_mean
    return decoded


def clpkv_encode(x, bits, kappa, a, c, value, details=False):
    """clpkv_core for one side: x (..., H, T, C) float16, a and c per head."""
    H = x.shape[-3]
    P = clpkv_params(np.full((1, 1), bits), np.full((1, 1), kappa), np.asarray(a, np.float32).reshape(H, 1),
                     np.asarray(c, np.float32).reshape(H, 1), np.full((1, 1), bool(value)), x.shape[-2], x.device)
    return clpkv_core(x, P, details)


class CLPKVCodec:
    """codec(x, layer, side) -> what the decoder reads instead of x. x: (B, H, T, C) float16, side "k" or "v".
    A side planned at 16 bits is returned unchanged (that is the FP16 cache of the same code)."""

    def __init__(self, plan):
        self.plan = plan

    def __call__(self, x, layer, side):
        s = self.plan["sides"][layer][0 if side == "k" else 1]
        if s["bits"] == 16:
            return x
        if x.shape[-3] != self.plan["heads"]:
            raise ValueError(f"plan has {self.plan['heads']} heads, input has {x.shape[-3]}")
        return clpkv_encode(x, s["bits"], s["kappa"], s["a"], s["c"], side == "v")


class CrossHooks:
    """Install a codec on every decoder layer's cross-attention K/V projection of a transformers
    WhisperForConditionalGeneration. Like whisper.cpp, K is multiplied by d_head^-1/4 and rounded to FP16 before the
    codec (and divided back after), V includes its bias. One window = the 1500 encoder frames of one 30 s input."""

    def __init__(self, model, codec):
        cfg = model.config
        self.nh = cfg.decoder_attention_heads
        self.dh = cfg.d_model // self.nh
        self.scale = torch.tensor(np.float32(self.dh ** -0.25), dtype=torch.float32,
                                  device=next(model.parameters()).device)
        self.codec = codec
        self.handles = []
        for i, layer in enumerate(model.model.decoder.layers):
            att = layer.encoder_attn
            self.handles.append(att.k_proj.register_forward_hook(self._hook(i, "k")))
            self.handles.append(att.v_proj.register_forward_hook(self._hook(i, "v")))

    def _hook(self, layer, side):
        def hook(module, inputs, out):
            B, T, _ = out.shape
            x = out.view(B, T, self.nh, self.dh).transpose(1, 2)
            if side == "k":
                x = (x.to(torch.float32) * self.scale).to(torch.float16)
            else:
                x = x.to(torch.float16)
            y = self.codec(x, layer, side)
            if y is x:
                return out
            if side == "k":
                y = (y.to(torch.float32) / self.scale).to(torch.float16)
            return y.transpose(1, 2).reshape(B, T, -1).to(out.dtype)
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


# ------------------------------------------------------------------------------------- comparison with the C++ writer
def check_oracle(path):
    """Compare codes, steps and means with the C++ writer's packets in the kernel oracle file clpkv-packet-oracle.bin
    from the Release (inputs of pi/check/fixture.cpp: 3 heads, a = 0.875 / -0.5 / 0.25, c = 0.5, kappa = 3, frames
    1, 17, 65, 131, 1500, widths 2, 3, 4, 16). The 16-bit sides of the file hold the FP16 input itself, which is fed to
    clpkv_encode here."""
    raw = Path(path).read_bytes()
    at, H, D = 0, 3, 64
    a, c, kappa = np.array([0.875, -0.5, 0.25], np.float32), np.full(3, 0.5, np.float32), 3.0
    total = same_codes = same_steps = 0
    for n in (1, 17, 65, 131, 1500):
        packets = {}
        for bits in (2, 3, 4, 16):
            for side in range(2):
                if bits == 16:                                              # FP16 words [head][frame][channel]
                    packets[(16, side)] = np.frombuffer(raw, "<f2", H * n * D, at).reshape(H, n, D)
                    at += 2 * H * n * D
                    continue
                payload = np.frombuffer(raw, np.uint8, H * n * 8 * bits, at).reshape(H, n, 4, bits, 2)
                at += payload.size
                steps = np.frombuffer(raw, "<u2", H * D, at).reshape(H, D)
                at += 2 * H * D
                means = None
                if side:
                    means = np.frombuffer(raw, "<u2", H * D, at).reshape(H, D)
                    at += 2 * H * D
                at += 2 * (2 * H + 1)                                       # a, c per head and kappa
                words = payload[..., 0].astype(np.uint16) | (payload[..., 1].astype(np.uint16) << 8)   # (H,T,4,bits)
                codes = np.zeros((H, n, D), np.int64)                       # bit k of channel 16g+i: bit i of word k
                for g in range(4):
                    for k in range(bits):
                        for i in range(16):
                            codes[:, :, g * 16 + i] |= ((words[:, :, g, k] >> i) & 1).astype(np.int64) << k
                packets[(bits, side)] = (codes, steps, means)
            at += 8 * H * D                                                 # FP64 attention oracle, not used here
        for bits in (2, 3, 4):
            for side in range(2):
                ref_codes, ref_steps, ref_means = packets[(bits, side)]
                x = torch.from_numpy(packets[(16, side)].copy())
                _, codes, step, mean = clpkv_encode(x, bits, kappa, a, c, side == 1, details=True)
                got = codes.numpy().astype(np.int64)
                ok_c = np.array_equal(got, ref_codes)
                ok_s = np.array_equal(step.numpy().view(np.uint16), ref_steps) and (
                    ref_means is None or np.array_equal(mean.numpy().view(np.uint16), ref_means))
                total += 1
                same_codes += ok_c
                same_steps += ok_s
                if not (ok_c and ok_s):
                    print(f"frames {n} bits {bits} {'V' if side else 'K'}: codes {'same' if ok_c else 'DIFFER'} "
                          f"({int((got != ref_codes).sum())} of {got.size}), steps/means {'same' if ok_s else 'DIFFER'}")
    if at != len(raw):
        raise ValueError(f"oracle size mismatch: parsed {at} of {len(raw)} bytes")
    print(f"{same_codes}/{total} compressed sides with identical codes, {same_steps}/{total} with identical steps"
          f" and means")
    return same_codes == total and same_steps == total


def main(argv):
    if len(argv) == 3 and argv[1] == "plan-info":
        plan = read_plan(argv[2])
        for i, (k, v) in enumerate(plan["sides"]):
            print(f"layer {i}: K bits {k['bits']} kappa {k['kappa']}, V bits {v['bits']} kappa {v['kappa']}")
        return 0
    if len(argv) == 3 and argv[1] == "check-oracle":
        return 0 if check_oracle(argv[2]) else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
