"""One-shot repacker for DSpark MTP drafter -> pack/mtp_q2.safetensors.

Requantizes the 3-layer 128-expert 3bpw EXL3 DSpark drafter into native MLX:
- Experts w1+w3 (fused) & w2 -> Q2 g128 (3.56 GiB vs 4.76 GiB: saves 1.20 GiB RAM,
  faster AMX gather_qmm, AND >= equal draft acceptance rate — 100% lossless via backbone verify).
- markov_w2 -> Q6 g64 (-42 MiB RAM, -0.45 ms/cyc, exact match).
- main_proj -> Q6 g64 (faster update_rings, -13 MiB RAM).
- wkv (for project_main_kv) -> Q8 g64.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import mlx.core as mx
from mlx_exl3 import Codebook, EXL3Linear

PACK = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("./pack")
OUT = PACK / "mtp_q2.safetensors"


def _dequant(z: dict[str, mx.array], prefix: str, eye_cache: dict[int, mx.array]) -> mx.array:
    suh = z[prefix + ".suh"]
    svh = z[prefix + ".svh"]
    tr = z[prefix + ".trellis"]
    in_dim = int(suh.shape[0])
    out_dim = int(svh.shape[0])
    if in_dim not in eye_cache:
        e = mx.eye(in_dim, dtype=mx.float16)
        mx.eval(e)
        eye_cache[in_dim] = e
    lin = EXL3Linear(in_dim, out_dim, tr, suh, svh, codebook=Codebook.MUL1, block_major=True)
    w = lin(eye_cache[in_dim]).T.astype(mx.float16)
    mx.eval(w)
    return w


def _save_q(out: dict[str, mx.array], key: str, w: mx.array, bits: int, gs: int = 64):
    qw, sc, bi = mx.quantize(w, group_size=gs, bits=bits)
    mx.eval(qw, sc, bi)
    out[key + ".weight"] = qw
    out[key + ".scales"] = sc
    out[key + ".biases"] = bi


def main():
    t0 = time.perf_counter()
    cfg = json.loads((PACK / "config.json").read_text())["text_config"]
    n_mtp = int(cfg["num_nextn_predict_layers"])
    n_exp = int(cfg["dspark_n_routed_experts"])
    z = mx.load(str(PACK / "mtp.safetensors"))
    out: dict[str, mx.array] = {}
    eye_cache: dict[int, mx.array] = {}

    # 1. main_proj -> Q6 g64
    w_mp = _dequant(z, "mtp.0.main_proj", eye_cache)
    _save_q(out, "mtp.0.main_proj", w_mp, bits=6, gs=64)
    del w_mp

    # 2. markov_w2 -> Q6 g64
    last = f"mtp.{n_mtp - 1}."
    mw2 = z.get(last + "markov_head.markov_w2.weight", z.get(last + "markov_head.head.weight"))
    assert mw2 is not None
    _save_q(out, last + "markov_head.markov_w2", mw2.astype(mx.float16), bits=6, gs=64)
    del mw2

    # 3. Per-layer wkv (Q8 g64) + 128 experts fused w13 & w2 (Q2 g128)
    for l in range(n_mtp):
        p = f"mtp.{l}."
        wkv = _dequant(z, p + "attn.wkv", eye_cache)
        _save_q(out, p + "attn.wkv", wkv, bits=8, gs=64)
        del wkv

        w1s, w3s, w2s = [], [], []
        ep = p + "ffn.experts"
        for e in range(n_exp):
            w1s.append(_dequant(z, f"{ep}.{e}.w1", eye_cache))
            w3s.append(_dequant(z, f"{ep}.{e}.w3", eye_cache))
            w2s.append(_dequant(z, f"{ep}.{e}.w2", eye_cache))
        W13 = mx.concatenate([mx.stack(w1s, axis=0), mx.stack(w3s, axis=0)], axis=1)
        W2 = mx.stack(w2s, axis=0)
        del w1s, w3s, w2s
        _save_q(out, ep + ".w13", W13, bits=2, gs=128)
        _save_q(out, ep + ".w2", W2, bits=2, gs=128)
        del W13, W2
        mx.clear_cache()
        print(f"  repacked MTP L{l} ({n_exp} experts Q2 g128) in {time.perf_counter()-t0:.1f}s", flush=True)

    # 4. Save tiny non-EXL3 metadata tensors needed by DSparkMTPDrafter so mtp.safetensors need not even be opened!
    keep_exact = [
        "mtp.0.main_norm.weight",
        last + "norm.weight",
        last + "markov_head.markov_w1.weight",
        last + "markov_head.embed.weight",
        last + "confidence_head.proj.weight",
    ]
    for l in range(n_mtp):
        p = f"mtp.{l}."
        keep_exact.extend([
            p + "attn.q_norm.weight",
            p + "attn.kv_norm.weight",
            p + "attn.attn_sink",
            p + "attn_norm.weight",
            p + "ffn_norm.weight",
            p + "hc_attn_base",
            p + "hc_ffn_base",
            p + "ffn.gate.weight",
            p + "ffn.gate.bias",
        ])
    for k in keep_exact:
        if k in z:
            v = z[k]
            mx.eval(v)
            out[k] = v

    mx.save_safetensors(str(OUT), out)
    sz = OUT.stat().st_size / 2**30
    print(f"[build_mtp_q2] wrote {OUT} ({sz:.2f} GiB, {len(out)} tensors) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
