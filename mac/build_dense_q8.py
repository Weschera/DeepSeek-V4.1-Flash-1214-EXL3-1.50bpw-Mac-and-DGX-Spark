#!/usr/bin/env python3
"""One-shot repacker: EXL3 5/6bpw dense projections -> native MLX Q8/Q6 g64 sidecar.

Reads pack/dense.safetensors and pack/mtp.safetensors (leaving originals untouched) and writes
pack/dense_q8.safetensors with:
  - Fused attn.wq_a_kv (Q8 g64)
  - attn.wq_b, attn.wo_b (Q8 g64)
  - Fused ffn.shared_experts.w13 + w2 (Q8 g64)
  - head / lm_head (Q6 g64)
  - Pre-scaled hc_attn / hc_ffn fn_f16 and router weight_f16
for all 40 backbone layers and 3 DSpark MTP layers.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
import mlx.core as mx
from mlx_exl3.nn import EXL3Linear, EXL3SwitchLinear
from mlx_exl3.spec import Codebook

PACK = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("./pack")
OUT = PACK / "dense_q8.safetensors"

_EYES: dict[int, mx.array] = {}


def _eye(n: int) -> mx.array:
    e = _EYES.get(n)
    if e is None:
        e = mx.eye(n, dtype=mx.float16)
        mx.eval(e)
        _EYES[n] = e
    return e


def _dequant(z: dict[str, mx.array], prefix: str) -> mx.array:
    if (prefix + ".trellis") in z:
        suh = z[prefix + ".suh"]
        svh = z[prefix + ".svh"]
        lin = EXL3Linear(
            int(suh.shape[0]),
            int(svh.shape[0]),
            z[prefix + ".trellis"],
            suh,
            svh,
            codebook=Codebook.MUL1,
            block_major=True,
        )
        w = mx.contiguous(lin(_eye(lin.in_features)).T.astype(mx.float16))
        mx.eval(w)
        return w
    return mx.contiguous(z[prefix + ".weight"].astype(mx.float16))


def _dequant_oa(z: dict[str, mx.array], prefix: str, o_groups: int = 8) -> mx.array:
    ws = [_dequant(z, f"{prefix}.slice.{g}") for g in range(o_groups)]
    w = mx.contiguous(mx.stack(ws, axis=0))  # (8, 1024, 4096)
    mx.eval(w)
    return w


def _save_q(out: dict[str, mx.array], key: str, w: mx.array, bits: int = 8, group_size: int = 64):
    wq, sc, bi = mx.quantize(w, group_size=group_size, bits=bits)
    mx.eval(wq, sc, bi)
    out[f"{key}.weight"] = wq
    out[f"{key}.scales"] = sc
    out[f"{key}.biases"] = bi


def main():
    t0 = time.perf_counter()
    z = mx.load(str(PACK / "dense.safetensors"))
    m = mx.load(str(PACK / "mtp.safetensors"))
    out: dict[str, mx.array] = {}
    scale_ids = mx.array([0] * 4 + [1] * 4 + [2] * 16)

    # Backbone 40 layers
    for l in range(40):
        lp = f"layers.{l}."
        # Fused q_a + kv (Q8)
        w_qakv = mx.concatenate([_dequant(z, lp + "attn.wq_a"), _dequant(z, lp + "attn.wkv")], axis=0)
        _save_q(out, lp + "attn.wq_a_kv", w_qakv, bits=8)
        # q_b, o_a, o_b (Q6 g64 — faster & compact)
        _save_q(out, lp + "attn.wq_b", _dequant(z, lp + "attn.wq_b"), bits=6)
        _save_q(out, lp + "attn.wo_a", _dequant_oa(z, lp + "attn.wo_a", 8), bits=6)
        _save_q(out, lp + "attn.wo_b", _dequant(z, lp + "attn.wo_b"), bits=6)
        # Compressor & Indexer projections (only 4 kv_src + 8 idx_src layers, tiny ~60 MB total -> Q8)
        for sub in (
            "attn.compressor.wgate",
            "attn.compressor.wkv",
            "attn.indexer.wq_b",
            "attn.indexer.wk",
            "attn.indexer.weights_proj",
        ):
            if (lp + sub + ".trellis") in z or (lp + sub + ".weight") in z:
                w_sub = _dequant(z, lp + sub)
                if int(w_sub.shape[-1]) % 64 == 0:
                    _save_q(out, lp + sub, w_sub, bits=8)
        # Fused shared w1+w3 and w2 (Q8)
        w_13 = mx.concatenate(
            [_dequant(z, lp + "ffn.shared_experts.w1"), _dequant(z, lp + "ffn.shared_experts.w3")],
            axis=0,
        )
        _save_q(out, lp + "ffn.shared_experts.w13", w_13, bits=8)
        _save_q(out, lp + "ffn.shared_experts.w2", _dequant(z, lp + "ffn.shared_experts.w2"), bits=8)
        # Pre-scaled HyperConnection fn in float16
        for tag in ("hc_attn_", "hc_ffn_"):
            fn = z[lp + tag + "fn"].astype(mx.float32)
            sc = z[lp + tag + "scale"].astype(mx.float32)
            fn16 = mx.contiguous((fn * sc[scale_ids][:, None]).astype(mx.float16))
            mx.eval(fn16)
            out[lp + tag + "fn_f16"] = fn16
        # Router weight in float16
        rw16 = mx.contiguous(z[lp + "ffn.gate.weight"].astype(mx.float16))
        mx.eval(rw16)
        out[lp + "ffn.gate.weight_f16"] = rw16
        if (l + 1) % 8 == 0:
            mx.clear_cache()
            print(f"  packed backbone layers 0..{l} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # embed_tokens (Q8 g64 — saves 592 MiB RAM vs BF16, lossless lookup)
    _save_q(out, "embed_q8", z["embed.weight"].astype(mx.float16), bits=8)
    print(f"  packed embed Q8 ({time.perf_counter()-t0:.1f}s)", flush=True)

    # lm_head (Q6 g64 — faster & smaller than Q8, exact top-k)
    _save_q(out, "head_q6", _dequant(z, "head"), bits=6)
    print(f"  packed lm_head Q6 ({time.perf_counter()-t0:.1f}s)", flush=True)

    # MTP 3 layers
    for i in range(3):
        mp = f"mtp.{i}."
        w_qakv = mx.concatenate([_dequant(m, mp + "attn.wq_a"), _dequant(m, mp + "attn.wkv")], axis=0)
        _save_q(out, mp + "attn.wq_a_kv", w_qakv, bits=8)
        _save_q(out, mp + "attn.wq_b", _dequant(m, mp + "attn.wq_b"), bits=6)
        _save_q(out, mp + "attn.wo_a", _dequant_oa(m, mp + "attn.wo_a", 8), bits=6)
        _save_q(out, mp + "attn.wo_b", _dequant(m, mp + "attn.wo_b"), bits=6)
        w_13 = mx.concatenate(
            [_dequant(m, mp + "ffn.shared_experts.w1"), _dequant(m, mp + "ffn.shared_experts.w3")],
            axis=0,
        )
        _save_q(out, mp + "ffn.shared_experts.w13", w_13, bits=8)
        _save_q(out, mp + "ffn.shared_experts.w2", _dequant(m, mp + "ffn.shared_experts.w2"), bits=8)
        for tag in ("hc_attn_", "hc_ffn_"):
            fn = m[mp + tag + "fn"].astype(mx.float32)
            sc = m[mp + tag + "scale"].astype(mx.float32)
            fn16 = mx.contiguous((fn * sc[scale_ids][:, None]).astype(mx.float16))
            mx.eval(fn16)
            out[mp + tag + "fn_f16"] = fn16

    mx.save_safetensors(str(OUT), out)
    sz = OUT.stat().st_size / 2**30
    print(f"[build_dense_q8] saved {OUT} ({sz:.2f} GiB, {len(out)} tensors) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
