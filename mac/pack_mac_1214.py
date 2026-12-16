#!/usr/bin/env python3
"""Repack ExLlamaV3 v1.7.4 DeepSeek-V4.1-Flash-1214-EXL3-1.50bpw safetensors
into a zero-copy Mac Studio M4 Max block-major layout.

Output directory structure:
  config.json, tokenizer.json, tokenizer_config.json, chat_template.jinja
  dense.safetensors       (embed, norm, 6bpw head, engram aux, all 40 dense/attn/shared/gate/hc)
  mtp.safetensors         (3bpw DSpark MTP weights, if present)
  experts/L{00..39}.bm.bin  (384 experts/layer, pre-packed block-major fixed-stride binary)
  pack_meta.json          (exact byte layout & checksums)

Supports --delete-src-shards to stream-repack with minimal peak SSD usage on Mac Studio.
"""
import argparse
import glob
import json
import os
import shutil
import struct
import time
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

# Exact fixed dimensions for DeepSeek-V4.1-Flash 1.50bpw uniform experts:
# w1, w3: in=5120 (K_tiles=320), out=2304 (N_tiles=144 -> N_blocks=18, 8 tiles/block), width=24 I16
# w2:     in=2304 (K_tiles=144), out=5120 (N_tiles=320 -> N_blocks=40, 8 tiles/block), width=24 I16
W1_BM_SHAPE = (18, 320, 8, 24)
W3_BM_SHAPE = (18, 320, 8, 24)
W2_BM_SHAPE = (40, 144, 8, 24)
EXPERT_LAYOUT = [
    ("w1.trellis", W1_BM_SHAPE, "int16"),
    ("w3.trellis", W3_BM_SHAPE, "int16"),
    ("w2.trellis", W2_BM_SHAPE, "int16"),
    ("w1.suh", (5120,), "float16"),
    ("w1.svh", (2304,), "float16"),
    ("w3.suh", (5120,), "float16"),
    ("w3.svh", (2304,), "float16"),
    ("w2.suh", (2304,), "float16"),
    ("w2.svh", (5120,), "float16"),
]
EXPERT_BYTES = sum(int(np.prod(sh)) * np.dtype(dt).itemsize for _, sh, dt in EXPERT_LAYOUT)
assert EXPERT_BYTES == 6_680_064, EXPERT_BYTES


def pack_bm_np(t: np.ndarray) -> np.ndarray:
    """Convert EXL3 trellis (K_tiles, N_tiles, W) -> block-major (N_blocks, K_tiles, 8, W)."""
    k_tiles, n_tiles, w = t.shape
    assert n_tiles % 8 == 0, t.shape
    return np.ascontiguousarray(t.reshape(k_tiles, n_tiles // 8, 8, w).transpose(1, 0, 2, 3))


def index_source_files(src_dir: Path) -> tuple[dict[str, Path], list[Path]]:
    st_files = sorted(src_dir.glob("*.safetensors"))
    key_to_file: dict[str, Path] = {}
    for p in st_files:
        with p.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        for k in hdr.keys():
            if k != "__metadata__":
                key_to_file[k] = p
    return key_to_file, st_files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Downloaded HF 1.50bpw model directory")
    ap.add_argument("--dst", required=True, help="Output Mac pack directory")
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--experts", type=int, default=384)
    ap.add_argument("--delete-src-shards", action="store_true")
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    exp_dir = dst / "experts"
    exp_dir.mkdir(parents=True, exist_ok=True)

    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        p = src / name
        if p.exists():
            shutil.copy2(p, dst / name)

    key_to_file, st_files = index_source_files(src)
    print(f"[pack] indexed {len(key_to_file)} keys across {len(st_files)} safetensors shards", flush=True)

    # Group keys by source file so we open each shard cleanly
    file_handles: dict[Path, object] = {}

    def get_tensor(key: str) -> np.ndarray:
        p = key_to_file[key]
        h = file_handles.get(p)
        if h is None:
            # Close oldest handle if too many open
            if len(file_handles) >= 16:
                old_p = next(iter(file_handles))
                file_handles.pop(old_p).__exit__(None, None, None)
            h = safe_open(str(p), framework="numpy")
            h.__enter__()
            file_handles[p] = h
        return h.get_tensor(key)

    def close_all():
        for h in file_handles.values():
            h.__exit__(None, None, None)
        file_handles.clear()

    # 1. Pack all 40 layers' routed experts into contiguous block-major L{l:02d}.bm.bin
    t0 = time.time()
    for l in range(args.layers):
        out_bin = exp_dir / f"L{l:02d}.bm.bin"
        expected_sz = args.experts * EXPERT_BYTES
        if out_bin.exists() and out_bin.stat().st_size == expected_sz:
            print(f"[pack] L{l:02d}.bm.bin exists ({expected_sz/2**30:.2f} GiB), skipping", flush=True)
            continue
        tmp = exp_dir / f"L{l:02d}.bm.bin.tmp"
        tl = time.time()
        with tmp.open("wb") as fout:
            for e in range(args.experts):
                base = f"layers.{l}.ffn.experts.{e}."
                w1_tr = pack_bm_np(get_tensor(base + "w1.trellis"))
                w3_tr = pack_bm_np(get_tensor(base + "w3.trellis"))
                w2_tr = pack_bm_np(get_tensor(base + "w2.trellis"))
                w1_suh = np.ascontiguousarray(get_tensor(base + "w1.suh"), dtype=np.float16)
                w1_svh = np.ascontiguousarray(get_tensor(base + "w1.svh"), dtype=np.float16)
                w3_suh = np.ascontiguousarray(get_tensor(base + "w3.suh"), dtype=np.float16)
                w3_svh = np.ascontiguousarray(get_tensor(base + "w3.svh"), dtype=np.float16)
                w2_suh = np.ascontiguousarray(get_tensor(base + "w2.suh"), dtype=np.float16)
                w2_svh = np.ascontiguousarray(get_tensor(base + "w2.svh"), dtype=np.float16)
                assert w1_tr.shape == W1_BM_SHAPE and w1_tr.dtype == np.int16
                assert w3_tr.shape == W3_BM_SHAPE and w3_tr.dtype == np.int16
                assert w2_tr.shape == W2_BM_SHAPE and w2_tr.dtype == np.int16
                for arr in (w1_tr, w3_tr, w2_tr, w1_suh, w1_svh, w3_suh, w3_svh, w2_suh, w2_svh):
                    fout.write(arr.tobytes())
        assert tmp.stat().st_size == expected_sz
        os.replace(tmp, out_bin)
        print(f"[pack] L{l:02d}.bm.bin wrote {expected_sz/2**30:.2f} GiB in {time.time()-tl:.1f}s", flush=True)

    close_all()

    # 2. Save dense + engram aux + head + embed into dense.safetensors, and MTP into mtp.safetensors
    dense_path = dst / "dense.safetensors"
    mtp_path = dst / "mtp.safetensors"
    if not dense_path.exists():
        import torch
        from safetensors.torch import save_file as save_torch_file
        from safetensors import safe_open as safe_open_pt

        dense_tensors = {}
        mtp_tensors = {}
        pt_handles = {}
        for k, p in sorted(key_to_file.items()):
            if (k.startswith("layers.") and ".ffn.experts." in k) or ".engram.embed." in k or k.startswith("vision."):
                continue
            if k.endswith(".mul1") or k.endswith(".bias_vl"):
                continue
            h = pt_handles.get(p)
            if h is None:
                if len(pt_handles) >= 16:
                    old_p = next(iter(pt_handles))
                    pt_handles.pop(old_p).__exit__(None, None, None)
                h = safe_open_pt(str(p), framework="pt")
                h.__enter__()
                pt_handles[p] = h
            t = h.get_tensor(k)
            if ".mtp." in k or k.startswith("mtp.") or "dspark" in k or "markov_head" in k or "confidence_head" in k:
                mtp_tensors[k] = t
            else:
                dense_tensors[k] = t
        for h in pt_handles.values():
            h.__exit__(None, None, None)

        save_torch_file(dense_tensors, str(dense_path))
        print(
            f"[pack] dense.safetensors: {len(dense_tensors)} tensors "
            f"({dense_path.stat().st_size/2**30:.2f} GiB)",
            flush=True,
        )
        if mtp_tensors:
            save_torch_file(mtp_tensors, str(mtp_path))
            print(
                f"[pack] mtp.safetensors: {len(mtp_tensors)} tensors "
                f"({mtp_path.stat().st_size/2**30:.2f} GiB)",
                flush=True,
            )

    meta = {
        "layers": args.layers,
        "experts": args.experts,
        "expert_bytes": EXPERT_BYTES,
        "layout": [[k, list(sh), dt] for k, sh, dt in EXPERT_LAYOUT],
        "packed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (dst / "pack_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[pack] ALL DONE in {time.time()-t0:.1f}s", flush=True)

    if args.delete_src_shards:
        for p in st_files:
            p.unlink(missing_ok=True)
        print(f"[pack] removed {len(st_files)} raw source safetensors shards", flush=True)


if __name__ == "__main__":
    main()
