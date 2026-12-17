#!/usr/bin/env python3
"""CUDA or CPU nonlinear-refit Q4 converter for DeepSeek-V4.1-Flash-1214 Engram tables.

Reads local FP8+E8M0 safetensors shards (model-00047/48-of-00048.safetensors) on local SSD
and writes 1M-row 144-byte/row Q4 binary shards (L1.q4/*.bin, L14.q4/*.bin, ~103 GiB total)
using the exact verified 16-level codebook from ds41-full/engram4.py.
Resumable per 1M-row shard with atomic temp->rename + SHA256 receipt.
"""
import argparse
import hashlib
import json
import os
import struct
import time
from pathlib import Path

import numpy as np
import torch

LEVELS_NP = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)


def read_st_header(path: Path):
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return 8 + n, header


@torch.no_grad()
def encode_chunk(w_u8: np.ndarray, s_u8: np.ndarray, ref: torch.Tensor, mids: torch.Tensor) -> bytes:
    """Encode N rows (N x 256 FP8 E4M3 + N x 8 E8M0 scale) -> N x 144 bytes Q4."""
    n = w_u8.shape[0]
    wt = torch.from_numpy(w_u8).to(device=ref.device)
    st = torch.from_numpy(s_u8).to(device=ref.device)
    # Dequant FP8 E4M3 * 2^(e8m0 - 127)
    x = wt.view(torch.float8_e4m3fn).float().reshape(n * 8, 32)
    sc_in = torch.exp2(st.float().reshape(n * 8, 1) - 127.0)
    x = x * sc_in

    pivot = x.gather(1, x.abs().argmax(1, keepdim=True))
    best = torch.full_like(pivot, float("inf"))
    best_idx = torch.zeros_like(x, dtype=torch.long)
    best_scale = torch.zeros_like(pivot)

    for f in (-1.0, -0.9, -1.13, 1.0, 0.9, 1.13):
        step = pivot * (f / 127.0)
        q = torch.bucketize(x / torch.where(step == 0, torch.ones_like(step), step), mids)
        for _ in range(4):
            lv = ref[q]
            denom = lv.square().sum(1, keepdim=True).clamp_min(1.0)
            s = ((lv * x).sum(1, keepdim=True) / denom).half().float()
            loss = (lv * s - x).square().sum(1, keepdim=True)
            win = loss < best
            best_idx = torch.where(win, q, best_idx)
            best_scale = torch.where(win, s, best_scale)
            best = torch.minimum(best, loss)
            q = torch.bucketize(x / torch.where(s == 0, torch.ones_like(s), s), mids)

    packed = (best_idx[:, 0::2] | (best_idx[:, 1::2] << 4)).to(torch.uint8).reshape(n, 128)
    scales = best_scale.half().reshape(n, 8).view(torch.uint8)
    blob = torch.cat([packed, scales], dim=1).cpu().numpy()
    return blob.tobytes()


def convert_layer(shard_path: Path, layer_id: int, out_root: Path, chunk_rows: int = 32768):
    base, hdr = read_st_header(shard_path)
    wk = f"layers.{layer_id}.engram.embed.weight"
    sk = f"layers.{layer_id}.engram.embed.scale"
    n_rows = int(hdr[wk]["shape"][0])
    w_off = base + int(hdr[wk]["data_offsets"][0])
    s_off = base + int(hdr[sk]["data_offsets"][0])

    out_dir = out_root / f"L{layer_id}.q4"
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = out_root / f"L{layer_id}.q4.receipt.json"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {"layer": layer_id, "rows": n_rows, "shards": {}}

    ref = torch.tensor(LEVELS_NP, device="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.float32)
    mids = (ref[1:] + ref[:-1]) * 0.5

    t0 = time.time()
    shard_rows = 1 << 20  # 1,048,576 rows per bin file (matches ds41-full lookup)
    fd = os.open(str(shard_path), os.O_RDONLY)
    try:
        for start in range(0, n_rows, shard_rows):
            cnt = min(shard_rows, n_rows - start)
            fname = f"{start:09d}.bin"
            dst = out_dir / fname
            expected_bytes = cnt * 144
            if dst.exists() and dst.stat().st_size == expected_bytes and fname in receipt["shards"]:
                continue
            tmp = out_dir / (fname + ".tmp")
            h = hashlib.sha256()
            with tmp.open("wb") as fout:
                for off in range(0, cnt, chunk_rows):
                    cur = min(chunk_rows, cnt - off)
                    row_idx = start + off
                    wb = os.pread(fd, cur * 256, w_off + row_idx * 256)
                    sb = os.pread(fd, cur * 8, s_off + row_idx * 8)
                    w_arr = np.frombuffer(wb, dtype=np.uint8).copy().reshape(cur, 256)
                    s_arr = np.frombuffer(sb, dtype=np.uint8).copy().reshape(cur, 8)
                    blob = encode_chunk(w_arr, s_arr, ref, mids)
                    fout.write(blob)
                    h.update(blob)
            os.replace(tmp, dst)
            receipt["shards"][fname] = {"rows": cnt, "sha256": h.hexdigest()}
            receipt_tmp = receipt_path.with_suffix(".tmp")
            receipt_tmp.write_text(json.dumps(receipt, indent=2))
            os.replace(receipt_tmp, receipt_path)
            done = start + cnt
            if (start // shard_rows) % 25 == 0 or done == n_rows:
                dt = time.time() - t0
                rate = done / max(dt, 1e-3) / 1e6
                print(
                    f"[L{layer_id}] {done:,}/{n_rows:,} ({100*done/n_rows:.1f}%) "
                    f"{rate:.2f}M rows/s  elapsed={dt:.0f}s",
                    flush=True,
                )
    finally:
        os.close(fd)

    print(f"[L{layer_id}] DONE {n_rows:,} rows in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engram-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--chunk-rows", type=int, default=32768)
    args = ap.parse_args()

    src = Path(args.engram_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    convert_layer(src / "model-00047-of-00048.safetensors", 1, out, args.chunk_rows)
    convert_layer(src / "model-00048-of-00048.safetensors", 14, out, args.chunk_rows)


if __name__ == "__main__":
    main()