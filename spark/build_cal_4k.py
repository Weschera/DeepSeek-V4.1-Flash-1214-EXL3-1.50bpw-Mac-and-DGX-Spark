#!/usr/bin/env python3
"""Build a 100%-unique, non-contaminated 280x4096 calibration pack for DeepSeek-V4.1-Flash-1214.

Default mode (offline-safe, zero repetition):
  Extracts strictly non-repeating 4096-token spans from exllamav3's standard_cal_data
  (code, technical, c4, wiki, multilingual) — never loops or duplicates text.

--hf_enrich mode (on RunPod with fast internet):
  Streams strictly non-repeating, coherent 4K coding, math/reasoning, and web-edu docs from
  public training corpora (never eval suites), topped up with local standard_cal_data to reach
  exact target rows with zero duplicates.
"""
import argparse
import os
import sys
import torch
from safetensors.torch import save_file


def take_unique_rows(ids: list[int], cols: int, max_rows: int) -> list[list[int]]:
    n_avail = len(ids) // cols
    n_take = min(n_avail, max_rows)
    return [ids[i * cols : (i + 1) * cols] for i in range(n_take)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--exl3_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=280)
    ap.add_argument("--cols", type=int, default=4096)
    ap.add_argument("--hf_enrich", action="store_true",
                    help="Stream unique code/math/edu docs from HuggingFace datasets")
    args = ap.parse_args()

    sys.path.insert(0, args.exl3_dir)
    from exllamav3 import Config, Tokenizer

    cfg = Config.from_directory(args.model_dir)
    tok = Tokenizer.from_config(cfg)
    vocab = tok.actual_vocab_size
    print(f"Loaded tokenizer: actual_vocab_size={vocab}")

    cal_dir = os.path.join(args.exl3_dir, "exllamav3", "conversion", "standard_cal_data")
    all_rows: list[list[int]] = []

    if args.hf_enrich:
        try:
            from datasets import load_dataset

            hf_sources = [
                ("hf_code", "OpenCoder-LLM/opc-sft-stage2", "package_instruct", "train", "output", 80),
                ("hf_math", "AI-MO/NuminaMath-CoT", None, "train", "solution", 60),
                ("hf_edu", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", 50),
            ]
            bos = getattr(tok, "bos_token_id", 0) or 0
            for label, repo, cfg_name, split, field, target in hf_sources:
                try:
                    ds = load_dataset(repo, cfg_name, split=split, streaming=True)
                    buf: list[int] = []
                    need = target * args.cols
                    for ex in ds:
                        txt = ex.get(field) or ""
                        if len(txt) < 400:
                            continue
                        buf.append(bos)
                        buf.extend(tok.encode(txt, add_bos=False).view(-1).tolist())
                        if len(buf) >= need:
                            break
                    got = take_unique_rows(buf, args.cols, target)
                    all_rows.extend(got)
                    print(f"  {label:20s}: {len(got):3d} unique rows x {args.cols}")
                except Exception as e:
                    print(f"  WARN: {label} skipped ({e})")
        except Exception as e:
            print(f"  WARN: datasets not available ({e}); using local standard_cal_data only")

    local_order = [
        ("code.utf8", 90),
        ("technical.utf8", 30),
        ("c4.utf8", 70),
        ("wiki.utf8", 85),
        ("multilingual.utf8", 30),
    ]
    for fname, cap in local_order:
        if len(all_rows) >= args.rows:
            break
        fpath = os.path.join(cal_dir, fname)
        assert os.path.exists(fpath), f"Missing calibration source: {fpath}"
        with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
            ids = tok.encode(f.read(), add_bos=False).view(-1).tolist()
        need_more = min(cap, args.rows - len(all_rows))
        got = take_unique_rows(ids, args.cols, need_more)
        all_rows.extend(got)
        print(f"  {fname:20s}: {len(got):3d} unique rows x {args.cols} (avail={len(ids)//args.cols})")

    assert len(all_rows) > 0, "No calibration rows produced"
    packed = torch.tensor(all_rows, dtype=torch.int32).contiguous()

    gen = torch.Generator().manual_seed(1214)
    perm = torch.randperm(packed.shape[0], generator=gen)
    packed = packed[perm].contiguous()

    row_hashes = {bytes(r.numpy().tobytes()) for r in packed}
    assert len(row_hashes) == packed.shape[0], f"Duplicate rows detected: {len(row_hashes)} vs {packed.shape[0]}"
    min_id, max_id = int(packed.min().item()), int(packed.max().item())
    assert 0 <= min_id and max_id < vocab, f"Token ID out of bounds: [{min_id}, {max_id}] vs vocab {vocab}"

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_file({"input_ids": packed}, args.out)
    print(f"WROTE {args.out}: shape={tuple(packed.shape)} unique_rows={len(row_hashes)} range=[{min_id}, {max_id}]")


if __name__ == "__main__":
    main()
