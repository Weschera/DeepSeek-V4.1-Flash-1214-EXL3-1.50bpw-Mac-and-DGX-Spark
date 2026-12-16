#!/usr/bin/env python3
"""Optimized Apple Silicon M4 Max MLX runtime for DeepSeek-V4.1-Flash-1214-EXL3-1.50bpw.

Supports two comparable modes on the exact same pack for verifiable A/B benchmarking:
  - mode='baseline':  mimics ds41-full style (12 resident layers, unfused EXL3SwitchLinear
                      3-call gate/up/down, per-layer mx.eval sync, synchronous Engram reads,
                      96-slot paged bank, sync on every paged layer).
  - mode='optimized': maximizes resident layers (~24-28/40 while keeping oMLX :8895 intact
                      and macOS pressure == 1), fused Metal EXL3 MoE kernels
                      (hadamard_128_dual_broadcast_indexed -> exl3_moe_gate_up_swiglu_prehad
                      -> exl3_moe_down_weighted_sum), fused 5bpw EXL3 SharedMLP
                      (hadamard_128_dual -> exl3_dense_gate_up_swiglu_prehad -> exl3_gemv_post_had),
                      single-call 6bpw block-major EXL3 lm_head, zero-sync resident layer graph,
                      persistent open FDs + 144-slot block-major LRU banks with zero-sync hit path,
                      and async background Q4 Engram row prefetch overlapped with GPU compute.
"""
from __future__ import annotations

import fcntl
import gc
import json
import math
import os
import subprocess
import sys
import threading
import time
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait
from functools import lru_cache
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Regex, Tokenizer, normalizers as norm

# Ensure latest mlx-exl3 (60500c6 with fused Metal MoE + dense SwiGLU kernels) is importable
_MLX_EXL3_SRC = os.environ.get("MLX_EXL3_SRC", "")
if _MLX_EXL3_SRC and _MLX_EXL3_SRC not in sys.path:
    sys.path.insert(0, _MLX_EXL3_SRC)

from mlx_lm.models import deepseek_v41 as d
from mlx_lm.models.deepseek_v41 import _append, _collapse, _window_indices
from mlx_exl3.kernels import (
    exl3_dense_gate_up_swiglu_prehad,
    exl3_gemv_post_had,
    exl3_moe_down_dedup_weighted_sum,
    exl3_moe_down_weighted_sum,
    exl3_moe_gate_up_swiglu_prehad,
    exl3_moe_prefill_gather_mm,
    hadamard_128_dual,
    hadamard_128_dual_broadcast_indexed,
    pack_trellis_block_major,
)
from mlx_exl3.nn import EXL3Linear, EXL3SwitchLinear
from mlx_exl3.spec import Codebook

# Exact fixed layout matching pack_mac_1214.py
W1_BM_SHAPE = (18, 320, 8, 24)
W3_BM_SHAPE = (18, 320, 8, 24)
W2_BM_SHAPE = (40, 144, 8, 24)
EXPERT_BYTES = 6_680_064

LEVELS_Q4 = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)


def vm_pressure_level() -> int:
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], timeout=3
        ).strip()
        return int(out)
    except Exception:
        return 1


def swap_used_mb() -> float:
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=3)
        for part in out.split():
            if part.startswith("used"):
                pass
        import re
        m = re.search(r"used\s*=\s*([0-9.]+)M", out)
        return float(m.group(1)) if m else 0.0
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Engram Hashing + Persistent-FD Async Q4 Table Reader
# ---------------------------------------------------------------------------

def build_compressed_vocab(tok: Tokenizer, expected_vocab: int) -> np.ndarray:
    normal = norm.Sequence(
        [
            norm.NFKC(),
            norm.NFD(),
            norm.StripAccents(),
            norm.Lowercase(),
            norm.Replace(Regex(r"[ \t\r\n]+"), " "),
            norm.Replace(Regex("^ $"), "\ue000"),
            norm.Strip(),
            norm.Replace("\ue000", " "),
        ]
    )
    table = {}
    idx = []
    for j in range(tok.get_vocab_size()):
        s = tok.decode([j], skip_special_tokens=False)
        key = tok.id_to_token(j) if "\ufffd" in s else (normal.normalize_str(s) or s)
        idx.append(table.setdefault(key, len(table)))
    assert len(table) == expected_vocab, (len(table), expected_vocab)
    return np.array(idx, dtype=np.int64)


class EngramHashes:
    def __init__(self, cfg: dict, vocab_table: np.ndarray):
        self.table = vocab_table
        self.pad = int(vocab_table[cfg["engram_pad_token_id"]])
        n = cfg["engram_vocab_size"] - 1
        mod, mul = [], []
        for layer, size in zip(cfg["engram_layer_ids"], cfg["engram_num_embeddings"]):
            a = []
            for _ in range((cfg["engram_max_ngram_size"] - 1) * cfg["engram_n_heads"]):
                n += 1
                while any(n % j == 0 for j in range(2, math.isqrt(n) + 1)):
                    n += 1
                a.append(n)
            assert sum(a) == size
            mod.append(a)
            rng = np.random.default_rng(10007 * layer)
            bound = (2**63 - 1) // cfg["engram_compressed_vocab_size"] // 2
            mul.append(rng.integers(0, bound, size=cfg["engram_max_ngram_size"], dtype=np.int64) * 2 + 1)
        self.mod = np.asarray(mod, dtype=np.int64)
        self.offset = self.mod.cumsum(1) - self.mod
        self.mul = np.asarray(mul, dtype=np.int64)
        self.state = np.full(3, self.pad, dtype=np.int64)

    def reset(self):
        self.state.fill(self.pad)

    def update(self, ids: np.ndarray) -> np.ndarray:
        seq = np.concatenate((self.state, self.table[ids]))
        self.state = seq[-3:].copy()
        windows = np.lib.stride_tricks.sliding_window_view(seq, 4)[:, ::-1]
        v = np.bitwise_xor.accumulate(windows[:, None, :] * self.mul, axis=-1)[:, :, 1:]
        return np.repeat(v, 8, axis=-1) % self.mod + self.offset


class Q4EngramStore:
    """Persistent-FD, LRU-cached Q4 Engram reader with parallel miss reads + background prefetch."""

    def __init__(self, engram_root: Path, cfg: dict, cache_rows: int = 262144):
        self.root = engram_root
        self.layer_ids = list(cfg["engram_layer_ids"])
        self.num_emb = dict(zip(self.layer_ids, cfg["engram_num_embeddings"]))
        self.fds: dict[tuple[int, int], int] = {}
        self._fd_lock = threading.Lock()
        self.cache_rows = cache_rows
        self._cache: dict[int, dict[int, bytes]] = {l: {} for l in self.layer_ids}
        self._cache_lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="engram")
        self.io_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="engram-io")
        self.stats = Counter()

    def _get_fd(self, layer: int, start: int) -> int:
        key = (layer, start)
        fd = self.fds.get(key)
        if fd is not None:
            return fd
        with self._fd_lock:
            fd = self.fds.get(key)
            if fd is None:
                p = self.root / f"L{layer}.q4" / f"{start:09d}.bin"
                fd = os.open(str(p), os.O_RDONLY)
                try:
                    fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
                except OSError:
                    pass
                self.fds[key] = fd
            return fd

    def _pread_row(self, layer: int, row_id: int) -> bytes:
        start = (row_id >> 20) << 20
        fd = self._get_fd(layer, start)
        raw = os.pread(fd, 144, 144 * (row_id - start))
        if len(raw) != 144:
            raise EOFError(f"short engram read L{layer} row={row_id}")
        return raw

    def lookup(self, layer: int, ids: np.ndarray) -> np.ndarray:
        flat, inv = np.unique(ids.ravel(), return_inverse=True)
        row_ids = flat.tolist()
        cache = self._cache[layer]
        rows: list[bytes | None] = [None] * len(row_ids)
        miss_pos: list[int] = []
        miss_ids: list[int] = []
        hits = 0
        with self._cache_lock:
            for idx_i, rid in enumerate(row_ids):
                hit = cache.get(rid)
                if hit is not None:
                    rows[idx_i] = hit
                    hits += 1
                else:
                    miss_pos.append(idx_i)
                    miss_ids.append(rid)
        if miss_ids:
            if len(miss_ids) >= 4:
                fetched = list(self.io_pool.map(lambda r: self._pread_row(layer, r), miss_ids))
            else:
                fetched = [self._pread_row(layer, r) for r in miss_ids]
            with self._cache_lock:
                if len(cache) + len(fetched) > self.cache_rows:
                    # Drop oldest 25% cheaply (Python dict preserves insertion order)
                    drop = max(len(fetched), self.cache_rows // 4)
                    for k in list(cache.keys())[:drop]:
                        del cache[k]
                for idx_i, rid, raw in zip(miss_pos, miss_ids, fetched):
                    cache[rid] = raw
                    rows[idx_i] = raw
                self.stats["misses"] += len(miss_ids)
        if hits:
            self.stats["hits"] += hits
        buf = np.frombuffer(b"".join(rows), dtype=np.uint8).reshape(-1, 144)
        b = buf[:, :128]
        u = np.stack((b & 15, b >> 4), axis=-1).reshape(-1, 8, 32)
        sc = buf[:, 128:].copy().view("<f2").astype(np.float32)
        return (LEVELS_Q4[u] * sc[..., None]).reshape(-1, 256)[inv].reshape(*ids.shape, 256)

    def prefetch_async(self, ids_both: np.ndarray):
        """Submit L1 and L14 Q4 lookups concurrently in background threads."""
        f1 = self.pool.submit(self.lookup, 1, ids_both[:, 0])
        f14 = self.pool.submit(self.lookup, 14, ids_both[:, 1])
        return {1: f1, 14: f14}

    def close(self):
        self.pool.shutdown(wait=False)
        self.io_pool.shutdown(wait=False)
        for fd in self.fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self.fds.clear()


class EngramMemory:
    def __init__(self, layer: int, wkv_f16: mx.array, q_weight: mx.array, k_weight: mx.array):
        self.layer = layer
        self.wkv_t = mx.contiguous(wkv_f16.T)  # (6144, 25600) F16
        self.qk = (q_weight.astype(mx.float32) * k_weight.astype(mx.float32))
        mx.eval(self.wkv_t, self.qk)

    def __call__(self, x: mx.array, h_np: np.ndarray) -> mx.array:
        h = mx.array(h_np.reshape(-1, 6144), dtype=mx.float16)
        kv = (h @ self.wkv_t).astype(mx.float32)
        key = kv[:, :20480].reshape(-1, 4, 5120)
        value = kv[:, 20480:]
        z = x[0].astype(mx.float32)
        r = mx.rsqrt(mx.mean(z * z, -1) + 1e-20) * mx.rsqrt(mx.mean(key * key, -1) + 1e-20)
        g = mx.sum(z * self.qk * key, -1) * r * (5120**-0.5)
        v = mx.sqrt(mx.maximum(mx.abs(g), 1e-6))
        a = mx.sigmoid(mx.where(g < 0, -v, v))
        return (z + a[..., None] * value[:, None, :])[None].astype(x.dtype)


# ---------------------------------------------------------------------------
# Fused EXL3 SharedMLP (5 bpw)
# ---------------------------------------------------------------------------

class FusedEXL3SharedMLP(nn.Module):
    """Fused 5bpw EXL3 SharedMLP using hadamard_128_dual + exl3_dense_gate_up_swiglu_prehad."""

    def __init__(self, gate: EXL3Linear, up: EXL3Linear, down: EXL3Linear, limit: float = 10.0, fused: bool = True):
        super().__init__()
        self.gate_proj = gate
        self.up_proj = up
        self.down_proj = down
        self.limit = float(limit)
        self.fused = bool(fused)
        self.activation = d.DeepseekV41SwiGLU(limit)

    def __call__(self, x: mx.array) -> mx.array:
        if self.fused and x.ndim == 2 and x.shape[0] <= 8 and self.gate_proj.block_major:
            x16 = x.astype(mx.float16)
            xh_g, xh_u = hadamard_128_dual(x16, self.gate_proj.suh, self.up_proj.suh)
            act_h = exl3_dense_gate_up_swiglu_prehad(
                xh_g,
                xh_u,
                self.gate_proj.trellis,
                self.gate_proj.svh,
                self.up_proj.trellis,
                self.up_proj.svh,
                self.down_proj.suh,
                codebook=Codebook.MUL1,
                swiglu_limit=self.limit,
            )
            return exl3_gemv_post_had(
                act_h,
                self.down_proj.trellis,
                self.down_proj.svh,
                codebook=Codebook.MUL1,
                out_dtype=x.dtype,
                block_major=True,
            )
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        return self.down_proj(self.activation(up, gate).astype(x.dtype))


# ---------------------------------------------------------------------------
# Resident & Paged Uniform 1.50bpw Block-Major MoE Experts
# ---------------------------------------------------------------------------

def _alloc_bank(n: int):
    """Allocate contiguous block-major Metal tensors + writable zero-copy NumPy views."""
    g_tr = mx.zeros((n, *W1_BM_SHAPE), dtype=mx.int16)
    u_tr = mx.zeros((n, *W3_BM_SHAPE), dtype=mx.int16)
    d_tr = mx.zeros((n, *W2_BM_SHAPE), dtype=mx.int16)
    g_suh = mx.zeros((n, 5120), dtype=mx.float16)
    g_svh = mx.zeros((n, 2304), dtype=mx.float16)
    u_suh = mx.zeros((n, 5120), dtype=mx.float16)
    u_svh = mx.zeros((n, 2304), dtype=mx.float16)
    d_suh = mx.zeros((n, 2304), dtype=mx.float16)
    d_svh = mx.zeros((n, 5120), dtype=mx.float16)
    tensors = (g_tr, u_tr, d_tr, g_suh, g_svh, u_suh, u_svh, d_suh, d_svh)
    mx.eval(*tensors)
    views = [np.asarray(t) for t in tensors]
    for v in views:
        assert v.flags.c_contiguous and v.flags.writeable
    return tensors, views


_EXPERT_SLICE_OFFS = (
    (0, 2211840),
    (2211840, 4423680),
    (4423680, 6635520),
    (6635520, 6645760),
    (6645760, 6650368),
    (6650368, 6660608),
    (6660608, 6665216),
    (6665216, 6669824),
    (6669824, 6680064),
)
_IO_TLS = threading.local()


def _pread_expert_into_slot(fd: int, expert_id: int, views: list[np.ndarray], slot: int):
    """Single contiguous 6.68 MB pread into thread-local buffer + fast C-memcpy into slot views.
    Avoids 9-iov direct-DMA bounce penalties on macOS (~1.8x faster even with F_NOCACHE=1).
    """
    buf = getattr(_IO_TLS, "buf", None)
    if buf is None:
        buf = bytearray(EXPERT_BYTES)
        _IO_TLS.buf = buf
        _IO_TLS.mv = memoryview(buf)
        _IO_TLS.np = np.frombuffer(buf, dtype=np.uint8)
    n = os.preadv(fd, [_IO_TLS.mv], expert_id * EXPERT_BYTES)
    if n != EXPERT_BYTES:
        raise EOFError(f"short expert pread expert={expert_id} got={n} want={EXPERT_BYTES}")
    src = _IO_TLS.np
    for v, (a, b) in zip(views, _EXPERT_SLICE_OFFS):
        v[slot].view(np.uint8).reshape(-1)[:] = src[a:b]


def _build_cpu_dedup_ctx(mapped: list[int], rows: int, max_chunk: int = 4):
    """Build compact zero-sync CPU expert dedup plan for M=2..8 MTP verify batches.

    Uses exact pad_m = min(max_m, max_chunk) (splitting rare experts with >max_chunk hits)
    so Metal dedup kernels stay in low-register max_m<=4 variants instead of spilling at 6.
    """
    if not (2 <= rows <= 8):
        return None
    by_s: dict[int, list[int]] = {}
    for slot_i, s in enumerate(mapped):
        lst = by_s.get(s)
        if lst is None:
            by_s[s] = [slot_i]
        else:
            lst.append(slot_i)
    if len(by_s) >= len(mapped):
        return None
    uniq_list: list[int] = []
    groups: list[list[int]] = []
    for s, grp in by_s.items():
        if len(grp) <= max_chunk:
            uniq_list.append(s)
            groups.append(grp)
        else:
            for k in range(0, len(grp), max_chunk):
                uniq_list.append(s)
                groups.append(grp[k : k + max_chunk])
    counts = [len(g) for g in groups]
    pad_m = max(counts)
    if pad_m < 2 or pad_m > 8:
        return None
    smap = [g + [0] * (pad_m - len(g)) for g in groups]
    uslots = [g + [-1] * (pad_m - len(g)) for g in groups]
    return (
        mx.array(uniq_list, dtype=mx.uint32),
        mx.array(counts, dtype=mx.uint32),
        mx.array(smap, dtype=mx.uint32),
        mx.array(uslots, dtype=mx.int32),
    )


def _moe_forward_fused(
    x: mx.array,
    indices: mx.array,
    weights: mx.array,
    tensors: tuple,
    swiglu_limit: float = 10.0,
    dedup_ctx: tuple | None = None,
    shared: mx.array | None = None,
) -> mx.array:
    g_tr, u_tr, d_tr, g_suh, g_svh, u_suh, u_svh, d_suh, d_svh = tensors
    rows = x.shape[0]
    x16 = x.astype(mx.float16)
    idx_u32 = indices.astype(mx.uint32)
    if rows >= 64:
        routed = exl3_moe_prefill_gather_mm(
            x16,
            g_tr, g_suh, g_svh,
            u_tr, u_suh, u_svh,
            d_tr, d_suh, d_svh,
            idx_u32,
            codebook_gu=Codebook.MUL1,
            codebook_d=Codebook.MUL1,
            swiglu_limit=swiglu_limit,
            expert_chunk=16,
        ).reshape(rows, 6, 5120)
        out = mx.sum(routed.astype(mx.float32) * weights[..., None].astype(mx.float32), axis=1)
        return (out + shared.astype(mx.float32)).astype(x.dtype) if shared is not None else out
    xh_g, xh_u = hadamard_128_dual_broadcast_indexed(x16, g_suh, u_suh, idx_u32)
    if dedup_ctx is not None:
        uniq_exp, slot_counts, slot_map, uniq_slots = dedup_ctx
        act_h = exl3_moe_gate_up_swiglu_prehad(
            xh_g, xh_u, g_tr, g_svh, u_tr, u_svh, d_suh, idx_u32,
            codebook=Codebook.MUL1, swiglu_limit=swiglu_limit,
            dedup_plan=(uniq_exp, slot_counts, slot_map),
        )
        uniq_weights = weights.astype(mx.float32).reshape(-1)[mx.maximum(uniq_slots, 0)]
        out = exl3_moe_down_dedup_weighted_sum(
            act_h, d_tr, d_svh, uniq_exp, uniq_slots, uniq_weights,
            rows, int(indices.shape[-1]), codebook=Codebook.MUL1,
            shared=shared,
        )
        return out.astype(x.dtype) if shared is not None else out.astype(mx.float32)
    act_h = exl3_moe_gate_up_swiglu_prehad(
        xh_g, xh_u, g_tr, g_svh, u_tr, u_svh, d_suh, idx_u32,
        codebook=Codebook.MUL1, swiglu_limit=swiglu_limit,
    )
    out = exl3_moe_down_weighted_sum(
        act_h, d_tr, d_svh, idx_u32, weights.astype(mx.float32),
        codebook=Codebook.MUL1, out_dtype=mx.float32,
    )
    return (out + shared.astype(mx.float32)).astype(x.dtype) if shared is not None else out


def _moe_forward_unfused(
    x: mx.array,
    indices: mx.array,
    weights: mx.array,
    gate_m: EXL3SwitchLinear,
    up_m: EXL3SwitchLinear,
    down_m: EXL3SwitchLinear,
    swiglu_limit: float = 10.0,
) -> mx.array:
    """Unfused 3-call baseline path (matches ds41-full compute structure)."""
    v = mx.repeat(x.astype(mx.float32), 6, axis=0)[:, None, :]
    j = indices.reshape(-1).astype(mx.uint32)
    a = mx.minimum(gate_m(v, j), swiglu_limit)
    h = a * mx.sigmoid(a) * mx.clip(up_m(v, j), -swiglu_limit, swiglu_limit)
    y = down_m(h, j)[:, 0, :].reshape(-1, 6, 5120)
    return mx.sum(y.astype(mx.float32) * weights[..., None].astype(mx.float32), axis=1)


class ResidentExperts(nn.Module):
    """All 384 uniform 1.50bpw block-major experts resident in unified GPU memory."""

    def __init__(self, bin_path: Path, fused: bool = True, swiglu_limit: float = 10.0):
        super().__init__()
        self.fused = fused
        self.limit = swiglu_limit
        self.tensors, views = _alloc_bank(384)
        fd = os.open(str(bin_path), os.O_RDONLY)
        try:
            for e in range(384):
                _pread_expert_into_slot(fd, e, views, e)
        finally:
            os.close(fd)
        if not fused:
            g_tr, u_tr, d_tr, g_suh, g_svh, u_suh, u_svh, d_suh, d_svh = self.tensors
            self.gate_m = EXL3SwitchLinear(5120, 2304, 384, g_tr, g_suh, g_svh, block_major=False)
            self.gate_m.block_major = True
            self.gate_m.trellis = g_tr
            self.up_m = EXL3SwitchLinear(5120, 2304, 384, u_tr, u_suh, u_svh, block_major=False)
            self.up_m.block_major = True
            self.up_m.trellis = u_tr
            self.down_m = EXL3SwitchLinear(2304, 5120, 384, d_tr, d_suh, d_svh, block_major=False)
            self.down_m.block_major = True
            self.down_m.trellis = d_tr

    def __call__(self, x: mx.array, indices: mx.array, weights: mx.array) -> mx.array:
        if self.fused:
            return _moe_forward_fused(x, indices, weights, self.tensors, self.limit)
        return _moe_forward_unfused(x, indices, weights, self.gate_m, self.up_m, self.down_m, self.limit)


class PagedExperts(nn.Module):
    """Persistent-FD, block-major LRU slot bank with flat-array O(1) hit path."""

    _io_pool = ThreadPoolExecutor(max_workers=12, thread_name_prefix="expio")

    def __init__(
        self,
        bin_path: Path,
        slots: int = 144,
        fused: bool = True,
        sync_always: bool = False,
        swiglu_limit: float = 10.0,
        stats: Counter | None = None,
        os_cache: bool = False,
    ):
        super().__init__()
        self.fd = os.open(str(bin_path), os.O_RDONLY)
        if not os_cache:
            try:
                fcntl.fcntl(self.fd, fcntl.F_NOCACHE, 1)
            except OSError:
                pass
        self.slots = int(slots)
        self.fused = fused
        self.sync_always = sync_always
        self.limit = swiglu_limit
        self.stats = stats if stats is not None else Counter()
        self.tensors, self.views = _alloc_bank(self.slots)
        self._slot_of = [-1] * 384
        self._owner = [-1] * self.slots
        self._stamp = [0] * self.slots
        self._freq = [0] * self.slots
        self._tick = 0
        self._used = 0
        if not fused:
            g_tr, u_tr, d_tr, g_suh, g_svh, u_suh, u_svh, d_suh, d_svh = self.tensors
            self.gate_m = EXL3SwitchLinear(5120, 2304, self.slots, g_tr, g_suh, g_svh, block_major=False)
            self.gate_m.block_major = True
            self.gate_m.trellis = g_tr
            self.up_m = EXL3SwitchLinear(5120, 2304, self.slots, u_tr, u_suh, u_svh, block_major=False)
            self.up_m.block_major = True
            self.up_m.trellis = u_tr
            self.down_m = EXL3SwitchLinear(2304, 5120, self.slots, d_tr, d_suh, d_svh, block_major=False)
            self.down_m.block_major = True
            self.down_m.trellis = d_tr

    def close(self):
        try:
            os.close(self.fd)
        except OSError:
            pass

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        weights: mx.array,
        shared: mx.array | None = None,
    ) -> mx.array:
        ids = indices.reshape(-1).tolist()
        tensors = self.tensors
        views = self.views
        slot_of = self._slot_of
        stamp = self._stamp
        freq = self._freq
        tick = self._tick + 1
        self._tick = tick
        if (tick & 31) == 0:
            for j in range(self._used):
                freq[j] >>= 1

        # Fast path: check if ALL ids are already resident (zero sets/dicts/allocs!)
        mapped = [0] * len(ids)
        miss_at = -1
        for i, e in enumerate(ids):
            s = slot_of[e]
            if s < 0:
                miss_at = i
                break
            if stamp[s] != tick:
                stamp[s] = tick
                f = freq[s] + 1
                freq[s] = f if f < 4 else 4
            mapped[i] = s

        if miss_at < 0:
            self.stats["hits"] += len(ids)
            local_ids = mx.array(mapped, dtype=mx.uint32).reshape(indices.shape)
            if self.fused:
                dedup_ctx = _build_cpu_dedup_ctx(mapped, int(x.shape[0]))
                y = _moe_forward_fused(
                    x, local_ids, weights, tensors, self.limit, dedup_ctx=dedup_ctx, shared=shared
                )
            else:
                y = _moe_forward_unfused(x, local_ids, weights, self.gate_m, self.up_m, self.down_m, self.limit)
                if shared is not None:
                    y = (y + shared.astype(mx.float32)).astype(x.dtype)
            if self.sync_always:
                mx.eval(y)
            return y

        # Slow path: at least one miss
        unique = list(dict.fromkeys(ids))
        if len(unique) > self.slots:
            # Sub-chunk large prefills into <=48-token slices so they reuse self.tensors
            # (zero 2.4 GiB temporary bank allocation, zero OOM spike, and warms the cache!).
            rows = int(x.shape[0])
            step = min(48, max(16, self.slots // 3))
            if rows > step:
                self.stats["overflow"] += 1
                outs = []
                for start in range(0, rows, step):
                    end = min(start + step, rows)
                    sh_slice = None if shared is None else shared[start:end]
                    cy = self(x[start:end], indices[start:end], weights[start:end], shared=sh_slice)
                    mx.eval(cy)
                    outs.append(cy)
                return mx.concatenate(outs, axis=0)
            self.stats["overflow"] += 1
            unique_sorted = sorted(unique)
            tensors, views = _alloc_bank(len(unique_sorted))
            slot_map = {e: i for i, e in enumerate(unique_sorted)}
            fs = [self._io_pool.submit(_pread_expert_into_slot, self.fd, e, views, i) for i, e in enumerate(unique_sorted)]
            for f in fs:
                f.result()
            local_ids = mx.array([slot_map[e] for e in ids], dtype=mx.uint32).reshape(indices.shape)
            if self.fused:
                y = _moe_forward_fused(x, local_ids, weights, tensors, self.limit, shared=shared)
            else:
                g_tr, u_tr, d_tr, g_suh, g_svh, u_suh, u_svh, d_suh, d_svh = tensors
                gm = EXL3SwitchLinear(5120, 2304, len(unique_sorted), g_tr, g_suh, g_svh, block_major=False); gm.block_major = True; gm.trellis = g_tr
                um = EXL3SwitchLinear(5120, 2304, len(unique_sorted), u_tr, u_suh, u_svh, block_major=False); um.block_major = True; um.trellis = u_tr
                dm = EXL3SwitchLinear(2304, 5120, len(unique_sorted), d_tr, d_suh, d_svh, block_major=False); dm.block_major = True; dm.trellis = d_tr
                y = _moe_forward_unfused(x, local_ids, weights, gm, um, dm, self.limit)
                if shared is not None:
                    y = (y + shared.astype(mx.float32)).astype(x.dtype)
            mx.eval(y)
            del tensors, views
            return y

        # Mark hits in this batch as protected (stamp = tick) before choosing LFU-aged LRU victims
        need_set = set(unique)
        misses: list[int] = []
        for e in unique:
            s = slot_of[e]
            if s >= 0:
                if stamp[s] != tick:
                    stamp[s] = tick
                    f = freq[s] + 1
                    freq[s] = f if f < 4 else 4
            else:
                misses.append(e)

        jobs = []
        owner = self._owner
        for e in misses:
            if self._used < self.slots:
                s = self._used
                self._used += 1
            else:
                best_s = -1
                best_key = (99, 1 << 62)
                for cand in range(self.slots):
                    if owner[cand] not in need_set:
                        tier = 1 if freq[cand] >= 2 else 0
                        k = (tier, stamp[cand])
                        if k < best_key:
                            best_key = k
                            best_s = cand
                s = best_s if best_s >= 0 else 0
                old_e = owner[s]
                if old_e >= 0:
                    slot_of[old_e] = -1
                self.stats["evict"] += 1
            slot_of[e] = s
            owner[s] = e
            stamp[s] = tick
            freq[s] = 1
            jobs.append((e, s))

        self.stats["hits"] += len(unique) - len(jobs)
        self.stats["misses"] += len(jobs)

        if jobs:
            if self.sync_always:
                mx.synchronize()
            if len(jobs) == 1:
                _pread_expert_into_slot(self.fd, jobs[0][0], views, jobs[0][1])
            else:
                fs = [self._io_pool.submit(_pread_expert_into_slot, self.fd, e, views, s) for e, s in jobs]
                _, pending = wait(fs, timeout=60)
                if pending:
                    raise TimeoutError("expert preadv timeout")
                for f in fs:
                    f.result()

        for i in range(miss_at, len(ids)):
            mapped[i] = slot_of[ids[i]]
        local_ids = mx.array(mapped, dtype=mx.uint32).reshape(indices.shape)
        if self.fused:
            dedup_ctx = _build_cpu_dedup_ctx(mapped, int(x.shape[0]))
            y = _moe_forward_fused(
                x, local_ids, weights, tensors, self.limit, dedup_ctx=dedup_ctx, shared=shared
            )
        else:
            y = _moe_forward_unfused(x, local_ids, weights, self.gate_m, self.up_m, self.down_m, self.limit)
            if shared is not None:
                y = (y + shared.astype(mx.float32)).astype(x.dtype)
        if self.sync_always:
            mx.eval(y)
        return y


class PipelinedMoE(nn.Module):
    """Enqueues 5bpw shared_experts on GPU BEFORE PagedExperts CPU .tolist()/preadv,
    and fuses `+ shared` directly into the deduped MoE down_proj reduction epilogue."""

    def __init__(self, mlp: d.MoE):
        super().__init__()
        self.dim = mlp.dim
        self.gate = mlp.gate
        self.experts = mlp.experts
        self.shared_experts = mlp.shared_experts

    def __call__(self, x: mx.array) -> mx.array:
        shape = x.shape
        flat = x.reshape(-1, self.dim)
        indices, weights = self.gate(flat)
        shared = self.shared_experts(flat)
        out = self.experts(flat, indices, weights, shared=shared)
        return out.reshape(shape).astype(x.dtype)


# ---------------------------------------------------------------------------
# Full Model Assembly & Inference Engine
# ---------------------------------------------------------------------------

def _make_exl3_linear(z: dict[str, mx.array], prefix: str) -> nn.Module:
    if (prefix + ".trellis") in z:
        tr = z[prefix + ".trellis"]
        suh = z[prefix + ".suh"]
        svh = z[prefix + ".svh"]
        return EXL3Linear(int(suh.shape[0]), int(svh.shape[0]), tr, suh, svh, codebook=Codebook.MUL1, block_major=True)
    w = z[prefix + ".weight"]
    lin = nn.Linear(int(w.shape[1]), int(w.shape[0]), bias=False)
    lin.weight = w
    return lin


def _make_exl3_oa(z: dict[str, mx.array], prefix: str, groups: int = 8) -> EXL3SwitchLinear:
    trs = mx.stack([z[f"{prefix}.slice.{i}.trellis"] for i in range(groups)])
    suhs = mx.stack([z[f"{prefix}.slice.{i}.suh"] for i in range(groups)])
    svhs = mx.stack([z[f"{prefix}.slice.{i}.svh"] for i in range(groups)])
    return EXL3SwitchLinear(
        int(suhs.shape[-1]), int(svhs.shape[-1]), groups, trs, suhs, svhs, codebook=Codebook.MUL1, block_major=True
    )


_COMPILED_D41 = False


def _enable_compiled_d41_ops():
    """Compile pure-MLX glue ops (HyperConnection, _collapse, _expand, _fake_quant_fp8) once."""
    global _COMPILED_D41, _collapse
    if _COMPILED_D41:
        return
    _COMPILED_D41 = True
    _orig_collapse = d._collapse
    _orig_expand = d._expand
    _orig_fq8 = d._fake_quant_fp8

    c_collapse = mx.compile(_orig_collapse)
    c_expand = mx.compile(_orig_expand)
    c_fq8_32 = mx.compile(lambda x: _orig_fq8(x, 32))

    @mx.compile
    def _hc_core(streams, fn_w, base, scale, scale_ids):
        flat = streams.reshape(*streams.shape[:2], -1).astype(mx.float32)
        flat = mx.fast.rms_norm(flat, weight=None, eps=1e-20)
        mix = (flat @ fn_w.T) * scale[scale_ids] + base
        pre, post, comb = mx.split(mix, [4, 8], axis=-1)
        pre = mx.sigmoid(pre) + 1e-6
        post = 2.0 * mx.sigmoid(post)
        comb = comb.reshape(*comb.shape[:-1], 4, 4)
        comb = mx.softmax(comb, axis=-1) + 1e-6
        return pre, post, comb

    _orig_hc_call = d.HyperConnection.__call__

    def _fast_hc_call(self, streams: mx.array):
        if self.hc == 4 and self.hc_eps == 1e-6 and self.norm_eps == 1e-20:
            pre, post, comb = _hc_core(streams, self.fn, self.base, self.scale, self._scale_ids)
            return pre, post, d._sinkhorn(comb, iters=self.iters, eps=self._eps)
        return _orig_hc_call(self, streams)

    def _fast_fq8(x: mx.array, block_size: int = 32) -> mx.array:
        if block_size == 32 and x.shape[-1] % 32 == 0:
            return c_fq8_32(x)
        return _orig_fq8(x, block_size)

    d._collapse = c_collapse
    d._expand = c_expand
    d._fake_quant_fp8 = _fast_fq8
    d.HyperConnection.__call__ = _fast_hc_call
    _collapse = c_collapse


class DeepSeek1214MacEngine:
    def __init__(
        self,
        pack_dir: str | Path,
        engram_dir: str | Path,
        *,
        mode: str = "optimized",
        resident_layers: int | None = None,
        paged_slots: int | None = None,
        max_active_gib: float = 84.0,
        use_mtp: bool = False,
        mtp_conf: float = 0.5,
        os_cache: bool | None = None,
        use_dense_q8: bool | None = None,
    ):
        assert mode in ("baseline", "optimized")
        self.pack_dir = Path(pack_dir)
        self.engram_dir = Path(engram_dir)
        self.mode = mode
        self.fused = mode == "optimized"
        self.async_engram = mode == "optimized"
        self.sync_every_layer = mode == "baseline"
        self.use_mtp = bool(use_mtp)
        self.os_cache = False if os_cache is None else bool(os_cache)
        q8_file = self.pack_dir / "dense_q8.safetensors"
        self.use_dense_q8 = (mode == "optimized" and q8_file.exists()) if use_dense_q8 is None else bool(use_dense_q8)
        self.mtp = None

        if self.fused:
            _enable_compiled_d41_ops()
            if self.use_dense_q8:
                from fast_ops import install_fast_d41_metal_ops
                install_fast_d41_metal_ops()

        raw_cfg = json.loads((self.pack_dir / "config.json").read_text())
        self.cfg = raw_cfg["text_config"]
        self.args = d.ModelArgs.from_dict(dict(self.cfg, engram_layer_ids=()))
        self.tok = Tokenizer.from_file(str(self.pack_dir / "tokenizer.json"))
        # Standard ExLlamaV3 DRY sequence breakers (prevents penalizing URLs, code punctuation, newlines)
        self._dry_breakers: set[int] = set()
        for _ch in ("\n", ":", "\"", "*", "/", ".", "`", "(", ")", "[", "]", "{", "}", ";", ","):
            for _s in (_ch, " " + _ch):
                _ids = self.tok.encode(_s, add_special_tokens=False).ids
                if len(_ids) == 1:
                    self._dry_breakers.add(int(_ids[0]))
        self._think_end_id = self.tok.token_to_id("</think>")
        self.vocab_table = build_compressed_vocab(self.tok, self.cfg["engram_compressed_vocab_size"])
        self.engram_store = Q4EngramStore(self.engram_dir, self.cfg)
        self.expert_stats = Counter()

        if resident_layers is None:
            resident_layers = 12 if mode == "baseline" else 0
        if paged_slots is None:
            paged_slots = 96 if mode == "baseline" else (166 if self.use_mtp else 192)

        mx.set_cache_limit(512 << 20)
        t0 = time.perf_counter()
        z = mx.load(str(self.pack_dir / "dense.safetensors"))
        zq = mx.load(str(q8_file)) if self.use_dense_q8 else None

        self.norm = z["norm.weight"]
        if zq is not None:
            from fast_ops import FastQEmbed, FastQLinear
            if "embed_q8.weight" in zq:
                self.embed = FastQEmbed(zq["embed_q8.weight"], zq["embed_q8.scales"], zq["embed_q8.biases"], bits=8, dtype=z["norm.weight"].dtype)
                mx.eval(*self.embed.arrays())
            else:
                self.embed = z["embed.weight"]
                mx.eval(self.embed)
            self.lm_head = FastQLinear(zq["head_q6.weight"], zq["head_q6.scales"], zq["head_q6.biases"], bits=6)
        else:
            self.embed = z["embed.weight"]
            mx.eval(self.embed)
            self.lm_head = _make_exl3_linear(z, "head")
        mx.eval(self.norm, self.lm_head.parameters())

        # Engram aux projections (L1, L14)
        self.mem: dict[int, EngramMemory] = {}
        for l in self.cfg["engram_layer_ids"]:
            p = f"layers.{l}.engram."
            self.mem[l] = EngramMemory(l, z[p + "wkv.weight"], z[p + "q_weight"], z[p + "k_weight"])

        # Load resident 3bpw DSpark MTP drafter FIRST if requested (~4.8 GiB) so resident layer budget accounts for it
        mtp_file = self.pack_dir / "mtp.safetensors"
        if self.use_mtp and mtp_file.exists():
            from dspark_mtp import DSparkMTPDrafter
            self.mtp = DSparkMTPDrafter(mtp_file, self.args, self.cfg, FusedEXL3SharedMLP, conf_threshold=mtp_conf, zq=zq)
        elif self.use_mtp:
            print(f"[mac-engine] warning: {mtp_file} not found; running without MTP", flush=True)
            self.use_mtp = False

        # Phase 1: Build all 40 dense layers first, then immediately release raw dense.safetensors (`z`)
        # before allocating the 40 paged expert banks (~4.9 GiB lower peak memory -> room for more slots!).
        self.blocks: list[d.DecoderLayer] = []
        self.actual_resident = 0
        self.paged_layers: list[PagedExperts] = []
        limit_bytes = int(max_active_gib * (2**30))

        for l in range(self.cfg["num_hidden_layers"]):
            blk = self._build_layer(l, z, zq=zq)
            # Drop unquantized dummy MoE experts BEFORE mx.eval() so MLX never materializes ~200 GiB of FP32/BF16 weights!
            blk.mlp.experts = None
            mx.eval(blk.parameters())
            self.blocks.append(blk)
            if l % 8 == 7:
                mx.clear_cache()

        del z
        if zq is not None:
            del zq
        gc.collect()
        mx.clear_cache()

        # Entropy-weighted per-layer slot schedule (profiled across code+prose+math):
        # DeepSeek-V4.1 has 19 low-entropy layers (0 misses at ~115 slots) and 14 high-entropy layers
        # (L00, L01, L02, L04, L13, L15, L19, L23, L34-L39) that cause 97% of all misses.
        # Normalized to the EXACT same total slot budget (40 * paged_slots) -> zero extra RAM!
        _LAYER_SLOT_BASE = (
            240, 222, 194, 166, 182, 150, 134, 140,
            140, 134, 140, 160, 162, 188, 152, 200,
            140, 154, 146, 224, 144, 148, 148, 186,
            142, 134, 142, 166, 140, 164, 152, 166,
            166, 168, 176, 184, 184, 204, 182, 212,
        )
        n_layers = self.cfg["num_hidden_layers"]
        if mode == "optimized" and resident_layers == 0 and paged_slots >= 96 and n_layers == 40:
            total_budget = n_layers * paged_slots
            base_sum = sum(_LAYER_SLOT_BASE)
            layer_slots = [max(48, min(384, int(round(w * total_budget / base_sum)))) for w in _LAYER_SLOT_BASE]
            # Exact-budget correction so total RAM matches uniform 40 * paged_slots
            diff = total_budget - sum(layer_slots)
            for idx in range(abs(diff)):
                j = idx % n_layers
                if diff > 0 and layer_slots[j] < 384:
                    layer_slots[j] += 1
                elif diff < 0 and layer_slots[j] > 48:
                    layer_slots[j] -= 1
        else:
            layer_slots = [paged_slots] * n_layers

        # Phase 2: Attach ResidentExperts / PagedExperts honoring max_active_gib + pressure == 1
        for l, blk in enumerate(self.blocks):
            bin_path = self.pack_dir / "experts" / f"L{l:02d}.bm.bin"
            rem_paged = n_layers - l - 1
            projected_after_res = mx.get_active_memory() + int(2.42 * 2**30) + rem_paged * int(paged_slots * EXPERT_BYTES * 1.03)
            can_res = (
                l < resident_layers
                and projected_after_res <= limit_bytes
                and vm_pressure_level() == 1
            )
            if can_res:
                blk.mlp.experts = ResidentExperts(bin_path, fused=self.fused, swiglu_limit=self.args.swiglu_limit)
                self.actual_resident += 1
            else:
                pe = PagedExperts(
                    bin_path,
                    slots=layer_slots[l],
                    fused=self.fused,
                    sync_always=(mode == "baseline"),
                    swiglu_limit=self.args.swiglu_limit,
                    stats=self.expert_stats,
                    os_cache=self.os_cache,
                )
                blk.mlp.experts = pe
                if mode == "optimized":
                    blk.mlp = PipelinedMoE(blk.mlp)
                self.paged_layers.append(pe)
            if l % 8 == 7:
                mx.clear_cache()

        mx.clear_cache()
        self.load_s = time.perf_counter() - t0
        print(
            f"[mac-engine] mode={mode} loaded in {self.load_s:.1f}s | resident={self.actual_resident}/40 "
            f"| paged={40-self.actual_resident}x{paged_slots} | active={mx.get_active_memory()/2**30:.2f}GiB "
            f"| peak={mx.get_peak_memory()/2**30:.2f}GiB | pressure={vm_pressure_level()}",
            flush=True,
        )

    def _build_layer(self, l: int, z: dict[str, mx.array], zq: dict[str, mx.array] | None = None) -> d.DecoderLayer:
        obj = d.DecoderLayer(self.args, l)
        lp = f"layers.{l}."
        if zq is not None:
            from fast_ops import (
                FastBatchedQ6OA,
                FastMetalHyperConnection,
                FastMetalRouter,
                FastQ8SharedMLP,
                FastQLinear,
                patch_attention_fused_qakv,
            )
            qakv = FastQLinear(zq[lp + "attn.wq_a_kv.weight"], zq[lp + "attn.wq_a_kv.scales"], zq[lp + "attn.wq_a_kv.biases"], bits=8)
            patch_attention_fused_qakv(obj.self_attn, qakv, q_rank=self.args.q_lora_rank)
            obj.self_attn.q_a_proj = None
            obj.self_attn.kv_proj = None
            obj.self_attn.q_b_proj = FastQLinear(zq[lp + "attn.wq_b.weight"], zq[lp + "attn.wq_b.scales"], zq[lp + "attn.wq_b.biases"], bits=6)
            if (lp + "attn.wo_a.weight") in zq:
                obj.self_attn.o_a_proj = FastBatchedQ6OA(zq[lp + "attn.wo_a.weight"], zq[lp + "attn.wo_a.scales"], zq[lp + "attn.wo_a.biases"], bits=6)
            else:
                obj.self_attn.o_a_proj = _make_exl3_oa(z, lp + "attn.wo_a", self.args.o_groups)
            obj.self_attn.o_b_proj = FastQLinear(zq[lp + "attn.wo_b.weight"], zq[lp + "attn.wo_b.scales"], zq[lp + "attn.wo_b.biases"], bits=6)
        else:
            # Attention EXL3 modules
            obj.self_attn.q_a_proj = _make_exl3_linear(z, lp + "attn.wq_a")
            obj.self_attn.q_b_proj = _make_exl3_linear(z, lp + "attn.wq_b")
            obj.self_attn.kv_proj = _make_exl3_linear(z, lp + "attn.wkv")
            obj.self_attn.o_a_proj = _make_exl3_oa(z, lp + "attn.wo_a", self.args.o_groups)
            obj.self_attn.o_b_proj = _make_exl3_linear(z, lp + "attn.wo_b")
        obj.self_attn.q_a_norm.weight = z[lp + "attn.q_norm.weight"]
        obj.self_attn.kv_norm.weight = z[lp + "attn.kv_norm.weight"]
        obj.self_attn.sinks = z[lp + "attn.attn_sink"]

        def _lin_q8_or_exl3(sub: str):
            if zq is not None and (lp + sub + ".weight") in zq:
                return FastQLinear(zq[lp + sub + ".weight"], zq[lp + sub + ".scales"], zq[lp + sub + ".biases"], bits=8)
            return _make_exl3_linear(z, lp + sub)

        if obj.self_attn.is_kv_source:
            if obj.self_attn.compressor.ratio > 1:
                obj.self_attn.compressor.gate_proj = _lin_q8_or_exl3("attn.compressor.wgate")
            obj.self_attn.compressor.kv_proj = _lin_q8_or_exl3("attn.compressor.wkv")
            obj.self_attn.compressor.kv_norm.weight = z[lp + "attn.compressor.norm.weight"]

        if obj.self_attn.is_index_source:
            obj.self_attn.indexer.q_b_proj = _lin_q8_or_exl3("attn.indexer.wq_b")
            if (lp + "attn.indexer.wk.weight") in z or (lp + "attn.indexer.wk.trellis") in z:
                obj.self_attn.indexer.k_proj = _lin_q8_or_exl3("attn.indexer.wk")
            if (lp + "attn.indexer.k_norm.weight") in z:
                obj.self_attn.indexer.k_norm.weight = z[lp + "attn.indexer.k_norm.weight"]
            obj.self_attn.indexer.weights_proj = _lin_q8_or_exl3("attn.indexer.weights_proj")

        # Norms + mHC
        obj.input_layernorm.weight = z[lp + "attn_norm.weight"]
        obj.post_attention_layernorm.weight = z[lp + "ffn_norm.weight"]
        if zq is not None:
            obj.attn_hc = FastMetalHyperConnection(
                zq[lp + "hc_attn_fn_f16"], z[lp + "hc_attn_base"],
                norm_eps=self.args.rms_norm_eps, hc_eps=self.args.hc_eps, iters=self.args.hc_sinkhorn_iters,
            )
            obj.ffn_hc = FastMetalHyperConnection(
                zq[lp + "hc_ffn_fn_f16"], z[lp + "hc_ffn_base"],
                norm_eps=self.args.rms_norm_eps, hc_eps=self.args.hc_eps, iters=self.args.hc_sinkhorn_iters,
            )
            obj.mlp.gate = FastMetalRouter(
                zq[lp + "ffn.gate.weight_f16"], z[lp + "ffn.gate.bias"],
                gate_temp=self.args.gate_temp, route_scale=self.args.routed_scaling_factor,
            )
            obj.mlp.shared_experts = FastQ8SharedMLP(
                zq[lp + "ffn.shared_experts.w13.weight"],
                zq[lp + "ffn.shared_experts.w13.scales"],
                zq[lp + "ffn.shared_experts.w13.biases"],
                zq[lp + "ffn.shared_experts.w2.weight"],
                zq[lp + "ffn.shared_experts.w2.scales"],
                zq[lp + "ffn.shared_experts.w2.biases"],
            )
        else:
            for hc_dst, hc_src in ((obj.attn_hc, "hc_attn_"), (obj.ffn_hc, "hc_ffn_")):
                hc_dst.base = z[lp + hc_src + "base"]
                hc_dst.fn = z[lp + hc_src + "fn"]
                hc_dst.scale = z[lp + hc_src + "scale"]

            # Router + Fused 5bpw SharedMLP
            obj.mlp.gate.weight = z[lp + "ffn.gate.weight"]
            obj.mlp.gate.e_score_correction_bias = z[lp + "ffn.gate.bias"]
            g_sh = _make_exl3_linear(z, lp + "ffn.shared_experts.w1")
            u_sh = _make_exl3_linear(z, lp + "ffn.shared_experts.w3")
            d_sh = _make_exl3_linear(z, lp + "ffn.shared_experts.w2")
            obj.mlp.shared_experts = FusedEXL3SharedMLP(
                g_sh, u_sh, d_sh, limit=self.args.swiglu_limit, fused=self.fused
            )
        return obj

    def fresh_state(self):
        caches = [d.LayerCache(self.args.sliding_window) for _ in range(len(self.blocks))]
        hs = EngramHashes(self.cfg, self.vocab_table)
        rings = self.mtp.fresh_rings() if self.mtp is not None else None
        return caches, hs, rings

    def forward_logits(
        self,
        tokens: list[int],
        state,
        *,
        return_all_logits: bool = False,
        capture_taps: bool = False,
        capture_comp_x: bool = False,
    ):
        caches, hs, _ = state
        start = caches[0].offset
        size = len(tokens)
        previous = 0 if caches[0].window is None else caches[0].window.shape[1]
        win = _window_indices(previous=previous, length=size, window=self.args.sliding_window)[None]
        ids_engram = hs.update(np.asarray(tokens, dtype=np.int64))

        engram_futs = self.engram_store.prefetch_async(ids_engram) if self.async_engram else None

        h = self.embed[mx.array(tokens)][None]
        x = mx.broadcast_to(h[:, :, None, :], (1, size, 4, 5120))
        mix = mx.zeros((1, size, 4), dtype=mx.float32)
        mix[:, :, 0] = 1.0
        shared: dict = {}

        tap_ids = set(self.mtp.target_layer_ids) if (capture_taps and self.mtp is not None) else set()
        taps: dict[int, mx.array] = {}
        comp_xs: dict[int, mx.array] = {}

        for l, blk in enumerate(self.blocks):
            if l in self.mem:
                h_np = engram_futs[l].result() if engram_futs is not None else self.engram_store.lookup(
                    l, ids_engram[:, [1, 14].index(l)]
                )
                x = self.mem[l](x, h_np)
            if l in tap_ids:
                # DeepSeek-V4.1 DSpark taps: unweighted 4-stream mean at input of target_layer_ids
                taps[l] = mx.mean(x.astype(mx.float32), axis=2).astype(x.dtype)
            if capture_comp_x and blk.self_attn.is_kv_source:
                comp_xs[l] = blk.input_layernorm(d._collapse(x, mix))
            x, mix = blk(x, mix, start_pos=start, window_idx=win, cache=caches[l], shared=shared)
            if self.sync_every_layer:
                mx.eval(x, mix)

        h_out = mx.fast.rms_norm(d._collapse(x, mix), self.norm, self.args.rms_norm_eps)
        if return_all_logits:
            logits = self.lm_head(h_out)[0].astype(mx.float32)  # (size, vocab)
        else:
            logits = self.lm_head(h_out[:, -1:, :])[0, 0].astype(mx.float32)  # (vocab,)

        if capture_taps and self.mtp is not None:
            taps_cat = mx.concatenate([taps[tid] for tid in self.mtp.target_layer_ids], axis=-1)
            mx.eval(logits, taps_cat)
            return (logits, taps_cat, comp_xs) if capture_comp_x else (logits, taps_cat)
        mx.eval(logits)
        return logits

    def _rollback_caches(self, caches, snaps, comp_xs: dict[int, mx.array], n_prop: int, n_acc: int):
        """Exact zero-leak LayerCache rollback after partial speculative acceptance."""
        for l, (c, snap) in enumerate(zip(caches, snaps)):
            old_off, old_win, old_ckv, old_ik, old_pkv, old_pg = snap
            # Last n_prop rows of c.window are the exact new_kv produced by the speculative batch
            new_kv_acc = c.window[:, -n_prop : -n_prop + n_acc]
            c.window = _append(old_win, new_kv_acc)[:, -c.window_size :]
            c.offset = old_off + n_acc
            if l in comp_xs:
                c.compress_kv = old_ckv
                c.index_k = old_ik
                c.pending_kv = old_pkv
                c.pending_gate = old_pg
                self.blocks[l].self_attn._compress(
                    comp_xs[l][:, :n_acc], start_pos=old_off, cache=c, shared={}
                )
            elif c.index_k is not None:
                # index-only source layers (L24, L28, L32, L36): trim rejected tail rows cleanly
                old_ik_len = 0 if old_ik is None else old_ik.shape[1]
                c.index_k = c.index_k[:, : old_ik_len + n_acc]

    def generate(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 0.0,
        rep_sustain_range: int = 512,
        rep_decay_range: int = 256,
        dry_multiplier: float = 0.0,
        dry_base: float = 1.75,
        dry_allowed_length: int = 3,
        dry_range: int = 1024,
        stop_ids: set[int] | None = None,
        prefill_chunk: int = 256,
        on_token=None,
    ) -> dict:
        if stop_ids is None:
            stop_ids = set()
        state = self.fresh_state()
        caches, hs, rings = state
        t0 = time.perf_counter()

        # Chunked prefill (also seeds DSpark MTP rings if MTP is active)
        logits = None
        for off in range(0, len(prompt_ids), prefill_chunk):
            chunk = prompt_ids[off : off + prefill_chunk]
            if self.mtp is not None:
                logits, taps_cat = self.forward_logits(chunk, state, capture_taps=True)
                self.mtp.update_rings(rings, taps_cat, off)
            else:
                logits = self.forward_logits(chunk, state)

        t_prefill_end = time.perf_counter()
        generated: list[int] = []
        finish_reason = "stop"
        draft_proposed = 0
        draft_accepted = 0
        use_penalties = (presence_penalty > 0.0) or (dry_multiplier > 0.0)

        def apply_penalties_np(lg_np: np.ndarray, hist: list[int]) -> np.ndarray:
            if not hist:
                return lg_np
            # Drop thinking presence penalty once </think> is emitted so code/HTML is never distorted
            in_code = (self._think_end_id is not None) and (self._think_end_id in hist)
            if presence_penalty > 0.0 and not in_code:
                win = rep_sustain_range + rep_decay_range
                tail = hist[-win:] if win > 0 else hist
                n_tail = len(tail)
                seen_pen: dict[int, float] = {}
                for idx_r, tid in enumerate(reversed(tail)):
                    if tid in seen_pen:
                        continue
                    if idx_r < rep_sustain_range:
                        seen_pen[tid] = presence_penalty
                    elif rep_decay_range > 0:
                        frac = 1.0 - (idx_r - rep_sustain_range) / float(rep_decay_range)
                        if frac > 0.0:
                            seen_pen[tid] = presence_penalty * frac
                for tid, pen in seen_pen.items():
                    lg_np[tid] -= pen
            if dry_multiplier > 0.0 and len(hist) >= dry_allowed_length:
                tail = hist[-dry_range:] if dry_range > 0 else hist
                n = len(tail)
                last_tok = tail[-1]
                if last_tok not in self._dry_breakers:
                    max_match: dict[int, int] = {}
                    # Scan recent occurrences of last_tok to find longest matching suffix (stopping at sequence breakers)
                    for i in range(n - 2, -1, -1):
                        if tail[i] != last_tok:
                            continue
                        nxt = tail[i + 1]
                        if nxt in self._dry_breakers:
                            continue
                        mlen = 1
                        j = i - 1
                        k = n - 2
                        while j >= 0 and k >= 0 and tail[j] == tail[k] and tail[k] not in self._dry_breakers and mlen < 32:
                            mlen += 1
                            j -= 1
                            k -= 1
                        if mlen >= dry_allowed_length:
                            prev = max_match.get(nxt, 0)
                            if mlen > prev:
                                max_match[nxt] = mlen
                    for nxt, mlen in max_match.items():
                        lg_np[nxt] -= dry_multiplier * (dry_base ** (mlen - dry_allowed_length))
            return lg_np

        def target_probs_np(lg: mx.array, hist: list[int]) -> tuple[np.ndarray, np.ndarray]:
            """Return (candidate_ids, probs) for exact target distribution with DRY/pres/temp/top_k/top_p."""
            lg_np = np.array(lg, dtype=np.float32, copy=True)
            if use_penalties:
                apply_penalties_np(lg_np, hist)
            lg_np /= float(temperature)
            if top_k and 0 < top_k < len(lg_np):
                idx = np.argpartition(lg_np, -top_k)[-top_k:]
                vals = lg_np[idx]
                vals -= vals.max()
                probs = np.exp(vals)
                probs /= probs.sum()
                if 0 < top_p < 1.0:
                    order = np.argsort(-probs)
                    csum = np.cumsum(probs[order])
                    keep = max(1, int(np.searchsorted(csum, top_p) + 1))
                    order = order[:keep]
                    p = probs[order] / probs[order].sum()
                    return idx[order], p
                return idx, probs
            if 0 < top_p < 1.0:
                # Fast top-p over full vocab: narrow to top 256 logits first (covers >99.9999% mass)
                k_cap = min(256, len(lg_np))
                idx = np.argpartition(lg_np, -k_cap)[-k_cap:]
                vals = lg_np[idx]
                vals -= vals.max()
                probs = np.exp(vals)
                probs /= probs.sum()
                order = np.argsort(-probs)
                csum = np.cumsum(probs[order])
                keep = max(1, int(np.searchsorted(csum, top_p) + 1))
                order = order[:keep]
                p = probs[order] / probs[order].sum()
                return idx[order], p
            lg_np -= lg_np.max()
            probs = np.exp(lg_np)
            probs /= probs.sum()
            return np.arange(len(probs), dtype=np.int64), probs

        def sample_next(lg: mx.array, hist: list[int]) -> int:
            if not use_penalties and temperature <= 0.0:
                return int(mx.argmax(lg).item())
            if temperature <= 0.0:
                lg_np = np.array(lg, dtype=np.float32, copy=True)
                apply_penalties_np(lg_np, hist)
                return int(np.argmax(lg_np))
            ids_c, p = target_probs_np(lg, hist)
            return int(np.random.choice(ids_c, p=p))

        tok_id = sample_next(logits, generated)
        t_first = time.perf_counter()

        # Lossless DSpark MTP speculative decode:
        # - temperature <= 0: exact greedy match (incl. localized DRY/pres_p)
        # - temperature > 0: exact rejection sampling for deterministic drafter q = delta_{d_j}
        #   (accept with prob p_target(d_j); else sample from p_target \ {d_j} -> mathematically exact p_target)
        if self.mtp is not None:
            while True:
                if tok_id in stop_ids:
                    break
                generated.append(tok_id)
                if len(generated) % 1024 == 0:
                    mx.clear_cache()
                if on_token is not None:
                    on_token(tok_id)
                if len(generated) >= max_new_tokens:
                    finish_reason = "length"
                    break

                pos0 = caches[0].offset
                drafts = self.mtp.draft(tok_id, pos0, rings, self.embed, self.lm_head)
                rem_budget = max_new_tokens - len(generated)
                if len(drafts) > rem_budget:
                    drafts = drafts[:rem_budget]

                if not drafts:
                    logits, taps_cat = self.forward_logits([tok_id], state, capture_taps=True)
                    self.mtp.update_rings(rings, taps_cat, pos0)
                    tok_id = sample_next(logits, generated)
                    continue

                draft_proposed += len(drafts)
                prop = [tok_id] + drafts
                n_prop = len(prop)
                hs_snap = hs.state.copy()
                cache_snaps = [
                    (c.offset, c.window, c.compress_kv, c.index_k, c.pending_kv, c.pending_gate)
                    for c in caches
                ]
                logits_all, taps_all, comp_xs = self.forward_logits(
                    prop, state, return_all_logits=True, capture_taps=True, capture_comp_x=True
                )
                if temperature <= 0.0:
                    if not use_penalties:
                        preds = mx.argmax(logits_all, axis=-1).tolist()
                    else:
                        preds = []
                        sim_hist = list(generated)
                        for j in range(n_prop):
                            p_j = sample_next(logits_all[j], sim_hist)
                            preds.append(p_j)
                            if j < len(drafts):
                                if p_j != int(drafts[j]):
                                    break
                                sim_hist.append(int(drafts[j]))
                    # Verify prop[1:] against preds[:-1]
                    n_match = 0
                    for j, d_tok in enumerate(drafts):
                        if j < len(preds) and int(preds[j]) == int(d_tok):
                            n_match += 1
                        else:
                            break
                    next_tok = int(preds[n_match])
                else:
                    # Exact rejection sampling for deterministic drafter q = delta_{d_tok}
                    sim_hist = list(generated)
                    n_match = 0
                    next_tok = -1
                    for j, d_tok in enumerate(drafts):
                        d_int = int(d_tok)
                        ids_c, p = target_probs_np(logits_all[j], sim_hist)
                        loc = np.where(ids_c == d_int)[0]
                        p_d = float(p[loc[0]]) if len(loc) > 0 else 0.0
                        if p_d > 0.0 and np.random.random() < p_d:
                            n_match += 1
                            sim_hist.append(d_int)
                        else:
                            if len(loc) > 0 and len(p) > 1:
                                p_res = p.copy()
                                p_res[loc[0]] = 0.0
                                s_res = float(p_res.sum())
                                if s_res > 0.0:
                                    p_res /= s_res
                                    next_tok = int(np.random.choice(ids_c, p=p_res))
                                else:
                                    next_tok = d_int
                            else:
                                next_tok = int(np.random.choice(ids_c, p=p))
                            break
                    if next_tok < 0:
                        # All K drafts accepted -> sample bonus token from logits_all[len(drafts)]
                        next_tok = sample_next(logits_all[len(drafts)], sim_hist)

                draft_accepted += n_match
                n_acc = 1 + n_match  # prop[:n_acc] were all accepted inputs into trunk

                if n_acc < n_prop:
                    hs.state = hs_snap.copy()
                    hs.update(np.asarray(prop[:n_acc], dtype=np.int64))
                    self._rollback_caches(caches, cache_snaps, comp_xs, n_prop, n_acc)
                self.mtp.update_rings(rings, taps_all[:, :n_acc], pos0)

                # Emit the n_match verified draft tokens immediately
                hit_stop = False
                for j in range(n_match):
                    dtok = int(drafts[j])
                    if dtok in stop_ids:
                        hit_stop = True
                        break
                    generated.append(dtok)
                    if on_token is not None:
                        on_token(dtok)
                    if len(generated) >= max_new_tokens:
                        finish_reason = "length"
                        hit_stop = True
                        break
                if hit_stop:
                    break
                # Next seed token is the bonus/corrected token from trunk at index n_match
                tok_id = next_tok
        else:
            for _ in range(max_new_tokens):
                if tok_id in stop_ids:
                    break
                generated.append(tok_id)
                if len(generated) % 1024 == 0:
                    mx.clear_cache()
                if on_token is not None:
                    on_token(tok_id)
                if len(generated) >= max_new_tokens:
                    finish_reason = "length"
                    break
                logits = self.forward_logits([tok_id], state)
                tok_id = sample_next(logits, generated)

        t_end = time.perf_counter()
        dec_tokens = max(len(generated) - 1, 0)
        dec_s = max(t_end - t_first, 1e-6)
        return {
            "tokens": generated,
            "finish_reason": finish_reason,
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(generated),
            "ttft_s": t_first - t0,
            "prefill_s": t_prefill_end - t0,
            "decode_s": dec_s,
            "decode_tok_s": (dec_tokens / dec_s) if dec_tokens > 0 else 0.0,
            "total_tok_s": (len(generated) / max(t_end - t_prefill_end, 1e-6)) if generated else 0.0,
            "draft_proposed": draft_proposed,
            "draft_accepted": draft_accepted,
            "draft_accept_rate": round(draft_accepted / draft_proposed, 4) if draft_proposed > 0 else 0.0,
            "mlx_active_gib": mx.get_active_memory() / 2**30,
            "mlx_peak_gib": mx.get_peak_memory() / 2**30,
            "pressure": vm_pressure_level(),
            "swap_mb": swap_used_mb(),
            "expert_stats": dict(self.expert_stats),
            "engram_stats": dict(self.engram_store.stats),
        }

    def close(self):
        self.engram_store.close()
        for pe in self.paged_layers:
            pe.close()
