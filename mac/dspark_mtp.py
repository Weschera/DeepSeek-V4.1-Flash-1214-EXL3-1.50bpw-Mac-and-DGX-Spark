#!/usr/bin/env python3
"""Lossless DSpark 3bpw MTP Speculative Decoder for Mac Studio M4 Max (DeepSeek-V4.1-Flash-1214).

Matches the exact DeepSeek-V4.1 DSpark reference (hf/inference/model.py & ExLlamaV3 v1.7.4):
- Taps trunk stream-mean states _collapse(x, mix) right before dspark_target_layer_ids = [37, 38, 39].
- Projects concat([t37, t38, t39]) via mtp.0.main_proj + mtp.0.main_norm -> main_x (5120).
- Updates each of the 3 DSpark sliding-window rings (window=128) with main_kv.
- Runs 1 single 5-token non-causal forward [seed, noise, noise, noise, noise] through 3 resident
  DSpark blocks (128 experts @ 3bpw block-major, top_k=3) + shared trunk 6bpw EXL3 lm_head.
- Applies sequential 5-step Markov bigram head + confidence head (sigmoid >= conf_threshold)
  to emit K in [0..5] high-confidence draft tokens.
"""
from __future__ import annotations

import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_lm.models import deepseek_v41 as d
from mlx_lm.models.deepseek_v41 import (
    _apply_rope,
    _collapse,
    _expand,
    _fake_quant_fp8,
    _sparse_attention,
)
from mlx_exl3.kernels import (
    exl3_moe_down_weighted_sum,
    exl3_moe_gate_up_swiglu_prehad,
    hadamard_128_dual_broadcast_indexed,
    pack_trellis_block_major,
)
from mlx_exl3.nn import EXL3Linear, EXL3SwitchLinear
from mlx_exl3.spec import Codebook


def _load_lin(z: dict[str, mx.array], prefix: str) -> nn.Module:
    if (prefix + ".trellis") in z:
        return EXL3Linear(
            int(z[prefix + ".suh"].shape[0]),
            int(z[prefix + ".svh"].shape[0]),
            z[prefix + ".trellis"],
            z[prefix + ".suh"],
            z[prefix + ".svh"],
            codebook=Codebook.MUL1,
            block_major=True,
        )
    w = z[prefix + ".weight"]
    lin = nn.Linear(int(w.shape[1]), int(w.shape[0]), bias=False)
    lin.weight = w
    return lin


def _load_oa(z: dict[str, mx.array], prefix: str, groups: int = 8) -> EXL3SwitchLinear:
    trs = mx.stack([z[f"{prefix}.slice.{i}.trellis"] for i in range(groups)])
    suhs = mx.stack([z[f"{prefix}.slice.{i}.suh"] for i in range(groups)])
    svhs = mx.stack([z[f"{prefix}.slice.{i}.svh"] for i in range(groups)])
    return EXL3SwitchLinear(
        int(suhs.shape[-1]), int(svhs.shape[-1]), groups, trs, suhs, svhs, codebook=Codebook.MUL1, block_major=True
    )


class DSparkRouter(nn.Module):
    def __init__(self, weight: mx.array, bias: mx.array, top_k: int = 3, routed_scale: float = 1.0):
        super().__init__()
        self.weight = weight.astype(mx.float32)
        self.bias = bias.astype(mx.float32)
        self.top_k = top_k
        self.routed_scale = float(routed_scale)

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        # sqrtsoftplus noaux router matching DeepSeek-V4.1
        logits = x.astype(mx.float32) @ self.weight.T
        scores = mx.sqrt(mx.logaddexp(mx.array(0.0, dtype=mx.float32), logits))
        biased = scores + self.bias
        idx = mx.argpartition(-biased, kth=self.top_k - 1, axis=-1)[..., : self.top_k]
        top_s = mx.take_along_axis(scores, idx, axis=-1)
        denom = mx.sum(top_s, axis=-1, keepdims=True) + 1e-20
        weights = (top_s / denom) * self.routed_scale
        return idx.astype(mx.uint32), weights.astype(mx.float32)


class DSparkExperts(nn.Module):
    """128-expert 3bpw block-major resident experts for one DSpark MTP layer."""

    def __init__(self, z: dict[str, mx.array], prefix: str, num_experts: int = 128, limit: float = 10.0):
        super().__init__()
        self.limit = float(limit)
        g_tr = mx.stack([pack_trellis_block_major(z[f"{prefix}.{e}.w1.trellis"]) for e in range(num_experts)])
        u_tr = mx.stack([pack_trellis_block_major(z[f"{prefix}.{e}.w3.trellis"]) for e in range(num_experts)])
        d_tr = mx.stack([pack_trellis_block_major(z[f"{prefix}.{e}.w2.trellis"]) for e in range(num_experts)])
        g_suh = mx.stack([z[f"{prefix}.{e}.w1.suh"].astype(mx.float16) for e in range(num_experts)])
        g_svh = mx.stack([z[f"{prefix}.{e}.w1.svh"].astype(mx.float16) for e in range(num_experts)])
        u_suh = mx.stack([z[f"{prefix}.{e}.w3.suh"].astype(mx.float16) for e in range(num_experts)])
        u_svh = mx.stack([z[f"{prefix}.{e}.w3.svh"].astype(mx.float16) for e in range(num_experts)])
        d_suh = mx.stack([z[f"{prefix}.{e}.w2.suh"].astype(mx.float16) for e in range(num_experts)])
        d_svh = mx.stack([z[f"{prefix}.{e}.w2.svh"].astype(mx.float16) for e in range(num_experts)])
        self.tensors = (g_tr, u_tr, d_tr, g_suh, g_svh, u_suh, u_svh, d_suh, d_svh)
        mx.eval(*self.tensors)

    def __call__(self, x: mx.array, indices: mx.array, weights: mx.array) -> mx.array:
        g_tr, u_tr, d_tr, g_suh, g_svh, u_suh, u_svh, d_suh, d_svh = self.tensors
        x16 = x.astype(mx.float16)
        xh_g, xh_u = hadamard_128_dual_broadcast_indexed(x16, g_suh, u_suh, indices)
        act_h = exl3_moe_gate_up_swiglu_prehad(
            xh_g, xh_u, g_tr, g_svh, u_tr, u_svh, d_suh, indices,
            codebook=Codebook.MUL1, swiglu_limit=self.limit,
        )
        return exl3_moe_down_weighted_sum(
            act_h, d_tr, d_svh, indices, weights,
            codebook=Codebook.MUL1, out_dtype=mx.float32,
        )


class DSparkQ2Experts(nn.Module):
    """Native MLX Q2 g128 SwitchGLU for 128 resident DSpark MTP experts (3.56 GiB vs 4.76 GiB EXL3)."""

    def __init__(self, z2: dict[str, mx.array], prefix: str, limit: float = 7.0, bits: int = 2, gs: int = 128):
        super().__init__()
        self.limit = float(limit)
        self.bits = int(bits)
        self.gs = int(gs)
        self.w13_q = z2[prefix + ".w13.weight"]
        self.w13_s = z2[prefix + ".w13.scales"]
        self.w13_b = z2[prefix + ".w13.biases"]
        self.w2_q = z2[prefix + ".w2.weight"]
        self.w2_s = z2[prefix + ".w2.scales"]
        self.w2_b = z2[prefix + ".w2.biases"]
        self.h_dim = int(self.w13_q.shape[1]) // 2
        mx.eval(self.w13_q, self.w13_s, self.w13_b, self.w2_q, self.w2_s, self.w2_b)

    def __call__(self, x: mx.array, indices: mx.array, weights: mx.array) -> mx.array:
        x16 = x.astype(mx.float16)[:, None, None, :]
        gu = mx.gather_qmm(
            x16, self.w13_q, self.w13_s, self.w13_b,
            rhs_indices=indices, transpose=True, group_size=self.gs, bits=self.bits,
        )
        g = mx.minimum(gu[..., : self.h_dim], self.limit)
        u = mx.clip(gu[..., self.h_dim :], -self.limit, self.limit)
        act = (g * mx.sigmoid(g)) * u
        y = mx.gather_qmm(
            act, self.w2_q, self.w2_s, self.w2_b,
            rhs_indices=indices, transpose=True, group_size=self.gs, bits=self.bits,
        )
        return mx.sum(y[:, :, 0, :].astype(mx.float32) * weights[:, :, None].astype(mx.float32), axis=1)


class DSparkLayer(nn.Module):
    def __init__(self, idx: int, args: d.ModelArgs, cfg: dict, z: dict[str, mx.array], shared_mlp_cls, zq: dict[str, mx.array] | None = None, z2: dict[str, mx.array] | None = None):
        super().__init__()
        p = f"mtp.{idx}."
        src = z2 if z2 is not None else z
        self.num_heads = args.num_attention_heads
        self.head_dim = args.head_dim
        self.rope_dim = args.qk_rope_head_dim
        self.o_groups = args.o_groups
        self.window_size = args.sliding_window
        self.q_lora_rank = args.q_lora_rank
        self._group_ids = mx.arange(args.o_groups)[None]
        self.rope = d.YarnRoPE(dims=args.qk_rope_head_dim, traditional=True, base=args.rope_theta)

        self.q_a_norm = nn.RMSNorm(args.q_lora_rank, eps=args.rms_norm_eps)
        self.q_a_norm.weight = src[p + "attn.q_norm.weight"]
        self.kv_norm = nn.RMSNorm(args.head_dim, eps=args.rms_norm_eps)
        self.kv_norm.weight = src[p + "attn.kv_norm.weight"]
        self.sinks = src[p + "attn.attn_sink"]

        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.input_layernorm.weight = src[p + "attn_norm.weight"]
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm.weight = src[p + "ffn_norm.weight"]

        if zq is not None and (p + "attn.wq_a_kv.weight") in zq:
            from fast_ops import FastBatchedQ6OA, FastMetalHyperConnection, FastQ8SharedMLP, FastQLinear
            self.q_a_kv_proj = FastQLinear(zq[p + "attn.wq_a_kv.weight"], zq[p + "attn.wq_a_kv.scales"], zq[p + "attn.wq_a_kv.biases"], bits=8)
            self.q_a_proj = None
            if z2 is not None and (p + "attn.wkv.weight") in z2:
                self.kv_proj = FastQLinear(z2[p + "attn.wkv.weight"], z2[p + "attn.wkv.scales"], z2[p + "attn.wkv.biases"], bits=8)
            else:
                self.kv_proj = _load_lin(z, p + "attn.wkv")  # kept for project_main_kv
            self.q_b_proj = FastQLinear(zq[p + "attn.wq_b.weight"], zq[p + "attn.wq_b.scales"], zq[p + "attn.wq_b.biases"], bits=6)
            if (p + "attn.wo_a.weight") in zq:
                self.o_a_proj = FastBatchedQ6OA(zq[p + "attn.wo_a.weight"], zq[p + "attn.wo_a.scales"], zq[p + "attn.wo_a.biases"], bits=6)
            else:
                self.o_a_proj = _load_oa(z, p + "attn.wo_a", args.o_groups)
            self.o_b_proj = FastQLinear(zq[p + "attn.wo_b.weight"], zq[p + "attn.wo_b.scales"], zq[p + "attn.wo_b.biases"], bits=6)
            self.attn_hc = FastMetalHyperConnection(zq[p + "hc_attn_fn_f16"], src[p + "hc_attn_base"], norm_eps=args.rms_norm_eps, hc_eps=args.hc_eps, iters=args.hc_sinkhorn_iters)
            self.ffn_hc = FastMetalHyperConnection(zq[p + "hc_ffn_fn_f16"], src[p + "hc_ffn_base"], norm_eps=args.rms_norm_eps, hc_eps=args.hc_eps, iters=args.hc_sinkhorn_iters)
            self.shared_experts = FastQ8SharedMLP(
                zq[p + "ffn.shared_experts.w13.weight"], zq[p + "ffn.shared_experts.w13.scales"], zq[p + "ffn.shared_experts.w13.biases"],
                zq[p + "ffn.shared_experts.w2.weight"], zq[p + "ffn.shared_experts.w2.scales"], zq[p + "ffn.shared_experts.w2.biases"],
            )
            self._fast_mtp = True
        else:
            self._fast_mtp = False
            self.q_a_kv_proj = None
            self.q_a_proj = _load_lin(z, p + "attn.wq_a")
            self.q_b_proj = _load_lin(z, p + "attn.wq_b")
            self.kv_proj = _load_lin(z, p + "attn.wkv")
            self.o_a_proj = _load_oa(z, p + "attn.wo_a", args.o_groups)
            self.o_b_proj = _load_lin(z, p + "attn.wo_b")
            self.attn_hc = d.HyperConnection(args)
            self.attn_hc.base = z[p + "hc_attn_base"]
            self.attn_hc.fn = z[p + "hc_attn_fn"]
            self.attn_hc.scale = z[p + "hc_attn_scale"]
            self.ffn_hc = d.HyperConnection(args)
            self.ffn_hc.base = z[p + "hc_ffn_base"]
            self.ffn_hc.fn = z[p + "hc_ffn_fn"]
            self.ffn_hc.scale = z[p + "hc_ffn_scale"]
            self.shared_experts = shared_mlp_cls(
                _load_lin(z, p + "ffn.shared_experts.w1"),
                _load_lin(z, p + "ffn.shared_experts.w3"),
                _load_lin(z, p + "ffn.shared_experts.w2"),
                limit=args.swiglu_limit,
                fused=True,
            )

        self.router = DSparkRouter(
            src[p + "ffn.gate.weight"],
            src[p + "ffn.gate.bias"],
            top_k=int(cfg["dspark_num_experts_per_tok"]),
            routed_scale=float(cfg.get("routed_scaling_factor", 1.0)),
        )
        if z2 is not None and (p + "ffn.experts.w13.weight") in z2:
            self.experts = DSparkQ2Experts(z2, p + "ffn.experts", limit=args.swiglu_limit, bits=2, gs=128)
        else:
            self.experts = DSparkExperts(
                z, p + "ffn.experts", num_experts=int(cfg["dspark_n_routed_experts"]), limit=args.swiglu_limit
            )

    def project_main_kv(self, main_x: mx.array, start_pos: int) -> mx.array:
        kv = self.kv_norm(self.kv_proj(main_x))
        return _apply_rope(kv, self.rope, rope_dim=self.rope_dim, offset=start_pos)

    def forward_draft(self, x: mx.array, mix: mx.array, kv_ring: mx.array | None, pos0: int) -> tuple[mx.array, mx.array]:
        # Attention with mHC carry_pre
        if self._fast_mtp:
            from fast_ops import fast_collapse_rms_norm, fast_gemm_mqa_noncausal
            h = fast_collapse_rms_norm(x, mix, self.input_layernorm.weight, self.input_layernorm.eps)
        else:
            h = self.input_layernorm(d._collapse(x, mix))
        pre, post, comb = self.attn_hc(x)
        batch, length, _ = h.shape
        if self.q_a_kv_proj is not None:
            qakv = self.q_a_kv_proj(h)
            qr = self.q_a_norm(qakv[..., : self.q_lora_rank])
            kv = self.kv_norm(qakv[..., self.q_lora_rank :])
        else:
            qr = self.q_a_norm(self.q_a_proj(h))
            kv = self.kv_norm(self.kv_proj(h))
        q = self.q_b_proj(qr).reshape(batch, length, self.num_heads, self.head_dim)
        q = _apply_rope(q, self.rope, rope_dim=self.rope_dim, offset=pos0)
        kv = _apply_rope(kv, self.rope, rope_dim=self.rope_dim, offset=pos0)

        if kv_ring is not None and kv_ring.shape[1] > 0:
            full_kv = mx.concatenate([kv_ring, kv], axis=1)
        else:
            full_kv = kv
        if self._fast_mtp:
            out = fast_gemm_mqa_noncausal(q, full_kv, self.sinks, self.head_dim**-0.5)
        else:
            total_k = full_kv.shape[1]
            # Non-causal over [ring ++ block]: every query in the 5-token block attends to all total_k rows
            nc_idx = mx.broadcast_to(mx.arange(total_k, dtype=mx.int32)[None, None, :], (batch, length, total_k))
            out = _sparse_attention(q, [full_kv], [nc_idx], sinks=self.sinks, scale=self.head_dim**-0.5)
        out = _apply_rope(out, self.rope, rope_dim=self.rope_dim, offset=pos0, inverse=True)
        out = out.reshape(batch * length, self.o_groups, 1, -1)
        out = self.o_a_proj(out, self._group_ids)
        attn_out = self.o_b_proj(out.reshape(batch, length, -1))
        if self._fast_mtp:
            from fast_ops import fast_expand
            x = fast_expand(attn_out, x, post, comb)
            h2 = fast_collapse_rms_norm(x, pre, self.post_attention_layernorm.weight, self.post_attention_layernorm.eps)
        else:
            x = d._expand(attn_out, x, post, comb)
            h2 = self.post_attention_layernorm(d._collapse(x, pre))
        pre2, post2, comb2 = self.ffn_hc(x)
        flat = h2.reshape(-1, h2.shape[-1])
        idx, wts = self.router(flat)
        routed = self.experts(flat, idx, wts)
        shared = self.shared_experts(flat)
        mlp_out = (routed + shared).reshape(h2.shape).astype(x.dtype)
        if self._fast_mtp:
            x = fast_expand(mlp_out, x, post2, comb2)
        else:
            x = d._expand(mlp_out, x, post2, comb2)
        return x, pre2


class DSparkMTPDrafter:
    """Complete resident 3-layer DSpark MTP drafter for Mac Studio M4 Max."""

    def __init__(self, mtp_path: Path, args: d.ModelArgs, cfg: dict, shared_mlp_cls, conf_threshold: float = 0.5, zq: dict[str, mx.array] | None = None):
        t0 = time.perf_counter()
        self.cfg = cfg
        self.args = args
        self.block_size = int(cfg["dspark_block_size"])
        self.noise_token_id = int(cfg["dspark_noise_token_id"])
        self.target_layer_ids = tuple(int(i) for i in cfg["dspark_target_layer_ids"])
        self.window_size = int(args.sliding_window)
        self.conf_threshold = float(conf_threshold)

        q2_path = mtp_path.parent / "mtp_q2.safetensors"
        use_q2 = (zq is not None and q2_path.exists())
        if use_q2:
            from fast_ops import FastQLinear
            z2 = mx.load(str(q2_path))
            z = None
            src = z2
            self.main_proj = FastQLinear(z2["mtp.0.main_proj.weight"], z2["mtp.0.main_proj.scales"], z2["mtp.0.main_proj.biases"], bits=6)
        else:
            z2 = None
            z = mx.load(str(mtp_path))
            src = z
            self.main_proj = _load_lin(z, "mtp.0.main_proj")

        self.main_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.main_norm.weight = src["mtp.0.main_norm.weight"]

        n_mtp = int(cfg["num_nextn_predict_layers"])
        self.layers = [DSparkLayer(i, args, cfg, z, shared_mlp_cls, zq=zq, z2=z2) for i in range(n_mtp)]
        last = f"mtp.{n_mtp - 1}."
        self.norm_w = src[last + "norm.weight"]

        # Support both ExLlamaV3-renamed (markov_w1/w2) and raw HF (embed/head) names
        self.markov_w1 = src.get(last + "markov_head.markov_w1.weight", src.get(last + "markov_head.embed.weight"))
        assert self.markov_w1 is not None, "missing markov_w1 tensor"
        if use_q2 and (last + "markov_head.markov_w2.scales") in z2:
            self.markov_w2_q = (
                z2[last + "markov_head.markov_w2.weight"],
                z2[last + "markov_head.markov_w2.scales"],
                z2[last + "markov_head.markov_w2.biases"],
            )
            self.markov_w2_t = None
        else:
            markov_w2 = src.get(last + "markov_head.markov_w2.weight", src.get(last + "markov_head.head.weight"))
            assert markov_w2 is not None, "missing markov_w2 tensor"
            self.markov_w2_t = mx.contiguous(markov_w2.T.astype(mx.float16))
            self.markov_w2_q = None
            del markov_w2
        self.conf_w = src[last + "confidence_head.proj.weight"].astype(mx.float32)  # (1, 5120+256)

        eval_items = [
            self.main_proj.parameters(),
            self.main_norm.parameters(),
            self.norm_w,
            self.markov_w1,
            self.conf_w,
        ]
        if self.markov_w2_q is not None:
            eval_items.extend(self.markov_w2_q)
        else:
            eval_items.append(self.markov_w2_t)
        mx.eval(*eval_items)
        del z, z2, src
        mx.clear_cache()
        tag = "128xQ2g128" if use_q2 else "128x3bpw"
        print(
            f"[dspark-mtp] loaded {n_mtp} layers ({tag}) in {time.perf_counter()-t0:.1f}s "
            f"| active={mx.get_active_memory()/2**30:.2f}GiB",
            flush=True,
        )

    def fresh_rings(self) -> list[mx.array | None]:
        return [None for _ in self.layers]

    def update_rings(self, rings: list[mx.array | None], taps_cat: mx.array, start_pos: int):
        """Append accepted trunk tap states (1, n_acc, 3*5120) to all 3 DSpark KV rings."""
        main_x = self.main_norm(self.main_proj(taps_cat))
        for i, layer in enumerate(self.layers):
            kv = layer.project_main_kv(main_x, start_pos)
            rings[i] = kv[:, -self.window_size :] if rings[i] is None else mx.concatenate([rings[i], kv], axis=1)[:, -self.window_size :]

    def draft(
        self,
        seed_id: int,
        pos0: int,
        rings: list[mx.array | None],
        embed: mx.array,
        lm_head: nn.Module,
    ) -> list[int]:
        """Run 1 block-parallel forward and return K in [0..block_size] high-confidence draft token IDs."""
        draft_ids = [seed_id] + [self.noise_token_id] * (self.block_size - 1)
        h = embed[mx.array(draft_ids)][None]
        x = mx.broadcast_to(h[:, :, None, :], (1, self.block_size, 4, self.args.hidden_size))
        mix = mx.zeros((1, self.block_size, 4), dtype=mx.float32)
        mix[:, :, 0] = 1.0

        for layer, ring in zip(self.layers, rings):
            x, mix = layer.forward_draft(x, mix, ring, pos0)

        x_pre = _collapse(x, mix)  # (1, block_size, 5120)
        h_norm = mx.fast.rms_norm(x_pre, self.norm_w, self.args.rms_norm_eps)
        logits = lm_head(h_norm)[0].astype(mx.float16)  # (block_size, vocab)

        # Sequential 5-step Markov bigram sampling loop (fully on Metal, 1 eval at end)
        cur = mx.array(seed_id, dtype=mx.int32)
        out_ids = []
        m_embs = []
        if self.markov_w2_q is not None:
            mw2_q, mw2_s, mw2_b = self.markov_w2_q
            for i in range(self.block_size):
                emb = self.markov_w1[cur].astype(mx.float16)
                m_embs.append(emb)
                bias = mx.quantized_matmul(emb[None, :], mw2_q, mw2_s, mw2_b, transpose=True, group_size=64, bits=6)[0]
                cur = mx.argmax(logits[i] + bias).astype(mx.int32)
                out_ids.append(cur)
        else:
            for i in range(self.block_size):
                emb = self.markov_w1[cur].astype(mx.float16)
                m_embs.append(emb)
                bias = (emb[None, :] @ self.markov_w2_t)[0]
                cur = mx.argmax(logits[i] + bias).astype(mx.int32)
                out_ids.append(cur)

        m_stack = mx.stack(m_embs, axis=0).astype(mx.float32)  # (block_size, 256)
        conf_in = mx.concatenate([x_pre[0].astype(mx.float32), m_stack], axis=-1)
        conf = mx.sigmoid((conf_in @ self.conf_w.T)[:, 0])  # (block_size,)
        ids_arr = mx.stack(out_ids, axis=0)
        mx.eval(ids_arr, conf, *[r for r in rings if r is not None])

        ids_list = ids_arr.tolist()
        conf_list = conf.tolist()
        keep = []
        for tid, c in zip(ids_list, conf_list):
            if c >= self.conf_threshold:
                keep.append(int(tid))
            else:
                break
        return keep
