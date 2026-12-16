#!/usr/bin/env python3
"""Fused Metal kernels and native MLX Q8/Q6 dense modules for DeepSeek-V4.1-Flash-1214 on Apple Silicon."""
from __future__ import annotations

from typing import Optional
import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models import deepseek_v41 as d


# ---------------------------------------------------------------------------
# 1. Native MLX Quantized Linear & Fused Q8 SharedMLP
# ---------------------------------------------------------------------------

class FastQEmbed:
    """Drop-in Q8 g64 embedding table (670 MiB vs 1262 MiB BF16; saves 592 MiB RAM)."""

    def __init__(self, w: mx.array, s: mx.array, b: mx.array, *, bits: int = 8, group_size: int = 64, dtype=mx.bfloat16):
        self.w = w
        self.s = s
        self.b = b
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.dtype = dtype

    def __getitem__(self, ids: mx.array) -> mx.array:
        return mx.dequantize(
            self.w[ids], self.s[ids], self.b[ids],
            group_size=self.group_size, bits=self.bits, dtype=self.dtype,
        )

    def arrays(self):
        return (self.w, self.s, self.b)


class FastQLinear(nn.Module):
    def __init__(self, w: mx.array, scales: mx.array, biases: mx.array, *, bits: int = 8, group_size: int = 64):
        super().__init__()
        self.weight = w
        self.scales = scales
        self.biases = biases
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        return mx.quantized_matmul(
            x, self.weight, self.scales, self.biases,
            transpose=True, group_size=self.group_size, bits=self.bits,
        )


class FastBatchedQ6OA(nn.Module):
    """Batched Q6 g64 o_a_proj: (M, 8, 1, 4096) -> (8, M, 4096) @ (8, 1024, 4096).T -> (M, 8, 1, 1024)."""

    def __init__(self, w: mx.array, scales: mx.array, biases: mx.array, *, bits: int = 6, group_size: int = 64):
        super().__init__()
        self.weight = w
        self.scales = scales
        self.biases = biases
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.freeze()

    def __call__(self, x: mx.array, _group_ids: mx.array | None = None) -> mx.array:
        # x: (M, 8, 1, 4096) -> (8, M, 4096)
        m, g = int(x.shape[0]), int(x.shape[1])
        xt = mx.swapaxes(x.reshape(m, g, -1), 0, 1)
        y = mx.quantized_matmul(
            xt, self.weight, self.scales, self.biases,
            transpose=True, group_size=self.group_size, bits=self.bits,
        )
        return mx.swapaxes(y, 0, 1)


_SOFTMAX_SINK_SRC = r"""
uint r = threadgroup_position_in_grid.x;
uint lane = thread_position_in_threadgroup.x;
uint T_len = params[0];
uint M = params[1];
uint H = params[2];
uint win = params[3];
uint causal = params[4];
float scale = scale_arr[0];

uint h = r % H;
uint m = (r / H) % M;
int q_pos = int(T_len) - int(M) + int(m);
int lo = (causal != 0) ? max(0, q_pos - int(win) + 1) : 0;
int hi = (causal != 0) ? q_pos : (int(T_len) - 1);

const device T* s_row = scores + r * T_len;
device T* p_row = probs + r * T_len;

float sink_v = sinks[h];
float mx_v = sink_v;
for (int j = lo + int(lane); j <= hi; j += 32) {
    float v = float(s_row[j]) * scale;
    mx_v = max(mx_v, v);
}
mx_v = simd_max(mx_v);

float denom = (lane == 0) ? exp(sink_v - mx_v) : 0.0f;
for (int j = lo + int(lane); j <= hi; j += 32) {
    float e = exp(float(s_row[j]) * scale - mx_v);
    denom += e;
}
denom = simd_sum(denom);
float inv = 1.0f / denom;

for (uint j = lane; j < T_len; j += 32) {
    int ji = int(j);
    if (ji >= lo && ji <= hi) {
        p_row[j] = T(exp(float(s_row[j]) * scale - mx_v) * inv);
    } else {
        p_row[j] = T(0.0f);
    }
}
"""

_SOFTMAX_SINK_KERNEL = mx.fast.metal_kernel(
    name="d41_softmax_sink_mask_t",
    input_names=["scores", "sinks", "params", "scale_arr"],
    output_names=["probs"],
    source=_SOFTMAX_SINK_SRC,
)
_SCALE_ARR_CACHE: dict[float, mx.array] = {}


def _fused_mqa_dispatch(q: mx.array, kv: mx.array, window_size: int, sinks: mx.array, scale: float, causal: int) -> mx.array:
    B, M, H, D = q.shape
    T = int(kv.shape[1])
    dt = q.dtype
    kv_t = kv if kv.dtype == dt else kv.astype(dt)
    sinks32 = sinks if sinks.dtype == mx.float32 else sinks.astype(mx.float32)
    scores = q.reshape(B, M * H, D) @ kv_t.swapaxes(-1, -2)  # (B, M*H, T) in native dt (bf16/fp16)
    scale_arr = _SCALE_ARR_CACHE.get(scale)
    if scale_arr is None:
        scale_arr = mx.array([scale], dtype=mx.float32)
        mx.eval(scale_arr)
        _SCALE_ARR_CACHE[scale] = scale_arr
    params = mx.array([T, M, H, window_size, causal], dtype=mx.uint32)
    rows = B * M * H
    probs = _SOFTMAX_SINK_KERNEL(
        inputs=[scores, sinks32, params, scale_arr],
        template=[("T", dt)],
        output_shapes=[(B, M * H, T)],
        output_dtypes=[dt],
        grid=(rows * 32, 1, 1),
        threadgroup=(32, 1, 1),
    )[0]
    return (probs @ kv_t).reshape(B, M, H, D)


def fast_gemm_mqa_noncausal(q: mx.array, kv: mx.array, sinks: mx.array, scale: float) -> mx.array:
    return _fused_mqa_dispatch(q, kv, 1024, sinks, scale, 0)


def fast_gemm_mqa_window(q: mx.array, kv: mx.array, window_size: int, sinks: mx.array, scale: float) -> mx.array:
    """Exact banded-causal MQA over sliding window kv using dense FP16 AMX GEMMs + fused Metal softmax+sink+mask."""
    return _fused_mqa_dispatch(q, kv, window_size, sinks, scale, 1)


@mx.compile
def _clamped_swiglu_split(gu: mx.array) -> mx.array:
    g, u = mx.split(gu, 2, axis=-1)
    g = mx.minimum(g, 10.0)
    u = mx.clip(u, -10.0, 10.0)
    return (g * mx.sigmoid(g)) * u


class FastQ8SharedMLP(nn.Module):
    """Fused Q8 g64 SharedMLP: single (5120->4608) qmm + clamped SwiGLU + (2304->5120) qmm."""

    def __init__(
        self,
        w13: mx.array, s13: mx.array, b13: mx.array,
        w2: mx.array, s2: mx.array, b2: mx.array,
        *, bits: int = 8, group_size: int = 64,
    ):
        super().__init__()
        self.w13 = w13; self.s13 = s13; self.b13 = b13
        self.w2 = w2; self.s2 = s2; self.b2 = b2
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        gu = mx.quantized_matmul(
            x, self.w13, self.s13, self.b13,
            transpose=True, group_size=self.group_size, bits=self.bits,
        )
        act = _clamped_swiglu_split(gu)
        return mx.quantized_matmul(
            act, self.w2, self.s2, self.b2,
            transpose=True, group_size=self.group_size, bits=self.bits,
        )


# ---------------------------------------------------------------------------
# 2. Fused Metal Router (384 experts, sqrtsoftplus, top_k=6)
# ---------------------------------------------------------------------------

_ROUTER_TOP6_KERNEL = mx.fast.metal_kernel(
    name="d41_sqrtsoftplus_top6_384",
    input_names=["logits", "bias", "params"],
    output_names=["out_idx", "out_wts"],
    source=r"""
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint warp = tid >> 5;
        uint lane = tid & 31u;
        float inv_temp = params[0];
        float rscale = params[1];
        float lg = float(logits[row * 384u + tid]) * inv_temp;
        float sp = (lg > 20.0f) ? lg : ((lg < -20.0f) ? exp(lg) : log(1.0f + exp(lg)));
        float sc = sqrt(max(sp, 0.0f));
        float bs = sc + bias[tid];
        threadgroup float s_bs[72];
        threadgroup float s_sc[72];
        threadgroup uint  s_id[72];
        float cur = bs;
        for (uint k = 0u; k < 6u; ++k) {
            float mxv = simd_max(cur);
            uint wmask = uint(uint64_t(simd_ballot(cur == mxv)));
            uint wlane = ctz(wmask);
            if (lane == wlane) {
                s_bs[warp * 6u + k] = cur;
                s_sc[warp * 6u + k] = sc;
                s_id[warp * 6u + k] = tid;
                cur = -1e30f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float b0 = s_bs[tid], b1 = s_bs[tid + 32u], b2 = (tid < 8u) ? s_bs[tid + 64u] : -1e30f;
            float c0 = s_sc[tid], c1 = s_sc[tid + 32u], c2 = (tid < 8u) ? s_sc[tid + 64u] : 0.0f;
            uint  i0 = s_id[tid], i1 = s_id[tid + 32u], i2 = (tid < 8u) ? s_id[tid + 64u] : 0u;
            uint chosen_id[6];
            float chosen_sc[6];
            float sum_sc = 0.0f;
            for (uint k = 0u; k < 6u; ++k) {
                float lv = max(b0, max(b1, b2));
                float gm = simd_max(lv);
                uint wm = uint(uint64_t(simd_ballot(lv == gm)));
                uint wl = ctz(wm);
                uint cid = 0u; float csc = 0.0f;
                if (lane == wl) {
                    if (b0 == gm) { cid = i0; csc = c0; b0 = -1e30f; }
                    else if (b1 == gm) { cid = i1; csc = c1; b1 = -1e30f; }
                    else { cid = i2; csc = c2; b2 = -1e30f; }
                }
                cid = simd_broadcast(cid, wl);
                csc = simd_broadcast(csc, wl);
                chosen_id[k] = cid;
                chosen_sc[k] = csc;
                sum_sc += csc;
            }
            if (lane < 6u) {
                out_idx[row * 6u + lane] = chosen_id[lane];
                out_wts[row * 6u + lane] = (chosen_sc[lane] / (sum_sc + 1e-20f)) * rscale;
            }
        }
    """,
)


class FastMetalRouter(nn.Module):
    def __init__(self, w_f16: mx.array, e_bias: mx.array, *, gate_temp: float = 1.0, route_scale: float = 1.5):
        super().__init__()
        self.w_f16_t = mx.contiguous(w_f16.T)
        self.e_bias = mx.contiguous(e_bias.astype(mx.float32))
        self.params = mx.array([1.0 / float(gate_temp), float(route_scale)], dtype=mx.float32)
        self.freeze()

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        m = int(x.shape[0])
        lg = x.astype(mx.float16) @ self.w_f16_t
        return _ROUTER_TOP6_KERNEL(
            inputs=[lg, self.e_bias, self.params],
            grid=(m * 384, 1, 1),
            threadgroup=(384, 1, 1),
            output_shapes=[(m, 6), (m, 6)],
            output_dtypes=[mx.uint32, mx.float32],
        )


# ---------------------------------------------------------------------------
# 3. Fused Metal HyperConnection (rms_norm + fn_f16 + exact 20-iter Sinkhorn)
# ---------------------------------------------------------------------------

_HC_FUSED_KERNEL = mx.fast.metal_kernel(
    name="d41_hc_fused_exact",
    input_names=["streams", "fn_f16", "base_f32", "cfg"],
    output_names=["pre_out", "post_out", "comb_out"],
    source=r"""
        uint m = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint warp = tid >> 5;
        uint lane = tid & 31u;
        const uint D = 20480u;
        const device T* x_row = streams + m * D;
        const device half* w_row = fn_f16 + warp * D;
        float dot = 0.0f;
        float ssq = 0.0f;
        for (uint i = lane * 4u; i < D; i += 128u) {
            float4 xv = float4(float(x_row[i]), float(x_row[i + 1u]), float(x_row[i + 2u]), float(x_row[i + 3u]));
            float4 wv = float4(*(const device half4*)(w_row + i));
            dot += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
            if (warp == 0u) {
                ssq += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
            }
        }
        dot = simd_sum(dot);
        threadgroup float s_inv_rms;
        if (warp == 0u) {
            ssq = simd_sum(ssq);
            if (lane == 0u) s_inv_rms = rsqrt(ssq / float(D) + cfg[0]);
        }
        threadgroup float s_mix[24];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            s_mix[warp] = dot * s_inv_rms + base_f32[warp];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            const float eps = cfg[1];
            const uint iters = uint(cfg[2]);
            for (uint i = 0u; i < 4u; ++i) {
                pre_out[m * 4u + i] = 1.0f / (1.0f + exp(-s_mix[i])) + eps;
                post_out[m * 4u + i] = 2.0f / (1.0f + exp(-s_mix[4u + i]));
            }
            float c[16];
            for (uint r = 0u; r < 4u; ++r) {
                float mxv = max(max(s_mix[8u + r * 4u], s_mix[8u + r * 4u + 1u]),
                                max(s_mix[8u + r * 4u + 2u], s_mix[8u + r * 4u + 3u]));
                float e0 = exp(s_mix[8u + r * 4u + 0u] - mxv);
                float e1 = exp(s_mix[8u + r * 4u + 1u] - mxv);
                float e2 = exp(s_mix[8u + r * 4u + 2u] - mxv);
                float e3 = exp(s_mix[8u + r * 4u + 3u] - mxv);
                float inv = 1.0f / (e0 + e1 + e2 + e3);
                c[r * 4u + 0u] = e0 * inv + eps;
                c[r * 4u + 1u] = e1 * inv + eps;
                c[r * 4u + 2u] = e2 * inv + eps;
                c[r * 4u + 3u] = e3 * inv + eps;
            }
            // Exact mlx_lm._sinkhorn order: col norm first, then (row, col) iters-1 times!
            for (uint col = 0u; col < 4u; ++col) {
                float inv = 1.0f / (c[col] + c[4u + col] + c[8u + col] + c[12u + col] + eps);
                c[col] *= inv; c[4u + col] *= inv; c[8u + col] *= inv; c[12u + col] *= inv;
            }
            for (uint it = 1u; it < iters; ++it) {
                for (uint r = 0u; r < 4u; ++r) {
                    float inv = 1.0f / (c[r * 4u] + c[r * 4u + 1u] + c[r * 4u + 2u] + c[r * 4u + 3u] + eps);
                    c[r * 4u] *= inv; c[r * 4u + 1u] *= inv; c[r * 4u + 2u] *= inv; c[r * 4u + 3u] *= inv;
                }
                for (uint col = 0u; col < 4u; ++col) {
                    float inv = 1.0f / (c[col] + c[4u + col] + c[8u + col] + c[12u + col] + eps);
                    c[col] *= inv; c[4u + col] *= inv; c[8u + col] *= inv; c[12u + col] *= inv;
                }
            }
            for (uint i = 0u; i < 16u; ++i) comb_out[m * 16u + i] = c[i];
        }
    """,
)


class FastMetalHyperConnection(nn.Module):
    def __init__(self, fn_f16: mx.array, base_f32: mx.array, *, norm_eps: float = 1e-20, hc_eps: float = 1e-6, iters: int = 20):
        super().__init__()
        self.fn_f16 = mx.contiguous(fn_f16)
        self.base_f32 = mx.contiguous(base_f32.astype(mx.float32))
        self.cfg = mx.array([float(norm_eps), float(hc_eps), float(iters)], dtype=mx.float32)
        self.freeze()

    def __call__(self, streams: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        B, S = int(streams.shape[0]), int(streams.shape[1])
        m_tot = B * S
        return _HC_FUSED_KERNEL(
            inputs=[mx.contiguous(streams), self.fn_f16, self.base_f32, self.cfg],
            template=[("T", streams.dtype)],
            grid=(m_tot * 768, 1, 1),
            threadgroup=(768, 1, 1),
            output_shapes=[(B, S, 4), (B, S, 4), (B, S, 4, 4)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )


# ---------------------------------------------------------------------------
# 4. Fused Metal _collapse & _expand (zero 4D broadcast intermediate)
# ---------------------------------------------------------------------------

_COLLAPSE_KERNEL = mx.fast.metal_kernel(
    name="d41_collapse_fused",
    input_names=["streams", "mix"],
    output_names=["out"],
    source=r"""
        uint idx = thread_position_in_grid.x;
        uint d4 = idx % 1280u;
        uint m = idx / 1280u;
        uint d = d4 * 4u;
        uint mo = m * 4u;
        float w0 = mix[mo], w1 = mix[mo + 1u], w2 = mix[mo + 2u], w3 = mix[mo + 3u];
        const device T* sp = streams + m * 20480u + d;
        float4 s0 = float4(float(sp[0]), float(sp[1]), float(sp[2]), float(sp[3]));
        float4 s1 = float4(float(sp[5120u]), float(sp[5121u]), float(sp[5122u]), float(sp[5123u]));
        float4 s2 = float4(float(sp[10240u]), float(sp[10241u]), float(sp[10242u]), float(sp[10243u]));
        float4 s3 = float4(float(sp[15360u]), float(sp[15361u]), float(sp[15362u]), float(sp[15363u]));
        float4 y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * s3;
        device T* op = out + m * 5120u + d;
        op[0] = T(y.x); op[1] = T(y.y); op[2] = T(y.z); op[3] = T(y.w);
    """,
)

_EXPAND_KERNEL = mx.fast.metal_kernel(
    name="d41_expand_fused",
    input_names=["x_in", "res", "post", "comb"],
    output_names=["out"],
    source=r"""
        uint idx = thread_position_in_grid.x;
        uint d4 = idx % 1280u;
        uint m = idx / 1280u;
        uint d = d4 * 4u;
        uint xo = m * 5120u + d;
        float4 xv = float4(float(x_in[xo]), float(x_in[xo + 1u]), float(x_in[xo + 2u]), float(x_in[xo + 3u]));
        uint ro = m * 20480u + d;
        float4 r0 = float4(float(res[ro]), float(res[ro + 1u]), float(res[ro + 2u]), float(res[ro + 3u]));
        float4 r1 = float4(float(res[ro + 5120u]), float(res[ro + 5121u]), float(res[ro + 5122u]), float(res[ro + 5123u]));
        float4 r2 = float4(float(res[ro + 10240u]), float(res[ro + 10241u]), float(res[ro + 10242u]), float(res[ro + 10243u]));
        float4 r3 = float4(float(res[ro + 15360u]), float(res[ro + 15361u]), float(res[ro + 15362u]), float(res[ro + 15363u]));
        uint po = m * 4u;
        uint co = m * 16u;
        device T* op = out + m * 20480u + d;
        for (uint j = 0u; j < 4u; ++j) {
            float4 y = post[po + j] * xv + comb[co + j] * r0 + comb[co + 4u + j] * r1 + comb[co + 8u + j] * r2 + comb[co + 12u + j] * r3;
            uint off = j * 5120u;
            op[off + 0u] = T(y.x); op[off + 1u] = T(y.y); op[off + 2u] = T(y.z); op[off + 3u] = T(y.w);
        }
    """,
)


def fast_collapse(streams: mx.array, mix: mx.array) -> mx.array:
    B, S = int(streams.shape[0]), int(streams.shape[1])
    m_tot = B * S
    return _COLLAPSE_KERNEL(
        inputs=[mx.contiguous(streams), mx.contiguous(mix.astype(mx.float32))],
        template=[("T", streams.dtype)],
        grid=(m_tot * 1280, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, S, 5120)],
        output_dtypes=[streams.dtype],
    )[0]


def fast_expand(x: mx.array, residual: mx.array, post: mx.array, comb: mx.array) -> mx.array:
    B, S = int(residual.shape[0]), int(residual.shape[1])
    m_tot = B * S
    return _EXPAND_KERNEL(
        inputs=[mx.contiguous(x), mx.contiguous(residual), mx.contiguous(post), mx.contiguous(comb)],
        template=[("T", residual.dtype)],
        grid=(m_tot * 1280, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[residual.shape],
        output_dtypes=[residual.dtype],
    )[0]


# ---------------------------------------------------------------------------
# 5. Fused q_a + kv Attention patch (1 single Q8 projection instead of 2)
# ---------------------------------------------------------------------------

def patch_attention_fused_qakv(attn: d.Attention, w_qakv: FastQLinear, q_rank: int = 1280):
    """Attach fused q_a+kv projection to a DeepSeek-V4.1 Attention module."""
    object.__setattr__(attn, "_fast_qakv", w_qakv)
    object.__setattr__(attn, "_fast_q_rank", int(q_rank))


_ORIG_ATTN_CALL = d.Attention.__call__


def _fast_attn_call(
    self,
    x: mx.array,
    *,
    start_pos: int,
    window_idx: mx.array,
    cache: d.LayerCache,
    shared: dict[str, Optional[mx.array]],
) -> mx.array:
    qakv_mod = self.__dict__.get("_fast_qakv")
    if qakv_mod is None:
        return _ORIG_ATTN_CALL(self, x, start_pos=start_pos, window_idx=window_idx, cache=cache, shared=shared)
    batch, length, _ = x.shape
    q_rank = self.__dict__["_fast_q_rank"]
    qakv = qakv_mod(x)
    q_residual = self.q_a_norm(qakv[..., :q_rank])
    q = self.q_b_proj(q_residual).reshape(batch, length, self.num_heads, self.head_dim)
    q = d._apply_rope(q, self.rope, rope_dim=self.rope_dim, offset=start_pos)

    kv = self.kv_norm(qakv[..., q_rank:])
    kv = d._apply_rope(kv, self.rope, rope_dim=self.rope_dim, offset=start_pos)
    kv = d._fake_quant_fp8(kv, 32)
    kvs = [cache.update_window(kv)]
    indices = [window_idx]
    if self.ratio:
        if self.is_kv_source:
            self._compress(x, start_pos=start_pos, cache=cache, shared=shared)
        if self.is_index_source:
            topk, candidates = self.indexer(
                x,
                q_residual,
                index_k=shared.get("index_k"),
                candidates=shared.get("candidates"),
                rope=self.rope,
                start_pos=start_pos,
            )
            shared["topk_idx"] = topk
            if self.indexer.is_candidate_source:
                shared["candidates"] = candidates
        compressed = shared.get("compress_kv")
        topk = shared.get("topk_idx")
        if compressed is not None and topk is not None and topk.shape[-1] > 0:
            kvs.append(compressed)
            indices.append(topk)

    if len(kvs) == 1:
        output = fast_gemm_mqa_window(q, kvs[0], cache.window_size, self.sinks, self.head_dim**-0.5)
    else:
        output = d._sparse_attention(q, kvs, indices, sinks=self.sinks, scale=self.head_dim**-0.5)
    output = d._apply_rope(output, self.rope, rope_dim=self.rope_dim, offset=start_pos, inverse=True)
    output = output.reshape(batch * length, self.o_groups, 1, -1)
    output = self.o_a_proj(output, self._group_ids)
    return self.o_b_proj(output.reshape(batch, length, -1))


_COLLAPSE_RMS_KERNEL = mx.fast.metal_kernel(
    name="d41_collapse_rms_fused",
    input_names=["streams", "mix", "weight", "eps_arr"],
    output_names=["out"],
    source=r"""
        uint m = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x; // 0..255
        uint warp = tid >> 5;
        uint lane = tid & 31u;
        uint mo = m * 4u;
        float w0 = mix[mo], w1 = mix[mo + 1u], w2 = mix[mo + 2u], w3 = mix[mo + 3u];
        const device T* sp_base = streams + m * 20480u;
        // 5120 / 256 = 20 elems/thread (5 float4s)
        float4 yv[5];
        float ssq = 0.0f;
        for (uint k = 0u; k < 5u; ++k) {
            uint d = (tid + k * 256u) * 4u;
            const device T* sp = sp_base + d;
            float4 s0 = float4(float(sp[0]), float(sp[1]), float(sp[2]), float(sp[3]));
            float4 s1 = float4(float(sp[5120u]), float(sp[5121u]), float(sp[5122u]), float(sp[5123u]));
            float4 s2 = float4(float(sp[10240u]), float(sp[10241u]), float(sp[10242u]), float(sp[10243u]));
            float4 s3 = float4(float(sp[15360u]), float(sp[15361u]), float(sp[15362u]), float(sp[15363u]));
            float4 y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * s3;
            yv[k] = y;
            ssq += dot(y, y);
        }
        ssq = simd_sum(ssq);
        threadgroup float s_warp[8];
        if (lane == 0u) s_warp[warp] = ssq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float s_inv;
        if (tid == 0u) {
            float tot = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3] + s_warp[4] + s_warp[5] + s_warp[6] + s_warp[7];
            s_inv = rsqrt(tot / 5120.0f + eps_arr[0]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = s_inv;
        device T* op_base = out + m * 5120u;
        for (uint k = 0u; k < 5u; ++k) {
            uint d = (tid + k * 256u) * 4u;
            float4 y = yv[k] * inv;
            op_base[d + 0u] = T(y.x * float(weight[d + 0u]));
            op_base[d + 1u] = T(y.y * float(weight[d + 1u]));
            op_base[d + 2u] = T(y.z * float(weight[d + 2u]));
            op_base[d + 3u] = T(y.w * float(weight[d + 3u]));
        }
    """,
)

_EPS_CACHE: dict[float, mx.array] = {}


def fast_collapse_rms_norm(streams: mx.array, mix: mx.array, weight: mx.array, eps: float = 1e-6) -> mx.array:
    B, S = int(streams.shape[0]), int(streams.shape[1])
    m_tot = B * S
    eps_arr = _EPS_CACHE.get(eps)
    if eps_arr is None:
        eps_arr = mx.array([float(eps)], dtype=mx.float32)
        mx.eval(eps_arr)
        _EPS_CACHE[eps] = eps_arr
    return _COLLAPSE_RMS_KERNEL(
        inputs=[mx.contiguous(streams), mx.contiguous(mix.astype(mx.float32)), mx.contiguous(weight), eps_arr],
        template=[("T", streams.dtype)],
        grid=(m_tot * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, S, 5120)],
        output_dtypes=[streams.dtype],
    )[0]


@mx.compile
def _fast_fake_quant_fp8_32(x: mx.array) -> mx.array:
    dtype = x.dtype
    shape = x.shape
    blocks = x.astype(mx.float32).reshape(*shape[:-1], -1, 32)
    amax = mx.maximum(mx.max(mx.abs(blocks), axis=-1, keepdims=True), 1e-4)
    scale = mx.power(2.0, mx.ceil(mx.log2(amax / 448.0)))
    quantized = mx.clip(blocks / scale, -448.0, 448.0)
    return (mx.from_fp8(mx.to_fp8(quantized), mx.float32) * scale).reshape(shape).astype(dtype)


def _fast_fake_quant_fp8(x: mx.array, block_size: int = 32) -> mx.array:
    if block_size == 32 and (x.shape[-1] % 32 == 0):
        return _fast_fake_quant_fp8_32(x)
    return _ORIG_FAKE_QUANT_FP8(x, block_size)


_ORIG_FAKE_QUANT_FP8 = d._fake_quant_fp8


def _fast_decoder_layer_call(
    self,
    streams: mx.array,
    pre_mix: mx.array,
    *,
    start_pos: int,
    window_idx: mx.array,
    cache: d.LayerCache,
    shared: dict[str, Optional[mx.array]],
) -> tuple[mx.array, mx.array]:
    attn_pre, attn_post, attn_comb = self.attn_hc(streams)
    h = fast_collapse_rms_norm(streams, pre_mix, self.input_layernorm.weight, self.input_layernorm.eps)
    h = self.self_attn(h, start_pos=start_pos, window_idx=window_idx, cache=cache, shared=shared)
    streams = fast_expand(h, streams, attn_post, attn_comb)

    ffn_pre, ffn_post, ffn_comb = self.ffn_hc(streams)
    h = fast_collapse_rms_norm(streams, attn_pre, self.post_attention_layernorm.weight, self.post_attention_layernorm.eps)
    h = self.mlp(h)
    streams = fast_expand(h, streams, ffn_post, ffn_comb)
    return streams, ffn_pre


def install_fast_d41_metal_ops():
    """Replace deepseek_v41._collapse, _expand, _fake_quant_fp8, Attention, and DecoderLayer with fused Metal versions."""
    d._collapse = fast_collapse
    d._expand = fast_expand
    d._fake_quant_fp8 = _fast_fake_quant_fp8
    d.Attention.__call__ = _fast_attn_call
    d.DecoderLayer.__call__ = _fast_decoder_layer_call
