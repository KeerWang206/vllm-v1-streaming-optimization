#!/usr/bin/env python3
"""Unit & numerical accuracy tests for Qwen3 fused Triton & CUDA C++ kernels + torch.compile & CUDA Graph."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
WORKTREE = PROJECT / "vllm-cu126-quant-kernel"
DRIVER_LIB = PROJECT / "driver_lib"
os.environ.setdefault("LIBRARY_PATH", f"{DRIVER_LIB}:{os.environ.get('LIBRARY_PATH', '')}")
os.environ.setdefault("LD_LIBRARY_PATH", f"{DRIVER_LIB}:{os.environ.get('LD_LIBRARY_PATH', '')}")
os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-12.6")
os.environ.setdefault("CC", "/usr/bin/gcc-11")
sys.path.insert(0, str(WORKTREE))

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.qwen3_fused_ops import (
    _cuda_ext,
    fused_qk_norm_rope,
)
from vllm.model_executor.layers.rotary_embedding import get_rope


def reference_qk_norm_rope(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    rope,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
):
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim
    q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
    q_by_head = q.view(*q.shape[:-1], num_q_heads, head_dim)
    q_by_head = q_norm.forward_native(q_by_head)
    q = q_by_head.view(q.shape)

    k_by_head = k.view(*k.shape[:-1], num_kv_heads, head_dim)
    k_by_head = k_norm.forward_native(k_by_head)
    k = k_by_head.view(k.shape)

    q, k = rope.forward_native(positions, q, k)
    return q, k, v


@pytest.mark.parametrize("mode", ["triton", "cuda"])
@pytest.mark.parametrize("num_tokens", [1, 7, 32, 261, 512, 1024])
@pytest.mark.parametrize("num_q_heads,num_kv_heads", [(32, 8), (40, 8)])
def test_fused_qk_norm_rope_accuracy(
    mode: str, num_tokens: int, num_q_heads: int, num_kv_heads: int
):
    assert _cuda_ext is not None, "_qwen3_fused_C.so failed to load!"
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    head_dim = 128
    eps = 1e-6

    total_dim = (num_q_heads + 2 * num_kv_heads) * head_dim
    qkv = torch.randn((num_tokens, total_dim), device=device, dtype=dtype)
    positions = torch.randint(0, 4096, (num_tokens,), device=device, dtype=torch.int64)

    with torch.device(device):
        torch.set_default_dtype(dtype)
        q_norm = RMSNorm(head_dim, eps=eps)
        k_norm = RMSNorm(head_dim, eps=eps)
        q_norm.weight.data.copy_(torch.randn(head_dim, device=device, dtype=dtype) * 0.2 + 1.0)
        k_norm.weight.data.copy_(torch.randn(head_dim, device=device, dtype=dtype) * 0.2 + 1.0)
        rope = get_rope(head_dim, rotary_dim=head_dim, max_position=4096, base=1000000)
        rope._match_cos_sin_cache_dtype(qkv)
        torch.set_default_dtype(torch.float32)

    q_ref, k_ref, v_ref = reference_qk_norm_rope(
        qkv, positions, q_norm, k_norm, rope, num_q_heads, num_kv_heads, head_dim
    )
    q_fused, k_fused, v_fused = fused_qk_norm_rope(
        qkv=qkv,
        positions=positions,
        q_weight=q_norm.weight,
        k_weight=k_norm.weight,
        cos_sin_cache=rope.cos_sin_cache,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        eps=eps,
        mode=mode,
    )

    torch.testing.assert_close(v_fused, v_ref, rtol=0, atol=0)
    # Native reference rounds intermediate RMSNorm & RoPE products to BF16 3 times;
    # fused FP32-register accumulation eliminates intermediate BF16 rounding (<= 2 BF16 ULPs = 0.03125).
    torch.testing.assert_close(q_fused, q_ref, rtol=2e-2, atol=3.2e-2)
    torch.testing.assert_close(k_fused, k_ref, rtol=2e-2, atol=3.2e-2)
    cos_q = torch.nn.functional.cosine_similarity(
        q_fused.float().flatten(), q_ref.float().flatten(), dim=0
    ).item()
    assert cos_q > 0.99998, f"Cosine similarity too low: {cos_q}"


@pytest.mark.parametrize("mode", ["triton", "cuda"])
@pytest.mark.parametrize("num_tokens", [1, 16, 256, 512])
@pytest.mark.parametrize("inter_size", [9728, 12288, 17408])
def test_fused_silu_mul_dynamic_fp8(mode: str, num_tokens: int, inter_size: int):
    assert _cuda_ext is not None, "_qwen3_fused_C.so failed to load!"
    torch.manual_seed(123)
    device = torch.device("cuda:0")
    gate_up = torch.randn((num_tokens, 2 * inter_size), device=device, dtype=torch.bfloat16)

    act = SiluAndMul()
    bf16_mid = act.forward_native(gate_up)
    q_ref, s_ref = ops.scaled_fp8_quant(bf16_mid, scale=None, use_per_token_if_dynamic=True)

    q_fused, s_fused = torch.ops.vllm.fused_silu_mul_dynamic_fp8(
        gate_up, mode == "triton"
    )
    deq_ref = q_ref.float() * s_ref
    deq_fused = q_fused.float() * s_fused
    cos_sim = torch.nn.functional.cosine_similarity(
        deq_ref.flatten(), deq_fused.flatten(), dim=0
    ).item()
    assert cos_sim > 0.9995, f"FP8 dequant cosine similarity too low: {cos_sim}"
    torch.testing.assert_close(s_fused, s_ref, rtol=2e-2, atol=1e-4)


def test_torch_compile_and_cudagraph_capture():
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    head_dim = 128
    num_q_heads, num_kv_heads = 32, 8
    total_dim = (num_q_heads + 2 * num_kv_heads) * head_dim

    q_w = torch.ones(head_dim, device=device, dtype=dtype)
    k_w = torch.ones(head_dim, device=device, dtype=dtype)
    cs_cache = torch.ones((4096, head_dim), device=device, dtype=dtype) * 0.5

    def fn(qkv, pos):
        q, k, v = fused_qk_norm_rope(
            qkv, pos, q_w, k_w, cs_cache, num_q_heads, num_kv_heads, head_dim, 1e-6, "cuda"
        )
        return q, k, v

    compiled_fn = torch.compile(fn, fullgraph=True, dynamic=True)
    x = torch.randn((16, total_dim), device=device, dtype=dtype)
    p = torch.arange(16, device=device, dtype=torch.int64)
    cq, ck, cv = compiled_fn(x, p)
    rq0, rk0, rv0 = fn(x, p)
    torch.testing.assert_close(cq, rq0, rtol=0, atol=0)
    torch.testing.assert_close(ck, rk0, rtol=0, atol=0)
    torch.testing.assert_close(cv, rv0, rtol=0, atol=0)

    # Verify CUDA Graph capture works cleanly
    g = torch.cuda.CUDAGraph()
    static_qkv = torch.randn((8, total_dim), device=device, dtype=dtype)
    static_pos = torch.arange(8, device=device, dtype=torch.int64)
    # Warmup
    _ = fused_qk_norm_rope(
        static_qkv, static_pos, q_w, k_w, cs_cache, num_q_heads, num_kv_heads, head_dim, 1e-6, "cuda"
    )
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        gq, gk, _ = fused_qk_norm_rope(
            static_qkv, static_pos, q_w, k_w, cs_cache, num_q_heads, num_kv_heads, head_dim, 1e-6, "cuda"
        )
    static_qkv.normal_()
    g.replay()
    rq, rk, _ = fused_qk_norm_rope(
        static_qkv, static_pos, q_w, k_w, cs_cache, num_q_heads, num_kv_heads, head_dim, 1e-6, "cuda"
    )
    torch.testing.assert_close(gq, rq, rtol=0, atol=0)
    torch.testing.assert_close(gk, rk, rtol=0, atol=0)
