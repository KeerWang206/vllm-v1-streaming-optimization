"""Unit tests & CUDAGraph microbenchmarks for deep-fused sm_89 Qwen3 CUDA kernels:
1. fused_rmsnorm_dynamic_fp8 & fused_add_rmsnorm_dynamic_fp8 (single-reduction algebraic kernel)
2. fused_qk_norm_rope_cache_write_cuda (7-in-1 QKV Split + Q/K Norm + RoPE + Paged KV Write)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

PROJECT = Path(__file__).resolve().parents[2]
WORKTREE = PROJECT / "vllm-cu126-quant-kernel"
sys.path.insert(0, str(WORKTREE))

from vllm import _custom_ops as ops
from vllm import _qwen3_fused_C as cuda_ext
import vllm.model_executor.layers.qwen3_fused_ops  # noqa: F401


def ref_add_rmsnorm_dynamic_fp8(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float = 1e-6,
):
    if residual is not None:
        r_bf16 = (x + residual).to(torch.bfloat16)
    else:
        r_bf16 = x
    rf = r_bf16.float()
    inv_rms = torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = (rf * inv_rms) * weight.float()
    amax = y.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = (amax / 448.0).to(torch.float32)
    q = torch.clamp(y / scale, -448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale, r_bf16


@pytest.mark.parametrize("hidden_size", [1024, 2560, 4096, 5120])
@pytest.mark.parametrize("num_tokens", [1, 17, 128, 1024])
@pytest.mark.parametrize("has_residual", [False, True])
def test_fused_add_rmsnorm_dynamic_fp8_numerical(hidden_size: int, num_tokens: int, has_residual: bool):
    torch.manual_seed(42)
    x = torch.randn((num_tokens, hidden_size), device="cuda", dtype=torch.bfloat16) * 2.5
    res = torch.randn((num_tokens, hidden_size), device="cuda", dtype=torch.bfloat16) * 1.5 if has_residual else None
    w = torch.randn((hidden_size,), device="cuda", dtype=torch.bfloat16) * 0.8 + 1.0
    eps = 1e-6

    q_ref, s_ref, r_ref = ref_add_rmsnorm_dynamic_fp8(x, res, w, eps)

    if has_residual:
        q_got, s_got, r_got = torch.ops.vllm.fused_add_rmsnorm_dynamic_fp8(x, res, w, eps)
        assert torch.equal(r_got, r_ref)
    else:
        q_got, s_got = torch.ops.vllm.fused_rmsnorm_dynamic_fp8(x, w, eps)

    torch.testing.assert_close(s_got, s_ref, rtol=1e-4, atol=1e-6)
    dq_ref = q_ref.float() * s_ref
    dq_got = q_got.float() * s_got
    rel_err = torch.norm(dq_got - dq_ref) / torch.norm(dq_ref).clamp(min=1e-6)
    # FP8 E4M3 has 3 mantissa bits (step ~6.25%); 1 boundary ULP flip across 17k elements is ~1.6e-3
    assert rel_err.item() < 3e-3


def test_fused_add_rmsnorm_dynamic_fp8_compile_and_cudagraph():
    torch.manual_seed(7)
    n, d = 64, 5120
    x = torch.randn((n, d), device="cuda", dtype=torch.bfloat16)
    res = torch.randn((n, d), device="cuda", dtype=torch.bfloat16)
    w = torch.ones((d,), device="cuda", dtype=torch.bfloat16)

    @torch.compile
    def fn(a, b, weight):
        return torch.ops.vllm.fused_add_rmsnorm_dynamic_fp8(a, b, weight, 1e-6)

    q1, s1, r1 = fn(x, res, w)
    q_ref, s_ref, r_ref = ref_add_rmsnorm_dynamic_fp8(x, res, w, 1e-6)
    assert torch.equal(r1, r_ref)
    torch.testing.assert_close(s1, s_ref, rtol=1e-4, atol=1e-6)

    # CUDAGraph capture & replay
    g = torch.cuda.CUDAGraph()
    x_buf = x.clone()
    res_buf = res.clone()
    q_out, s_out, r_out = torch.ops.vllm.fused_add_rmsnorm_dynamic_fp8(x_buf, res_buf, w, 1e-6)
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        q_g, s_g, r_g = torch.ops.vllm.fused_add_rmsnorm_dynamic_fp8(x_buf, res_buf, w, 1e-6)
    x_new = torch.randn_like(x_buf)
    res_new = torch.randn_like(res_buf)
    x_buf.copy_(x_new)
    res_buf.copy_(res_new)
    g.replay()
    torch.cuda.synchronize()
    q_exp, s_exp, r_exp = ref_add_rmsnorm_dynamic_fp8(x_new, res_new, w, 1e-6)
    assert torch.equal(r_g, r_exp)
    torch.testing.assert_close(s_g, s_exp, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("num_q_heads,num_kv_heads", [(32, 8), (40, 8)])
@pytest.mark.parametrize("num_padded,num_actual", [(16, 16), (64, 43), (256, 256)])
def test_fused_qk_norm_rope_cache_write_equivalence(
    num_q_heads: int, num_kv_heads: int, num_padded: int, num_actual: int
):
    torch.manual_seed(123)
    head_dim = 128
    block_size = 16
    num_blocks = 32
    eps = 1e-6

    total_dim = (num_q_heads + 2 * num_kv_heads) * head_dim
    qkv = torch.randn((num_padded, total_dim), device="cuda", dtype=torch.bfloat16)
    positions = torch.randint(0, 2048, (num_padded,), device="cuda", dtype=torch.int64)
    qw = torch.randn((head_dim,), device="cuda", dtype=torch.bfloat16) + 1.0
    kw = torch.randn((head_dim,), device="cuda", dtype=torch.bfloat16) + 1.0
    cos_sin = torch.randn((4096, head_dim), device="cuda", dtype=torch.bfloat16)

    perm = torch.randperm(num_blocks * block_size, device="cuda")[:num_actual].to(torch.int64)
    # Mark one slot as -1 padding to test negative slot guard
    if num_actual > 4:
        perm[3] = -1

    # Reference path: Phase 1 fused_qk_norm_rope + reshape_and_cache_flash
    q_ref, k_ref, v_ref = vllm.model_executor.layers.qwen3_fused_ops.fused_qk_norm_rope(
        qkv, positions, qw, kw, cos_sin, num_q_heads, num_kv_heads, head_dim, eps, mode="cuda"
    )
    q_ref_3d = q_ref.view(num_padded, num_q_heads, head_dim)
    k_ref_3d = k_ref.view(num_padded, num_kv_heads, head_dim)
    v_ref_3d = v_ref.contiguous().view(num_padded, num_kv_heads, head_dim)

    kv_ref = torch.zeros((2, num_blocks, block_size, num_kv_heads, head_dim), device="cuda", dtype=torch.bfloat16)
    dummy_scale = torch.ones((1,), device="cuda", dtype=torch.float32)
    ops.reshape_and_cache_flash(
        k_ref_3d, v_ref_3d, kv_ref[0], kv_ref[1], perm, "auto", dummy_scale, dummy_scale
    )

    # New 7-in-1 fused path
    kv_got = torch.zeros_like(kv_ref)
    q_got_3d = torch.zeros_like(q_ref_3d)
    cuda_ext.fused_qk_norm_rope_cache_write_cuda(
        qkv, positions, qw, kw, cos_sin, perm,
        q_got_3d, kv_got[0], kv_got[1],
        num_q_heads, num_kv_heads, head_dim, eps
    )

    assert torch.equal(q_got_3d[:num_actual], q_ref_3d[:num_actual])
    assert torch.equal(kv_got[0], kv_ref[0])
    assert torch.equal(kv_got[1], kv_ref[1])
