#!/usr/bin/env python3
"""Microbenchmark & profiler kernel-count audit for Qwen3 fused Triton and CUDA C++ sm_89 kernels."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
WORKTREE = PROJECT / "vllm-cu126-quant-kernel"
DRIVER_LIB = PROJECT / "driver_lib"
os.environ.setdefault("LIBRARY_PATH", f"{DRIVER_LIB}:{os.environ.get('LIBRARY_PATH', '')}")
os.environ.setdefault("LD_LIBRARY_PATH", f"{DRIVER_LIB}:{os.environ.get('LD_LIBRARY_PATH', '')}")
sys.path.insert(0, str(WORKTREE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.qwen3_fused_ops import fused_qk_norm_rope
from vllm.model_executor.layers.rotary_embedding import get_rope


PEAK_BW_GBPS = 1008.0  # RTX 4090 D GDDR6X peak memory bandwidth


def bench_cuda_us(fn, warmup: int = 40, rep: int = 200) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    for i in range(rep):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times_us = [s.elapsed_time(e) * 1e3 for s, e in zip(starts, ends)]
    return round(statistics.median(times_us), 3)


def bench_cudagraph_us(fn, warmup: int = 15, rep: int = 200) -> float:
    """Measure pure GPU kernel execution time via CUDA Graph replay (eliminates CPU launch overhead)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    for _ in range(20):
        g.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(rep):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return round((start.elapsed_time(end) * 1e3) / rep, 3)


def count_cuda_kernels(fn) -> list[str]:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fn()
        torch.cuda.synchronize()
    kernels = [
        ev.name
        for ev in prof.events()
        if getattr(ev, "device_type", None) == torch.autograd.DeviceType.CUDA
        and ev.cuda_time_total > 0
    ]
    # Fallback check via key_averages if event device_type naming varies in PyTorch 2.8
    if not kernels:
        for ev in prof.key_averages():
            if ev.device_time_total > 0 and not ev.key.startswith("aten::") and not ev.key.startswith("vllm::"):
                kernels.extend([ev.key] * ev.count)
    return kernels


def run_qknorm_rope_benchmarks() -> list[dict]:
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    head_dim = 128
    eps = 1e-6
    results = []

    for model_tag, num_q, num_kv in [("Qwen3-4B (32Q/8KV)", 32, 8), ("Qwen3-14B (40Q/8KV)", 40, 8)]:
        total_dim = (num_q + 2 * num_kv) * head_dim
        q_size = num_q * head_dim
        kv_size = num_kv * head_dim

        with torch.device(device):
            torch.set_default_dtype(dtype)
            q_norm = RMSNorm(head_dim, eps=eps)
            k_norm = RMSNorm(head_dim, eps=eps)
            rope = get_rope(head_dim, rotary_dim=head_dim, max_position=8192, base=1000000)
            torch.set_default_dtype(torch.float32)

        def eager_unfused(qkv, pos):
            q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
            qb = q_norm.forward_native(q.view(-1, num_q, head_dim)).view(q.shape)
            kb = k_norm.forward_native(k.view(-1, num_kv, head_dim)).view(k.shape)
            qb, kb = rope.forward_native(pos, qb, kb)
            return qb, kb, v

        inductor_unfused = torch.compile(eager_unfused, fullgraph=True, dynamic=True)

        for n_tokens in [1, 8, 32, 64, 128, 256, 512, 1024, 2048]:
            qkv = torch.randn((n_tokens, total_dim), device=device, dtype=dtype)
            pos = torch.randint(0, 4096, (n_tokens,), device=device, dtype=torch.int64)
            rope._match_cos_sin_cache_dtype(qkv)

            # Warmup inductor
            _ = inductor_unfused(qkv, pos)
            torch.cuda.synchronize()

            t_eager = bench_cuda_us(lambda: eager_unfused(qkv, pos))
            t_inductor = bench_cuda_us(lambda: inductor_unfused(qkv, pos))
            t_triton = bench_cuda_us(
                lambda: fused_qk_norm_rope(
                    qkv, pos, q_norm.weight, k_norm.weight, rope.cos_sin_cache,
                    num_q, num_kv, head_dim, eps, mode="triton"
                )
            )
            t_cuda = bench_cuda_us(
                lambda: fused_qk_norm_rope(
                    qkv, pos, q_norm.weight, k_norm.weight, rope.cos_sin_cache,
                    num_q, num_kv, head_dim, eps, mode="cuda"
                )
            )
            g_inductor = bench_cudagraph_us(lambda: inductor_unfused(qkv, pos))
            g_triton = bench_cudagraph_us(
                lambda: fused_qk_norm_rope(
                    qkv, pos, q_norm.weight, k_norm.weight, rope.cos_sin_cache,
                    num_q, num_kv, head_dim, eps, mode="triton"
                )
            )
            g_cuda = bench_cudagraph_us(
                lambda: fused_qk_norm_rope(
                    qkv, pos, q_norm.weight, k_norm.weight, rope.cos_sin_cache,
                    num_q, num_kv, head_dim, eps, mode="cuda"
                )
            )

            # Minimal theoretical bytes: read Q&K once + write Q&K once (2 bytes/elem) + positions + weights/cos_sin
            min_bytes = n_tokens * ((num_q + num_kv) * head_dim * 2 * 2 + 8 + head_dim * 2)
            eff_bw_cuda_gbps = round((min_bytes / (g_cuda * 1e-6)) / 1e9, 2)
            eff_bw_inductor_gbps = round((min_bytes / (g_inductor * 1e-6)) / 1e9, 2)

            k_inductor = count_cuda_kernels(lambda: inductor_unfused(qkv, pos)) if n_tokens == 512 else []
            k_cuda = count_cuda_kernels(
                lambda: fused_qk_norm_rope(
                    qkv, pos, q_norm.weight, k_norm.weight, rope.cos_sin_cache,
                    num_q, num_kv, head_dim, eps, mode="cuda"
                )
            ) if n_tokens == 512 else []

            row = {
                "model": model_tag,
                "num_tokens": n_tokens,
                "eager_dispatch_us": t_eager,
                "inductor_dispatch_us": t_inductor,
                "fused_triton_dispatch_us": t_triton,
                "fused_cuda_dispatch_us": t_cuda,
                "inductor_gpu_graph_us": g_inductor,
                "fused_triton_gpu_graph_us": g_triton,
                "fused_cuda_gpu_graph_us": g_cuda,
                "dispatch_speedup_cuda_vs_inductor": round(t_inductor / t_cuda, 2),
                "gpu_kernel_speedup_cuda_vs_inductor": round(g_inductor / g_cuda, 2),
                "eff_bw_inductor_gbps": eff_bw_inductor_gbps,
                "eff_bw_cuda_gbps": eff_bw_cuda_gbps,
                "pct_peak_bw_cuda": round(100.0 * eff_bw_cuda_gbps / PEAK_BW_GBPS, 1),
            }
            if n_tokens == 512:
                row["kernels_inductor_512"] = k_inductor
                row["kernels_cuda_512"] = k_cuda
            results.append(row)
            print(
                f"[QK-Norm+RoPE | {model_tag} | N={n_tokens:4d}] "
                f"GPU-Graph: Inductor={g_inductor:6.2f}us | Triton={g_triton:6.2f}us | CUDA={g_cuda:6.2f}us "
                f"({row['gpu_kernel_speedup_cuda_vs_inductor']:.2f}x GPU, {row['dispatch_speedup_cuda_vs_inductor']:.2f}x Dispatch) "
                f"| EffBW={eff_bw_cuda_gbps:6.1f} GB/s ({row['pct_peak_bw_cuda']}%)"
            )
    return results


def run_swiglu_fp8_benchmarks() -> list[dict]:
    device = torch.device("cuda:0")
    act = SiluAndMul()
    results = []

    def unfused_v1_path(gate_up):
        mid = act.forward_native(gate_up)
        return ops.scaled_fp8_quant(mid, scale=None, use_per_token_if_dynamic=True)

    compiled_unfused = torch.compile(unfused_v1_path, dynamic=True)

    for model_tag, inter_size in [("Qwen3-4B (D=9728)", 9728), ("Qwen3-14B (D=17408)", 17408)]:
        for n_tokens in [1, 8, 32, 128, 256, 512, 1024]:
            gate_up = torch.randn((n_tokens, 2 * inter_size), device=device, dtype=torch.bfloat16)
            _ = compiled_unfused(gate_up)
            torch.cuda.synchronize()

            t_custom_unfused = bench_cuda_us(
                lambda: (lambda m: ops.scaled_fp8_quant(m, scale=None, use_per_token_if_dynamic=True))(
                    act.forward_cuda(gate_up)
                )
            )
            t_inductor_unfused = bench_cuda_us(lambda: compiled_unfused(gate_up))
            t_triton = bench_cuda_us(
                lambda: torch.ops.vllm.fused_silu_mul_dynamic_fp8(gate_up, True)
            )
            t_cuda = bench_cuda_us(
                lambda: torch.ops.vllm.fused_silu_mul_dynamic_fp8(gate_up, False)
            )

            g_custom_unfused = bench_cudagraph_us(
                lambda: (lambda m: ops.scaled_fp8_quant(m, scale=None, use_per_token_if_dynamic=True))(
                    act.forward_cuda(gate_up)
                )
            )
            g_inductor_unfused = bench_cudagraph_us(lambda: compiled_unfused(gate_up))
            g_triton = bench_cudagraph_us(
                lambda: torch.ops.vllm.fused_silu_mul_dynamic_fp8(gate_up, True)
            )
            g_cuda = bench_cudagraph_us(
                lambda: torch.ops.vllm.fused_silu_mul_dynamic_fp8(gate_up, False)
            )

            # Minimal theoretical bytes: read gate_up (2 * D * 2B) + write fp8_out (D * 1B) + scale (4B) = 5*D + 4
            min_bytes = n_tokens * (5 * inter_size + 4)
            eff_bw_cuda_gbps = round((min_bytes / (g_cuda * 1e-6)) / 1e9, 2)
            eff_bw_unfused_gbps = round((min_bytes / (g_inductor_unfused * 1e-6)) / 1e9, 2)

            row = {
                "model": model_tag,
                "inter_size": inter_size,
                "num_tokens": n_tokens,
                "cuda_unfused_2kernel_gpu_us": g_custom_unfused,
                "inductor_unfused_gpu_us": g_inductor_unfused,
                "fused_triton_gpu_us": g_triton,
                "fused_cuda_gpu_us": g_cuda,
                "inductor_dispatch_us": t_inductor_unfused,
                "fused_cuda_dispatch_us": t_cuda,
                "gpu_kernel_speedup_cuda_vs_inductor": round(g_inductor_unfused / g_cuda, 2),
                "gpu_kernel_speedup_cuda_vs_2kernel": round(g_custom_unfused / g_cuda, 2),
                "eff_bw_unfused_gbps": eff_bw_unfused_gbps,
                "eff_bw_cuda_gbps": eff_bw_cuda_gbps,
                "pct_peak_bw_cuda": round(100.0 * eff_bw_cuda_gbps / PEAK_BW_GBPS, 1),
            }
            results.append(row)
            print(
                f"[SwiGLU+FP8 | {model_tag} | N={n_tokens:4d}] "
                f"GPU-Graph: V1-Unfused={g_inductor_unfused:6.2f}us | Triton={g_triton:6.2f}us | CUDA={g_cuda:6.2f}us "
                f"({row['gpu_kernel_speedup_cuda_vs_inductor']:.2f}x) | EffBW={eff_bw_cuda_gbps:6.1f} GB/s ({row['pct_peak_bw_cuda']}%)"
            )
    return results


def plot_results(qknorm_res: list[dict], swiglu_res: list[dict], out_png: Path) -> None:
    q4b = [r for r in qknorm_res if r["model"].startswith("Qwen3-4B")]
    s14b = [r for r in swiglu_res if r["model"].startswith("Qwen3-14B")]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=160)

    xs1 = [str(r["num_tokens"]) for r in q4b]
    axes[0].plot(xs1, [r["inductor_gpu_graph_us"] for r in q4b], "o--", label="vLLM V1 Inductor (4-5 Kernels)", color="#d62728")
    axes[0].plot(xs1, [r["fused_triton_gpu_graph_us"] for r in q4b], "s-", label="Fused Triton (1 Kernel)", color="#ff7f0e")
    axes[0].plot(xs1, [r["fused_cuda_gpu_graph_us"] for r in q4b], "^-", label="Fused CUDA C++ sm_89 (1 Kernel)", color="#1f77b4", linewidth=2.2)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Batch Token Count (num_tokens)")
    axes[0].set_ylabel("Pure GPU Execution Time via CUDAGraph (µs, log)")
    axes[0].set_title("Fused QK-Norm + RoPE GPU Kernel Latency (Qwen3-4B)")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8.5)

    xs2 = [str(r["num_tokens"]) for r in s14b]
    axes[1].plot(xs2, [r["eff_bw_unfused_gbps"] for r in s14b], "o--", label="vLLM V1 Unfused (SiluMul + QuantFP8)", color="#d62728")
    axes[1].plot(xs2, [r["eff_bw_cuda_gbps"] for r in s14b], "^-", label="Fused CUDA C++ Single-Pass", color="#2ca02c", linewidth=2.2)
    axes[1].axhline(PEAK_BW_GBPS, linestyle=":", color="black", alpha=0.6, label="4090 D Peak GDDR6X (1008 GB/s)")
    axes[1].set_xlabel("Batch Token Count (num_tokens)")
    axes[1].set_ylabel("Effective Algorithmic Bandwidth (GB/s)")
    axes[1].set_title("Fused SwiGLU + Dynamic FP8 Effective Bandwidth (Qwen3-14B)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.suptitle("Custom Ada sm_89 Operator Fusion Microbenchmarks (Median of 200 CUDA-Event Runs)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=PROJECT / "experiments/week08/results/fused_kernel_microbench.json",
    )
    parser.add_argument(
        "--output-figure",
        type=Path,
        default=PROJECT / "experiments/week08/figures/fused_kernel_speedup.png",
    )
    args = parser.parse_args()

    qknorm_res = run_qknorm_rope_benchmarks()
    swiglu_res = run_swiglu_fp8_benchmarks()
    plot_results(qknorm_res, swiglu_res, args.output_figure)

    payload = {
        "gpu": torch.cuda.get_device_name(0),
        "peak_gddr6x_bw_gbps": PEAK_BW_GBPS,
        "qknorm_rope_microbench": qknorm_res,
        "swiglu_dynamic_fp8_microbench": swiglu_res,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved microbenchmark JSON to {args.output_json}")


if __name__ == "__main__":
    main()
