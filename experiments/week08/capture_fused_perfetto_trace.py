#!/usr/bin/env python3
"""Capture & verify a Perfetto Torch Profiler trace of vLLM V1 running our CUDA C++ fused kernels."""

from __future__ import annotations

import gzip
import json
import os
import subprocess
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT / "vllm-cu126-quant-kernel"
RUNNER = PROJECT / "experiments/week02/run_single_gpu_baseline.py"
LOGGED = PROJECT / "experiments/run_logged.py"


def inspect_perfetto_trace(trace_gz: Path) -> dict:
    with gzip.open(trace_gz, "rt", encoding="utf-8") as f:
        data = json.load(f)
    events = data.get("traceEvents", [])
    k_counts: Counter = Counter()
    k_dur_us: Counter = Counter()
    for ev in events:
        if ev.get("cat") == "kernel" and ev.get("ph") == "X":
            name = ev.get("name", "")
            k_counts[name] += 1
            k_dur_us[name] += float(ev.get("dur", 0.0))

    fused_qknorm_calls = sum(
        c for name, c in k_counts.items() if "fused_qk_norm_rope" in name
    )
    fused_swiglu_calls = sum(
        c for name, c in k_counts.items() if "fused_silu_mul_dynamic_fp8" in name
    )
    cutlass_fp8_calls = sum(
        c for name, c in k_counts.items() if "cutlass" in name.lower() or "sm89" in name.lower() or "gemm" in name.lower()
    )
    old_frag_qknorm = sum(
        c
        for name, c in k_counts.items()
        if any(t in name for t in ("mean_pow_3", "mean_pow_4", "add_mul_sub_5", "add_mul_sub_6"))
    )
    top15 = [
        {"kernel": k[:95], "calls": k_counts[k], "total_ms": round(d / 1e3, 3)}
        for k, d in k_dur_us.most_common(15)
    ]
    return {
        "trace_file": str(trace_gz),
        "total_kernel_events": sum(k_counts.values()),
        "fused_qk_norm_rope_cuda_calls": fused_qknorm_calls,
        "fused_silu_mul_dynamic_fp8_cuda_calls": fused_swiglu_calls,
        "gemm_calls": cutlass_fp8_calls,
        "legacy_fragmented_qknorm_rope_calls": old_frag_qknorm,
        "top15_kernels_by_time": top15,
    }


def main() -> None:
    out_dir = PROJECT / "experiments/week08/results/perfetto_fused_fp8_verify"
    driver_lib = PROJECT / "driver_lib"
    model_dir = PROJECT / "models/Qwen3-4B-W8A8-FP8-Mixed"
    workload_dir = PROJECT / "experiments/week08/workloads/qwen3_4b_fp8_mixed_sharegpt"

    if not (out_dir / "summary.json").is_file():
        env = os.environ.copy()
        env["VLLM_EXPERIMENT_FUSED_QKNORM_ROPE"] = "cuda"
        env["VLLM_EXPERIMENT_FUSED_SWIGLU_FP8"] = "cuda"
        env["LIBRARY_PATH"] = f"{driver_lib}:{env.get('LIBRARY_PATH', '')}"
        env["LD_LIBRARY_PATH"] = f"{driver_lib}:{env.get('LD_LIBRARY_PATH', '')}"

        cmd = [
            "/usr/bin/python3",
            str(LOGGED),
            "--name",
            "week8-perfetto-trace-fused-fp8",
            "--question",
            "Does the live V1 Trace show fused QK-Norm+RoPE and SwiGLU+FP8 kernels plus sm_89 FP8 CUTLASS GEMM?",
            "--why",
            "Diagnostic Perfetto trace verification (not used for latency claims)",
            "--config",
            "gpu=1",
            "--config",
            "model=Qwen3-4B-W8A8-FP8-Mixed",
            "--config",
            "fused_qknorm_rope=cuda",
            "--config",
            "fused_swiglu_fp8=cuda",
            "--source-dir",
            str(SOURCE),
            "--",
            "/usr/bin/python3",
            str(RUNNER),
            "--gpu",
            "1",
            "--model",
            str(model_dir),
            "--source-dir",
            str(SOURCE),
            "--workload-dir",
            str(workload_dir),
            "--output-dir",
            str(out_dir),
            "--budgets",
            "512",
            "--rates",
            "10",
            "--arrival-seed",
            "42",
            "--repeats",
            "1",
            "--port",
            "19249",
            "--max-model-len",
            "4096",
            "--max-seqs",
            "32",
            "--gpu-memory-utilization",
            "0.75",
            "--ttft-slo-ms",
            "2000",
            "--tpot-slo-ms",
            "100",
            "--itl-slo-ms",
            "100",
            "--profile-mixed",
        ]
        subprocess.run(cmd, cwd=PROJECT, env=env, check=True)

    trace_dir = out_dir / "budget_512/torch_profiles"
    traces = sorted(trace_dir.glob("*.pt.trace.json.gz"), key=lambda p: p.stat().st_size, reverse=True)
    assert traces, f"No Perfetto trace found in {trace_dir}"
    # Pick the largest worker trace (GPU execution worker)
    report = inspect_perfetto_trace(traces[0])
    out_json = PROJECT / "experiments/week08/results/perfetto_fused_fp8_verification.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
