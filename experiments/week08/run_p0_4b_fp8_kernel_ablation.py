#!/usr/bin/env python3
"""P0 Ablation: Decompose Qwen3-4B W8A8-FP8 Tensor Core gain vs custom CUDA fused kernels
(Fused QK-Norm+RoPE and Fused SwiGLU+Dynamic-FP8) under identical single-GPU serving conditions,
plus paired Perfetto worker trace kernel time & launch attribution.
"""

from __future__ import annotations

import gzip
import json
import os
import statistics
import subprocess
from collections import Counter, defaultdict
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT / "vllm-cu126-quant-kernel"
RUNNER = PROJECT / "experiments/week02/run_single_gpu_baseline.py"
AUDITOR = PROJECT / "experiments/audit_benchmark_matrix.py"
LOGGED = PROJECT / "experiments/run_logged.py"

# 8-arm formal matrix:
# A (BF16 anchor) + B1/C/D1/D2/B2 (seed 42 interleaved ABBA on B vs D + C midpoint) + seed 43 B1/D1 holdout
ARMS = (
    ("s42_A_bf16_unfused", 42, False, "0", "0", 19271),
    ("s42_B1_fp8_unfused", 42, True, "0", "0", 19272),
    ("s42_C_fp8_qk_only", 42, True, "cuda", "0", 19273),
    ("s42_D1_fp8_both_fused", 42, True, "cuda", "cuda", 19274),
    ("s42_D2_fp8_both_fused", 42, True, "cuda", "cuda", 19275),
    ("s42_B2_fp8_unfused", 42, True, "0", "0", 19276),
    ("s43_B1_fp8_unfused", 43, True, "0", "0", 19277),
    ("s43_D1_fp8_both_fused", 43, True, "cuda", "cuda", 19278),
)


def summarize_arm(output_dir: Path) -> dict[str, dict]:
    rows = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    by_wl = {}
    for row in rows:
        raw = json.loads(Path(row["result"]).read_text(encoding="utf-8"))
        ttfts, itls, errs = raw["ttfts"], raw["itls"], raw["errors"]
        slo_ok = sum(
            not e and t * 1000.0 <= 2000.0 and g and max(g) * 1000.0 <= 100.0
            for t, g, e in zip(ttfts, itls, errs)
        )
        by_wl[row["workload"]] = {
            "slo_pass_count": slo_ok,
            "completed": raw["completed"],
            "duration_s": round(raw["duration"], 4),
            "p50_itl_ms": round(raw.get("median_itl_ms", 0.0), 3),
            "p95_itl_ms": round(raw.get("p95_itl_ms", 0.0), 3),
            "p99_itl_ms": round(row["p99_itl_ms"], 3),
            "p50_ttft_ms": round(raw.get("median_ttft_ms", 0.0), 3),
            "p95_ttft_ms": round(raw.get("p95_ttft_ms", 0.0), 3),
            "p99_ttft_ms": round(row["p99_ttft_ms"], 3),
            "p99_tpot_ms": round(row["p99_tpot_ms"], 3),
            "total_tok_s": round(raw.get("total_token_throughput", 0.0), 3),
            "stream_slo_goodput_req_s": round(row["stream_slo_goodput_req_s"], 3),
        }
    return by_wl


def categorize_fp8_trace_kernel(name: str) -> str:
    low = name.lower()
    if "fused_qk_norm_rope" in low:
        return "Custom CUDA: Fused QK-Norm+RoPE"
    if "fused_silu_mul_dynamic_fp8" in low:
        return "Custom CUDA: Fused SwiGLU+Dynamic FP8"
    if any(t in name for t in ("mean_pow_3", "mean_pow_4", "add_mul_sub_5", "add_mul_sub_6")):
        return "Unfused Inductor: QK-Norm+RoPE (4 kernels)"
    if "mul_silu" in low or "silu_and_mul" in low:
        return "Unfused SwiGLU Activation"
    if "dynamic_per_token_scaled_fp8_quant" in low or "scaled_fp8_quant" in low:
        return "Standalone Dynamic FP8 Activation Quant"
    if "cutlass" in low or "gemm" in low or name == "Kernel2":
        return "Linear GEMM (FP8 CUTLASS / BF16 Fallback)"
    if "flash_fwd" in low or name == "kernel":
        return "FlashAttention-2"
    if "reshape_and_cache" in low:
        return "KV Cache Write"
    if "add_mean_mul_pow_rsqrt" in low or "rms_norm" in low:
        return "LayerNorm + Residual"
    return "Other (View/Copy/Sampling)"


def summarize_perfetto_worker_trace(trace_gz: Path) -> dict:
    with gzip.open(trace_gz, "rt", encoding="utf-8") as f:
        data = json.load(f)
    cat_us: dict[str, float] = defaultdict(float)
    cat_calls: Counter = Counter()
    raw_us: Counter = Counter()
    raw_calls: Counter = Counter()
    for ev in data.get("traceEvents", []):
        if ev.get("cat") == "kernel" and ev.get("ph") == "X":
            name = ev.get("name", "")
            dur = float(ev.get("dur", 0.0))
            cat = categorize_fp8_trace_kernel(name)
            cat_us[cat] += dur
            cat_calls[cat] += 1
            raw_us[name] += dur
            raw_calls[name] += 1
    total_us = sum(cat_us.values())
    total_calls = sum(cat_calls.values())
    categories = {}
    for cat, us in sorted(cat_us.items(), key=lambda kv: kv[1], reverse=True):
        categories[cat] = {
            "total_ms": round(us / 1e3, 3),
            "time_share_pct": round(100.0 * us / total_us, 2) if total_us else 0.0,
            "calls": cat_calls[cat],
            "call_share_pct": round(100.0 * cat_calls[cat] / total_calls, 2) if total_calls else 0.0,
        }
    return {
        "trace_file": str(trace_gz),
        "total_kernel_ms": round(total_us / 1e3, 3),
        "total_kernel_calls": total_calls,
        "categories": categories,
        "top12_raw_kernels": [
            {"kernel": k[:100], "calls": raw_calls[k], "total_ms": round(d / 1e3, 3)}
            for k, d in raw_us.most_common(12)
        ],
    }


def main() -> None:
    results_root = PROJECT / "experiments/week08/results"
    driver_lib = PROJECT / "driver_lib"

    for label, seed, is_fp8, qk_mode, swiglu_mode, port in ARMS:
        name = f"week8_p0_4b_ablation_{label}"
        output = results_root / name
        audit_file = output / "audit.json"
        if (output / "summary.json").is_file() and audit_file.is_file():
            print(f"Skipping completed & audited {name}", flush=True)
            continue

        model_dir = (
            PROJECT / "models/Qwen3-4B-W8A8-FP8-Mixed"
            if is_fp8
            else PROJECT / "models/Qwen3-4B"
        )
        workload_dir = (
            PROJECT / "experiments/week08/workloads/qwen3_4b_fp8_mixed_sharegpt"
            if is_fp8
            else PROJECT / "experiments/qq/workloads/sharegpt_1000"
        )

        env = os.environ.copy()
        env["VLLM_EXPERIMENT_FUSED_QKNORM_ROPE"] = qk_mode
        env["VLLM_EXPERIMENT_FUSED_SWIGLU_FP8"] = swiglu_mode
        env["LIBRARY_PATH"] = f"{driver_lib}:{env.get('LIBRARY_PATH', '')}"
        env["LD_LIBRARY_PATH"] = f"{driver_lib}:{env.get('LD_LIBRARY_PATH', '')}"

        cmd = [
            "/usr/bin/python3",
            str(LOGGED),
            "--name",
            name,
            "--question",
            "How much of Qwen3-4B's +22-23% full-stack serving speedup comes from Ada sm_89 W8A8-FP8 GEMM vs custom CUDA fused kernels?",
            "--why",
            "P0 same-session A/B/C/D ablation + interleaved B-D-D-B ABBA + seed43 B-D holdout on GPU 1",
            "--config",
            "gpu=1",
            "--config",
            f"model={model_dir.name}",
            "--config",
            "arrival_rate_req_s=15",
            "--config",
            f"seed={seed}",
            "--config",
            "budget=512",
            "--config",
            f"fused_qknorm_rope={qk_mode}",
            "--config",
            f"fused_swiglu_fp8={swiglu_mode}",
            "--config",
            f"arm={label}",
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
            str(output),
            "--budgets",
            "512",
            "--rates",
            "15",
            "--arrival-seed",
            str(seed),
            "--repeats",
            "1",
            "--port",
            str(port),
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
            "--async-scheduling",
            "--short-prefill-priority-threshold",
            "512",
            "--short-prefill-max-bypass-ms",
            "1000",
        ]
        print(f"Running {name} (fp8={is_fp8}, qk={qk_mode}, swiglu={swiglu_mode})...", flush=True)
        subprocess.run(cmd, cwd=PROJECT, env=env, check=True)
        subprocess.run(
            [
                "/usr/bin/python3",
                str(AUDITOR),
                "--results",
                str(output),
                "--output",
                str(audit_file),
                "--source-dir",
                str(SOURCE),
            ],
            cwd=PROJECT,
            check=True,
        )

    # Capture paired Perfetto trace for Group B (FP8 Unfused) at budget=512, rate=10, seed=42
    # to pair directly against existing perfetto_fused_fp8_verify (Group D, budget=512, rate=10, seed=42)
    perf_b_dir = results_root / "perfetto_unfused_fp8_verify"
    if not (perf_b_dir / "summary.json").is_file():
        env_b = os.environ.copy()
        env_b["VLLM_EXPERIMENT_FUSED_QKNORM_ROPE"] = "0"
        env_b["VLLM_EXPERIMENT_FUSED_SWIGLU_FP8"] = "0"
        env_b["LIBRARY_PATH"] = f"{driver_lib}:{env_b.get('LIBRARY_PATH', '')}"
        env_b["LD_LIBRARY_PATH"] = f"{driver_lib}:{env_b.get('LD_LIBRARY_PATH', '')}"
        cmd_perf_b = [
            "/usr/bin/python3",
            str(LOGGED),
            "--name",
            "week8-perfetto-trace-unfused-fp8",
            "--question",
            "What are the GPU kernel time and launch shares of FP8 GEMM vs unfused SwiGLU + QuantFP8 + QK-Norm/RoPE in Group B?",
            "--why",
            "Diagnostic Perfetto trace for Group B (FP8 Unfused) paired with Group D trace (not used for latency claims)",
            "--config",
            "gpu=1",
            "--config",
            "model=Qwen3-4B-W8A8-FP8-Mixed",
            "--config",
            "fused_qknorm_rope=0",
            "--config",
            "fused_swiglu_fp8=0",
            "--source-dir",
            str(SOURCE),
            "--",
            "/usr/bin/python3",
            str(RUNNER),
            "--gpu",
            "1",
            "--model",
            str(PROJECT / "models/Qwen3-4B-W8A8-FP8-Mixed"),
            "--source-dir",
            str(SOURCE),
            "--workload-dir",
            str(PROJECT / "experiments/week08/workloads/qwen3_4b_fp8_mixed_sharegpt"),
            "--output-dir",
            str(perf_b_dir),
            "--budgets",
            "512",
            "--rates",
            "10",
            "--arrival-seed",
            "42",
            "--repeats",
            "1",
            "--port",
            "19279",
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
        subprocess.run(cmd_perf_b, cwd=PROJECT, env=env_b, check=True)

    # Summarize all 8 arms
    arms_out = {}
    for label, seed, is_fp8, qk_mode, swiglu_mode, _ in ARMS:
        odir = results_root / f"week8_p0_4b_ablation_{label}"
        arms_out[label] = {
            "seed": seed,
            "is_fp8": is_fp8,
            "qk_mode": qk_mode,
            "swiglu_mode": swiglu_mode,
            "audit": json.loads((odir / "audit.json").read_text(encoding="utf-8"))["status"],
            "workloads": summarize_arm(odir),
        }

    def med_metric(keys: list[str], wl: str, m: str) -> float:
        return round(statistics.median(arms_out[k]["workloads"][wl][m] for k in keys), 3)

    ladder_s42 = {}
    for wl in ("mixed", "short"):
        a_gp = arms_out["s42_A_bf16_unfused"]["workloads"][wl]["stream_slo_goodput_req_s"]
        b_gp = med_metric(["s42_B1_fp8_unfused", "s42_B2_fp8_unfused"], wl, "stream_slo_goodput_req_s")
        c_gp = arms_out["s42_C_fp8_qk_only"]["workloads"][wl]["stream_slo_goodput_req_s"]
        d_gp = med_metric(["s42_D1_fp8_both_fused", "s42_D2_fp8_both_fused"], wl, "stream_slo_goodput_req_s")

        a_itl = arms_out["s42_A_bf16_unfused"]["workloads"][wl]["p99_itl_ms"]
        b_itl = med_metric(["s42_B1_fp8_unfused", "s42_B2_fp8_unfused"], wl, "p99_itl_ms")
        c_itl = arms_out["s42_C_fp8_qk_only"]["workloads"][wl]["p99_itl_ms"]
        d_itl = med_metric(["s42_D1_fp8_both_fused", "s42_D2_fp8_both_fused"], wl, "p99_itl_ms")

        a_ttft = arms_out["s42_A_bf16_unfused"]["workloads"][wl]["p99_ttft_ms"]
        b_ttft = med_metric(["s42_B1_fp8_unfused", "s42_B2_fp8_unfused"], wl, "p99_ttft_ms")
        c_ttft = arms_out["s42_C_fp8_qk_only"]["workloads"][wl]["p99_ttft_ms"]
        d_ttft = med_metric(["s42_D1_fp8_both_fused", "s42_D2_fp8_both_fused"], wl, "p99_ttft_ms")

        s43_b_gp = arms_out["s43_B1_fp8_unfused"]["workloads"][wl]["stream_slo_goodput_req_s"]
        s43_d_gp = arms_out["s43_D1_fp8_both_fused"]["workloads"][wl]["stream_slo_goodput_req_s"]
        s43_b_itl = arms_out["s43_B1_fp8_unfused"]["workloads"][wl]["p99_itl_ms"]
        s43_d_itl = arms_out["s43_D1_fp8_both_fused"]["workloads"][wl]["p99_itl_ms"]

        ladder_s42[wl] = {
            "A_bf16_unfused": {"goodput_req_s": a_gp, "p99_itl_ms": a_itl, "p99_ttft_ms": a_ttft},
            "B_fp8_unfused_abba_median": {
                "goodput_req_s": b_gp,
                "p99_itl_ms": b_itl,
                "p99_ttft_ms": b_ttft,
                "goodput_gain_vs_A_pct": round(100.0 * (b_gp - a_gp) / a_gp, 2),
                "p99_itl_delta_vs_A_pct": round(100.0 * (b_itl - a_itl) / a_itl, 2),
            },
            "C_fp8_qk_only": {
                "goodput_req_s": c_gp,
                "p99_itl_ms": c_itl,
                "p99_ttft_ms": c_ttft,
                "goodput_gain_vs_B_pct": round(100.0 * (c_gp - b_gp) / b_gp, 2),
            },
            "D_fp8_both_fused_abba_median": {
                "goodput_req_s": d_gp,
                "p99_itl_ms": d_itl,
                "p99_ttft_ms": d_ttft,
                "goodput_gain_vs_A_pct": round(100.0 * (d_gp - a_gp) / a_gp, 2),
                "goodput_gain_vs_B_pct": round(100.0 * (d_gp - b_gp) / b_gp, 2),
                "p99_itl_delta_vs_B_pct": round(100.0 * (d_itl - b_itl) / b_itl, 2),
            },
            "holdout_seed43_B_vs_D": {
                "B_goodput_req_s": s43_b_gp,
                "D_goodput_req_s": s43_d_gp,
                "goodput_gain_D_vs_B_pct": round(100.0 * (s43_d_gp - s43_b_gp) / s43_b_gp, 2),
                "B_p99_itl_ms": s43_b_itl,
                "D_p99_itl_ms": s43_d_itl,
                "p99_itl_delta_D_vs_B_pct": round(100.0 * (s43_d_itl - s43_b_itl) / s43_b_itl, 2),
            },
        }

    traces_b = sorted(
        (perf_b_dir / "budget_512/torch_profiles").glob("*.pt.trace.json.gz"),
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    perf_d_dir = results_root / "perfetto_fused_fp8_verify"
    traces_d = sorted(
        (perf_d_dir / "budget_512/torch_profiles").glob("*.pt.trace.json.gz"),
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    perfetto_pair = {
        "group_B_fp8_unfused": summarize_perfetto_worker_trace(traces_b[0]) if traces_b else None,
        "group_D_fp8_both_fused": summarize_perfetto_worker_trace(traces_d[0]) if traces_d else None,
    }

    summary_path = results_root / "p0_4b_fp8_vs_fused_kernel_ablation.json"
    summary_path.write_text(
        json.dumps(
            {
                "arms": arms_out,
                "ablation_ladder": ladder_s42,
                "perfetto_paired_attribution": perfetto_pair,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(ladder_s42, indent=2))


if __name__ == "__main__":
    main()
