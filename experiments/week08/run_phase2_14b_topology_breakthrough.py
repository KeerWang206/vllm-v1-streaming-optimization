#!/usr/bin/env python3
"""Phase 2 Topology Breakthrough: Qwen3-14B W8A8-FP8 + Fused CUDA Kernels
Breaks the 24 GB single-GPU memory wall so Qwen3-14B shifts from PCIe TP2 (0.24 req/s Goodput)
to single-GPU TP1 (1x 4090 D) and dual-GPU DP2 + Prompt-Debt Router (2x 4090 D, zero AllReduce).
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT / "vllm-cu126-quant-kernel"
RUNNER = PROJECT / "experiments/week02/run_single_gpu_baseline.py"
AUDITOR = PROJECT / "experiments/audit_benchmark_matrix.py"
LOGGED = PROJECT / "experiments/run_logged.py"


def get_free_gpus(max_used_mib: int = 512) -> list[int]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    free = []
    for line in out.splitlines():
        if not line.strip():
            continue
        idx_s, mem_s = [x.strip() for x in line.split(",")]
        if int(mem_s) <= max_used_mib:
            free.append(int(idx_s))
    return free


def summarize_matrix(output_dir: Path) -> list[dict]:
    rows = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    grouped: dict[tuple[str, float], list[dict]] = {}
    for r in rows:
        grouped.setdefault((r["workload"], r["rate_req_s"]), []).append(r)
    summary_out = []
    for (wl, rate), items in sorted(grouped.items()):
        summary_out.append(
            {
                "workload": wl,
                "rate_req_s": rate,
                "repeats": len(items),
                "median_p99_itl_ms": round(statistics.median(x["p99_itl_ms"] for x in items), 2),
                "median_p99_ttft_ms": round(statistics.median(x["p99_ttft_ms"] for x in items), 2),
                "median_p99_tpot_ms": round(statistics.median(x["p99_tpot_ms"] for x in items), 2),
                "median_stream_slo_goodput_req_s": round(
                    statistics.median(x["stream_slo_goodput_req_s"] for x in items), 3
                ),
            }
        )
    return summary_out


def main() -> None:
    results_root = PROJECT / "experiments/week08/results"
    driver_lib = PROJECT / "driver_lib"
    model_dir = PROJECT / "models/Qwen3-14B-W8A8-FP8-Dynamic"
    workload_dir = PROJECT / "experiments/week08/workloads/sharegpt_qwen3_14b_fp8"

    free_gpus = get_free_gpus()
    print(f"Detected idle GPUs (<=512 MiB): {free_gpus}", flush=True)
    if not free_gpus:
        raise RuntimeError("No idle GPU available for Qwen3-14B serving validation!")

    primary_gpu = 1 if 1 in free_gpus else free_gpus[0]

    env = os.environ.copy()
    env["VLLM_EXPERIMENT_FUSED_QKNORM_ROPE"] = "cuda"
    env["VLLM_EXPERIMENT_FUSED_SWIGLU_FP8"] = "cuda"
    env["LIBRARY_PATH"] = f"{driver_lib}:{env.get('LIBRARY_PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{driver_lib}:{env.get('LD_LIBRARY_PATH', '')}"

    # Matched two-GPU BF16 control: same source tree, scheduling, SLO, and
    # ShareGPT request files as the quantized DP2 arm below.
    matched_bf16_dir = results_root / "qwen3_14b_bf16_tp2_matched"
    matched_bf16_audit = matched_bf16_dir / "audit.json"
    if len(free_gpus) >= 2 and not (
        (matched_bf16_dir / "summary.json").is_file() and matched_bf16_audit.is_file()
    ):
        control_gpus = free_gpus[:2]
        control_env = env.copy()
        control_env["VLLM_EXPERIMENT_FUSED_QKNORM_ROPE"] = "0"
        control_env["VLLM_EXPERIMENT_FUSED_SWIGLU_FP8"] = "0"
        control_env["NCCL_P2P_DISABLE"] = "1"
        control_env["NCCL_SHM_DISABLE"] = "1"
        control_cmd = [
            "/usr/bin/python3", str(LOGGED),
            "--name", "week8-qwen3-14b-bf16-tp2-matched-control",
            "--question", "How does BF16 TP2 compare with quantized DP2 on the same two GPUs and workload?",
            "--why", "Matched Phase 2 topology control with identical scheduling and request files",
            "--config", f"gpus={control_gpus[0]},{control_gpus[1]}",
            "--config", "model=Qwen3-14B-BF16", "--config", "tp=2",
            "--config", "dp=1", "--config", "rates=2,5", "--config", "repeats=3",
            "--config", "budget=512", "--source-dir", str(SOURCE), "--",
            "/usr/bin/python3", str(RUNNER),
            "--gpu", str(control_gpus[0]),
            "--gpus", f"{control_gpus[0]},{control_gpus[1]}",
            "--tensor-parallel-size", "2",
            "--model", str(PROJECT / "models/Qwen3-14B"),
            "--source-dir", str(SOURCE),
            "--workload-dir", str(PROJECT / "experiments/week06/workloads/sharegpt_qwen3_14b"),
            "--output-dir", str(matched_bf16_dir),
            "--budgets", "512", "--rates", "2,5", "--arrival-seed", "42",
            "--repeats", "3", "--port", "19260", "--max-model-len", "4096",
            "--max-seqs", "24", "--gpu-memory-utilization", "0.88",
            "--ttft-slo-ms", "2000", "--tpot-slo-ms", "100", "--itl-slo-ms", "100",
            "--async-scheduling", "--short-prefill-priority-threshold", "512",
            "--short-prefill-max-bypass-ms", "1000",
        ]
        if (matched_bf16_dir / "summary.json").is_file():
            control_cmd.append("--resume")
        subprocess.run(control_cmd, cwd=PROJECT, env=control_env, check=True)
        subprocess.run(
            ["/usr/bin/python3", str(AUDITOR), "--results", str(matched_bf16_dir),
             "--output", str(matched_bf16_audit), "--source-dir", str(SOURCE)],
            cwd=PROJECT, check=True,
        )

    # 1. Single-GPU TP1xDP1 at 2 req/s (3 repeats) and 5 req/s (3 repeats) - directly comparable to Week 6 BF16 TP2!
    tp1_dir = results_root / "qwen3_14b_fp8_fused_tp1_single_gpu"
    tp1_audit = tp1_dir / "audit.json"
    if not ((tp1_dir / "summary.json").is_file() and tp1_audit.is_file()):
        cmd_tp1 = [
            "/usr/bin/python3",
            str(LOGGED),
            "--name",
            "week8-qwen3-14b-fp8-fused-tp1-formal",
            "--question",
            "Can quantized Qwen3-14B-W8A8-FP8 + CUDA fused kernels run on a SINGLE 24GB 4090 D (TP1) and beat 2-GPU BF16 TP2 (0.24 req/s Goodput)?",
            "--why",
            "Eliminate 18,542 cross-GPU PCIe NCCL AllReduces by fitting 14B onto 1 card with Ada FP8 Tensor Cores",
            "--config",
            f"gpu={primary_gpu}",
            "--config",
            "model=Qwen3-14B-W8A8-FP8-Dynamic",
            "--config",
            "tp=1",
            "--config",
            "dp=1",
            "--config",
            "rates=2,5",
            "--config",
            "repeats=3",
            "--config",
            "budget=512",
            "--config",
            "fused_ops=cuda",
            "--source-dir",
            str(SOURCE),
            "--",
            "/usr/bin/python3",
            str(RUNNER),
            "--gpu",
            str(primary_gpu),
            "--model",
            str(model_dir),
            "--source-dir",
            str(SOURCE),
            "--workload-dir",
            str(workload_dir),
            "--output-dir",
            str(tp1_dir),
            "--budgets",
            "512",
            "--rates",
            "2,5",
            "--arrival-seed",
            "42",
            "--repeats",
            "3",
            "--port",
            "19261",
            "--max-model-len",
            "4096",
            "--max-seqs",
            "24",
            "--gpu-memory-utilization",
            "0.88",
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
        if (tp1_dir / "summary.json").is_file():
            cmd_tp1.append("--resume")
        subprocess.run(cmd_tp1, cwd=PROJECT, env=env, check=True)
        subprocess.run(
            [
                "/usr/bin/python3",
                str(AUDITOR),
                "--results",
                str(tp1_dir),
                "--output",
                str(tp1_audit),
                "--source-dir",
                str(SOURCE),
            ],
            cwd=PROJECT,
            check=True,
        )

    historical = PROJECT / "experiments/week06/results/qwen3_14b_tp2_gpu12_abba_rate2/summary.json"
    historical_rows = json.loads(historical.read_text(encoding="utf-8"))
    static_mixed = [
        row for row in historical_rows
        if row["strategy"] == "static" and row["workload"] == "mixed"
        and row["rate_req_s"] == 2.0
    ]
    report = {
        "week6_bf16_tp2_2gpu_historical_baseline": {
            "source": str(historical),
            "gpus": 2,
            "topology": "TP2xDP1 (BF16)",
            "workload": "mixed",
            "rate_req_s": 2.0,
            "repeats": len(static_mixed),
            "median_p99_itl_ms": round(statistics.median(r["p99_itl_ms"] for r in static_mixed), 2),
            "median_p99_ttft_ms": round(statistics.median(r["p99_ttft_ms"] for r in static_mixed), 2),
            "median_stream_slo_goodput_req_s": round(
                statistics.median(r["stream_slo_goodput_req_s"] for r in static_mixed), 3
            ),
            "comparison_limit": "Historical GPU 1/2 run with different scheduling; topology, quantization, kernels, and scheduling change together.",
        },
        "week8_fp8_fused_tp1_1gpu": {
            "gpus": 1,
            "gpu_index": primary_gpu,
            "topology": "TP1xDP1 (W8A8-FP8 + Fused CUDA + Async Short-Priority)",
            "audit": json.loads(tp1_audit.read_text(encoding="utf-8"))["status"],
            "results": summarize_matrix(tp1_dir),
        },
    }
    if matched_bf16_audit.is_file():
        report["week8_bf16_tp2_2gpu_matched_control"] = {
            "gpus": 2,
            "topology": "TP2xDP1 (BF16, same async short priority)",
            "audit": json.loads(matched_bf16_audit.read_text(encoding="utf-8"))["status"],
            "results": summarize_matrix(matched_bf16_dir),
        }

    # 2. If 2 GPUs are idle, ALSO run same-2-GPU-budget TP1xDP2 + Prompt-Debt Router!
    free_gpus_now = get_free_gpus()
    if len(free_gpus_now) >= 2:
        dp_gpus = free_gpus_now[:2]
        gpus_str = f"{dp_gpus[0]},{dp_gpus[1]}"
        dp2_dir = results_root / "qwen3_14b_fp8_fused_dp2_dual_gpu"
        dp2_audit = dp2_dir / "audit.json"
        if not ((dp2_dir / "summary.json").is_file() and dp2_audit.is_file()):
            dp_env = env.copy()
            dp_env["NCCL_P2P_DISABLE"] = "1"
            dp_env["NCCL_SHM_DISABLE"] = "1"
            cmd_dp2 = [
                "/usr/bin/python3",
                str(LOGGED),
                "--name",
                "week8-qwen3-14b-fp8-fused-dp2-workrouter-formal",
                "--question",
                "Using the EXACT same 2x 4090 D budget as BF16 TP2 (0.24 req/s @ 2 req/s, 0.04 req/s @ 5 req/s), what streaming Goodput does quantized Qwen3-14B DP2 + Prompt-Debt Router achieve?",
                "--why",
                "Full-stack culmination: Quantization enables TP2->DP2 topology shift, Fused CUDA kernels cut step cost, Async Short-Priority + DP Prompt-Debt Router control tail TTFT/ITL",
                "--config",
                f"gpus={gpus_str}",
                "--config",
                "model=Qwen3-14B-W8A8-FP8-Dynamic",
                "--config",
                "tp=1",
                "--config",
                "dp=2",
                "--config",
                "rates=2,5,10",
                "--config",
                "repeats=3",
                "--config",
                "budget=512",
                "--config",
                "dp_work_aware=true",
                "--config",
                "fused_ops=cuda",
                "--source-dir",
                str(SOURCE),
                "--",
                "/usr/bin/python3",
                str(RUNNER),
                "--gpu",
                str(dp_gpus[0]),
                "--gpus",
                gpus_str,
                "--tensor-parallel-size",
                "1",
                "--data-parallel-size",
                "2",
                "--model",
                str(model_dir),
                "--source-dir",
                str(SOURCE),
                "--workload-dir",
                str(workload_dir),
                "--output-dir",
                str(dp2_dir),
                "--budgets",
                "512",
                "--rates",
                "2,5,10",
                "--arrival-seed",
                "42",
                "--repeats",
                "3",
                "--port",
                "19262",
                "--max-model-len",
                "4096",
                "--max-seqs",
                "24",
                "--gpu-memory-utilization",
                "0.88",
                "--ttft-slo-ms",
                "2000",
                "--tpot-slo-ms",
                "100",
                "--itl-slo-ms",
                "100",
                "--async-scheduling",
                "--dp-work-aware",
                "--short-prefill-priority-threshold",
                "512",
                "--short-prefill-max-bypass-ms",
                "1000",
            ]
            if (dp2_dir / "summary.json").is_file():
                cmd_dp2.append("--resume")
            subprocess.run(cmd_dp2, cwd=PROJECT, env=dp_env, check=True)
            subprocess.run(
                [
                    "/usr/bin/python3",
                    str(AUDITOR),
                    "--results",
                    str(dp2_dir),
                    "--output",
                    str(dp2_audit),
                    "--source-dir",
                    str(SOURCE),
                ],
                cwd=PROJECT,
                check=True,
            )
        report["week8_fp8_fused_dp2_2gpu"] = {
            "gpus": 2,
            "gpu_indices": dp_gpus,
            "topology": "TP1xDP2 (W8A8-FP8 + Fused CUDA + Async Short-Priority + DP Prompt-Debt Router)",
            "audit": json.loads(dp2_audit.read_text(encoding="utf-8"))["status"],
            "results": summarize_matrix(dp2_dir),
        }

    out_json = results_root / "phase2_14b_topology_breakthrough.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
