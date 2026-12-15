#!/usr/bin/env python3
"""Run the 14B FP8/KV serving and accuracy matrix from published inputs:
1. BF16 KV vs FP8 KV on 64-token TP1 and 512-token DP2 workloads.
2. TP1 token budget sweep at 256, 512, 768, and 1024 tokens.
3. White-box Teacher-Forcing KL/PPL evaluation of 14B W8A8-FP8 + FP8 KV Cache
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "vllm_source"
PYTHON = SOURCE / ".venv/bin/python"
RESULTS = ROOT / "artifacts/quantization"
MODEL_14B_FP8 = "models/Qwen3-14B-W8A8-FP8-Dynamic"
WL_64 = "data/workloads/qwen3_14b_fp8_sharegpt"
WL_512 = "data/workloads/qwen3_14b_long_decode"


def build_env(gpus: str, *, dp: int, fuse_mode: str) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpus
    driver_lib = str(ROOT / "driver_lib")
    env["LIBRARY_PATH"] = driver_lib + ":" + env.get("LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = driver_lib + ":" + env.get("LD_LIBRARY_PATH", "")
    if dp > 1:
        env["NCCL_P2P_DISABLE"] = "1"
        env["NCCL_SHM_DISABLE"] = "1"
        env["VLLM_EXPERIMENT_DP_WORK_ROUTER"] = "1"
    else:
        env["VLLM_EXPERIMENT_DP_WORK_ROUTER"] = "0"

    for k in (
        "VLLM_EXPERIMENT_FUSED_QKNORM_ROPE",
        "VLLM_EXPERIMENT_FUSED_SWIGLU_FP8",
        "VLLM_EXPERIMENT_FUSED_ADD_RMSNORM_FP8",
        "VLLM_EXPERIMENT_FUSED_QKNORM_KV_WRITE",
    ):
        env[k] = "0"

    if fuse_mode == "full4":
        env["VLLM_EXPERIMENT_FUSED_QKNORM_ROPE"] = "cuda"
        env["VLLM_EXPERIMENT_FUSED_SWIGLU_FP8"] = "cuda"
        env["VLLM_EXPERIMENT_FUSED_ADD_RMSNORM_FP8"] = "cuda"
        env["VLLM_EXPERIMENT_FUSED_QKNORM_KV_WRITE"] = "cuda"
    elif fuse_mode == "phase1_2op":
        env["VLLM_EXPERIMENT_FUSED_QKNORM_ROPE"] = "cuda"
        env["VLLM_EXPERIMENT_FUSED_SWIGLU_FP8"] = "cuda"
    return env


def extract_serving_metrics(result_dir: Path) -> dict:
    rows = json.loads((result_dir / "summary.json").read_text(encoding="utf-8"))
    out = {}
    for w in ("short", "mixed"):
        sub = [r for r in rows if r["workload"] == w]
        if not sub:
            continue
        passed_list = []
        total_reqs = 0
        for r in sub:
            raw = json.loads(Path(r["result"]).read_text(encoding="utf-8"))
            total_reqs = raw["completed"]
            p = sum(
                not err and ttft * 1000.0 <= 2000.0 and bool(gaps) and max(gaps) * 1000.0 <= 100.0
                for ttft, gaps, err in zip(raw["ttfts"], raw["itls"], raw["errors"])
            )
            passed_list.append(p)
        out[w] = {
            "stream_slo_goodput_req_s": round(statistics.median(r["stream_slo_goodput_req_s"] for r in sub), 4),
            "p99_itl_ms": round(statistics.median(r["p99_itl_ms"] for r in sub), 3),
            "p99_ttft_ms": round(statistics.median(r["p99_ttft_ms"] for r in sub), 3),
            "p99_tpot_ms": round(statistics.median(r["p99_tpot_ms"] for r in sub), 3),
            "preemptions_total": sum(int(r.get("preemptions") or 0) for r in sub),
            "slo_passed": f"{statistics.median(passed_list)}/{total_reqs}",
        }
    return out


def run_arm(
    name: str,
    *,
    gpus: str,
    dp: int,
    workload: str,
    budget: int,
    kv_cache_dtype: str,
    fuse_mode: str,
    rate: int,
    seed: int,
    port: int,
    client_conc: int,
    allow_preemptions: bool = False,
) -> dict:
    output = RESULTS / name
    audit = output / "audit.json"
    if (output / "summary.json").is_file() and audit.is_file() and json.loads(audit.read_text()).get("status") == "PASS":
        return {
            "name": name,
            "budget": budget,
            "dp": dp,
            "kv_cache_dtype": kv_cache_dtype,
            "fuse_mode": fuse_mode,
            "metrics": extract_serving_metrics(output),
        }

    env = build_env(gpus, dp=dp, fuse_mode=fuse_mode)
    cmd = [
        "/usr/bin/python3", "tools/benchmark/serve.py",
        "--gpu", gpus.split(",")[0], "--gpus", gpus,
        "--tensor-parallel-size", "1", "--data-parallel-size", str(dp),
        "--model", MODEL_14B_FP8,
        "--source-dir", str(SOURCE),
        "--workload-dir", workload,
        "--output-dir", str(output),
        "--budgets", str(budget), "--rates", str(rate),
        "--arrival-seed", str(seed), "--repeats", "1",
        "--port", str(port), "--max-model-len", "4096",
        "--max-seqs", "24", "--client-max-concurrency", str(client_conc),
        "--gpu-memory-utilization", "0.88",
        "--kv-cache-dtype", kv_cache_dtype,
        "--ttft-slo-ms", "2000", "--tpot-slo-ms", "100", "--itl-slo-ms", "100",
        "--async-scheduling",
        "--short-prefill-priority-threshold", "512",
        "--short-prefill-max-bypass-ms", "1000",
    ]
    if dp > 1:
        cmd.append("--dp-work-aware")

    logged = [
        "/usr/bin/python3", "tools/benchmark/log_run.py",
        "--name", name.replace("_", "-"),
        "--question", f"Pure-FP8 closure check: {name} (budget={budget}, kv={kv_cache_dtype}, dp={dp})",
        "--why", "Quantify FP8 KV vs BF16 KV attention-backend crossover and FP8 Tensor Core token budget boundary",
        "--source-dir", str(SOURCE),
        "--config", f"model={MODEL_14B_FP8}",
        "--config", f"dp={dp}",
        "--config", f"gpus={gpus}",
        "--config", f"budget={budget}",
        "--config", f"kv_cache_dtype={kv_cache_dtype}",
        "--config", f"fuse_mode={fuse_mode}",
        "--config", f"rate={rate}",
        "--config", f"seed={seed}",
        "--",
    ] + cmd
    subprocess.run(logged, cwd=ROOT, env=env, check=True)

    audit_cmd = [
        "/usr/bin/python3", "tools/benchmark/audit.py",
        "--results", str(output), "--output", str(audit),
        "--source-dir", str(SOURCE),
    ]
    if allow_preemptions:
        audit_cmd.append("--allow-preemptions")
    subprocess.run(audit_cmd, cwd=ROOT, check=True)
    return {
        "name": name,
        "budget": budget,
        "dp": dp,
        "kv_cache_dtype": kv_cache_dtype,
        "fuse_mode": fuse_mode,
        "metrics": extract_serving_metrics(output),
    }


def main() -> None:
    # Generate matched baselines here so a fresh checkout has no hidden result dependency.
    bf16_tp1_b1 = run_arm(
        "qwen3_14b_fp8_64tok_tp1_bf16kv_b1",
        gpus="0", dp=1, workload=WL_64, budget=512,
        kv_cache_dtype="auto", fuse_mode="full4",
        rate=10, seed=42, port=19986, client_conc=24,
    )
    bf16_tp1_b2 = run_arm(
        "qwen3_14b_fp8_64tok_tp1_bf16kv_b2",
        gpus="0", dp=1, workload=WL_64, budget=512,
        kv_cache_dtype="auto", fuse_mode="full4",
        rate=10, seed=42, port=19987, client_conc=24,
    )
    bf16_dp2 = run_arm(
        "qwen3_14b_long512_dp2_bf16kv",
        gpus="0,1", dp=2, workload=WL_512, budget=512,
        kv_cache_dtype="auto", fuse_mode="phase1_2op",
        rate=10, seed=44, port=19988, client_conc=48,
        allow_preemptions=True,
    )

    # 1. Pure-FP8 Attention Backend / KV Precision Crossover
    kv_arms = [
        # Matched to the 64-token TP1 BF16 KV arms above.
        run_arm(
            "week8_14b_fp8_64tok_tp1_fp8kv_r10",
            gpus="0", dp=1, workload=WL_64, budget=512,
            kv_cache_dtype="fp8", fuse_mode="full4",
            rate=10, seed=42, port=19981, client_conc=24,
        ),
        # Matched to the 512-token DP2 BF16 KV arm above.
        run_arm(
            "week8_14b_long512_dp2_fp8kv_r10",
            gpus="0,1", dp=2, workload=WL_512, budget=512,
            kv_cache_dtype="fp8", fuse_mode="phase1_2op",
            rate=10, seed=44, port=19982, client_conc=48,
            allow_preemptions=True,
        ),
    ]

    # 2. 14B FP8 Token Budget Synergy Sweep (256, 512, 768, 1024)
    budget_arms = [
        run_arm(
            "week8_14b_fp8_budget256_tp1_r10",
            gpus="0", dp=1, workload=WL_64, budget=256,
            kv_cache_dtype="auto", fuse_mode="full4",
            rate=10, seed=42, port=19983, client_conc=24,
        ),
        bf16_tp1_b1,
        bf16_tp1_b2,
        run_arm(
            "week8_14b_fp8_budget768_tp1_r10",
            gpus="0", dp=1, workload=WL_64, budget=768,
            kv_cache_dtype="auto", fuse_mode="full4",
            rate=10, seed=42, port=19984, client_conc=24,
        ),
        run_arm(
            "week8_14b_fp8_budget1024_tp1_r10",
            gpus="0", dp=1, workload=WL_64, budget=1024,
            kv_cache_dtype="auto", fuse_mode="full4",
            rate=10, seed=42, port=19985, client_conc=24,
        ),
    ]

    # 3. White-box Teacher-Forcing KL/PPL evaluation of FP8 KV Cache on 14B
    kv_tf_json = RESULTS / "qwen3_14b_fp8_kv_heldout_study.json"
    if not kv_tf_json.is_file():
        env_tf = os.environ.copy()
        env_tf["CUDA_VISIBLE_DEVICES"] = "0"
        driver_lib = str(ROOT / "driver_lib")
        env_tf["LIBRARY_PATH"] = driver_lib + ":" + env_tf.get("LIBRARY_PATH", "")
        env_tf["LD_LIBRARY_PATH"] = driver_lib + ":" + env_tf.get("LD_LIBRARY_PATH", "")
        subprocess.run([
            "/usr/bin/python3", "tools/benchmark/log_run.py",
            "--name", "week8-14b-fp8-kv-heldout-tf",
            "--question", "What is the held-out ShareGPT KL/PPL impact of FP8 KV cache on Qwen3-14B-W8A8-FP8?",
            "--why", "Complete white-box accuracy closure for FP8 KV cache alongside GSM8K 95.00%",
            "--source-dir", str(SOURCE),
            "--config", "model=Qwen3-14B-W8A8-FP8-Dynamic",
            "--config", "kv_cache_dtype=fp8_e4m3fn",
            "--",
            str(PYTHON), str(ROOT / "tools/quantization/eval_fp8_kv.py"),
        ], cwd=ROOT, env=env_tf, check=True)

    summary = {
        "kv_crossover_new_arms": kv_arms,
        "kv_crossover_bf16_baselines": {
            "64tok_tp1_bf16kv_b1": bf16_tp1_b1,
            "64tok_tp1_bf16kv_b2": bf16_tp1_b2,
            "512tok_dp2_bf16kv": bf16_dp2,
        },
        "budget_synergy_14b_fp8": budget_arms,
        "fp8_kv_heldout_teacher_forcing": json.loads(kv_tf_json.read_text(encoding="utf-8")),
    }
    out_file = RESULTS / "week8_fp8_only_closure_summary.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
