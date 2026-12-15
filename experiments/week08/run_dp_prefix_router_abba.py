#!/usr/bin/env python3
"""ABBA comparison of native, work-only, and prefix-work-aware DP4 routing on shared-prefix RAG workload."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "vllm-cu126-quant-kernel"
RESULTS = ROOT / "experiments/week08/results"
WORKLOAD = ROOT / "experiments/week05/workloads/qwen3_4b_prefix_locality"


def parse_prom_counter(prom_path: Path, metric_name: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for line in prom_path.read_text(encoding="utf-8").splitlines():
        if line.startswith(metric_name + "{"):
            # Example: vllm:prefix_cache_hits_total{engine="0",...} 1234.0
            eng = "0"
            if 'engine="' in line:
                eng = line.split('engine="', 1)[1].split('"', 1)[0]
            values[eng] = float(line.rsplit(" ", 1)[-1])
    return values


def extract_metrics(result_dir: Path) -> dict:
    rows = json.loads((result_dir / "summary.json").read_text(encoding="utf-8"))
    out = {}
    for w in ("short", "mixed"):
        sub = [r for r in rows if r["workload"] == w]
        if not sub:
            continue
        res_path = Path(sub[0]["result"])
        raw = json.loads(res_path.read_text(encoding="utf-8"))
        run_dir = res_path.parent
        before_q = parse_prom_counter(run_dir / "metrics_before.prom", "vllm:prefix_cache_queries_total")
        after_q = parse_prom_counter(run_dir / "metrics_after.prom", "vllm:prefix_cache_queries_total")
        before_h = parse_prom_counter(run_dir / "metrics_before.prom", "vllm:prefix_cache_hits_total")
        after_h = parse_prom_counter(run_dir / "metrics_after.prom", "vllm:prefix_cache_hits_total")
        queries = sum(after_q.get(k, 0.0) - before_q.get(k, 0.0) for k in after_q)
        hits = sum(after_h.get(k, 0.0) - before_h.get(k, 0.0) for k in after_h)
        passed = sum(
            not err and ttft * 1000.0 <= 2000.0 and bool(gaps) and max(gaps) * 1000.0 <= 100.0
            for ttft, gaps, err in zip(raw["ttfts"], raw["itls"], raw["errors"])
        )
        out[w] = {
            "stream_slo_goodput_req_s": round(sub[0]["stream_slo_goodput_req_s"], 4),
            "p99_itl_ms": round(sub[0]["p99_itl_ms"], 3),
            "p99_ttft_ms": round(sub[0]["p99_ttft_ms"], 3),
            "p95_ttft_ms": round(raw.get("p95_ttft_ms", 0.0), 3),
            "slo_passed": f"{passed}/{raw['completed']}",
            "prefix_queries": int(queries),
            "prefix_hits": int(hits),
            "prefix_hit_rate_pct": round(100.0 * hits / queries, 2) if queries > 0 else 0.0,
        }
    return out


def run_arm(mode: str, seed: int, suffix: str, port: int, dry_run: bool) -> dict:
    assert mode in ("native", "work", "prefix_work")
    name = f"week8_dp4_prefix_s{seed}_{suffix}"
    output = RESULTS / name
    audit = output / "audit.json"
    env = os.environ.copy()
    env.update({
        "NCCL_P2P_DISABLE": "1",
        "NCCL_SHM_DISABLE": "1",
        "VLLM_EXPERIMENT_DP_WORK_ROUTER": "1" if mode == "work" else "0",
        "VLLM_EXPERIMENT_DP_PREFIX_ROUTER": "1" if mode == "prefix_work" else "0",
    })
    driver_lib = str(ROOT / "driver_lib")
    env["LIBRARY_PATH"] = driver_lib + ":" + env.get("LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = driver_lib + ":" + env.get("LD_LIBRARY_PATH", "")

    cmd = [
        "/usr/bin/python3", "experiments/week02/run_single_gpu_baseline.py",
        "--gpu", "0", "--gpus", "0,1,2,3",
        "--tensor-parallel-size", "1", "--data-parallel-size", "4",
        "--model", "models/Qwen3-4B",
        "--source-dir", str(SOURCE),
        "--workload-dir", str(WORKLOAD),
        "--output-dir", str(output),
        "--budgets", "1024", "--rates", "50",
        "--arrival-seed", str(seed), "--repeats", "1",
        "--port", str(port), "--max-model-len", "4096",
        "--max-seqs", "32", "--client-max-concurrency", "48",
        "--gpu-memory-utilization", "0.75",
        "--ttft-slo-ms", "2000", "--tpot-slo-ms", "100", "--itl-slo-ms", "100",
        "--async-scheduling",
        "--enable-prefix-caching",
    ]
    if mode == "work":
        cmd.append("--dp-work-aware")
    elif mode == "prefix_work":
        cmd.append("--dp-prefix-aware")

    if dry_run:
        subprocess.run(cmd + ["--dry-run"], cwd=ROOT, env=env, check=True)
        return {"name": name, "mode": mode, "seed": seed, "dry_run": True}

    if not ((output / "summary.json").is_file() and audit.is_file()
            and json.loads(audit.read_text()).get("status") == "PASS"):
        logged = [
            "/usr/bin/python3", "experiments/run_logged.py",
            "--name", name.replace("_", "-"),
            "--question", f"Does {mode} DP4 routing improve prefix cache hit rate and TTFT on shared-prefix RAG workload?",
            "--why", "Compare native, prompt-work, and prefix-work-aware DP4 routing under ABBA order",
            "--source-dir", str(SOURCE),
            "--config", "model=Qwen3-4B",
            "--config", "tp=1", "--config", "dp=4", "--config", "gpus=0,1,2,3",
            "--config", f"router={mode}", "--config", f"seed={seed}",
            "--config", "rate_req_s=50", "--config", "prefix_cache=on",
            "--",
        ]
        subprocess.run(logged + cmd, cwd=ROOT, env=env, check=True)
        subprocess.run([
            "/usr/bin/python3", "experiments/audit_benchmark_matrix.py",
            "--results", str(output), "--output", str(audit),
            "--source-dir", str(SOURCE),
        ], cwd=ROOT, check=True)

    return {"name": name, "mode": mode, "seed": seed, "metrics": extract_metrics(output)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    schedule = [
        # Seed 44: native vs prefix_work ABBA + work_only control
        ("native", 44, "a1_native", 19921),
        ("prefix_work", 44, "b1_prefix_work", 19922),
        ("prefix_work", 44, "b2_prefix_work", 19923),
        ("native", 44, "a2_native", 19924),
        ("work", 44, "c1_work_only", 19925),
        # Seed 45: holdout validation
        ("native", 45, "a1_native", 19926),
        ("prefix_work", 45, "b1_prefix_work", 19927),
    ]
    arms = []
    for mode, seed, suffix, port in schedule:
        arms.append(run_arm(mode, seed, suffix, port, args.dry_run))
    if args.dry_run:
        return

    s44_a = [a["metrics"]["mixed"] for a in arms if a["seed"] == 44 and a["mode"] == "native"]
    s44_b = [a["metrics"]["mixed"] for a in arms if a["seed"] == 44 and a["mode"] == "prefix_work"]
    summary = {
        "arms": arms,
        "seed44_abba_mixed_median": {
            mode: {
                k: round(statistics.median(item[k] for item in items), 4)
                for k in ("stream_slo_goodput_req_s", "p99_ttft_ms", "p95_ttft_ms", "p99_itl_ms", "prefix_hit_rate_pct")
            }
            for mode, items in (("native", s44_a), ("prefix_work", s44_b))
        },
    }
    out_path = RESULTS / "week8_dp4_prefix_router_abba.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary["seed44_abba_mixed_median"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
