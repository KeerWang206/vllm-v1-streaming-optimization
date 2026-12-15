#!/usr/bin/env python3
"""Run and audit the Qwen3-8B four-GPU TP/PP/DP matrix."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "vllm-cu126-quant-kernel"
MODEL = ROOT / "models/Qwen3-8B"
WORKLOAD = ROOT / "experiments/week06/workloads/sharegpt_qwen3_8b"
RUNNER = ROOT / "experiments/week02/run_single_gpu_baseline.py"
LOGGER = ROOT / "experiments/run_logged.py"
AUDITOR = ROOT / "experiments/audit_benchmark_matrix.py"
PLOTTER = ROOT / "experiments/week06/plot_four_gpu_comparison.py"
SHARD_HASHES = ROOT / "experiments/week06/qwen3_8b_shards.sha256"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
MODES = (("tp4", 4, 1, 1, 19100), ("tp2_dp2", 2, 1, 2, 19101),
         ("dp4", 1, 1, 4, 19102), ("pp2_dp2", 1, 2, 2, 19103))
METRICS = ("p99_itl_ms", "p99_ttft_ms", "p99_tpot_ms",
           "stream_slo_goodput_req_s", "preemptions")


def build_runner(mode: str, tp: int, pp: int, dp: int, port: int,
                 output: Path, dry_run: bool) -> list[str]:
    command = [str(SOURCE / ".venv/bin/python"), str(RUNNER),
               "--gpu", "0", "--gpus", "0,1,2,3",
               "--tensor-parallel-size", str(tp),
               "--pipeline-parallel-size", str(pp),
               "--data-parallel-size", str(dp),
               "--model", str(MODEL), "--source-dir", str(SOURCE),
               "--workload-dir", str(WORKLOAD),
               "--output-dir", str(output), "--budgets", "512",
               "--rates", "10,20", "--repeats", "3", "--port", str(port),
               "--max-model-len", "4096", "--max-seqs", "32",
               "--gpu-memory-utilization", "0.85",
               "--ttft-slo-ms", "2000", "--tpot-slo-ms", "150",
               "--itl-slo-ms", "100"]
    if dry_run:
        command.append("--dry-run")
    return command


def assert_gpu_gate() -> None:
    query = subprocess.run([
        "nvidia-smi", "--query-gpu=index,memory.used",
        "--format=csv,noheader,nounits"], capture_output=True, text=True,
        check=True)
    used = {}
    for line in query.stdout.splitlines():
        index, memory = line.split(",", 1)
        used[int(index.strip())] = int(memory.strip())
    if any(used.get(gpu, 10**9) > 512 for gpu in range(4)):
        raise RuntimeError(f"Four-GPU gate failed (MiB): {used}")
    print(f"GPU 0/1/2/3 initial memory gate passed: {used}", flush=True)


def complete_config(output: Path, tp: int, pp: int, dp: int) -> bool:
    if not output.exists():
        return False
    audit_path = output / "audit.json"
    config_path = output / "experiment_config.json"
    if not audit_path.is_file() or not config_path.is_file():
        raise RuntimeError(f"Partial result exists; inspect before retry: {output}")
    audit = json.loads(audit_path.read_text())
    config = json.loads(config_path.read_text())
    if (audit.get("status") != "PASS" or audit.get("runs_checked") != 12
            or audit.get("requests_completed") != 960
            or config.get("tensor_parallel_size") != tp
            or config.get("pipeline_parallel_size", 1) != pp
            or config.get("data_parallel_size") != dp
            or config.get("gpus") != [0, 1, 2, 3]
            or config.get("budgets") != ["512"]
            or config.get("rates") != [10.0, 20.0]
            or config.get("repeats") != 3
            or Path(config.get("model", "")).resolve() != MODEL.resolve()
            or Path(config.get("workload_dir", "")).resolve()
            != WORKLOAD.resolve()):
        raise RuntimeError(f"Existing result does not match matrix: {output}")
    return True


def summarize(output_root: Path) -> None:
    rows = []
    for mode, tp, pp, dp, _ in MODES:
        output = output_root / mode
        if not complete_config(output, tp, pp, dp):
            raise RuntimeError(f"Missing audited result: {output}")
        saved = json.loads((output / "summary.json").read_text())
        for workload in ("short", "mixed"):
            for rate in (10.0, 20.0):
                group = [row for row in saved if row["workload"] == workload
                         and row["rate_req_s"] == rate]
                if len(group) != 3:
                    raise RuntimeError(f"Expected 3 repeats: {mode}/{workload}/{rate}")
                rows.append({"mode": mode, "tp": tp, "pp": pp, "dp": dp,
                             "workload": workload, "rate_req_s": rate,
                             "repeats": 3,
                             **{key: round(statistics.median(
                                 row[key] for row in group), 5)
                                for key in METRICS}})
    report = {"model": "Qwen3-8B", "revision": REVISION,
              "gpus": [0, 1, 2, 3],
              "units": "latency ms; goodput req/s; preemptions count per run",
              "aggregation": "median of 3 audited runs per configuration",
              "limitations": "Same host and load files; fixed mode order and shared-host drift remain.",
              "rows": rows}
    (output_root / "comparison.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    subprocess.run([str(SOURCE / ".venv/bin/python"), str(PLOTTER),
                    "--input", str(output_root / "comparison.json"),
                    "--output-dir", str(output_root / "figures")], check=True)
    print(f"Audited 48 runs; comparison: {output_root / 'comparison.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    output_root = args.output_dir.resolve()
    environment = os.environ.copy()
    environment.update(NCCL_P2P_DISABLE="1", NCCL_SHM_DISABLE="1")
    verified_shards = False
    for mode, tp, pp, dp, port in MODES:
        output = output_root / mode
        runner = build_runner(mode, tp, pp, dp, port, output, args.dry_run)
        if args.dry_run:
            subprocess.run(runner, cwd=SOURCE, env=environment, check=True)
            continue
        if complete_config(output, tp, pp, dp):
            print(f"Skipping audited arm: {mode}", flush=True)
            continue
        assert_gpu_gate()
        if not verified_shards:
            subprocess.run(["sha256sum", "-c", str(SHARD_HASHES)],
                           cwd=MODEL, check=True)
            verified_shards = True
        log_command = ["/usr/bin/python3", str(LOGGER),
                       "--name", f"week6-qwen3-8b-four-gpu-{mode}",
                       "--question", "同模型四卡部署的 TP/PP/DP 延迟与 Goodput 如何比较",
                       "--why", "补齐与原 TP/DP 三臂匹配的 PP2×DP2",
                       "--expected", "12 轮、960 请求；保存原始指标并逐臂审计",
                       "--config", f"model_revision={REVISION}",
                       "--config", f"mode={mode}",
                       "--config", f"tp={tp}", "--config", f"dp={dp}",
                       "--config", f"pp={pp}",
                       "--config", "gpus=0,1,2,3",
                       "--config", "NCCL_P2P_DISABLE=1",
                       "--config", "NCCL_SHM_DISABLE=1",
                       "--config", "rate_req_s=10,20",
                       "--config", "budget=512",
                       "--workdir", str(SOURCE), "--", *runner]
        subprocess.run(log_command, cwd=ROOT, env=environment, check=True)
        subprocess.run(["/usr/bin/python3", str(AUDITOR),
                        "--results", str(output),
                        "--output", str(output / "audit.json"),
                        "--allow-preemptions"],
                       cwd=ROOT, check=True)
        complete_config(output, tp, pp, dp)
    if not args.dry_run:
        summarize(output_root)
    else:
        print("Dry run passed: 4 configurations; no GPU or service used.")


if __name__ == "__main__":
    main()
