#!/usr/bin/env python3
"""Fixed-order validation of bounded short-prefill priority with async V1."""

import subprocess
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT / "vllm-cu126-quant-kernel"
RUNNER = PROJECT / "experiments/week02/run_single_gpu_baseline.py"
LOGGED = PROJECT / "experiments/run_logged.py"
ARMS = (
    ("s42_a1", 42, False, 19211),
    ("s42_b1", 42, True, 19212),
    ("s42_b2", 42, True, 19213),
    ("s42_a2", 42, False, 19214),
    ("s43_a1", 43, False, 19215),
    ("s43_b1", 43, True, 19216),
)


def main() -> None:
    for label, seed, priority, port in ARMS:
        name = f"async_priority_rate50_{label}"
        output = PROJECT / "experiments/week05/results" / name
        if (output / "summary.json").is_file():
            print(f"Skipping completed {name}", flush=True)
            continue
        strategy = "bounded_short" if priority else "fcfs"
        command = [
            "/usr/bin/python3", str(LOGGED), "--name", name,
            "--question", "Does async bounded short-prefill priority improve short TTFT without harming mixed stream SLO goodput?",
            "--why", "Predeclared seed42 A-B-B-A followed by unseen seed43 A-B",
            "--config", "gpu=1", "--config", "target=Qwen3-4B",
            "--config", "dtype=bfloat16", "--config", "tp=1",
            "--config", "dp=1", "--config", "arrival_rate_req_s=50",
            "--config", f"seed={seed}", "--config", "mixed_requests=80",
            "--config", "budget=1024", "--config", f"strategy={strategy}",
            "--config", f"arm={label}", "--source-dir", str(SOURCE), "--",
            "/usr/bin/python3", str(RUNNER), "--gpu", "1",
            "--model", str(PROJECT / "models/Qwen3-4B"),
            "--source-dir", str(SOURCE),
            "--workload-dir", str(PROJECT / "experiments/week02/workloads/qwen3_4b"),
            "--output-dir", str(output), "--budgets", "1024",
            "--rates", "50", "--arrival-seed", str(seed), "--repeats", "1",
            "--port", str(port), "--max-model-len", "4096",
            "--max-seqs", "32", "--gpu-memory-utilization", "0.75",
            "--ttft-slo-ms", "2000", "--tpot-slo-ms", "100",
            "--itl-slo-ms", "100", "--async-scheduling",
        ]
        if priority:
            command += ["--short-prefill-priority-threshold", "512",
                        "--short-prefill-max-bypass-ms", "1000"]
        print(f"Starting {name}: {strategy}", flush=True)
        subprocess.run(command, cwd=PROJECT, check=True)


if __name__ == "__main__":
    main()
