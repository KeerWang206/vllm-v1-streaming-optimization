#!/usr/bin/env python3
"""Audit and compare fixed-order async short-prefill validation arms."""

import json
import statistics
import subprocess
import sys
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT / "experiments/week05/results"
SOURCE = PROJECT / "vllm-cu126-quant-kernel"
LABELS = ("s42_a1", "s42_b1", "s42_b2", "s42_a2",
          "s43_a1", "s43_b1")


def percentile(values, pct):
    values = sorted(values)
    index = (len(values) - 1) * pct / 100
    low = int(index)
    fraction = index - low
    return values[low] + fraction * (values[min(low + 1, len(values) - 1)] - values[low])


def arm_metrics(label):
    folder = RESULTS / f"async_priority_rate50_{label}"
    audit_path = folder / "audit.json"
    subprocess.run([sys.executable,
                    str(PROJECT / "experiments/audit_benchmark_matrix.py"),
                    "--results", str(folder), "--output", str(audit_path),
                    "--source-dir", str(SOURCE)], check=True,
                   capture_output=True, text=True)
    audit = json.loads(audit_path.read_text())
    if audit["status"] != "PASS" or audit["requests_completed"] != 160:
        raise ValueError(f"Audit failed for {label}: {audit}")
    summary = {row["workload"]: row for row in
               json.loads((folder / "summary.json").read_text())}
    result = json.loads((folder / "budget_1024/mixed_rate50_rep1/result.json").read_text())
    if result["completed"] != 80 or len(result["input_lens"]) != 80:
        raise ValueError(f"Incomplete mixed workload for {label}")
    groups = {}
    for group, length in (("short", 256), ("long", 3072)):
        indices = [i for i, value in enumerate(result["input_lens"])
                   if value == length]
        ttfts = [result["ttfts"][i] * 1000 for i in indices]
        groups[group] = {
            "count": len(indices),
            "p50_ttft_ms": percentile(ttfts, 50),
            "p95_ttft_ms": percentile(ttfts, 95),
            "slo_successes": sum(result["ttfts"][i] <= 2.0 and
                                 max(result["itls"][i], default=0) <= .1
                                 for i in indices),
        }
    if groups["short"]["count"] != 60 or groups["long"]["count"] != 20:
        raise ValueError(f"Unexpected prompt mix for {label}: {groups}")
    return {
        "label": label, "seed": int(label[1:3]),
        "strategy": "priority" if "_b" in label else "fcfs",
        "audit_status": audit["status"],
        "mixed_stream_goodput_req_s": summary["mixed"]["stream_slo_goodput_req_s"],
        "mixed_p99_itl_ms": summary["mixed"]["p99_itl_ms"],
        "mixed_p99_ttft_ms": summary["mixed"]["p99_ttft_ms"],
        "mixed_successes": sum(group["slo_successes"] for group in groups.values()),
        "preemptions": summary["mixed"]["preemptions"],
        "groups": groups,
        "input_lens": result["input_lens"],
        "output_lens": result["output_lens"],
        "generated_texts": result["generated_texts"],
    }


def median_metrics(arms):
    values = {}
    for strategy in ("fcfs", "priority"):
        selected = [arm for arm in arms if arm["strategy"] == strategy]
        values[strategy] = {
            "mixed_stream_goodput_req_s": statistics.median(
                arm["mixed_stream_goodput_req_s"] for arm in selected),
            "mixed_p99_itl_ms": statistics.median(
                arm["mixed_p99_itl_ms"] for arm in selected),
            "short_p95_ttft_ms": statistics.median(
                arm["groups"]["short"]["p95_ttft_ms"] for arm in selected),
            "long_p95_ttft_ms": statistics.median(
                arm["groups"]["long"]["p95_ttft_ms"] for arm in selected),
            "mixed_successes": [arm["mixed_successes"] for arm in selected],
        }
    return values


def change_pct(baseline, candidate):
    return 100 * (candidate / baseline - 1)


def main():
    arms = [arm_metrics(label) for label in LABELS]
    for arm in arms:
        reference = arms[0] if arm["seed"] == 42 else arms[4]
        if arm["input_lens"] != reference["input_lens"] or \
                arm["output_lens"] != reference["output_lens"]:
            raise ValueError(f"Request lengths changed for {arm['label']}")
    for arm in arms:
        reference = arms[0] if arm["seed"] == 42 else arms[4]
        arm["exact_text_matches_vs_seed_fcfs_a1"] = sum(
            a == b for a, b in zip(reference["generated_texts"],
                                   arm["generated_texts"]))
    abba = median_metrics(arms[:4])
    holdout = median_metrics(arms[4:])
    comparisons = {}
    for name, values in (("abba_seed42", abba), ("holdout_seed43", holdout)):
        baseline, candidate = values["fcfs"], values["priority"]
        comparisons[name] = {
            "median_by_strategy": values,
            "mixed_goodput_change_pct": change_pct(
                baseline["mixed_stream_goodput_req_s"],
                candidate["mixed_stream_goodput_req_s"]),
            "short_p95_ttft_change_pct": change_pct(
                baseline["short_p95_ttft_ms"], candidate["short_p95_ttft_ms"]),
            "long_p95_ttft_change_pct": change_pct(
                baseline["long_p95_ttft_ms"], candidate["long_p95_ttft_ms"]),
        }
    # Fixed before reading the validation arms. The screen arm is excluded.
    # A material short-latency win must persist on an unseen arrival order,
    # while mixed goodput, long latency, and stream ITL remain bounded.
    gates = {}
    for name, values in comparisons.items():
        candidate = values["median_by_strategy"]["priority"]
        gates[name] = (
            values["short_p95_ttft_change_pct"] <= -20
            and values["mixed_goodput_change_pct"] >= -2
            and values["long_p95_ttft_change_pct"] <= 10
            and candidate["mixed_p99_itl_ms"] <= 100
            and all(arm["preemptions"] == 0 for arm in arms
                    if (arm["seed"] == (42 if name == "abba_seed42" else 43)))
        )
    artifact = {
        "objective": "Short-prompt P95 TTFT under mixed 50 req/s, with bounded mixed goodput, long TTFT and stream ITL",
        "gates": gates, "validated": all(gates.values()),
        "comparisons": comparisons,
        "arms": [{k: v for k, v in arm.items()
                  if k not in ("input_lens", "output_lens", "generated_texts")}
                 for arm in arms],
    }
    path = RESULTS / "async_priority_validation_analysis.json"
    path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n")
    print(f"Validated: {artifact['validated']}; gates: {gates}; {path}")


if __name__ == "__main__":
    main()
