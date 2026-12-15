#!/usr/bin/env python3
"""Audit saved vLLM benchmark matrices against their raw request results."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "vllm-cu126-quant-kernel"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, default=SOURCE,
                        help="Worktree from which relative result paths were recorded")
    parser.add_argument("--allow-preemptions", action="store_true",
                        help="Record nonzero preemptions as an outcome, not an audit error")
    args = parser.parse_args()
    root = args.results.resolve()
    config = json.loads((root / "experiment_config.json").read_text())
    manifest = config["manifest"]
    rows = json.loads((root / "summary.json").read_text())
    errors = []
    expected = set(itertools.product(config["budgets"], ("short", "mixed"),
                                     config["rates"], range(1, config["repeats"] + 1)))
    observed = Counter((x["budget"], x["workload"], x["rate_req_s"], x["repeat"])
                       for x in rows)
    if set(observed) != expected or any(count != 1 for count in observed.values()):
        errors.append("Configuration matrix differs from experiment_config.json")
    if not (root / "gpu_after_all.csv").is_file():
        errors.append("Final GPU snapshot missing; run may have been interrupted")
    for name in ("short", "mixed"):
        path = Path(manifest["datasets"][name]["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["datasets"][name]["sha256"]:
            errors.append(f"Workload checksum mismatch: {name}")
    completed = 0
    input_lengths: dict[str, list[int]] = {}
    for row in rows:
        key = (row["budget"], row["workload"], row["rate_req_s"], row["repeat"])
        saved_path = Path(row["result"])
        path = (saved_path if saved_path.is_absolute()
                else args.source_dir / saved_path).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            errors.append(f"Missing or external raw result: {key}")
            continue
        raw = json.loads(path.read_text())
        count = manifest["datasets"][row["workload"]]["count"]
        completed += raw["completed"]
        if raw["completed"] != row["completed"] or raw["completed"] != count:
            errors.append(f"Completed count mismatch: {key}")
        if len(raw["errors"]) != count or any(raw["errors"]):
            errors.append(f"Request error or missing status: {key}")
        if len(raw["output_lens"]) != count or any(
                n != manifest["output_tokens"] for n in raw["output_lens"]):
            errors.append(f"Output token count mismatch: {key}")
        lengths = sorted(raw["input_lens"])
        if len(lengths) != count or (row["workload"] in input_lengths and
                                    lengths != input_lengths[row["workload"]]):
            errors.append(f"Input length distribution changed: {key}")
        input_lengths.setdefault(row["workload"], lengths)
        preemptions = row["preemptions"]
        if preemptions is None or preemptions < 0:
            errors.append(f"Preemption count missing or invalid: {key}")
        elif preemptions != 0 and not args.allow_preemptions:
            errors.append(f"Preemption nonzero: {key}")
        for summary_key, raw_key in (("p99_itl_ms", "p99_itl_ms"),
                                     ("p99_ttft_ms", "p99_ttft_ms"),
                                     ("p99_tpot_ms", "p99_tpot_ms"),
                                     ("goodput_req_s", "request_goodput")):
            if abs(row[summary_key] - raw[raw_key]) > 1e-6:
                errors.append(f"Metric {summary_key} mismatch: {key}")
        if raw["request_rate"] != row["rate_req_s"]:
            errors.append(f"Request rate mismatch: {key}")
        run_dir = path.parent
        if not (run_dir / "gpu_before.csv").is_file() or not (run_dir / "gpu_after.csv").is_file():
            errors.append(f"GPU snapshots missing: {key}")
    result = {"status": "PASS" if not errors else "FAIL",
              "runs_expected": len(expected), "runs_checked": len(rows),
              "requests_completed": completed, "errors": errors,
              "limit": "Audits saved files and request results, not causality or GPU trace."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
