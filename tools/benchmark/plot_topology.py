#!/usr/bin/env python3
"""Plot the audited four-GPU rate curves after the matrix finishes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-vllm-four-gpu")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/vllm-four-gpu-cache")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


MODES = (("tp4", "TP4"), ("tp2_dp2", "TP2 × DP2"),
         ("pp2_dp2", "PP2 × DP2"), ("dp4", "DP4"))
WORKLOADS = (("short", "Short prompts"), ("mixed", "Variable prompts"))
PLOTS = (("p99_itl_ms", "P99 ITL (ms)", "rate_vs_p99_itl.png"),
         ("stream_slo_goodput_req_s", "Stream SLO goodput (req/s)",
          "rate_vs_goodput.png"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.input.read_text(encoding="utf-8"))
    rows = report["rows"]
    if len(rows) != 16 or any(row["repeats"] != 3 for row in rows):
        raise ValueError("Expected 16 audited mode/workload/rate groups")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for metric, ylabel, filename in PLOTS:
        figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.0),
                                    sharey=True, constrained_layout=True)
        for axis, (workload, title) in zip(axes, WORKLOADS):
            for mode, label in MODES:
                group = sorted((row for row in rows
                                if row["mode"] == mode
                                and row["workload"] == workload),
                               key=lambda row: row["rate_req_s"])
                if len(group) != 2 or [row["rate_req_s"] for row in group] != [10.0, 20.0]:
                    raise ValueError(f"Missing rate pair: {mode}/{workload}")
                axis.plot([row["rate_req_s"] for row in group],
                          [row[metric] for row in group], marker="o",
                          linewidth=2, label=label)
            axis.set(title=title, xlabel="Offered rate (req/s)",
                     xticks=[10, 20])
            axis.grid(alpha=0.25)
        axes[0].set_ylabel(ylabel)
        axes[1].legend(frameon=False)
        figure.suptitle("Qwen3-8B, GPU 0–3, static budget 512; median of 3 runs")
        path = args.output_dir / filename
        figure.savefig(path, dpi=180)
        plt.close(figure)
        print(path)


if __name__ == "__main__":
    main()
