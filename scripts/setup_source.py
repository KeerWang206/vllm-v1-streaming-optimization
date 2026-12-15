#!/usr/bin/env python3
"""Checkout pinned vLLM V1 and apply this repository's focused source patches."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = "b8b302cde434df8c9289a2b465406b47ebab1c2d"
PATCHES = (
    ROOT / "patches/01_cuda_fusion.patch",
    ROOT / "patches/02_prefix_router.patch",
    ROOT / "patches/03_short_prefill.patch",
)


def run(*args: str, cwd: Path | None = None) -> None:
    subprocess.run(args, cwd=cwd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="https://github.com/vllm-project/vllm.git",
                        help="vLLM Git URL or local Git repository")
    parser.add_argument("--target", type=Path,
                        default=ROOT / "vllm_source")
    args = parser.parse_args()
    target = args.target.resolve()
    if target.exists():
        raise SystemExit(f"Target already exists: {target}")
    run("git", "clone", "--no-checkout", args.source, str(target))
    run("git", "checkout", "--detach", BASE, cwd=target)
    for patch in PATCHES:
        run("git", "apply", "--check", str(patch), cwd=target)
        run("git", "apply", str(patch), cwd=target)
    print(f"Prepared {target} at vLLM v0.11.0 base {BASE} with {len(PATCHES)} patches")


if __name__ == "__main__":
    main()
