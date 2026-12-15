#!/usr/bin/env python3
"""Check published workload bytes and local documentation links."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"\]\(([^)]+)\)")


def main() -> None:
    tracked = set(subprocess.check_output(
        ["git", "ls-files"], cwd=ROOT, text=True).splitlines())

    def require_tracked(path: Path) -> None:
        if path.is_file() and path.resolve().relative_to(ROOT.resolve()).as_posix() not in tracked:
            raise ValueError(f"File exists locally but is not tracked by Git: {path}")

    checked = 0
    for manifest in ROOT.glob("data/workloads/*/manifest.json"):
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for name, entry in data["datasets"].items():
            path = ROOT / entry["path"]
            if not path.is_file():
                raise FileNotFoundError(path)
            require_tracked(path)
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != entry["sha256"]:
                raise ValueError(f"SHA-256 mismatch: {manifest} {name}")
            count = sum(1 for line in path.open(encoding="utf-8") if line.strip())
            if count != entry["count"]:
                raise ValueError(f"Request count mismatch: {manifest} {name}")
            checked += 1

    for doc in [ROOT / "README.md", *ROOT.glob("docs/*.md")]:
        for target in LINK.findall(doc.read_text(encoding="utf-8")):
            if "://" in target or target.startswith("#"):
                continue
            local = doc.parent / target.split("#", 1)[0]
            if not local.exists():
                raise FileNotFoundError(f"{doc}: {target}")
            require_tracked(local)

    print(f"Verified {checked} workload files and local documentation links")


if __name__ == "__main__":
    main()
