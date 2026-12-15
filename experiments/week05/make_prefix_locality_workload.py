#!/usr/bin/env python3
"""Build a deterministic repeated-prefix RAG serving workload."""

import hashlib
import argparse
import json
import random
from pathlib import Path

from transformers import AutoTokenizer


PROJECT = Path(__file__).resolve().parents[2]
MODEL = PROJECT / "models/Qwen3-4B"
SOURCE = PROJECT / "experiments/week02/workloads/qwen3_4b"
OUTPUT_TOKENS = 64


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=int, default=20)
    parser.add_argument("--name", default="qwen3_4b_prefix_locality")
    args = parser.parse_args()
    if args.groups < 1 or args.groups > 80:
        parser.error("groups must be in [1, 80]")
    dest = PROJECT / "experiments/week05/workloads" / args.name
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    originals = [json.loads(line)["prompt"] for line in
                 (SOURCE / "mixed.jsonl").read_text().splitlines()]
    long_prompts = [prompt for prompt in originals
                    if len(tokenizer.encode(prompt)) >= 3000]
    if len(long_prompts) != 20:
        raise ValueError(f"Expected 20 long source prompts, got {len(long_prompts)}")
    groups = []
    for group_id in range(args.groups):
        prompt = long_prompts[group_id % len(long_prompts)]
        body = prompt.partition("\n")[2]
        prefix = (f"Shared retrieved context, collection {group_id:02d}.\n"
                  + body)
        prefix = tokenizer.decode(tokenizer.encode(prefix)[:2700],
                                  skip_special_tokens=False)
        groups.append(prefix)
    requests = [(group, repetition) for repetition in range(80)
                for group in range(args.groups) if repetition * args.groups + group < 80]
    random.Random(2026).shuffle(requests)
    mixed = [{"prompt": groups[group] +
              f"\nUser question {repetition:02d} for collection {group:02d}: "
              "give the main finding, supporting evidence, and caveat.\n"}
             for group, repetition in requests]
    short = [json.loads(line) for line in (SOURCE / "short.jsonl").read_text().splitlines()]
    dest.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model": str(MODEL), "output_tokens": OUTPUT_TOKENS,
        "description": f"{args.groups} repeated 2700-token group prefixes, 80 unique suffixes, shuffled across groups",
        "prefix_groups": args.groups,
        "shuffle_seed": 2026,
        "datasets": {},
    }
    for name, rows in (("short", short), ("mixed", mixed)):
        path = dest / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                for row in rows), encoding="utf-8")
        lengths = [len(tokenizer.encode(row["prompt"])) for row in rows]
        manifest["datasets"][name] = {
            "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "count": len(rows), "prompt_tokens_min": min(lengths),
            "prompt_tokens_mean": sum(lengths) / len(lengths),
            "prompt_tokens_max": max(lengths),
        }
    if manifest["datasets"]["mixed"]["prompt_tokens_max"] + OUTPUT_TOKENS > 4096:
        raise ValueError("Prefix workload exceeds model context")
    (dest / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["datasets"], indent=2))


if __name__ == "__main__":
    main()
