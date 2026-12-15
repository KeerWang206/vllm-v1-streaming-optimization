#!/usr/bin/env python3
"""Evaluate GSM8K exact-match accuracy via vLLM V1 offline batched inference."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
WORKTREE = PROJECT / "vllm-cu126-quant-kernel"
DRIVER_LIB = PROJECT / "driver_lib"
DEFAULT_DATASET = PROJECT / "experiments/week08/datasets/gsm8k_test.jsonl"

os.environ.setdefault("LIBRARY_PATH", f"{DRIVER_LIB}:{os.environ.get('LIBRARY_PATH', '')}")
os.environ.setdefault("LD_LIBRARY_PATH", f"{DRIVER_LIB}:{os.environ.get('LD_LIBRARY_PATH', '')}")
os.environ.setdefault("VLLM_USE_V1", "1")
sys.path.insert(0, str(WORKTREE))


def normalize_number(text: str) -> str | None:
    cleaned = text.strip().replace(",", "").replace("$", "").rstrip(".")
    m = re.search(r"-?\d+(?:\.\d+)?", cleaned)
    if not m:
        return None
    val = m.group(0)
    if "." in val:
        try:
            f = float(val)
            if f.is_integer():
                return str(int(f))
            return str(f)
        except ValueError:
            return val
    return str(int(val))


def extract_gold(answer_text: str) -> str:
    if "####" in answer_text:
        tail = answer_text.split("####")[-1]
        norm = normalize_number(tail)
        if norm is not None:
            return norm
    raise ValueError(f"Cannot extract gold answer from: {answer_text}")


def extract_pred(output_text: str) -> str | None:
    # Prefer explicit #### <num> or \boxed{<num>} markers, else last number.
    boxed = re.findall(r"\\boxed\{([^}]*)\}", output_text)
    if boxed:
        norm = normalize_number(boxed[-1])
        if norm is not None:
            return norm
    hash_match = re.findall(r"####\s*([^\n]+)", output_text)
    if hash_match:
        norm = normalize_number(hash_match[-1])
        if norm is not None:
            return norm
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", output_text)
    if nums:
        return normalize_number(nums[-1])
    return None


def load_gsm8k(path: Path, limit: int = 0) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if limit > 0:
        rows = rows[:limit]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-mem", type=float, default=0.88)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--kv-cache-dtype", default="auto",
                        choices=("auto", "fp8", "fp8_e4m3", "fp8_e5m2"))
    parser.add_argument("--quantization", default=None)
    parser.add_argument("--fused", action="store_true",
                        help="Enable custom sm_89 CUDA fused QK-Norm+RoPE & SwiGLU+FP8 kernels")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.fused:
        os.environ["VLLM_EXPERIMENT_FUSED_QKNORM_ROPE"] = "cuda"
        os.environ["VLLM_EXPERIMENT_FUSED_SWIGLU_FP8"] = "cuda"
        os.environ["VLLM_EXPERIMENT_FUSED_ADD_RMSNORM_FP8"] = "cuda"
        os.environ["VLLM_EXPERIMENT_FUSED_QKNORM_KV_WRITE"] = "cuda"
    else:
        for k in (
            "VLLM_EXPERIMENT_FUSED_QKNORM_ROPE",
            "VLLM_EXPERIMENT_FUSED_SWIGLU_FP8",
            "VLLM_EXPERIMENT_FUSED_ADD_RMSNORM_FP8",
            "VLLM_EXPERIMENT_FUSED_QKNORM_KV_WRITE",
        ):
            os.environ.pop(k, None)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    rows = load_gsm8k(args.dataset, args.limit)
    model_dir = args.model.resolve()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

    prompts = []
    golds = []
    for row in rows:
        user_msg = (
            f"{row['question']}\n"
            "Solve step by step and end your response with `#### <final_number>`."
        )
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompts.append(formatted)
        golds.append(extract_gold(row["answer"]))

    t0 = time.monotonic()
    llm = LLM(
        model=str(model_dir),
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        kv_cache_dtype=args.kv_cache_dtype,
        quantization=args.quantization,
        enforce_eager=args.enforce_eager,
    )
    load_s = time.monotonic() - t0

    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    t1 = time.monotonic()
    outputs = llm.generate(prompts, params)
    gen_s = time.monotonic() - t1

    correct = 0
    total_output_tokens = 0
    details = []
    for idx, (gold, out) in enumerate(zip(golds, outputs)):
        text = out.outputs[0].text
        out_tokens = len(out.outputs[0].token_ids)
        total_output_tokens += out_tokens
        pred = extract_pred(text)
        ok = (pred == gold)
        correct += int(ok)
        details.append({
            "idx": idx,
            "gold": gold,
            "pred": pred,
            "correct": ok,
            "output_tokens": out_tokens,
        })

    acc_pct = round(100.0 * correct / len(rows), 2)
    tok_s = round(total_output_tokens / gen_s, 2) if gen_s > 0 else 0.0
    result = {
        "benchmark": "gsm8k_test",
        "model": str(model_dir),
        "tensor_parallel_size": args.tensor_parallel_size,
        "kv_cache_dtype": args.kv_cache_dtype,
        "fused_kernels": args.fused,
        "enforce_eager": args.enforce_eager,
        "total": len(rows),
        "correct": correct,
        "accuracy_pct": acc_pct,
        "load_seconds": round(load_s, 2),
        "gen_seconds": round(gen_s, 2),
        "total_output_tokens": total_output_tokens,
        "output_tokens_per_s": tok_s,
        "details_sample": details[:20],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({k: v for k, v in result.items() if k != "details_sample"},
                     ensure_ascii=False))
    del llm


if __name__ == "__main__":
    main()
