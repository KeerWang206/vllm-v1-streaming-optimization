#!/usr/bin/env python3
"""White-box Teacher-Forcing KL/PPL evaluation of FP8 KV Cache on Qwen3-14B W8A8-FP8-Dynamic.

Simulates vLLM's uncalibrated `--kv-cache-dtype fp8` (unit scale e4m3fn K/V quantization)
on top of the exact same W8A8-FP8-Dynamic layer setup and 7,673-token ShareGPT held-out split
used in `quant_eval_and_calibrate.py`.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from quant_eval_and_calibrate import (
    FP8_MAX,
    build_token_batches,
    compute_3tier_metrics,
    streaming_layer_pass,
)

PROJECT = Path(__file__).resolve().parents[2]


@torch.no_grad()
def eval_w8a8_fp8_with_fp8_kv(
    model_dir: Path,
    eval_batches: list[torch.Tensor],
    device: torch.device,
    ignored_layers: set[str],
    kv_mode: str = "unit_scale",
) -> list[torch.Tensor]:
    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.eval()

    model.model.embed_tokens.to(device)
    eval_hs = [model.model.embed_tokens(b.to(device)).cpu() for b in eval_batches]
    model.model.embed_tokens.to("cpu")
    rotary_emb = model.model.rotary_emb.to(device)

    proj_names = (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    )

    for layer_idx, layer in enumerate(model.model.layers):
        layer.to(device)
        layer.eval()

        for sn in proj_names:
            full_name = f"model.layers.{layer_idx}.{sn}"
            if full_name in ignored_layers:
                continue
            mod = layer.get_submodule(sn)
            w_bf16 = mod.weight.data
            w_scale = (
                w_bf16.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / FP8_MAX
            ).to(torch.float32)
            w_fp8 = torch.clamp(w_bf16.float() / w_scale, -FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
            mod.weight.data.copy_((w_fp8.float() * w_scale).to(torch.bfloat16))

            def _dyn_act_pre_hook(_m, inputs):
                x_in = inputs[0]
                x_2d = x_in.reshape(-1, x_in.shape[-1])
                xs = x_2d.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / FP8_MAX
                xq = torch.clamp(x_2d.float() / xs, -FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
                xdq = (xq.float() * xs).to(x_in.dtype).reshape(x_in.shape)
                return (xdq,)

            mod.register_forward_pre_hook(_dyn_act_pre_hook)

        # Simulate FP8 e4m3fn KV cache storage on K and V projection outputs
        def _kv_fp8_hook(_m, _inputs, out):
            if kv_mode == "unit_scale":
                # Matches vLLM default `--kv-cache-dtype fp8` (k_scale=1.0, v_scale=1.0)
                q = torch.clamp(out.float(), -FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
                return q.to(out.dtype)
            elif kv_mode == "dynamic_per_tensor":
                s = out.float().abs().max().clamp(min=1e-12) / FP8_MAX
                q = torch.clamp(out.float() / s, -FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
                return (q.float() * s).to(out.dtype)
            raise ValueError(f"Unknown kv_mode: {kv_mode}")

        h_k = layer.self_attn.k_proj.register_forward_hook(_kv_fp8_hook)
        h_v = layer.self_attn.v_proj.register_forward_hook(_kv_fp8_hook)

        next_hs = []
        for h_cpu in eval_hs:
            h_gpu = h_cpu.to(device)
            seq_len = h_gpu.shape[1]
            pos_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
            pos_emb = rotary_emb(h_gpu, pos_ids)
            out = layer(h_gpu, position_ids=pos_ids, position_embeddings=pos_emb)
            if isinstance(out, tuple):
                out = out[0]
            next_hs.append(out.detach().cpu())
        eval_hs = next_hs

        h_k.remove()
        h_v.remove()
        layer.to("cpu")
        torch.cuda.empty_cache()

    model.model.norm.to(device)
    model.lm_head.to(device)
    logits = [
        model.lm_head(model.model.norm(h.to(device))).detach().float().cpu()
        for h in eval_hs
    ]
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return logits


def main() -> None:
    t0 = time.monotonic()
    device = torch.device("cuda:0")
    model_dir = (PROJECT / "models/Qwen3-14B").resolve()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    calib_good = build_token_batches(tokenizer, "sharegpt_matched", num_samples=32, seq_len=512, split="calib")
    eval_batches = build_token_batches(tokenizer, "sharegpt_matched", num_samples=16, seq_len=512, split="eval")

    ref_out = streaming_layer_pass(
        model_dir=model_dir,
        calib_batches=calib_good,
        eval_batches=eval_batches,
        device=device,
        scheme="bf16",
        collect_sensitivity=False,
    )
    ignored = {
        "lm_head",
        "model.layers.24.mlp.down_proj",
        "model.layers.3.mlp.down_proj",
    }

    unit_logits = eval_w8a8_fp8_with_fp8_kv(
        model_dir, eval_batches, device, ignored, kv_mode="unit_scale"
    )
    unit_metrics = compute_3tier_metrics(ref_out["logits"], unit_logits, eval_batches)

    dyn_logits = eval_w8a8_fp8_with_fp8_kv(
        model_dir, eval_batches, device, ignored, kv_mode="dynamic_per_tensor"
    )
    dyn_metrics = compute_3tier_metrics(ref_out["logits"], dyn_logits, eval_batches)

    summary = {
        "model": str(model_dir),
        "ignored_layers": sorted(ignored),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "w8a8_fp8_unit_fp8_kv": unit_metrics,
        "w8a8_fp8_dynamic_fp8_kv": dyn_metrics,
    }
    out_path = PROJECT / "experiments/week08/results/qwen3_14b_fp8_kv_heldout_study.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
