#!/usr/bin/env python3
"""White-box PTQ calibration, layer-wise outlier/sensitivity diagnostics, 3-tier accuracy evaluation,
and vLLM-native compressed-tensors W8A8-FP8 checkpoint exporter for Qwen3 (4B / 8B / 14B).

Supports layer-by-layer GPU streaming so even Qwen3-14B (~28 GB BF16) calibrates, evaluates,
and exports on a single 24 GB RTX 4090 D using < 6 GiB VRAM.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


PROJECT = Path(__file__).resolve().parents[2]
SHAREGPT_SOURCE = PROJECT / "experiments/qq/datasets/sharegpt_1000_source.jsonl"
FP8_MAX = 448.0

REASONING_QA = [
    ("Question: What is 17 * 24? Answer with the number only.\nAnswer:", "408"),
    ("Question: A cluster has 4 GPUs each with 24 GB memory. Total memory in GB is:\nAnswer:", "96"),
    ("Question: If 120 requests arrive over 6 seconds, what is the average rate in req/s?\nAnswer:", "20"),
    ("Question: Solve for x: 3x + 15 = 72. Answer with the integer x:\nAnswer:", "19"),
    ("Question: A batch processes 512 tokens in 32 ms. How many tokens per second is that?\nAnswer:", "16000"),
    ("Question: What is 2^10?\nAnswer:", "1024"),
    ("Question: Convert 0.375 to an irreducible fraction a/b:\nAnswer:", "3/8"),
    ("Question: What is the sum of primes between 10 and 20 (11+13+17+19)?\nAnswer:", "60"),
    ("Question: An FP8 weight takes 1 byte instead of 2 bytes in BF16. How many GB do 14 billion parameters take in FP8 (integer)?\nAnswer:", "14"),
    ("Question: If P99 latency drops from 200 ms to 150 ms, by what percentage did it decrease?\nAnswer:", "25"),
    ("Question: What is 144 / 12 + 35?\nAnswer:", "47"),
    ("Question: What is the next number in the sequence 2, 6, 18, 54, ...?\nAnswer:", "162"),
]


def load_sharegpt_texts(split: str, count: int) -> list[str]:
    rows = [
        json.loads(line)
        for line in SHAREGPT_SOURCE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Strictly disjoint splits: [0..600) for calibration, [700..1000) for held-out evaluation
    pool = rows[:600] if split == "calib" else rows[700:]
    texts = []
    for item in pool:
        convs = item.get("conversations", [])
        parts = []
        for turn in convs[:4]:
            role = "User" if turn.get("from") in ("human", "user") else "Assistant"
            val = (turn.get("value") or "").strip()
            if val:
                parts.append(f"{role}: {val}")
        joined = "\n".join(parts)
        if len(joined) >= 120:
            texts.append(joined)
        if len(texts) >= count:
            break
    return texts


def build_token_batches(
    tokenizer, mode: str, num_samples: int, seq_len: int, split: str = "calib"
) -> list[torch.Tensor]:
    if mode == "bad_short_synthetic":
        # Out-of-domain short repetitive synthetic calibration (128 tokens)
        texts = [
            (f"Note {i}: The system logged status OK for health check ping {i * 7}. " * 8)
            for i in range(num_samples)
        ]
        eff_len = min(seq_len, 128)
    else:
        texts = load_sharegpt_texts(split=split, count=num_samples * 2)
        eff_len = seq_len

    batches = []
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if mode != "bad_short_synthetic" and len(ids) < min(256, eff_len):
            continue
        ids = ids[:eff_len]
        if len(ids) >= 32:
            batches.append(torch.tensor([ids], dtype=torch.long))
        if len(batches) >= num_samples:
            break
    return batches


def quant_fp8_per_tensor(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    q = torch.clamp(x.float() / scale, -FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q


def dequant_fp8(q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return (q.float() * scale).to(dtype)


def find_mse_optimal_scale(x: torch.Tensor, candidates: int = 24) -> torch.Tensor:
    amax = x.detach().float().abs().max().clamp(min=1e-12)
    base_scale = amax / FP8_MAX
    best_scale = base_scale
    best_err = float("inf")
    # Subsample up to 262144 elements for fast GPU MSE grid search
    flat = x.detach().float().flatten()
    if flat.numel() > 262144:
        step = flat.numel() // 262144
        flat = flat[::step]
    for ratio in np.linspace(0.65, 1.0, candidates):
        cand = base_scale * float(ratio)
        q = torch.clamp(flat / cand, -FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        dq = q.float() * cand
        err = F.mse_loss(dq, flat).item()
        if err < best_err:
            best_err = err
            best_scale = cand
    return best_scale.reshape(1)


@torch.no_grad()
def streaming_layer_pass(
    model_dir: Path,
    calib_batches: list[torch.Tensor],
    eval_batches: list[torch.Tensor],
    device: torch.device,
    scheme: str,
    act_clip_mode: str = "absmax",
    smooth_alpha: float = 0.5,
    ignored_layers: Optional[set[str]] = None,
    collect_sensitivity: bool = False,
    export_dir: Optional[Path] = None,
    w4_group_size: int = 128,
    w4_clip_ratio: float = 1.0,
) -> dict:
    """Layer-by-layer streaming calibration, quantization simulation, sensitivity scan, and checkpoint export."""
    ignored_layers = set(ignored_layers or {"lm_head"})
    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=False)

    # Load full model on CPU in BF16 (~8 GB for 4B, ~28 GB for 14B - fits easily in host RAM!)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.eval()

    num_layers = len(model.model.layers)

    # Prepare hidden states on CPU for both calib_batches and eval_batches
    model.model.embed_tokens.to(device)
    calib_hs = [model.model.embed_tokens(b.to(device)).cpu() for b in calib_batches]
    eval_hs_quant = [model.model.embed_tokens(b.to(device)).cpu() for b in eval_batches]
    model.model.embed_tokens.to("cpu")

    rotary_emb = model.model.rotary_emb.to(device)

    def make_pos_and_cos_sin(seq_tensor: torch.Tensor):
        seq_len = seq_tensor.shape[1]
        pos_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
        cos, sin = rotary_emb(seq_tensor.to(device), pos_ids)
        return pos_ids, (cos, sin)

    sensitivity_records = []
    exported_tensors: dict[str, torch.Tensor] = {}

    if export_dir is not None:
        exported_tensors["model.embed_tokens.weight"] = model.model.embed_tokens.weight.detach().cpu().clone()

    proj_groups = [
        ("attn_qkv", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], "input_layernorm"),
        ("attn_o", ["self_attn.o_proj"], None),
        ("mlp_gate_up", ["mlp.gate_proj", "mlp.up_proj"], "post_attention_layernorm"),
        ("mlp_down", ["mlp.down_proj"], None),
    ]

    for layer_idx in range(num_layers):
        layer = model.model.layers[layer_idx].to(device)
        layer.eval()

        # 1. Hook input activations on calibration batches using unquantized layer
        group_inputs: dict[str, list[torch.Tensor]] = {g[0]: [] for g in proj_groups}
        handles = []

        def make_hook(gname: str):
            def _hook(_mod, inp, _out):
                x = inp[0].detach()
                # Subsample tokens if large to keep calibration fast & low-VRAM
                flat = x.reshape(-1, x.shape[-1])
                if flat.shape[0] > 512:
                    idx = torch.linspace(0, flat.shape[0] - 1, 512, device=flat.device).long()
                    flat = flat[idx]
                group_inputs[gname].append(flat.cpu())
            return _hook

        handles.append(layer.self_attn.q_proj.register_forward_hook(make_hook("attn_qkv")))
        handles.append(layer.self_attn.o_proj.register_forward_hook(make_hook("attn_o")))
        handles.append(layer.mlp.gate_proj.register_forward_hook(make_hook("mlp_gate_up")))
        handles.append(layer.mlp.down_proj.register_forward_hook(make_hook("mlp_down")))

        next_calib_hs = []
        for h_cpu in calib_hs:
            h_gpu = h_cpu.to(device)
            pos_ids, pos_emb = make_pos_and_cos_sin(h_gpu)
            out = layer(h_gpu, position_ids=pos_ids, position_embeddings=pos_emb)
            if isinstance(out, tuple):
                out = out[0]
            next_calib_hs.append(out.detach().cpu())
        calib_hs = next_calib_hs

        for handle in handles:
            handle.remove()

        # 2. Optional Layer Sensitivity Analysis + SmoothQuant + Weight/Activation Quantization
        layer_sens = {"layer": layer_idx, "sublayers": {}}

        for gname, sub_names, norm_attr in proj_groups:
            cat_x = torch.cat(group_inputs[gname], dim=0).to(device)  # [M, in_dim]
            x_abs = cat_x.float().abs()
            amax_val = x_abs.max().item()
            rms_val = cat_x.float().pow(2).mean().sqrt().clamp(min=1e-12).item()
            p9995_val = torch.quantile(x_abs.flatten()[:: max(1, x_abs.numel() // 200000)], 0.9995).item()
            chan_max = x_abs.max(dim=0).values.clamp(min=1e-6)
            crest_factor = amax_val / rms_val

            # Optional SmoothQuant migration into norm_attr (for attn_qkv and mlp_gate_up)
            if scheme == "w8a8_fp8_smoothquant" and norm_attr is not None:
                sub_mods = [layer.get_submodule(sn) for sn in sub_names]
                # Check none of sub_mods are ignored
                full_names = [f"model.layers.{layer_idx}.{sn}" for sn in sub_names]
                if not any(fn in ignored_layers for fn in full_names):
                    w_cat = torch.cat([m.weight.data.float().abs() for m in sub_mods], dim=0)
                    w_col_max = w_cat.max(dim=0).values.clamp(min=1e-6)
                    smooth_s = (chan_max.pow(smooth_alpha) / w_col_max.pow(1.0 - smooth_alpha)).clamp(min=1e-3, max=1e3)
                    norm_mod = getattr(layer, norm_attr)
                    norm_mod.weight.data.copy_((norm_mod.weight.data.float() / smooth_s).to(torch.bfloat16))
                    for m in sub_mods:
                        m.weight.data.copy_((m.weight.data.float() * smooth_s.unsqueeze(0)).to(torch.bfloat16))
                    cat_x = (cat_x.float() / smooth_s.unsqueeze(0)).to(torch.bfloat16)
                    x_abs = cat_x.float().abs()
                    amax_val = x_abs.max().item()
                    p9995_val = torch.quantile(
                        x_abs.flatten()[:: max(1, x_abs.numel() // 200000)], 0.9995
                    ).item()

            # Compute input activation scale for static schemes
            if act_clip_mode == "absmax":
                act_scale = torch.tensor([max(amax_val, 1e-12) / FP8_MAX], dtype=torch.float32, device=device)
            elif act_clip_mode == "p9995":
                act_scale = torch.tensor([max(p9995_val, 1e-12) / FP8_MAX], dtype=torch.float32, device=device)
            elif act_clip_mode == "mse":
                act_scale = find_mse_optimal_scale(cat_x).to(device)
            else:
                raise ValueError(f"Unknown act_clip_mode: {act_clip_mode}")

            for sn in sub_names:
                full_name = f"model.layers.{layer_idx}.{sn}"
                mod = layer.get_submodule(sn)
                w_bf16 = mod.weight.data  # [out, in]

                if collect_sensitivity:
                    # Measure Static Per-Tensor FP8 vs Per-Channel+Dynamic-Per-Token FP8 output L2 error
                    y_ref = F.linear(cat_x.float(), w_bf16.float())
                    ws_static = w_bf16.float().abs().max().clamp(min=1e-12) / FP8_MAX
                    xs_static = torch.tensor(max(amax_val, 1e-12) / FP8_MAX, device=device)
                    wq_s = quant_fp8_per_tensor(w_bf16, ws_static).float() * ws_static
                    xq_s = quant_fp8_per_tensor(cat_x, xs_static).float() * xs_static
                    y_static = F.linear(xq_s, wq_s)
                    rel_l2_static = (torch.norm(y_ref - y_static) / torch.norm(y_ref).clamp(min=1e-12)).item()

                    ws_chan = w_bf16.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / FP8_MAX
                    xs_tok = cat_x.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / FP8_MAX
                    wq_d = torch.clamp(w_bf16.float() / ws_chan, -FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float() * ws_chan
                    xq_d = torch.clamp(cat_x.float() / xs_tok, -FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float() * xs_tok
                    y_dyn = F.linear(xq_d, wq_d)
                    rel_l2_dyn = (torch.norm(y_ref - y_dyn) / torch.norm(y_ref).clamp(min=1e-12)).item()

                    layer_sens["sublayers"][sn] = {
                        "act_amax": round(amax_val, 4),
                        "act_rms": round(rms_val, 4),
                        "crest_factor": round(crest_factor, 2),
                        "static_fp8_rel_l2_err": round(rel_l2_static, 5),
                        "dynamic_fp8_rel_l2_err": round(rel_l2_dyn, 5),
                    }

                if scheme == "bf16" or full_name in ignored_layers:
                    if export_dir is not None:
                        exported_tensors[f"{full_name}.weight"] = w_bf16.detach().cpu().clone()
                    continue

                if scheme == "w4a16_rtn":
                    out_dim, in_dim = w_bf16.shape
                    assert in_dim % w4_group_size == 0
                    grouped = w_bf16.float().T.contiguous().reshape(
                        in_dim // w4_group_size, w4_group_size, out_dim
                    )
                    scale = (grouped.abs().amax(dim=1).clamp(min=1e-8)
                             * w4_clip_ratio / 7.0).to(torch.bfloat16).float()
                    q = (grouped / scale[:, None, :]).round().clamp(-8, 7)
                    w_dq = (q * scale[:, None, :]).reshape(in_dim, out_dim).T
                    mod.weight.data.copy_(w_dq.to(torch.bfloat16))
                    del grouped, scale, q, w_dq

                elif scheme in ("w8a8_fp8_static", "w8a8_fp8_smoothquant"):
                    w_scale = (w_bf16.float().abs().max().clamp(min=1e-12) / FP8_MAX).reshape(1).to(torch.float32)
                    w_fp8 = quant_fp8_per_tensor(w_bf16, w_scale)
                    if export_dir is not None:
                        exported_tensors[f"{full_name}.weight"] = w_fp8.detach().cpu()
                        exported_tensors[f"{full_name}.weight_scale"] = w_scale.detach().cpu()
                        exported_tensors[f"{full_name}.input_scale"] = act_scale.detach().cpu()

                    # Replace forward on module for accurate Teacher-Forcing quantized forward evaluation
                    w_dq = dequant_fp8(w_fp8, w_scale, torch.bfloat16)
                    mod.weight.data.copy_(w_dq)
                    saved_act_scale = act_scale.clone()

                    def _make_static_fwd(s_scale: torch.Tensor):
                        def _pre_hook(_m, inputs):
                            x_in = inputs[0]
                            xq = quant_fp8_per_tensor(x_in, s_scale)
                            return (dequant_fp8(xq, s_scale, x_in.dtype),)
                        return _pre_hook

                    mod.register_forward_pre_hook(_make_static_fwd(saved_act_scale))

                elif scheme == "w8a8_fp8_dynamic":
                    w_scale = (
                        w_bf16.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / FP8_MAX
                    ).to(torch.float32)
                    w_fp8 = torch.clamp(w_bf16.float() / w_scale, -FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
                    if export_dir is not None:
                        exported_tensors[f"{full_name}.weight"] = w_fp8.detach().cpu()
                        exported_tensors[f"{full_name}.weight_scale"] = w_scale.detach().cpu()

                    w_dq = (w_fp8.float() * w_scale).to(torch.bfloat16)
                    mod.weight.data.copy_(w_dq)

                    def _dyn_pre_hook(_m, inputs):
                        x_in = inputs[0]
                        x_2d = x_in.reshape(-1, x_in.shape[-1])
                        xs = x_2d.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / FP8_MAX
                        xq = torch.clamp(x_2d.float() / xs, -FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
                        xdq = (xq.float() * xs).to(x_in.dtype).reshape(x_in.shape)
                        return (xdq,)

                    mod.register_forward_pre_hook(_dyn_pre_hook)
                else:
                    raise ValueError(f"Unsupported scheme: {scheme}")

        if collect_sensitivity:
            sensitivity_records.append(layer_sens)

        # Save non-weight layer parameters (layernorms, qk_norms, biases if any) if exporting
        if export_dir is not None:
            linear_weight_names = {
                f"model.layers.{layer_idx}.{sn}.weight"
                for _, sns, _ in proj_groups
                for sn in sns
            }
            for pname, param in layer.named_parameters():
                full_pname = f"model.layers.{layer_idx}.{pname}"
                if full_pname not in exported_tensors and full_pname not in linear_weight_names:
                    exported_tensors[full_pname] = param.detach().cpu().clone()

        # 3. Advance eval_batches through the quantized layer!
        next_eval_hs = []
        for h_cpu in eval_hs_quant:
            h_gpu = h_cpu.to(device)
            pos_ids, pos_emb = make_pos_and_cos_sin(h_gpu)
            out = layer(h_gpu, position_ids=pos_ids, position_embeddings=pos_emb)
            if isinstance(out, tuple):
                out = out[0]
            next_eval_hs.append(out.detach().cpu())
        eval_hs_quant = next_eval_hs

        layer.to("cpu")
        del group_inputs
        torch.cuda.empty_cache()

    # Final norm + lm_head on GPU to compute final eval logits
    model.model.norm.to(device)
    model.lm_head.to(device)
    if export_dir is not None:
        exported_tensors["model.norm.weight"] = model.model.norm.weight.detach().cpu().clone()
        if not getattr(config, "tie_word_embeddings", False):
            exported_tensors["lm_head.weight"] = model.lm_head.weight.detach().cpu().clone()

    final_logits_list = []
    for h_cpu in eval_hs_quant:
        h_gpu = model.model.norm(h_cpu.to(device))
        logits = model.lm_head(h_gpu).detach().float().cpu()  # [1, seq, vocab]
        final_logits_list.append(logits)

    model.model.norm.to("cpu")
    model.lm_head.to("cpu")

    if export_dir is not None:
        save_compressed_tensors_checkpoint(
            base_model_dir=model_dir,
            export_dir=export_dir,
            tensors=exported_tensors,
            scheme=scheme,
            ignored_layers=sorted(ignored_layers),
        )

    del model, exported_tensors
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "logits": final_logits_list,
        "sensitivity": sensitivity_records,
    }


def save_compressed_tensors_checkpoint(
    base_model_dir: Path,
    export_dir: Path,
    tensors: dict[str, torch.Tensor],
    scheme: str,
    ignored_layers: list[str],
) -> None:
    export_dir.mkdir(parents=True, exist_ok=True)
    # Copy tokenizer & generation config files
    for fname in (
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "added_tokens.json",
        "generation_config.json",
    ):
        src = base_model_dir / fname
        if src.is_file():
            shutil.copy2(src, export_dir / fname)

    cfg = json.loads((base_model_dir / "config.json").read_text(encoding="utf-8"))
    if scheme in ("w8a8_fp8_static", "w8a8_fp8_smoothquant"):
        weight_args = {
            "actorder": None,
            "block_structure": None,
            "dynamic": False,
            "group_size": None,
            "num_bits": 8,
            "observer": "minmax",
            "observer_kwargs": {},
            "strategy": "tensor",
            "symmetric": True,
            "type": "float",
        }
        input_args = {
            "actorder": None,
            "block_structure": None,
            "dynamic": False,
            "group_size": None,
            "num_bits": 8,
            "observer": "minmax",
            "observer_kwargs": {},
            "strategy": "tensor",
            "symmetric": True,
            "type": "float",
        }
    elif scheme == "w8a8_fp8_dynamic":
        weight_args = {
            "actorder": None,
            "block_structure": None,
            "dynamic": False,
            "group_size": None,
            "num_bits": 8,
            "observer": "minmax",
            "observer_kwargs": {},
            "strategy": "channel",
            "symmetric": True,
            "type": "float",
        }
        input_args = {
            "actorder": None,
            "block_structure": None,
            "dynamic": True,
            "group_size": None,
            "num_bits": 8,
            "observer": None,
            "observer_kwargs": {},
            "strategy": "token",
            "symmetric": True,
            "type": "float",
        }
    else:
        raise ValueError(f"Cannot export non-FP8 scheme: {scheme}")

    cfg["quantization_config"] = {
        "config_groups": {
            "group_0": {
                "format": "float-quantized",
                "input_activations": input_args,
                "output_activations": None,
                "targets": ["Linear"],
                "weights": weight_args,
            }
        },
        "format": "float-quantized",
        "global_compression_ratio": None,
        "ignore": ignored_layers,
        "kv_cache_scheme": None,
        "quant_method": "compressed-tensors",
        "sparsity_config": {},
        "transform_config": {},
    }
    (export_dir / "config.json").write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Shard safetensors cleanly at <= 4.5 GB per shard
    max_shard_bytes = int(4.5 * (1024**3))
    shards: list[dict[str, torch.Tensor]] = []
    cur_shard: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    total_bytes = 0
    for k in sorted(tensors.keys()):
        t = tensors[k].contiguous()
        nbytes = t.numel() * t.element_size()
        if cur_shard and (cur_bytes + nbytes > max_shard_bytes):
            shards.append(cur_shard)
            cur_shard = {}
            cur_bytes = 0
        cur_shard[k] = t
        cur_bytes += nbytes
        total_bytes += nbytes
    if cur_shard:
        shards.append(cur_shard)

    if len(shards) == 1:
        save_file(shards[0], str(export_dir / "model.safetensors"), metadata={"format": "pt"})
    else:
        weight_map = {}
        total_shards = len(shards)
        for idx, shard_dict in enumerate(shards, start=1):
            sname = f"model-{idx:05d}-of-{total_shards:05d}.safetensors"
            save_file(shard_dict, str(export_dir / sname), metadata={"format": "pt"})
            for tk in shard_dict:
                weight_map[tk] = sname
        index_obj = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
        (export_dir / "model.safetensors.index.json").write_text(
            json.dumps(index_obj, indent=2) + "\n", encoding="utf-8"
        )
    print(
        f"Exported compressed-tensors checkpoint to {export_dir} "
        f"({len(shards)} shard(s), {total_bytes / (1024**3):.2f} GiB)"
    )


def create_matching_workload_dir(
    base_workload_dir: Path, target_workload_dir: Path, quantized_model_dir: Path
) -> None:
    """Create workload directory with identical SHA256 jsonl prompts pointing to quantized model."""
    target_workload_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((base_workload_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["model"] = str(quantized_model_dir.resolve())
    for name in ("short", "mixed"):
        src_jsonl = (base_workload_dir / f"{name}.jsonl").resolve()
        dst_jsonl = target_workload_dir / f"{name}.jsonl"
        shutil.copy2(src_jsonl, dst_jsonl)
        manifest["datasets"][name]["path"] = str(dst_jsonl.resolve())
        assert (
            hashlib.sha256(dst_jsonl.read_bytes()).hexdigest()
            == manifest["datasets"][name]["sha256"]
        )
    (target_workload_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def compute_3tier_metrics(
    ref_logits_list: list[torch.Tensor],
    cand_logits_list: list[torch.Tensor],
    eval_batches: list[torch.Tensor],
) -> dict:
    total_nll_cand = 0.0
    total_nll_ref = 0.0
    total_tokens = 0
    kl_values = []
    cos_values = []
    top1_matches = 0
    top5_matches = 0
    total_positions = 0

    for ref_l, cand_l, ids in zip(ref_logits_list, cand_logits_list, eval_batches):
        # ref_l, cand_l: [1, seq, vocab], ids: [1, seq]
        seq_len = ids.shape[1]
        # Perplexity on targets 1..seq_len-1
        shift_cand = cand_l[0, :-1, :]
        shift_ref = ref_l[0, :-1, :]
        targets = ids[0, 1:]
        total_nll_cand += F.cross_entropy(shift_cand, targets, reduction="sum").item()
        total_nll_ref += F.cross_entropy(shift_ref, targets, reduction="sum").item()
        total_tokens += targets.numel()

        # Teacher-forcing KL(P_ref || P_cand)
        log_p_ref = F.log_softmax(ref_l[0], dim=-1)
        p_ref = log_p_ref.exp()
        log_p_cand = F.log_softmax(cand_l[0], dim=-1)
        token_kl = (p_ref * (log_p_ref - log_p_cand)).sum(dim=-1)
        kl_values.extend(token_kl.tolist())

        # Cosine similarity & Top-1 / Top-5 agreement
        cos = F.cosine_similarity(ref_l[0], cand_l[0], dim=-1)
        cos_values.extend(cos.tolist())

        ref_top1 = ref_l[0].argmax(dim=-1)
        cand_top1 = cand_l[0].argmax(dim=-1)
        top1_matches += (ref_top1 == cand_top1).sum().item()

        cand_top5 = cand_l[0].topk(5, dim=-1).indices
        top5_matches += (cand_top5 == ref_top1.unsqueeze(-1)).any(dim=-1).sum().item()
        total_positions += seq_len

    kl_arr = np.array(kl_values, dtype=np.float64)
    cos_arr = np.array(cos_values, dtype=np.float64)
    return {
        "eval_tokens": total_tokens,
        "ref_ppl": round(math.exp(total_nll_ref / total_tokens), 4),
        "quant_ppl": round(math.exp(total_nll_cand / total_tokens), 4),
        "ppl_delta": round(
            math.exp(total_nll_cand / total_tokens) - math.exp(total_nll_ref / total_tokens),
            4,
        ),
        "mean_kl_div": round(float(kl_arr.mean()), 6),
        "p95_kl_div": round(float(np.percentile(kl_arr, 95)), 6),
        "mean_logits_cosine": round(float(cos_arr.mean()), 6),
        "top1_agreement_pct": round(100.0 * top1_matches / total_positions, 2),
        "top5_agreement_pct": round(100.0 * top5_matches / total_positions, 2),
    }


def plot_sensitivity_and_pareto(
    sensitivity: list[dict], ablation_table: list[dict], out_png: Path
) -> None:
    layers = [r["layer"] for r in sensitivity]
    crest_qkv = [r["sublayers"]["self_attn.q_proj"]["crest_factor"] for r in sensitivity]
    crest_o = [r["sublayers"]["self_attn.o_proj"]["crest_factor"] for r in sensitivity]
    crest_gu = [r["sublayers"]["mlp.gate_proj"]["crest_factor"] for r in sensitivity]
    crest_down = [r["sublayers"]["mlp.down_proj"]["crest_factor"] for r in sensitivity]

    err_down_static = [
        100.0 * r["sublayers"]["mlp.down_proj"]["static_fp8_rel_l2_err"] for r in sensitivity
    ]
    err_down_dyn = [
        100.0 * r["sublayers"]["mlp.down_proj"]["dynamic_fp8_rel_l2_err"] for r in sensitivity
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.2), dpi=160)

    axes[0].plot(layers, crest_down, "o-", color="#d62728", label="mlp.down_proj (SwiGLU out)", linewidth=2.0, markersize=3.5)
    axes[0].plot(layers, crest_o, "s-", color="#ff7f0e", label="self_attn.o_proj", linewidth=1.4, markersize=3)
    axes[0].plot(layers, crest_gu, "^--", color="#1f77b4", label="mlp.gate_up_proj", linewidth=1.3, markersize=3)
    axes[0].plot(layers, crest_qkv, "d:", color="#2ca02c", label="self_attn.qkv_proj", linewidth=1.3, markersize=3)
    axes[0].set_xlabel("Decoder Layer Index")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Activation Outlier Ratio (AbsMax / RMS, log)")
    axes[0].set_title("(A) Layer-Wise Activation Outlier Crest Factor")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(layers, err_down_static, "o--", color="#d62728", label="Static Per-Tensor FP8", markersize=3.5)
    axes[1].plot(layers, err_down_dyn, "^-", color="#1f77b4", label="Per-Channel W + Dynamic Per-Token FP8", linewidth=2.0, markersize=3.5)
    axes[1].set_xlabel("Decoder Layer Index")
    axes[1].set_ylabel("mlp.down_proj Output Rel-L2 Error (%)")
    axes[1].set_title("(B) Static vs. Dynamic FP8 Error on down_proj")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    names = [r["short_label"] for r in ablation_table]
    kls = [r["metrics"]["mean_kl_div"] for r in ablation_table]
    bars = axes[2].barh(range(len(names)), kls, color=["#d62728", "#ff7f0e", "#9467bd", "#1f77b4", "#2ca02c"][: len(names)], alpha=0.88)
    axes[2].set_yticks(range(len(names)))
    axes[2].set_yticklabels(names, fontsize=8.5)
    axes[2].invert_yaxis()
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Mean KL vs. BF16 (log; lower is better)")
    axes[2].set_title("(C) Calibration & Granularity Tuning Ablation")
    max_kl = max(kls) if kls else 1.0
    axes[2].set_xlim(0.005, max_kl * 1.35)
    for bar, v in zip(bars, kls):
        axes[2].text(v * 1.07, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.5)

    fig.suptitle("Qwen3 White-Box PTQ Diagnostics: Activation Outlier Localization & Calibration Recovery", fontsize=11, fontweight="bold")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def run_qwen3_4b_study(args: argparse.Namespace) -> None:
    device = torch.device("cuda:0")
    model_dir = (PROJECT / "models/Qwen3-4B").resolve()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)

    calib_bad = build_token_batches(tokenizer, "bad_short_synthetic", num_samples=16, seq_len=128, split="calib")
    calib_good = build_token_batches(tokenizer, "sharegpt_matched", num_samples=64, seq_len=1024, split="calib")
    eval_batches = build_token_batches(tokenizer, "sharegpt_matched", num_samples=24, seq_len=512, split="eval")

    print(f"Prepared {len(calib_bad)} bad-short calib, {len(calib_good)} ShareGPT calib, {len(eval_batches)} held-out eval sequences.")

    # 0. BF16 Reference + Layer Sensitivity Scan
    print("Running BF16 reference & 36-layer outlier sensitivity scan...")
    ref_out = streaming_layer_pass(
        model_dir=model_dir,
        calib_batches=calib_good,
        eval_batches=eval_batches,
        device=device,
        scheme="bf16",
        collect_sensitivity=True,
    )
    ref_logits = ref_out["logits"]
    sensitivity = ref_out["sensitivity"]

    # Identify top-4 most sensitive mlp.down_proj layers by static_fp8_rel_l2_err
    ranked_down = sorted(
        sensitivity,
        key=lambda r: r["sublayers"]["mlp.down_proj"]["static_fp8_rel_l2_err"],
        reverse=True,
    )
    top4_sensitive_down = [f"model.layers.{r['layer']}.mlp.down_proj" for r in ranked_down[:4]]
    print(f"Top-4 most quantization-sensitive down_proj layers: {top4_sensitive_down}")

    ablations = [
        {
            "id": "1_static_bad_calib_absmax",
            "short_label": "1. Static FP8\n(Out-of-Domain Short + AbsMax)",
            "calib": calib_bad,
            "scheme": "w8a8_fp8_static",
            "clip": "absmax",
            "ignore": {"lm_head"},
            "export": None,
        },
        {
            "id": "2_static_sharegpt_p9995",
            "short_label": "2. Static FP8\n(ShareGPT + 99.95% Clip)",
            "calib": calib_good,
            "scheme": "w8a8_fp8_static",
            "clip": "p9995",
            "ignore": {"lm_head"},
            "export": None,
        },
        {
            "id": "3_smoothquant_a05_static",
            "short_label": "3. SmoothQuant (α=0.5)\n+ Static FP8 (MSE Clip)",
            "calib": calib_good,
            "scheme": "w8a8_fp8_smoothquant",
            "clip": "mse",
            "ignore": {"lm_head"},
            "export": None,
        },
        {
            "id": "4_dynamic_per_channel_token",
            "short_label": "4. Per-Channel W +\nDynamic Per-Token FP8",
            "calib": calib_good,
            "scheme": "w8a8_fp8_dynamic",
            "clip": "absmax",
            "ignore": {"lm_head"},
            "export": PROJECT / "models/Qwen3-4B-W8A8-FP8-Dynamic",
        },
        {
            "id": "5_dynamic_mixed_top4_fallback",
            "short_label": "5. Dynamic FP8 +\nTop-4 down_proj BF16 Fallback",
            "calib": calib_good,
            "scheme": "w8a8_fp8_dynamic",
            "clip": "absmax",
            "ignore": {"lm_head", *top4_sensitive_down},
            "export": PROJECT / "models/Qwen3-4B-W8A8-FP8-Mixed",
        },
    ]

    ablation_results = []
    for cfg in ablations:
        print(f"Evaluating PTQ config: {cfg['id']} ...")
        res = streaming_layer_pass(
            model_dir=model_dir,
            calib_batches=cfg["calib"],
            eval_batches=eval_batches,
            device=device,
            scheme=cfg["scheme"],
            act_clip_mode=cfg["clip"],
            smooth_alpha=0.5,
            ignored_layers=cfg["ignore"],
            collect_sensitivity=False,
            export_dir=cfg["export"],
        )
        metrics = compute_3tier_metrics(ref_logits, res["logits"], eval_batches)
        print(f"  -> {cfg['id']}: {json.dumps(metrics)}")
        ablation_results.append(
            {
                "id": cfg["id"],
                "short_label": cfg["short_label"],
                "scheme": cfg["scheme"],
                "clip": cfg["clip"],
                "ignored_layers": sorted(cfg["ignore"]),
                "exported_model": str(cfg["export"]) if cfg["export"] else None,
                "metrics": metrics,
            }
        )

    # Create matching workload directories for exported Qwen3-4B models (both synthetic and real ShareGPT!)
    for model_name, tag in [
        ("Qwen3-4B-W8A8-FP8-Dynamic", "qwen3_4b_fp8_dynamic"),
        ("Qwen3-4B-W8A8-FP8-Mixed", "qwen3_4b_fp8_mixed"),
    ]:
        create_matching_workload_dir(
            PROJECT / "experiments/week02/workloads/qwen3_4b",
            PROJECT / f"experiments/week08/workloads/{tag}_synth",
            PROJECT / f"models/{model_name}",
        )
        create_matching_workload_dir(
            PROJECT / "experiments/qq/workloads/sharegpt_1000",
            PROJECT / f"experiments/week08/workloads/{tag}_sharegpt",
            PROJECT / f"models/{model_name}",
        )

    plot_sensitivity_and_pareto(
        sensitivity,
        ablation_results,
        PROJECT / "experiments/week08/figures/layer_sensitivity_heatmap.png",
    )

    out_json = PROJECT / "experiments/week08/results/qwen3_4b_ptq_calibration_study.json"
    out_json.write_text(
        json.dumps(
            {
                "model": str(model_dir),
                "top4_sensitive_down_proj": top4_sensitive_down,
                "ablations": ablation_results,
                "layer_sensitivity": sensitivity,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved Qwen3-4B PTQ calibration study to {out_json}")


def run_qwen3_large_export(args: argparse.Namespace, model_size: str) -> None:
    device = torch.device("cuda:0")
    model_dir = (PROJECT / f"models/Qwen3-{model_size}").resolve()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)

    calib_good = build_token_batches(tokenizer, "sharegpt_matched", num_samples=32, seq_len=512, split="calib")
    eval_batches = build_token_batches(tokenizer, "sharegpt_matched", num_samples=16, seq_len=512, split="eval")

    print(f"Running Qwen3-{model_size} BF16 streaming reference and sensitivity scan...")
    ref_out = streaming_layer_pass(
        model_dir=model_dir,
        calib_batches=calib_good,
        eval_batches=eval_batches,
        device=device,
        scheme="bf16",
        collect_sensitivity=True,
    )
    ranked_down = sorted(
        ref_out["sensitivity"],
        key=lambda r: r["sublayers"]["mlp.down_proj"]["static_fp8_rel_l2_err"],
        reverse=True,
    )
    top2_sensitive_down = [f"model.layers.{r['layer']}.mlp.down_proj" for r in ranked_down[:2]]
    print(f"Qwen3-{model_size} Top-2 most sensitive down_proj layers: {top2_sensitive_down}")

    export_path = PROJECT / f"models/Qwen3-{model_size}-W8A8-FP8-Dynamic"
    print(f"Quantizing and exporting Qwen3-{model_size} -> {export_path} ...")
    q_out = streaming_layer_pass(
        model_dir=model_dir,
        calib_batches=calib_good,
        eval_batches=eval_batches,
        device=device,
        scheme="w8a8_fp8_dynamic",
        act_clip_mode="absmax",
        ignored_layers={"lm_head", *top2_sensitive_down},
        collect_sensitivity=False,
        export_dir=export_path,
    )
    metrics = compute_3tier_metrics(ref_out["logits"], q_out["logits"], eval_batches)
    print(f"Qwen3-{model_size} W8A8-FP8-Dynamic (Mixed Top-2 Fallback) metrics: {json.dumps(metrics)}")

    create_matching_workload_dir(
        PROJECT / f"experiments/week06/workloads/sharegpt_qwen3_{model_size.lower()}",
        PROJECT / f"experiments/week08/workloads/sharegpt_qwen3_{model_size.lower()}_fp8",
        export_path,
    )

    out_json = PROJECT / f"experiments/week08/results/qwen3_{model_size.lower()}_ptq_export.json"
    out_json.write_text(
        json.dumps(
            {
                "base_model": str(model_dir),
                "exported_model": str(export_path),
                "ignored_layers": sorted({"lm_head", *top2_sensitive_down}),
                "metrics": metrics,
                "layer_sensitivity": ref_out["sensitivity"],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved Qwen3-{model_size} PTQ report to {out_json}")


def run_qwen3_w4_study(args: argparse.Namespace, model_size: str) -> None:
    device = torch.device("cuda:0")
    model_dir = (PROJECT / f"models/Qwen3-{model_size}").resolve()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    calib = build_token_batches(tokenizer, "sharegpt_matched", num_samples=4, seq_len=256, split="calib")
    eval_batches = build_token_batches(tokenizer, "sharegpt_matched", num_samples=16, seq_len=512, split="eval")
    ref = streaming_layer_pass(model_dir, calib, eval_batches, device, "bf16")
    rows = []
    for group_size in (int(value) for value in args.w4_groups.split(",")):
        quant = streaming_layer_pass(
            model_dir, calib, eval_batches, device, "w4a16_rtn",
            w4_group_size=group_size,
        )
        metrics = compute_3tier_metrics(ref["logits"], quant["logits"], eval_batches)
        row = {"group_size": group_size, "algorithm": "groupwise_symmetric_rtn",
               "checkpoint": str(PROJECT / f"models/Qwen3-{model_size}-W4A16-RTN-G{group_size}"),
               "metrics": metrics}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    out = PROJECT / f"experiments/week08/results/qwen3_{model_size.lower()}_w4a16_rtn_study.json"
    out.write_text(json.dumps({"base_model": str(model_dir), "calib_count": len(calib),
                               "eval_count": len(eval_batches), "variants": rows},
                              indent=2, ensure_ascii=False) + "\n")
    print(f"Saved {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("4b_study", "8b_export", "14b_export",
                                           "8b_w4_study", "14b_w4_study"), required=True)
    parser.add_argument("--w4-groups", default="128,64",
                        help="Comma-separated group sizes for W4A16 RTN accuracy study")
    args = parser.parse_args()
    if args.task == "4b_study":
        run_qwen3_4b_study(args)
    elif args.task.endswith("_w4_study"):
        run_qwen3_w4_study(args, "8B" if args.task.startswith("8b") else "14B")
    else:
        run_qwen3_large_export(args, "8B" if args.task == "8b_export" else "14B")


if __name__ == "__main__":
    main()
