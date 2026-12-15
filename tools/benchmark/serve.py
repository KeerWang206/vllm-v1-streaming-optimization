#!/usr/bin/env python3
"""Run repeatable single-GPU vLLM serving baselines from a local model."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener


PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT / "vllm_source"
PYTHON = SOURCE / ".venv/bin/python"
MODEL_NAME = "research-baseline"
LOCAL_HTTP = build_opener(ProxyHandler({}))


def run_capture(command: list[str]) -> str:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {command}\n{result.stderr}")
    return result.stdout


def gpu_snapshot(path: Path) -> str:
    output = run_capture([
        "nvidia-smi",
        "--query-gpu=index,name,pci.bus_id,memory.used,memory.free,utilization.gpu,driver_version",
        "--format=csv,noheader,nounits",
    ])
    path.write_text(output, encoding="utf-8")
    return output


def preemption_snapshot(port: int, path: Path) -> float | None:
    with LOCAL_HTTP.open(f"http://127.0.0.1:{port}/metrics", timeout=10) as response:
        output = response.read().decode("utf-8")
    path.write_text(output, encoding="utf-8")
    values = []
    for line in output.splitlines():
        if line.startswith("vllm:num_preemptions_total{") or line.startswith(
            "vllm:num_preemptions_total "
        ):
            values.append(float(line.rsplit(" ", 1)[-1]))
    return sum(values) if values else None


def check_port(port: int) -> None:
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))


def wait_ready(port: int, process: subprocess.Popen, timeout: int = 240) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM server exited with code {process.returncode}")
        try:
            with LOCAL_HTTP.open(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                if response.status == 200:
                    return
        except (OSError, URLError):
            pass
        time.sleep(2)
    raise TimeoutError(f"vLLM server did not become healthy within {timeout}s")


def warmup(port: int) -> None:
    payload = json.dumps({
        "model": MODEL_NAME, "prompt": "Summarize this short note.",
        "max_tokens": 8, "temperature": 0, "ignore_eos": True,
    }).encode()
    request = Request(
        f"http://127.0.0.1:{port}/v1/completions", data=payload,
        headers={"Content-Type": "application/json"},
    )
    with LOCAL_HTTP.open(request, timeout=120) as response:
        result = json.load(response)
    if not result.get("choices"):
        raise RuntimeError(f"Warmup returned no choices: {result}")


def stop_server(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True, help="Physical nvidia-smi GPU index")
    parser.add_argument("--gpus", help="Comma-separated physical GPU indices for TP x PP x DP; defaults to --gpu")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--pipeline-parallel-size", type=int, default=1)
    parser.add_argument("--data-parallel-size", type=int, default=1)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--quantization", choices=("awq", "awq_marlin", "gptq", "gptq_marlin"))
    parser.add_argument("--dtype", choices=("auto", "half", "bfloat16"), default="auto")
    parser.add_argument("--source-dir", type=Path, default=SOURCE,
                        help="vLLM source worktree; defaults to the cu126 research tree")
    parser.add_argument("--workload-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--budgets", default="default,512,1024,4096")
    parser.add_argument("--rates", default="1.0")
    parser.add_argument("--arrival-seed", type=int, default=42,
                        help="Benchmark arrival-order seed; default matches earlier experiments")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-seqs", type=int, default=32)
    parser.add_argument("--client-max-concurrency", type=int,
                        help="Load-generator concurrency; defaults to max-seqs")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--kv-cache-dtype", choices=("auto", "fp8", "fp8_e4m3",
                                                    "fp8_e5m2"), default="auto")
    parser.add_argument("--calculate-kv-scales", action="store_true")
    parser.add_argument("--speculative-model", type=Path,
                        help="Optional local draft model for speculative decoding")
    parser.add_argument("--num-speculative-tokens", type=int, default=3)
    parser.add_argument("--async-scheduling", action="store_true",
                        help="Use V1 async scheduling when supported")
    parser.add_argument("--experimental-async-pp", action="store_true",
                        help="Enable the PP2 x TP1 async control in the isolated research worktree")
    parser.add_argument("--dp-work-aware", action="store_true",
                        help="Enable opt-in prompt-work-aware V1 DP load balancing")
    parser.add_argument("--dp-prefix-aware", action="store_true",
                        help="Enable opt-in prefix-cache-aware + prompt-work V1 DP load balancing")
    parser.add_argument("--enable-prefix-caching", action="store_true",
                        help="Enable native V1 prefix caching for repeated-prefix workloads")
    parser.add_argument("--max-initial-used-mib", type=int, default=512)
    parser.add_argument("--ttft-slo-ms", type=float, required=True)
    parser.add_argument("--tpot-slo-ms", type=float, required=True)
    parser.add_argument("--itl-slo-ms", type=float,
                        help="Optional per-request max inter-token gap SLO")
    parser.add_argument("--profile-mixed", action="store_true",
                        help="Capture a Torch Profiler trace for one mixed run; not for timing claims")
    parser.add_argument("--experimental-dynamic-budget", action="store_true",
                        help="Enable the opt-in research budget controller")
    parser.add_argument("--experimental-feedback", action="store_true",
                        help="Enable EMA feedback with the dynamic controller")
    parser.add_argument("--cost-aware-slo", action="store_true")
    parser.add_argument("--cost-profile-path", type=Path)
    parser.add_argument("--cost-feedback", action="store_true")
    parser.add_argument("--cost-fallback-budget", type=int, default=512)
    parser.add_argument("--phase-decode-budget", type=int, default=0,
                        help="Use this budget when any request is decoding; full budget otherwise")
    parser.add_argument("--phase-multi-decode-budget", type=int, default=0,
                        help="Optional lower budget when at least two requests decode")
    parser.add_argument("--short-prefill-priority-threshold", type=int,
                        default=0, help="Bounded FCFS lookahead for prompts at most this many tokens")
    parser.add_argument("--short-prefill-max-bypass-ms", type=float,
                        default=1000.0, help="Maximum age of a long prompt before it cannot be bypassed")
    parser.add_argument("--aged-srpt-lookahead", type=int, default=0,
                        help="Age-bounded shortest remaining Prefill queue window")
    parser.add_argument("--aged-srpt-max-bypass-ms", type=float,
                        default=1000.0)
    parser.add_argument("--prefix-locality-lookahead", type=int, default=0,
                        help="Inspect this many waiting requests for resident KV prefix hits")
    parser.add_argument("--prefix-locality-max-bypass-ms", type=float,
                        default=1000.0, help="Age after which the FCFS head cannot be bypassed")
    parser.add_argument("--long-prefill-token-threshold", type=int, default=0)
    parser.add_argument("--adaptive-long-prefill-threshold", action="store_true")
    parser.add_argument("--prefill-schedule-interval", type=int, default=1)
    parser.add_argument("--record-steps", action="store_true",
                        help="Write buffered per-step CPU and execution wall times")
    parser.add_argument("--trace-steps", action="store_true",
                        help="Add per-step NVTX IDs and EngineCore token timestamps; diagnostic only")
    parser.add_argument("--record-gpu-forward", action="store_true",
                        help="Calibration only: record CUDA-event Forward times")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Skip fully saved runs in an interrupted matrix")
    args = parser.parse_args()
    if args.gpu < 0 or args.repeats < 1 or args.max_model_len < 128:
        parser.error("gpu >= 0, repeats >= 1, max-model-len >= 128 required")
    if args.client_max_concurrency is not None and args.client_max_concurrency < 1:
        parser.error("client-max-concurrency must be positive")
    if args.arrival_seed < 0:
        parser.error("arrival-seed must be nonnegative")
    if args.dp_work_aware and (args.data_parallel_size < 2
                               or not args.async_scheduling):
        parser.error("dp-work-aware requires async data-parallel-size >= 2")
    if args.experimental_async_pp:
        if (not args.async_scheduling or args.pipeline_parallel_size != 2
                or args.tensor_parallel_size != 1):
            parser.error("experimental async PP requires --async-scheduling, PP2 and TP1")
    elif args.pipeline_parallel_size > 1 and args.async_scheduling:
        parser.error("this vLLM version requires --experimental-async-pp for async PP")
    args.gpus = [int(value) for value in (args.gpus or str(args.gpu)).split(",")]
    if (args.tensor_parallel_size < 1 or args.pipeline_parallel_size < 1
            or args.data_parallel_size < 1
            or args.tensor_parallel_size * args.pipeline_parallel_size
            * args.data_parallel_size != len(args.gpus)
            or args.gpu != args.gpus[0]
            or len(set(args.gpus)) != len(args.gpus) or any(g < 0 for g in args.gpus)):
        parser.error("--gpus must start with --gpu and contain exactly TP x PP x DP distinct nonnegative indices")
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("gpu-memory-utilization must be in (0, 1]")
    if args.calculate_kv_scales and not args.kv_cache_dtype.startswith("fp8"):
        parser.error("calculate-kv-scales requires an fp8 KV cache dtype")
    if args.speculative_model:
        args.speculative_model = args.speculative_model.resolve()
        if (not (args.speculative_model / "config.json").is_file()
                or not any(args.speculative_model.glob("*.safetensors"))
                or args.num_speculative_tokens < 1):
            parser.error("speculative-model needs local weights and num-speculative-tokens >= 1")
    if args.ttft_slo_ms <= 0 or args.tpot_slo_ms <= 0:
        parser.error("SLO values must be positive")
    if args.itl_slo_ms is not None and args.itl_slo_ms <= 0:
        parser.error("itl-slo-ms must be positive")
    args.budgets = [value.strip() for value in args.budgets.split(",")]
    if not args.budgets or any(v != "default" and (not v.isdigit() or int(v) < args.max_seqs) for v in args.budgets):
        parser.error("budgets must be comma-separated 'default' or integers >= max-seqs")
    args.rates = [float(value) for value in args.rates.split(",")]
    if any(rate <= 0 for rate in args.rates):
        parser.error("all request rates must be positive")
    if args.profile_mixed and (len(args.budgets) != 1 or len(args.rates) != 1 or args.repeats != 1):
        parser.error("--profile-mixed requires one budget, one rate, and one repeat")
    if args.experimental_feedback and not args.experimental_dynamic_budget:
        parser.error("--experimental-feedback requires --experimental-dynamic-budget")
    if args.trace_steps and not args.record_steps:
        parser.error("--trace-steps requires --record-steps")
    if args.cost_aware_slo:
        if not args.cost_profile_path or not args.cost_profile_path.is_file():
            parser.error("--cost-aware-slo requires an existing --cost-profile-path")
        if args.experimental_dynamic_budget:
            parser.error("Cost-aware SLO conflicts with experimental dynamic budget")
        if args.cost_fallback_budget <= 0:
            parser.error("cost-fallback-budget must be positive")
        args.cost_profile_path = args.cost_profile_path.resolve()
    elif args.cost_feedback:
        parser.error("--cost-feedback requires --cost-aware-slo")
    if args.phase_decode_budget:
        if (args.phase_decode_budget < args.max_seqs
                or any(value != "default" and
                       args.phase_decode_budget > int(value)
                       for value in args.budgets)):
            parser.error("phase-decode-budget must be between max-seqs and every budget")
        if args.cost_aware_slo or args.experimental_dynamic_budget:
            parser.error("phase-decode-budget conflicts with other budget controllers")
    if args.phase_multi_decode_budget:
        if not (args.max_seqs <= args.phase_multi_decode_budget <=
                args.phase_decode_budget):
            parser.error("phase-multi-decode-budget must be between max-seqs and phase-decode-budget")
    if args.short_prefill_priority_threshold:
        if (args.short_prefill_priority_threshold < 0 or
                args.short_prefill_max_bypass_ms <= 0):
            parser.error("short prefill threshold and bypass age must be positive")
        if args.cost_aware_slo or args.experimental_dynamic_budget:
            parser.error("short prefill priority conflicts with other budget controllers")
    if args.aged_srpt_lookahead:
        if (args.aged_srpt_lookahead < 2 or args.aged_srpt_max_bypass_ms <= 0
                or args.short_prefill_priority_threshold or args.cost_aware_slo
                or args.experimental_dynamic_budget):
            parser.error("aged SRPT requires lookahead >= 2, positive age, "
                         "and no other queue controller")
    if args.prefix_locality_lookahead:
        if (args.prefix_locality_lookahead < 2
                or args.prefix_locality_max_bypass_ms <= 0
                or not args.enable_prefix_caching
                or args.short_prefill_priority_threshold
                or args.cost_aware_slo):
            parser.error("prefix locality requires lookahead >= 2, prefix caching, "
                         "positive bypass age, and no other queue controller")
    if args.async_scheduling and (args.cost_aware_slo or
                                  args.experimental_dynamic_budget or
                                  args.speculative_model):
        parser.error("async scheduling conflicts with these experimental controllers or draft speculation")
    if args.long_prefill_token_threshold < 0 or args.prefill_schedule_interval < 1:
        parser.error("prefill threshold must be >= 0 and interval must be >= 1")
    if args.adaptive_long_prefill_threshold and args.long_prefill_token_threshold == 0:
        parser.error("adaptive threshold requires a nonzero fixed threshold")
    if (args.prefill_schedule_interval > 1 and
            (args.tensor_parallel_size != 1 or args.data_parallel_size != 1)):
        parser.error("experimental interval currently supports only one GPU")
    args.source_dir = args.source_dir.resolve()
    # The bench subprocess runs in a different source worktree. Keep every
    # output path absolute so its --result-dir points to this experiment.
    args.output_dir = args.output_dir.resolve()
    if not (args.source_dir / "vllm/v1/core/sched/scheduler.py").is_file():
        parser.error("source-dir must contain vLLM V1 scheduler source")
    return args


def validate_workloads(args: argparse.Namespace) -> tuple[dict, dict[str, Path]]:
    model = args.model.resolve()
    if not (model / "config.json").is_file() or not any(model.glob("*.safetensors")):
        raise FileNotFoundError(f"Model weights or config missing: {model}")
    index_path = model / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        missing = sorted({name for name in index["weight_map"].values()
                          if not (model / name).is_file()})
        if missing:
            raise FileNotFoundError(f"Model weight shards missing: {missing}")
    manifest = json.loads((args.workload_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest_model = Path(manifest["model"])
    if not manifest_model.is_absolute():
        manifest_model = PROJECT / manifest_model
    if manifest_model.resolve() != model:
        raise ValueError("Workload tokenizer/model differs from the serving model")
    if manifest["datasets"]["mixed"]["prompt_tokens_max"] + manifest["output_tokens"] > args.max_model_len:
        raise ValueError("max-model-len is too small for the longest prompt and output")
    files = {}
    for name in ("short", "mixed"):
        path = args.workload_dir / f"{name}.jsonl"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != manifest["datasets"][name]["sha256"]:
            raise ValueError(f"Workload checksum changed: {path}")
        files[name] = path.resolve()
    return manifest, files


def main() -> int:
    args = parse_args()
    manifest, workloads = validate_workloads(args)
    if not PYTHON.is_file():
        raise FileNotFoundError(PYTHON)
    print(f"Validated model and workloads. Matrix: {len(args.budgets)} budgets x "
          f"{len(workloads)} workloads x {len(args.rates)} rates x {args.repeats} repeats", flush=True)
    if args.dry_run:
        print("Dry run only: no GPU check, server, or benchmark executed.")
        return 0

    check_port(args.port)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    old_summaries: list[dict] = []
    if args.resume:
        old_config_path = args.output_dir / "experiment_config.json"
        old_summary_path = args.output_dir / "summary.json"
        if not old_config_path.is_file() or not old_summary_path.is_file():
            raise FileNotFoundError("--resume requires existing config and summary")
        old_config = json.loads(old_config_path.read_text(encoding="utf-8"))
        current = {**vars(args), "source_dir": str(args.source_dir),
                   "model": str(args.model.resolve()),
                   "speculative_model": (str(args.speculative_model)
                                         if args.speculative_model else None),
                   "workload_dir": str(args.workload_dir.resolve()),
                   "output_dir": str(args.output_dir.resolve()), "manifest": manifest}
        mismatched = [key for key, value in old_config.items()
                      if key in current and key not in ("dry_run", "resume")
                      and value != current[key]]
        if mismatched:
            raise ValueError(f"Resume configuration differs: {mismatched}")
        old_summaries = json.loads(old_summary_path.read_text(encoding="utf-8"))
    before = gpu_snapshot(args.output_dir / "gpu_before_all.csv")
    rows = [row.strip().split(", ") for row in before.splitlines() if row.strip()]
    matches = [row for row in rows if int(row[0]) in args.gpus]
    if len(matches) != len(args.gpus):
        raise ValueError(f"GPU indices {args.gpus} not all found in nvidia-smi")
    for row in matches:
        if int(row[3]) > args.max_initial_used_mib:
            raise RuntimeError(f"GPU {row[0]} already uses {row[3]} MiB")

    driver_lib = PROJECT / "driver_lib"
    if not (driver_lib / "libcuda.so").exists():
        raise FileNotFoundError("Project-local driver_lib/libcuda.so is missing; run the existing smoke setup first")
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, args.gpus)), "VLLM_USE_V1": "1",
        "CUDA_HOME": "/usr/local/cuda-12.6", "CC": "/usr/bin/gcc-11",
        "LIBRARY_PATH": f"{driver_lib}:{env.get('LIBRARY_PATH', '')}",
        "LD_LIBRARY_PATH": f"{driver_lib}:{env.get('LD_LIBRARY_PATH', '')}",
        "PATH": f"/usr/local/cuda-12.6/bin:{env.get('PATH', '')}",
        "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
    })
    env["PYTHONPATH"] = f"{args.source_dir}:{env.get('PYTHONPATH', '')}"
    args.output_dir.joinpath("experiment_config.json").write_text(
        json.dumps({**vars(args), "source_dir": str(args.source_dir),
                    "model": str(args.model.resolve()),
                    "speculative_model": (str(args.speculative_model)
                                          if args.speculative_model else None),
                    "cost_profile_path": (str(args.cost_profile_path)
                                          if args.cost_profile_path else None),
                    "workload_dir": str(args.workload_dir.resolve()),
                    "output_dir": str(args.output_dir.resolve()),
                    "manifest": manifest}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summaries: list[dict] = old_summaries.copy()
    for budget in args.budgets:
        group_dir = args.output_dir / f"budget_{budget}"
        group_dir.mkdir(exist_ok=True)
        server_env = env.copy()
        if args.experimental_dynamic_budget:
            server_env["VLLM_EXPERIMENT_DYNAMIC_BUDGET"] = "1"
        if args.dp_work_aware:
            server_env["VLLM_EXPERIMENT_DP_WORK_ROUTER"] = "1"
        if args.dp_prefix_aware:
            server_env["VLLM_EXPERIMENT_DP_PREFIX_ROUTER"] = "1"
        if args.experimental_async_pp:
            server_env["VLLM_EXPERIMENT_ASYNC_PP"] = "1"
        if args.experimental_feedback:
            server_env["VLLM_EXPERIMENT_FEEDBACK"] = "1"
        if args.adaptive_long_prefill_threshold:
            server_env["VLLM_EXPERIMENT_ADAPTIVE_PREFILL_THRESHOLD"] = "1"
        if args.prefill_schedule_interval > 1:
            server_env["VLLM_EXPERIMENT_PREFILL_INTERVAL"] = str(
                args.prefill_schedule_interval)
        if args.record_steps:
            step_dir = group_dir / "step_logs"
            step_dir.mkdir(exist_ok=True)
            server_env["VLLM_EXPERIMENT_STEP_LOG"] = str(step_dir)
        if args.trace_steps:
            server_env["VLLM_EXPERIMENT_TRACE_STEPS"] = "1"
        if args.record_gpu_forward:
            gpu_step_dir = group_dir / "gpu_forward_logs"
            gpu_step_dir.mkdir(exist_ok=True)
            server_env["VLLM_EXPERIMENT_GPU_FORWARD_LOG"] = str(gpu_step_dir)
        if args.profile_mixed:
            trace_dir = group_dir / "torch_profiles"
            trace_dir.mkdir(exist_ok=True)
            server_env["VLLM_TORCH_PROFILER_DIR"] = str(trace_dir)
        command = [str(PYTHON), "-m", "vllm.entrypoints.cli.main", "serve",
                   str(args.model.resolve()), "--host", "127.0.0.1", "--port", str(args.port),
                   "--served-model-name", MODEL_NAME, "--max-model-len", str(args.max_model_len),
                   "--max-num-seqs", str(args.max_seqs), "--gpu-memory-utilization",
                   str(args.gpu_memory_utilization), "--enable-chunked-prefill",
                   ("--enable-prefix-caching" if args.enable_prefix_caching
                    else "--no-enable-prefix-caching"),
                   "--generation-config", "vllm"]
        if args.quantization:
            command += ["--quantization", args.quantization]
        if args.dtype != "auto":
            command += ["--dtype", args.dtype]
        if args.kv_cache_dtype != "auto":
            command += ["--kv-cache-dtype", args.kv_cache_dtype]
        if args.calculate_kv_scales:
            command += ["--calculate-kv-scales"]
        if args.speculative_model:
            command += ["--speculative-config", json.dumps({
                "model": str(args.speculative_model),
                "num_speculative_tokens": args.num_speculative_tokens,
            })]
        if args.async_scheduling:
            command += ["--async-scheduling"]
        command += ["--tensor-parallel-size", str(args.tensor_parallel_size)]
        if args.pipeline_parallel_size != 1:
            command += ["--pipeline-parallel-size", str(args.pipeline_parallel_size)]
        if args.data_parallel_size != 1:
            command += ["--data-parallel-size", str(args.data_parallel_size)]
        if budget != "default":
            command += ["--max-num-batched-tokens", budget]
        if args.cost_aware_slo:
            command += ["--cost-aware-slo-enabled", "--cost-aware-profile-path",
                        str(args.cost_profile_path), "--cost-aware-itl-slo-ms",
                        str(args.itl_slo_ms or args.tpot_slo_ms),
                        "--cost-aware-ttft-slo-ms", str(args.ttft_slo_ms),
                        "--cost-aware-static-fallback-budget",
                        str(args.cost_fallback_budget)]
            if args.cost_feedback:
                command += ["--cost-aware-feedback-enabled"]
        if args.phase_decode_budget:
            command += ["--phase-aware-decode-budget",
                        str(args.phase_decode_budget)]
            if args.phase_multi_decode_budget:
                command += ["--phase-aware-multi-decode-budget",
                            str(args.phase_multi_decode_budget)]
        if args.short_prefill_priority_threshold:
            command += ["--bounded-short-prefill-threshold",
                        str(args.short_prefill_priority_threshold),
                        "--bounded-short-prefill-max-bypass-ms",
                        str(args.short_prefill_max_bypass_ms)]
        if args.aged_srpt_lookahead:
            command += ["--aged-srpt-lookahead", str(args.aged_srpt_lookahead),
                        "--aged-srpt-max-bypass-ms",
                        str(args.aged_srpt_max_bypass_ms)]
        if args.prefix_locality_lookahead:
            command += ["--prefix-locality-lookahead",
                        str(args.prefix_locality_lookahead),
                        "--prefix-locality-max-bypass-ms",
                        str(args.prefix_locality_max_bypass_ms)]
        if args.long_prefill_token_threshold:
            command += ["--long-prefill-token-threshold",
                        str(args.long_prefill_token_threshold)]
        (group_dir / "server_command.json").write_text(json.dumps(command, indent=2) + "\n", encoding="utf-8")
        print(f"Starting budget={budget}", flush=True)
        server_log_path = group_dir / (f"server_resume_{int(time.time())}.log"
                                       if args.resume else "server.log")
        with server_log_path.open("w", encoding="utf-8") as server_log:
            server = subprocess.Popen(command, cwd=args.source_dir, env=server_env, stdout=server_log,
                                      stderr=subprocess.STDOUT, start_new_session=True)
            try:
                wait_ready(args.port, server)
                warmup(args.port)
                for workload_name, workload in workloads.items():
                    for rate in args.rates:
                        for repeat in range(1, args.repeats + 1):
                            run_dir = group_dir / f"{workload_name}_rate{rate:g}_rep{repeat}"
                            if args.resume and run_dir.exists():
                                prior = [row for row in summaries
                                         if row["result"] == str(run_dir / "result.json")]
                                required = ("result.json", "gpu_before.csv", "gpu_after.csv",
                                            "metrics_before.prom", "metrics_after.prom")
                                if len(prior) == 1 and all((run_dir / name).is_file()
                                                           for name in required):
                                    print(f"  skip saved {workload_name} rate={rate:g} "
                                          f"repeat={repeat}", flush=True)
                                    continue
                                raise RuntimeError(f"Partial run must be moved aside before resume: {run_dir}")
                            run_dir.mkdir(exist_ok=False)
                            gpu_snapshot(run_dir / "gpu_before.csv")
                            preemptions_before = preemption_snapshot(
                                args.port, run_dir / "metrics_before.prom")
                            bench = [str(PYTHON), "-m", "vllm.entrypoints.cli.main",
                                     "bench", "serve", "--backend", "openai", "--host",
                                     "127.0.0.1", "--port", str(args.port), "--model", MODEL_NAME,
                                     "--tokenizer", str(args.model.resolve()), "--dataset-name",
                                     "custom", "--dataset-path", str(workload),
                                     "--custom-skip-chat-template", "--custom-output-len",
                                     str(manifest["output_tokens"]), "--num-prompts",
                                     str(manifest["datasets"][workload_name]["count"]),
                                     "--no-oversample", "--request-rate", str(rate),
                                     "--max-concurrency", str(args.client_max_concurrency
                                                              or args.max_seqs),
                                     "--seed", str(args.arrival_seed),
                                     "--ignore-eos", "--temperature", "0", "--save-result", "--save-detailed",
                                     "--result-dir", str(run_dir), "--result-filename", "result.json",
                                     "--percentile-metrics", "ttft,tpot,itl,e2el",
                                     "--metric-percentiles", "50,95,99", "--goodput",
                                     f"ttft:{args.ttft_slo_ms}", f"tpot:{args.tpot_slo_ms}"]
                            if args.profile_mixed and workload_name == "mixed":
                                bench.append("--profile")
                            (run_dir / "bench_command.json").write_text(
                                json.dumps(bench, indent=2) + "\n", encoding="utf-8")
                            print(f"  {workload_name} rate={rate:g} repeat={repeat}", flush=True)
                            with (run_dir / "bench.log").open("w", encoding="utf-8") as log:
                                result = subprocess.run(bench, cwd=SOURCE, env=env, stdout=log,
                                                        stderr=subprocess.STDOUT, check=False)
                            gpu_snapshot(run_dir / "gpu_after.csv")
                            preemptions_after = preemption_snapshot(
                                args.port, run_dir / "metrics_after.prom")
                            if result.returncode:
                                raise RuntimeError(f"Benchmark failed; inspect {run_dir / 'bench.log'}")
                            metrics = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
                            expected = manifest["datasets"][workload_name]["count"]
                            if metrics.get("completed") != expected:
                                raise RuntimeError(f"Only {metrics.get('completed')}/{expected} requests completed in {run_dir}")
                            stream_goodput = None
                            if args.itl_slo_ms is not None:
                                ttfts = metrics["ttfts"]
                                itls = metrics["itls"]
                                errors = metrics["errors"]
                                if not (len(ttfts) == len(itls) == len(errors) == expected):
                                    raise RuntimeError(f"Detailed timing length mismatch in {run_dir}")
                                good = sum(
                                    not error and ttft * 1000 <= args.ttft_slo_ms
                                    and gaps and max(gaps) * 1000 <= args.itl_slo_ms
                                    for ttft, gaps, error in zip(ttfts, itls, errors)
                                )
                                stream_goodput = good / metrics["duration"]
                            summary = {"budget": budget, "workload": workload_name,
                                       "rate_req_s": rate, "repeat": repeat,
                                       "completed": metrics["completed"],
                                       "p99_itl_ms": metrics.get("p99_itl_ms"),
                                       "p99_ttft_ms": metrics.get("p99_ttft_ms"),
                                       "p99_tpot_ms": metrics.get("p99_tpot_ms"),
                                       "goodput_req_s": metrics.get("request_goodput"),
                                       "stream_slo_goodput_req_s": stream_goodput,
                                       "preemptions": (
                                           preemptions_after - preemptions_before
                                           if preemptions_before is not None
                                           and preemptions_after is not None else None),
                                       "result": str(run_dir / "result.json")}
                            summaries.append(summary)
                            (args.output_dir / "summary.json").write_text(
                                json.dumps(summaries, ensure_ascii=False, indent=2) + "\n",
                                encoding="utf-8",
                            )
            finally:
                stop_server(server)
    gpu_snapshot(args.output_dir / "gpu_after_all.csv")
    print(f"Completed {len(summaries)} benchmark runs; summary: {args.output_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
