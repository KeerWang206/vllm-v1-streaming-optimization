#!/usr/bin/env python3
"""Run an experiment and append an evidence-backed entry to the interview log."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "vllm-cu126-quant-kernel"
DEFAULT_JOURNAL = PROJECT_ROOT / "experiments" / "INTERVIEW_EXPERIMENT_LOG.md"
DEFAULT_RUNS_DIR = PROJECT_ROOT / "experiments" / "runs"
GPU_QUERY = [
    "nvidia-smi",
    "--query-gpu=index,name,pci.bus_id,memory.used,memory.free,utilization.gpu,driver_version",
    "--format=csv,noheader,nounits",
]


def capture(args: list[str], *, cwd: Path | None = None) -> str:
    try:
        result = subprocess.run(
            args, cwd=cwd, capture_output=True, text=True, timeout=20, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"UNAVAILABLE: {type(exc).__name__}: {exc}"
    output = (result.stdout + result.stderr).strip()
    return output if result.returncode == 0 else f"UNAVAILABLE (exit {result.returncode}): {output}"


def redact(value: str) -> str:
    value = re.sub(r"hf_[A-Za-z0-9]{20,}", "[REDACTED_HF_TOKEN]", value)
    value = re.sub(r"(?i)(--token(?:=|\s+))\S+", r"\1[REDACTED]", value)
    return value


def artifact_link(journal: Path, artifact: Path, label: str) -> str:
    relative = os.path.relpath(artifact, journal.parent).replace(os.sep, "/")
    return f"[{label}]({relative})"


def read_metrics(path: Path | None) -> tuple[dict[str, object], str | None]:
    if path is None:
        return {}, None
    if not path.is_file():
        return {}, f"指标文件不存在：{path}"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {}, f"指标文件无法读取：{exc}"
    metrics = data.get("metrics") if isinstance(data, dict) else None
    if not isinstance(metrics, dict):
        return {}, "指标 JSON 须包含对象字段 metrics"
    scalars = {k: v for k, v in metrics.items() if isinstance(v, (int, float, str, bool))}
    return scalars, None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="实验名称")
    parser.add_argument("--question", required=True, help="本次实验要回答的问题")
    parser.add_argument("--why", required=True, help="为什么采用该操作或配置")
    parser.add_argument("--expected", default="未预设", help="预期现象或判定门槛")
    parser.add_argument("--limitation", action="append", default=[], help="已知限制，可重复")
    parser.add_argument("--config", action="append", default=[], help="实验配置，格式 key=value，可重复")
    parser.add_argument("--metric", action="append", default=[], help="已核对指标，格式 key=value，可重复")
    parser.add_argument("--metrics-json", type=Path, help='命令生成的 JSON，格式 {"metrics":{"itl_p99_ms":12.3}}')
    parser.add_argument("--artifact", type=Path, action="append", default=[], help="其他原始结果路径，可重复")
    parser.add_argument("--workdir", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR,
                        help="vLLM worktree used for Git status and environment metadata")
    parser.add_argument("--journal", type=Path, default=DEFAULT_JOURNAL)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("command", nargs=argparse.REMAINDER, help="在 -- 后提供完整命令")
    args = parser.parse_args()
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    if not args.command:
        parser.error("请在 -- 后提供待运行命令")
    for item in args.config + args.metric:
        if "=" not in item or not item.split("=", 1)[0].strip():
            parser.error("--config 和 --metric 必须使用 key=value 格式")
    return args


def main() -> int:
    args = parse_args()
    workdir = args.workdir.resolve()
    source_dir = args.source_dir.resolve()
    journal = args.journal.resolve()
    runs_dir = args.runs_dir.resolve()
    if not workdir.is_dir():
        raise SystemExit(f"工作目录不存在：{workdir}")
    if not source_dir.is_dir():
        raise SystemExit(f"源码目录不存在：{source_dir}")

    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    name = redact(args.name)
    question = redact(args.question)
    why = redact(args.why)
    expected = redact(args.expected)
    limitations = [redact(item) for item in args.limitation]
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "experiment"
    run_id = f"{now:%Y%m%dT%H%M%S%f%z}_{slug[:48]}"
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    gpu_before = capture(GPU_QUERY)
    (run_dir / "gpu_before.csv").write_text(gpu_before + "\n", encoding="utf-8")
    git_sha = capture(["git", "rev-parse", "HEAD"], cwd=source_dir)
    git_branch = capture(["git", "branch", "--show-current"], cwd=source_dir)
    git_status = capture(["git", "status", "--short"], cwd=source_dir)
    (run_dir / "git_status.txt").write_text(git_status + "\n", encoding="utf-8")
    versions = capture(
        [
            str(source_dir / ".venv/bin/python"),
            "-c",
            "import importlib.metadata as m, json, torch; "
            "print(json.dumps({'python': __import__('sys').version.split()[0], "
            "'torch': torch.__version__, 'torch_cuda': torch.version.cuda, "
            "'vllm': m.version('vllm'), 'transformers': m.version('transformers')}))",
        ],
        cwd=source_dir,
    )
    command_text = redact(shlex.join(args.command))
    config = {redact(key): redact(value) for key, value in (item.split("=", 1) for item in args.config)}
    metrics_path = args.metrics_json
    if metrics_path is not None and not metrics_path.is_absolute():
        metrics_path = workdir / metrics_path
    metrics_before = None
    if metrics_path is not None and metrics_path.is_file():
        stat = metrics_path.stat()
        metrics_before = (stat.st_mtime_ns, stat.st_size)

    start = time.monotonic()
    returncode = 127
    try:
        with (run_dir / "stdout.log").open("wb") as output:
            try:
                process = subprocess.Popen(
                    args.command, cwd=workdir, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, start_new_session=True,
                )
            except OSError as exc:
                message = f"无法启动命令：{exc}\n".encode()
                output.write(message)
                sys.stdout.buffer.write(message)
            else:
                try:
                    assert process.stdout is not None
                    while chunk := process.stdout.read1(65536):
                        output.write(chunk)
                        sys.stdout.buffer.write(chunk)
                        sys.stdout.buffer.flush()
                    returncode = process.wait()
                except KeyboardInterrupt:
                    process.send_signal(signal.SIGINT)
                    returncode = process.wait()
    finally:
        elapsed = round(time.monotonic() - start, 3)
        gpu_after = capture(GPU_QUERY)
        (run_dir / "gpu_after.csv").write_text(gpu_after + "\n", encoding="utf-8")

        metrics, metrics_error = read_metrics(metrics_path)
        if metrics_path is not None and metrics_before is not None and metrics_path.is_file():
            stat = metrics_path.stat()
            if (stat.st_mtime_ns, stat.st_size) == metrics_before:
                metrics = {}
                metrics_error = "指标文件在本次运行中未更新，未采纳可能过期的数值"
        metrics = {
            redact(str(key)): redact(value) if isinstance(value, str) else value
            for key, value in metrics.items()
        }
        metrics.update(
            {redact(key): redact(value) for key, value in (item.split("=", 1) for item in args.metric)}
        )

        artifact_paths = []
        for path in args.artifact:
            artifact_paths.append((path if path.is_absolute() else workdir / path).resolve())
        if metrics_path is not None:
            artifact_paths.append(metrics_path.resolve())

        metadata = {
            "run_id": run_id,
            "time_asia_shanghai": now.isoformat(),
            "name": name,
            "question": question,
            "why": why,
            "expected": expected,
            "config": config,
            "limitations": limitations,
            "command": command_text,
            "workdir": str(workdir),
            "hostname": socket.gethostname(),
            "git_sha": git_sha,
            "git_branch": git_branch,
            "git_status": git_status,
            "versions": versions,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "未设置"),
            "cuda_home": os.environ.get("CUDA_HOME", "未设置"),
            "gpu_before": gpu_before,
            "gpu_after": gpu_after,
            "duration_seconds": elapsed,
            "exit_code": returncode,
            "metrics": metrics,
            "metrics_error": metrics_error,
            "artifacts": [str(path) for path in artifact_paths],
        }
        (run_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        journal.parent.mkdir(parents=True, exist_ok=True)
        with journal.open("a", encoding="utf-8") as file:
            fcntl.flock(file, fcntl.LOCK_EX)
            file.write(f"\n### {run_id} · {name}\n\n")
            file.write(f"- 时间：{now:%Y-%m-%d %H:%M:%S %Z}；状态：{'成功' if returncode == 0 else '失败'}（退出码 {returncode}）；耗时：{elapsed} 秒。\n")
            file.write(f"- 问题：{question}\n- 操作原因：{why}\n- 预期或门槛：{expected}\n")
            if config:
                file.write("- 实验配置：" + "; ".join(f"{k}={v}" for k, v in config.items()) + "。\n")
            file.write("- 命令：`" + command_text.replace("`", "\\`") + "`\n")
            file.write(f"- 条件：`{git_sha}`（{git_branch}）；CUDA_VISIBLE_DEVICES=`{metadata['cuda_visible_devices']}`；版本：`{versions}`。\n")
            file.write(f"- GPU 开始状态：{gpu_before.replace(chr(10), '; ')}。\n")
            if metrics:
                file.write("- 已记录指标：" + "; ".join(f"{k}={v}" for k, v in metrics.items()) + "。\n")
            else:
                file.write("- 已记录指标：无结构化指标；检查原始输出后再写结论。\n")
            if metrics_error:
                file.write(f"- 指标读取：{metrics_error}。\n")
            for limitation in limitations:
                file.write(f"- 限制：{limitation}\n")
            file.write("- 证据：" + "、".join(
                [
                    artifact_link(journal, run_dir / "metadata.json", "元数据"),
                    artifact_link(journal, run_dir / "stdout.log", "原始输出"),
                    artifact_link(journal, run_dir / "gpu_before.csv", "GPU 开始状态"),
                    artifact_link(journal, run_dir / "gpu_after.csv", "GPU 结束状态"),
                    artifact_link(journal, run_dir / "git_status.txt", "Git 状态"),
                ]
                + [artifact_link(journal, path, path.name) for path in artifact_paths if path.exists()]
            ) + "。\n")
            file.write("- 面试结论：待人工核对实验设计、对照组和重复次数。\n")
            fcntl.flock(file, fcntl.LOCK_UN)

        print(f"\n实验记录：{journal}\n原始证据：{run_dir}", file=sys.stderr)

    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
