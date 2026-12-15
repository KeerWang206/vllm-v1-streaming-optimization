#!/usr/bin/env python3
"""Ahead-of-time builder for _qwen3_fused_C CUDA extension (sm_89, CUDA 12.6)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
VENV_BIN = PROJECT / "vllm-cu126-quant-kernel/.venv/bin"
os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-12.6")
os.environ.setdefault("CC", "/usr/bin/gcc-11")
os.environ.setdefault("CXX", "/usr/bin/g++-11")
os.environ.setdefault("NVCC_CCBIN", "/usr/bin/g++-11")
os.environ.setdefault("CUDAHOSTCXX", "/usr/bin/g++-11")
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
os.environ["PATH"] = f"{VENV_BIN}:/usr/local/cuda-12.6/bin:{os.environ.get('PATH', '')}"

from torch.utils.cpp_extension import load


def main() -> None:
    worktree = Path(__file__).resolve().parents[2] / "vllm-cu126-quant-kernel"
    src = worktree / "csrc/qwen3_fused_kernels.cu"
    build_dir = worktree / ".build_qwen3_fused"
    build_dir.mkdir(parents=True, exist_ok=True)

    load(
        name="_qwen3_fused_C",
        sources=[str(src)],
        build_directory=str(build_dir),
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++17",
            "--use_fast_math",
            "-gencode=arch=compute_89,code=sm_89",
        ],
        is_python_module=True,
        verbose=True,
    )
    target = worktree / "vllm/_qwen3_fused_C.so"
    so_files = sorted(build_dir.glob("_qwen3_fused_C*.so"))
    assert so_files, f"No built .so found in {build_dir}"
    shutil.copy2(so_files[0], target)
    print(f"Compiled shared object: {so_files[0]} -> {target}")


if __name__ == "__main__":
    main()
