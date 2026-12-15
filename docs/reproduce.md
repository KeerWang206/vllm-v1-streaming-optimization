# 复现指南

## 1. 固定源码与环境

在仓库根目录执行：

```bash
python3 scripts/setup_source.py
```

目标目录为 `vllm-cu126-quant-kernel/`；脚本从 vLLM v0.11.0 固定提交应用两个可审阅补丁，不修改上游分支。先安装 Python 3.12、CUDA Toolkit 12.6、GCC/G++ 11、与 cu126 匹配的 PyTorch，以及 vLLM v0.11.0 的编译依赖。原机的完整版本及 CUTLASS/FlashAttention/FlashMLA 来源与 SHA-256 见 [构建来源](../experiments/week01/env/build_sources.txt)；Transformers 固定为 4.55.2（[约束文件](../experiments/week01/env/constraints-cu126.txt)）。原机驱动为 560.35.03；不要把 `nvidia-smi` 显示的 CUDA 兼容上限当作 `nvcc` 版本。

原机用 `uv` 在源码目录创建 `.venv`，并设置：

```bash
export CUDA_HOME=/usr/local/cuda-12.6
export CC=/usr/bin/gcc-11
export CXX=/usr/bin/g++-11
export NVCC_CCBIN=/usr/bin/g++-11
export CUDAHOSTCXX=/usr/bin/g++-11
export TORCH_CUDA_ARCH_LIST=8.9
export VLLM_TARGET_DEVICE=cuda
uv venv --python 3.12 vllm-cu126-quant-kernel/.venv
uv pip install --python vllm-cu126-quant-kernel/.venv/bin/python --constraint experiments/week01/env/constraints-cu126.txt -e ./vllm-cu126-quant-kernel --torch-backend=cu126
vllm-cu126-quant-kernel/.venv/bin/python experiments/week08/build_qwen3_fused_ext.py
```

如编译时自动抓取依赖失败，按构建来源中的固定归档在本地准备并设置 `VLLM_CUTLASS_SRC_DIR`、`VLLM_FLASH_ATTN_SRC_DIR` 和 `FLASH_MLA_SRC_DIR`。CUDA 扩展构建脚本会在源码目录生成 `_qwen3_fused_C.so`；该二进制不进 Git。

## 2. 模型与数据

把官方 Qwen3 权重放入 `models/Qwen3-4B`、`models/Qwen3-8B`、`models/Qwen3-14B`。原实验固定 revision：4B `1cfa9a7208912126459214e8b04321603b3df60c`、8B `b968826d9c46dd6066d109eabc6255188de91218`、14B `40c069824f4251a91eefaf281ebe4c544efd3e18`。8B/14B 原始权重分片校验文件位于 [week06](../experiments/week06/)。

量化导出示例：

```bash
vllm-cu126-quant-kernel/.venv/bin/python experiments/week08/quant_eval_and_calibrate.py --task 14b_export --help
```

脚本需要 `experiments/qq/datasets/sharegpt_1000_source.jsonl`，其原始 SHA-256 为 `c23a769a19085deec118f5113268d13c55920f173563c63cb815cde530012e9b`。该原始文本文件和模型权重不随仓库分发；已固定生成的服务压测负载与各自哈希包含在 `experiments/*/workloads/`。GSM8K test 全集位于 [数据集](../experiments/week08/datasets/gsm8k_test.jsonl)。

## 3. 定向验证

CPU 定向测试（需要 `models/Qwen3-0.6B` 供调度器配置读取）：

```bash
export PYTHONPATH="$PWD/vllm-cu126-quant-kernel"
export VLLM_TEST_MODEL="$PWD/models/Qwen3-0.6B"
vllm-cu126-quant-kernel/.venv/bin/python -m pytest -q experiments/week08/test_dp_prefix_router_cpu.py experiments/week05/test_bounded_short_prefill_cpu.py
```

融合算子的 GPU 单测：

```bash
vllm-cu126-quant-kernel/.venv/bin/python -m pytest -q experiments/week08/test_qwen3_fused_kernels.py experiments/week08/test_qwen3_deep_fused_kernels.py
```

压测入口使用同一个[基线运行器](../experiments/week02/run_single_gpu_baseline.py)，保存请求级结果、Prometheus 前后快照、GPU 快照与审计 JSON。先用 `--dry-run` 确认模型、负载和参数；实际 GPU 运行遵守[实验记录](../experiments/run_logged.py)的 `--name`、`--question`、`--why`、`--config` 封装。针对三个主张的执行脚本分别为 [FP8/KV](../experiments/week08/run_fp8_only_closure_suite.py)、[DP4 前缀路由](../experiments/week08/run_dp_prefix_router_abba.py)、[异步短优先](../experiments/week05/run_async_priority_validation.py)。四卡拓扑脚本位于 [week06](../experiments/week06/run_four_gpu_matrix.py)。这些脚本会占用指定 GPU 并运行多臂实验，正式复现前检查源码、模型目录、GPU 空闲状态、工作负载哈希和端口。

## 4. 指标审计

`vllm bench serve` 的默认 `request_goodput` 不等同于本项目逐请求最差 ITL 判定。运行器记录每条请求的 TTFT、完整 ITL 序列和错误，再计算严格流式 SLO Goodput；[审计脚本](../experiments/audit_benchmark_matrix.py)核查完成数、错误、输出长度、抢占及聚合结果。所有比较应保持请求集、到达种子、预算、精度、拓扑和卡位一致；跨精度/拓扑结果仅表示部署端点。
