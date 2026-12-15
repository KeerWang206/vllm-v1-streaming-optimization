# 复现指南

## 1. 固定源码与环境

在仓库根目录执行：

```bash
python3 scripts/setup_source.py
```

目标目录为 `vllm_source/`；脚本从 vLLM v0.11.0 固定提交依次应用 CUDA 融合、DP 路由和短 Prefill 三个可审阅补丁，不修改上游分支。先安装 Python 3.12、CUDA Toolkit 12.6、GCC/G++ 11、与 cu126 匹配的 PyTorch，以及 vLLM v0.11.0 的编译依赖。原机的完整版本及 CUTLASS/FlashAttention/FlashMLA 来源与 SHA-256 见 [构建来源](../configs/build_sources.txt)；Transformers 固定为 4.55.2（[约束文件](../configs/constraints-cu126.txt)）。原机驱动为 560.35.03；不要把 `nvidia-smi` 显示的 CUDA 兼容上限当作 `nvcc` 版本。

原机用 `uv` 在源码目录创建 `.venv`，并设置：

```bash
export CUDA_HOME=/usr/local/cuda-12.6
export CC=/usr/bin/gcc-11
export CXX=/usr/bin/g++-11
export NVCC_CCBIN=/usr/bin/g++-11
export CUDAHOSTCXX=/usr/bin/g++-11
export TORCH_CUDA_ARCH_LIST=8.9
export VLLM_TARGET_DEVICE=cuda
uv venv --python 3.12 vllm_source/.venv
uv pip install --python vllm_source/.venv/bin/python --constraint configs/constraints-cu126.txt -e ./vllm_source --torch-backend=cu126
vllm_source/.venv/bin/python tools/kernels/build.py
```

如编译时自动抓取依赖失败，按构建来源中的固定归档在本地准备并设置 `VLLM_CUTLASS_SRC_DIR`、`VLLM_FLASH_ATTN_SRC_DIR` 和 `FLASH_MLA_SRC_DIR`。CUDA 扩展构建脚本会在源码目录生成 `_qwen3_fused_C.so`；该二进制不进 Git。

## 2. 模型与数据

把官方 Qwen3 权重放入 `models/Qwen3-4B`、`models/Qwen3-8B`、`models/Qwen3-14B`。原测量固定 revision：4B `1cfa9a7208912126459214e8b04321603b3df60c`、8B `b968826d9c46dd6066d109eabc6255188de91218`、14B `40c069824f4251a91eefaf281ebe4c544efd3e18`。8B/14B 原始权重分片校验文件位于 [模型哈希目录](../configs/weights/)。

量化导出示例：

```bash
vllm_source/.venv/bin/python tools/quantization/quantize_qwen3.py --task 14b_export
```

脚本需要 `data/source/sharegpt_1000_source.jsonl`，其原始 SHA-256 为 `c23a769a19085deec118f5113268d13c55920f173563c63cb815cde530012e9b`。该原始文本文件和模型权重不随仓库分发；已固定生成的服务压测负载与各自哈希包含在 `data/workloads/`。GSM8K test 全集位于 [数据集](../data/datasets/gsm8k_test.jsonl)。

## 3. 定向验证

CPU 定向测试（需要 `models/Qwen3-0.6B` 供调度器配置读取）：

```bash
export PYTHONPATH="$PWD/vllm_source"
export VLLM_TEST_MODEL="$PWD/models/Qwen3-0.6B"
vllm_source/.venv/bin/python -m pytest -q tests/routing/test_dp_prefix_router_cpu.py tests/scheduling/test_bounded_short_prefill_cpu.py
```

融合算子的 GPU 单测：

```bash
vllm_source/.venv/bin/python -m pytest -q tests/kernels/test_qwen3_fused_kernels.py tests/kernels/test_qwen3_deep_fused_kernels.py
```

压测入口使用同一个[服务运行器](../tools/benchmark/serve.py)，保存请求级结果、Prometheus 前后快照、GPU 快照与审计 JSON。先用 `--dry-run` 确认模型、负载和参数；实际 GPU 运行经[运行记录器](../tools/benchmark/log_run.py)保存命令、版本和 GPU 前后状态。针对三个主张的执行脚本分别为 [FP8/KV](../tools/quantization/run_fp8_kv_matrix.py)、[DP4 前缀路由](../tools/routing/run_prefix_router.py)、[异步短优先](../tools/scheduling/run_async_priority.py)；四卡拓扑入口为[拓扑矩阵](../tools/benchmark/topology_matrix.py)。这些脚本会占用指定 GPU 并运行多臂测量，启动前检查源码、模型目录、GPU 空闲状态、工作负载哈希和端口。新结果统一写入不提交的 `artifacts/`。

## 4. 指标审计

`vllm bench serve` 的默认 `request_goodput` 不等同于本项目逐请求最差 ITL 判定。运行器记录每条请求的 TTFT、完整 ITL 序列和错误，再计算严格流式 SLO Goodput；[审计脚本](../tools/benchmark/audit.py)核查完成数、错误、输出长度、抢占及聚合结果。所有比较应保持请求集、到达种子、预算、精度、拓扑和卡位一致；跨精度/拓扑结果仅表示部署端点。
