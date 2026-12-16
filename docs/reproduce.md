# 复现指南

## 1. 固定源码与环境

在仓库根目录执行：

```bash
python3 scripts/setup_source.py
```

目标目录为 `vllm_source/`；脚本从 vLLM v0.11.0 固定提交依次应用 CUDA 融合、DP 路由和短 Prefill 三个补丁。先安装 Python 3.12、CUDA Toolkit 12.6、GCC/G++ 11、与 cu126 匹配的 PyTorch，以及 vLLM v0.11.0 的编译依赖。CUTLASS/FlashAttention/FlashMLA 的来源与 SHA-256 见[构建来源](../configs/build_sources.txt)；Transformers 版本见[约束文件](../configs/constraints-cu126.txt)。

用 `uv` 在源码目录创建 `.venv`，并设置：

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

把官方 Qwen3 权重放入 `models/Qwen3-4B`、`models/Qwen3-8B`、`models/Qwen3-14B`。对应的 revision 为：4B `1cfa9a7208912126459214e8b04321603b3df60c`、8B `b968826d9c46dd6066d109eabc6255188de91218`、14B `40c069824f4251a91eefaf281ebe4c544efd3e18`。8B/14B 权重分片可用[模型哈希目录](../configs/weights/)校验。

量化导出示例：

```bash
vllm_source/.venv/bin/python tools/quantization/quantize_qwen3.py --task 14b_export
```

脚本需要 `data/source/sharegpt_1000_source.jsonl`，SHA-256 为 `c23a769a19085deec118f5113268d13c55920f173563c63cb815cde530012e9b`。服务压测请求集及其哈希位于 `data/workloads/`。GSM8K test 数据位于[数据集](../data/datasets/gsm8k_test.jsonl)。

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

## 4. 运行各模块

先验证固定负载与命令参数：

```bash
python3 scripts/verify_assets.py
python3 tools/routing/run_prefix_router.py --dry-run
python3 tools/benchmark/topology_matrix.py --dry-run --output-dir /tmp/vllm-topology-check
```

准备好模型和空闲 GPU 后，在仓库根目录运行所需模块：

```bash
python3 tools/quantization/run_fp8_kv_matrix.py
python3 tools/routing/run_prefix_router.py
python3 tools/scheduling/run_async_priority.py
python3 tools/benchmark/topology_matrix.py --output-dir artifacts/topology/qwen3_8b
```

[FP8/KV 矩阵](../tools/quantization/run_fp8_kv_matrix.py)使用 GPU 0/1 和量化后的 14B；[DP4 路由](../tools/routing/run_prefix_router.py)使用 GPU 0–3 与 4B；[异步短 Prefill](../tools/scheduling/run_async_priority.py)使用 GPU 1 与 4B；[四卡拓扑](../tools/benchmark/topology_matrix.py)使用 GPU 0–3 与 8B。这些入口调用[服务运行器](../tools/benchmark/serve.py)保存请求级结果、Prometheus 与 GPU 快照，运行输出写入 `artifacts/`。

## 5. 指标审计

运行器记录每条请求的 TTFT、完整 ITL 序列和错误，并按 TTFT ≤ 2 s、逐 token ITL ≤ 100 ms 计算流式 SLO Goodput。[审计脚本](../tools/benchmark/audit.py)核查完成数、错误、输出长度、抢占和聚合结果。
