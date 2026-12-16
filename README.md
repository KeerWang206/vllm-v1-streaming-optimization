# vLLM V1 流式推理协同优化

基于 **vLLM v0.11.0 V1** 的流式推理系统，面向 TTFT ≤ 2 s、逐 token ITL ≤ 100 ms 的服务目标，协同实现 FP8 量化、CUDA 算子融合、DP 前缀路由和异步调度。目标环境为 4× RTX 4090 D（`sm_89`，24 GiB/卡，无 GPU P2P）与 CUDA Toolkit 12.6。

运行时改动通过三个补丁接入固定的 vLLM 上游提交；量化、构建、路由、调度与压测入口按功能放在 `tools/`。固定负载放在 `data/workloads/`，运行输出写入 `artifacts/`。

## 主要实现

| 模块 | 实现 | 入口 |
| --- | --- | --- |
| 量化与 KV | 白盒激活离群值分析、动态 W8A8-FP8 导出、FP8 KV 精度与容量对照 | [量化脚本](tools/quantization/quantize_qwen3.py)、[FP8 KV 评估](tools/quantization/eval_fp8_kv.py) |
| CUDA 融合 | QK Norm + RoPE、SwiGLU + 动态 FP8、Add + RMSNorm + FP8、QKV + RoPE + Paged KV Write，共四条 CUDA 融合路径 | [源码补丁](patches/01_cuda_fusion.patch)、[构建脚本](tools/kernels/build.py) |
| DP4 路由 | 链式块哈希 LRU 前缀亲和、未命中 Prompt 债务、首 token/取消时撤销债务 | [源码补丁](patches/02_prefix_router.patch)、[对照脚本](tools/routing/run_prefix_router.py) |
| V1 异步调度 | 有年龄上限的短 Prefill 优先，保留 Decode 优先与长请求饥饿边界 | [源码补丁](patches/03_short_prefill.patch)、[对照脚本](tools/scheduling/run_async_priority.py) |

```mermaid
flowchart LR
    A[流式请求] --> R[前缀亲和 + Prompt 债务路由]
    R --> D[DP 副本]
    D --> S[V1 异步调度与 Chunked Prefill]
    S --> Q[动态 W8A8-FP8 Qwen3]
    Q --> K[四条 CUDA 融合路径 + FP8 KV]
```

## 仓库结构

```text
patches/             vLLM V1 运行时改动：CUDA、DP 路由、短 Prefill
tools/quantization/  FP8 校准导出、精度与 KV 容量评估
tools/kernels/       CUDA 扩展构建、微基准与 Trace
tools/routing/       前缀负载生成与 DP4 路由验证
tools/scheduling/    异步短 Prefill 验证与分析
tools/benchmark/     通用服务压测、指标审计与拓扑矩阵
data/workloads/      固定请求集及 SHA-256 manifest
configs/             构建依赖与模型权重哈希
tests/               路由、调度与 CUDA 算子测试
scripts/             源码重建与资源检查
```

运行时的数据流、补丁对应的 vLLM 文件和开关见[架构说明](docs/architecture.md)。

## 复现

以下命令均在仓库根目录执行。

### 1. 准备源码与环境

安装 Python 3.12、CUDA Toolkit 12.6、GCC/G++ 11、`uv` 和与 cu126 匹配的 PyTorch。依赖版本及 CUTLASS、FlashAttention、FlashMLA 的来源见[构建来源](configs/build_sources.txt)和[约束文件](configs/constraints-cu126.txt)。

```bash
python3 scripts/setup_source.py
```

该脚本检出 vLLM 固定提交 `b8b302cde434df8c9289a2b465406b47ebab1c2d`，并在 `vllm_source/` 中应用 CUDA 融合、DP 路由和短 Prefill 补丁。已有本地 vLLM Git 仓库时，可添加 `--source /path/to/vllm`。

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

如编译依赖需要本地源码，可按[构建来源](configs/build_sources.txt)准备归档，并设置 `VLLM_CUTLASS_SRC_DIR`、`VLLM_FLASH_ATTN_SRC_DIR` 和 `FLASH_MLA_SRC_DIR`。

### 2. 准备模型与数据

将 Qwen3 权重放入 `models/Qwen3-4B`、`models/Qwen3-8B` 和 `models/Qwen3-14B`。对应 revision 为 4B `1cfa9a7208912126459214e8b04321603b3df60c`、8B `b968826d9c46dd6066d109eabc6255188de91218`、14B `40c069824f4251a91eefaf281ebe4c544efd3e18`；8B/14B 分片可用[哈希文件](configs/weights/)校验。

量化导出需要 `data/source/sharegpt_1000_source.jsonl`，其 SHA-256 为 `c23a769a19085deec118f5113268d13c55920f173563c63cb815cde530012e9b`。固定服务负载位于 `data/workloads/`，GSM8K test 数据位于[data/datasets/gsm8k_test.jsonl](data/datasets/gsm8k_test.jsonl)。

```bash
vllm_source/.venv/bin/python tools/quantization/quantize_qwen3.py --task 14b_export
```

该命令导出 `models/Qwen3-14B-W8A8-FP8-Dynamic`，供 FP8/KV 矩阵使用。

### 3. 检查配置与运行测试

```bash
python3 scripts/verify_assets.py
vllm_source/.venv/bin/python tools/benchmark/serve.py --dry-run \
  --gpu 0 --model models/Qwen3-4B --source-dir vllm_source \
  --workload-dir data/workloads/qwen3_4b_mixed --output-dir /tmp/vllm-dry-run \
  --budgets 1024 --rates 50 --repeats 1 \
  --ttft-slo-ms 2000 --tpot-slo-ms 100 --itl-slo-ms 100
python3 tools/routing/run_prefix_router.py --dry-run
python3 tools/benchmark/topology_matrix.py --dry-run --output-dir /tmp/vllm-topology-check
```

CPU 定向测试需要 `models/Qwen3-0.6B` 供调度器读取配置：

```bash
export PYTHONPATH="$PWD/vllm_source"
export VLLM_TEST_MODEL="$PWD/models/Qwen3-0.6B"
vllm_source/.venv/bin/python -m pytest -q \
  tests/routing/test_dp_prefix_router_cpu.py \
  tests/scheduling/test_bounded_short_prefill_cpu.py
```

融合算子的 GPU 测试：

```bash
vllm_source/.venv/bin/python -m pytest -q \
  tests/kernels/test_qwen3_fused_kernels.py \
  tests/kernels/test_qwen3_deep_fused_kernels.py
```

### 4. 运行各模块

准备好相应模型及空闲 GPU 后，按需运行：

```bash
python3 tools/quantization/run_fp8_kv_matrix.py
python3 tools/routing/run_prefix_router.py
python3 tools/scheduling/run_async_priority.py
python3 tools/benchmark/topology_matrix.py --output-dir artifacts/topology/qwen3_8b
```

FP8/KV 矩阵使用 GPU 0/1 与量化后的 14B；DP4 路由使用 GPU 0–3 与 4B；异步短 Prefill 使用 GPU 1 与 4B；四卡拓扑使用 GPU 0–3 与 8B。运行器保存请求级结果、Prometheus 和 GPU 快照到 `artifacts/`。指标审计入口为[tools/benchmark/audit.py](tools/benchmark/audit.py)，按 TTFT ≤ 2 s、逐 token ITL ≤ 100 ms 计算流式 SLO Goodput。
