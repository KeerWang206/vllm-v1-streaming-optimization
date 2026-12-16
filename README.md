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

## 实现与复现

1. 在仓库根目录重建 vLLM 源码：

   ```bash
   python3 scripts/setup_source.py
   ```

   脚本检出固定提交 `b8b302cde434df8c9289a2b465406b47ebab1c2d`，并依次应用 CUDA、路由和调度补丁。已有本地 vLLM Git 仓库时，可传入 `--source /path/to/vllm`。

2. 按[复现指南](docs/reproduce.md)安装 Python/CUDA 依赖、编译 `_qwen3_fused_C`，并将 Qwen3 权重放到 `models/`。量化导出还需准备 `data/source/sharegpt_1000_source.jsonl`。

3. 检查负载文件和服务配置：

   ```bash
   python3 scripts/verify_assets.py
   vllm_source/.venv/bin/python tools/benchmark/serve.py --dry-run --gpu 0 --model models/Qwen3-4B --source-dir vllm_source --workload-dir data/workloads/qwen3_4b_mixed --output-dir /tmp/vllm-dry-run --budgets 1024 --rates 50 --repeats 1 --ttft-slo-ms 2000 --tpot-slo-ms 100 --itl-slo-ms 100
   ```

4. 运行各模块的验证入口：

   ```bash
   vllm_source/.venv/bin/python tools/quantization/quantize_qwen3.py --task 14b_export
   vllm_source/.venv/bin/python tools/kernels/build.py
   python3 tools/routing/run_prefix_router.py --dry-run
   python3 tools/benchmark/topology_matrix.py --dry-run --output-dir /tmp/vllm-topology-check
   ```

   GPU 测量命令、模型准备、CPU/GPU 测试和输出目录见[复现指南](docs/reproduce.md)。
