# vLLM V1 流式推理协同优化

基于 **vLLM v0.11.0 V1** 的可复现研究项目，围绕严格流式 SLO（TTFT ≤ 2 s，且每个输出 token 的 ITL ≤ 100 ms）优化请求 Goodput 和尾延迟。实验机器为 4× RTX 4090 D（`sm_89`，24 GiB/卡，无 GPU P2P），CUDA Toolkit 12.6。

仓库按推理系统的功能模块组织。运行时改动以三个补丁接入固定的 vLLM 上游提交；量化、构建、路由负载和性能验证工具分别放在 `tools/` 的对应模块。固定输入与已发布结果放在 `data/`，新的运行结果写入不提交的 `artifacts/`。模型权重与大型 Trace 不在 Git 中。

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
data/evidence/       按功能模块归档的结构化实测结果
configs/             构建依赖与模型权重哈希
tests/               路由、调度与 CUDA 算子测试
scripts/             源码重建与发布资源检查
```

运行时的数据流、补丁对应的 vLLM 文件和开关见[架构说明](docs/architecture.md)。

## 关键实测

| 场景 | 结果 | 证据 |
| --- | --- | --- |
| 14B 单卡 FP8 + FP8 KV | 权重 15.38 GiB；GSM8K 1253/1319 = **95.00%**；64 token mixed、10 req/s 下严格流式 Goodput **5.4536 req/s** | [精度](data/evidence/quantization/gsm8k_qwen3_14b_fp8kv_tp1.json)、[FP8/KV 对照](data/evidence/quantization/fp8_kv_serving_matrix.json) |
| 4 算子融合 | Add + RMSNorm + FP8 相比 Inductor Triton 单 kernel 快 **1.91×–2.62×**；全周期 kernel 发射 **−25.9%**；4B FP8 端到端 Goodput **+2.03%/+2.11%** | [微基准](data/evidence/kernels/fused_microbench.json)、[Trace](data/evidence/kernels/perfetto_kernel_counts.json)、[消融](data/evidence/kernels/fusion_abba.json) |
| 4B DP4 共享前缀，50 req/s | 缓存命中率约 **30%→70%**；P99 TTFT **−48.48%/−52.00%**；Goodput **+62.41%/+60.85%** | [路由 ABBA 与留出种子](data/evidence/routing/dp4_prefix_abba.json) |
| 4B 异步短 Prefill，50 req/s | 短请求 P95 TTFT **−61.63%/−68.31%**；第二组种子的 Goodput 基本持平，长请求 P95 TTFT 增约 5% | [异步调度对照](data/evidence/scheduling/async_priority.json) |

**比较口径：** 文中 `0.016→5.454 req/s` 分别来自 14B BF16 TP2 的 5 req/s 压测与 14B FP8+FP8 KV TP1 的 10 req/s 压测，配置和到达率同时变化，因此只表示两个部署端点，不能视为同负载的量化加速比。FP8 KV 自身的同配置对照为 **4.9661→5.4536 req/s**。四卡 DP、PP、TP 边界及每项结果的负载、重复次数和限制见[结果说明](docs/results.md)。

## 快速开始

1. 用固定 vLLM 提交重建研究源码：

   ```bash
   python3 scripts/setup_source.py
   ```

   该命令检出 `b8b302cde434df8c9289a2b465406b47ebab1c2d`，依次应用 CUDA、路由和调度三个补丁。若已有本地 vLLM Git 仓库，可用 `--source /path/to/vllm`，避免重新下载。

2. 按[复现指南](docs/reproduce.md)安装与 CUDA 12.6 匹配的 vLLM 环境、编译 `_qwen3_fused_C`，将 Qwen3 权重放到 `models/`。工作负载文件和 GSM8K test 数据已包含，ShareGPT 校准源文件需按[数据说明](docs/provenance.md)自行提供。

3. 做无需 GPU 的配置检查：

   ```bash
   vllm_source/.venv/bin/python tools/benchmark/serve.py --dry-run --gpu 0 --model models/Qwen3-4B --source-dir vllm_source --workload-dir data/workloads/qwen3_4b_mixed --output-dir /tmp/vllm-dry-run --budgets 1024 --rates 50 --repeats 1 --ttft-slo-ms 2000 --tpot-slo-ms 100 --itl-slo-ms 100
   ```

性能数字来自原研究源码提交 `e0a6aff89f` 的 GPU 记录；这里的三个补丁是从该提交提取并去掉无关实验控制器的发布版本。补丁已在 v0.11.0 基线通过应用检查、Python 编译和 7 项定向 CPU 测试；发布版本尚未重新跑 GPU 压测。详见[源码与证据边界](docs/provenance.md)。
