# 系统架构

这个项目以 vLLM v0.11.0 V1 为运行时，围绕流式请求的首 token、逐 token 间隔和达标请求吞吐做联合优化。`scripts/setup_source.py` 在固定上游提交上应用三个独立补丁；原版 vLLM 源码和模型权重不复制进本仓库。

```mermaid
flowchart LR
    C[OpenAI 兼容流式客户端] --> R[DP 路由器]
    R --> E1[EngineCore 副本 1]
    R --> E2[EngineCore 副本 2–4]
    E1 --> S[V1 异步调度器]
    E2 --> S
    S --> M[Qwen3 动态 W8A8-FP8]
    M --> F[sm_89 CUDA 融合算子]
    F --> KV[BF16 或 FP8 Paged KV Cache]
```

## 运行时边界

| 模块 | 职责 | vLLM 接入位置 | 仓库入口 |
| --- | --- | --- | --- |
| 量化与 KV | 白盒诊断激活离群值，导出动态 W8A8-FP8；按负载选择 KV 精度和 Chunked Prefill budget | vLLM 原生 compressed-tensors 与 `--kv-cache-dtype fp8` | [量化工具](../tools/quantization/quantize_qwen3.py)、[KV 矩阵](../tools/quantization/run_fp8_kv_matrix.py) |
| CUDA 融合 | 在 Qwen3 前向与注意力边界融合 Norm、RoPE、动态 FP8 和分页 KV 写入 | `csrc/qwen3_fused_kernels.cu`、`vllm/model_executor/models/qwen3.py`、`vllm/attention/layer.py` | [CUDA 补丁](../patches/01_cuda_fusion.patch)、[构建工具](../tools/kernels/build.py) |
| DP 路由 | 对每副本维护链式块哈希 LRU，结合缓存前缀、在途请求和 Prompt 债务选副本；首 token 或取消时撤销债务 | `vllm/v1/engine/core_client.py`、`dp_work_router.py` | [路由补丁](../patches/02_prefix_router.patch)、[路由工具](../tools/routing/run_prefix_router.py) |
| 异步调度 | Decode 优先；年轻长 Prefill 可被短请求有界绕过，并为短请求预留至多半个 step 预算 | `vllm/v1/core/sched/scheduler.py` 与配置/CLI | [调度补丁](../patches/03_short_prefill.patch)、[调度工具](../tools/scheduling/run_async_priority.py) |
| 服务压测 | 固定请求集、到达种子与拓扑，采集 TTFT/完整 ITL、Prometheus、GPU 状态并审计严格流式 Goodput | 独立于 vLLM 的运行工具 | [服务运行器](../tools/benchmark/serve.py)、[审计器](../tools/benchmark/audit.py) |

四条 CUDA 路径分别是 `QK Norm + RoPE`、`SwiGLU + 动态 FP8`、`Residual Add + RMSNorm + FP8`、`QKV Split + Q/K Norm + RoPE + Paged KV Write`。融合开关由 `VLLM_EXPERIMENT_FUSED_QKNORM_ROPE`、`VLLM_EXPERIMENT_FUSED_SWIGLU_FP8`、`VLLM_EXPERIMENT_FUSED_ADD_RMSNORM_FP8` 和 `VLLM_EXPERIMENT_FUSED_QKNORM_KV_WRITE` 控制。DP 前缀路由使用 `VLLM_EXPERIMENT_DP_PREFIX_ROUTER=1`；异步短 Prefill 的 CLI 参数为 `--bounded-short-prefill-threshold` 和 `--bounded-short-prefill-max-bypass-ms`。研究改动默认关闭，便于相同源码下做对照。

## 仓库中的文件流

`configs/` 固定构建和模型哈希；`data/workloads/` 保存不可变请求集与 SHA-256 manifest；`tools/` 按功能模块放校准、构建和验证入口；`data/evidence/` 保存已发布的结构化结果；新运行的日志、图、Trace 和服务输出统一进入被 Git 忽略的 `artifacts/`。`tests/` 包含可在 CPU 或 GPU 上运行的定向测试。这个划分让源码改动、输入、执行工具和测量结果各有固定位置。

各数字对应的模型、负载、重复次数和适用边界见[结果说明](results.md)，固定环境与运行步骤见[复现指南](reproduce.md)。
