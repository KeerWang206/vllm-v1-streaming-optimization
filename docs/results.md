# 实验结果与口径

所有 Goodput 均为 **TTFT ≤ 2000 ms 且请求的每个 ITL ≤ 100 ms** 的完成请求数除以该轮时长，单位 req/s。P99 ITL 是全请求的 token 间隔分布统计，不能替代逐请求最大 ITL 的 SLO 判断。以下数字来自原研究工作树的压测记录，发布补丁未重新测 GPU。

## 无 P2P 四卡部署边界

Qwen3-8B BF16，同四卡、同请求集、静态 token budget 512、`max_model_len=4096`、每条件 80 请求×3 轮；TP/DP 三臂各 12 轮共 2880 请求，审计 PASS。PP2×DP2 与 DP4 的同日补测各 12 轮。`NCCL_P2P_DISABLE=1`、`NCCL_SHM_DISABLE=1`。证据见原实验的[四卡矩阵](../experiments/week06/results/qwen3_8b_four_gpu/comparison.json)。

| 部署 | mixed 到达率 | P99 ITL | P99 TTFT | 流式 Goodput |
| --- | ---: | ---: | ---: | ---: |
| TP4 | 10 req/s | 538.63 ms | 31159.19 ms | 0.00 |
| TP2×DP2 | 10 req/s | 281.02 ms | 7161.49 ms | 0.03 |
| PP2×DP2 | 10 req/s | 91.23 ms | 338.84 ms | 7.82 |
| DP4（与 PP 同日） | 10 req/s | 69.47 ms | 557.51 ms | 8.45 |

在该硬件和该负载下，单卡放得下模型时，DP4 的 Goodput 与 ITL 优于 PP 和 TP；PP 的 mixed TTFT 有优势。三拓扑主矩阵和 PP 补测不是同日全部随机交错，表中数值是观察到的选型边界。

## FP8 与 KV 容量

白盒 Hook 定位 Qwen3 `mlp.down_proj` 激活离群值；动态 per-token 激活 FP8 配合 per-channel 权重 FP8，14B 导出权重 **15.38 GiB**。全量 GSM8K test 1319 题、`temperature=0`、`max_tokens=768` 下，14B FP8+FP8 KV 正确 **1253/1319（95.00%）**；BF16 TP2 为 **95.60%**。16 条 ShareGPT 留出序列（7673 eval tokens）中，14B FP8+FP8 KV 的 PPL 为 **4.3632**，BF16 为 **4.3493**。证据：[量化导出](../experiments/week08/results/qwen3_14b_ptq_export.json)、[GSM8K](../experiments/week08/results/gsm8k/qwen3_14b_fp8_dynamic_fused_fp8kv_tp1.json)、[KV 留出集](../experiments/week08/results/qwen3_14b_fp8_kv_heldout_study.json)。

14B FP8 单卡、64 token mixed、10 req/s、预算 512、同一四算子融合配置下，仅将 BF16 KV 改为 FP8 KV：流式 Goodput **4.9661→5.4536 req/s（+9.82%）**，P99 TTFT **1585.44→1442.56 ms**。在 512 token 长输出的 DP2 场景，FP8 KV 将 **109 次 KV 抢占降至 0**，Goodput **1.7187→2.5588 req/s**。证据：[FP8/KV 汇总](../experiments/week08/results/week8_fp8_only_closure_summary.json)。

原报告中的 BF16 TP2 **0.016 req/s** 与 FP8+FP8 KV TP1 **5.454 req/s** 使用不同精度、拓扑及到达率，不能计算为单因素加速比。Chunked Prefill budget 在 14B FP8 单卡 10 req/s 负载下，512 达到 **4.9661 req/s**；256 因 TTFT 违约降至 **3.0378**，768/1024 因 ITL 违约仅 **0.0565/0.0598**。这说明量化和 KV 容量需要与调度预算联合选择。

## CUDA 融合

在开启 `torch.compile(PIECEWISE)`、CUDAGraph 和 CUTLASS FP8 的基线上，手写 `sm_89` 四路径融合：QK Norm+RoPE、SwiGLU+动态 FP8、Add+RMSNorm+FP8、跨图边界 QKV+RoPE+Paged KV Write。Add+RMSNorm+FP8 在 14B `D=5120` 微基准相比 Inductor Triton 单 kernel 快 **1.91×–2.62×**；这不是整个模型的加速倍数。[微基准](../experiments/week08/results/fused_kernel_microbench.json)。

配对 Perfetto 中，GPU kernel 发射数 **177353→131488（−25.9%）**；4B FP8 mixed 15 req/s 的两组 seed，严格流式 Goodput **11.2924→11.5213（+2.03%）**、**11.8464→12.0963（+2.11%）**。14B FP8 mixed 10 req/s 为 **4.8959→4.9661（+1.43%）**。证据：[Trace 汇总](../experiments/week08/results/perfetto_4kernel_deep_fusion_verification.json)、[端到端消融](../experiments/week08/results/fusion_abba_summary.json)。原始 Trace 体积较大，未纳入仓库。

## DP4 路由与异步调度

Qwen3-4B、4×DP、共享 2700 token 前缀的 mixed 50 req/s 负载：seed 44 A–B–B–A 的原生路由对比前缀亲和+Prompt 债务，前缀缓存命中率 **31.28%→69.30%**、P99 TTFT **1348.27→694.69 ms（−48.48%）**、Goodput **14.350→23.305 req/s（+62.41%）**；独立 seed 45 为 **29.44%→69.91%**、**1422.47→682.85 ms（−52.00%）**、**14.660→23.581 req/s（+60.85%）**。7 臂 1120 请求审计 PASS；非前缀短负载 Goodput 基本持平。14B FP8 的受限 KV 容量场景，命中率只从 30.61% 升至 33.34%，不应外推 4B 的 70% 命中率。[路由结果](../experiments/week08/results/week8_dp4_prefix_router_abba.json)、[14B 容量边界](../experiments/week08/results/week8_14b_dp4_prefix_router_summary.json)。

Qwen3-4B 单卡异步 V1、50 req/s、60 个 256 token 短请求 + 20 个 3072 token 长请求：短请求 P95 TTFT 在 seed 42 A–B–B–A 中 **1751.74→672.06 ms（−61.63%）**；独立 seed 43 **1660.29→526.09 ms（−68.31%）**。Goodput 分别 **9.737→9.958（+2.27%）**、**10.19→10.17（−0.17%）**，长请求 P95 TTFT 增约 5%。此策略的稳定收益是拥塞短请求首 token 尾延迟。[调度分析](../experiments/week05/results/async_priority_validation_analysis.json)。
