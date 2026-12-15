# 源码、数据与结论边界

## 源码

- 上游基线：vLLM v0.11.0，`b8b302cde434df8c9289a2b465406b47ebab1c2d`。
- 原始实验工作树：`project/cu126-quant-kernel`，`e0a6aff89f`。本仓库的性能记录来自这棵树和同一主机的模型/负载配置。
- [CUDA 融合补丁](../patches/01_cuda_fusion.patch)从基线到 `e0a6aff89f` 的相关文件差异提取，包含四条 Qwen3 CUDA 融合路径。
- [DP 路由补丁](../patches/02_prefix_router.patch)从同一差异提取，包含前缀亲和与 Prompt 债务路由。
- [异步短 Prefill 补丁](../patches/03_short_prefill.patch)从原策略提取为仅含配置、CLI 和调度器的精简补丁，保留年龄有界绕过、Decode 优先、短请求预算预留和异步兼容。

W4A16 Marlin、Cost-Aware/动态预算控制器、诊断插桩与 APC 未缓存 token 实验开关未纳入。因此本仓库补丁与原实验提交**并非逐字相同的整树快照**。

发布补丁已在干净的 v0.11.0 基线上完成 `git apply --check`、`git diff --check` 和 Python 编译；DP 路由 4 项及短 Prefill 3 项 CPU 测试通过。没有在发布补丁上重跑 GPU，因此 [结果说明](results.md)中的性能数字应理解为原实验实现的记录，而不是对精简补丁新的性能承诺。

## 数据

本仓库在 `data/workloads/` 保留固定请求集，在 `data/datasets/` 保留 GSM8K test，在 `data/evidence/` 按系统模块保留结构化汇总和校准诊断 JSON。融合微基准与端到端消融 JSON 只保留相关字段，`_provenance.source_sha256` 标明原始完整文件哈希，字段值未修改。模型权重、ShareGPT 原始校准文本、请求级原始服务日志与大型 Nsight/Perfetto Trace 未纳入 Git；原始文件仍在本地研究目录 `/home/kerwang/code/vllm_project`。结构化汇总里的原机绝对路径仅作溯源，不是发布仓库的运行路径。工作负载 manifest 已改为相对路径，其 JSONL 文件的 SHA-256 保持原值。

## 指标范围

- 14B 的 **15.38 GiB** 是 FP8 checkpoint 权重体积；运行时显存会更高。**95.00%** 是 1319 题 GSM8K test 的准确率，不代表所有任务精度。
- **1.91×–2.62×** 是 Add+RMSNorm+FP8 这一算子对 Inductor Triton 单 kernel 的微基准；整轮 4B FP8 Goodput 收益约 **2%**。
- **+60.85%/+62.41%** 是 4B DP4 共享前缀负载的路由效果；14B 高 KV 压力下命中率没有达到 70%。
- **−61.63%/−68.31%** 是 4B 异步拥塞场景中短请求 P95 TTFT；长请求首 token 尾延迟约增加 5%，独立种子的 Goodput 未增加。
- 四卡 `DP > PP > TP` 是无 P2P、本机模型和所测负载的 Goodput/ITL 选型结果；PP 在 mixed 请求的 P99 TTFT 可能更低。
