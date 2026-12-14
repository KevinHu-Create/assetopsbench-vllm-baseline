# 任务二：原版 AssetOpsBench 基线与 GPU profiling

2026-12-14 · 已完成 OFF/ON × 并发 1/4/8 × 五次重复，共 **1,800/1,800 个计时请求传输成功**；另有 OFF/ON 各 4 个独立 profiling 请求，均成功。

[完整交付包 ZIP](Task2_Original_Baseline_Team.zip) · [汇总 CSV](summary.csv) · [五次重复](trials.csv) · [验收记录](acceptance.json)

原题采用 IBM 官方 `scenario_1` 的 **direct_llm 无工具模型基线**，统计 MAIN 站点工单；原始 prompt 保持不变，GT 与请求分离。所有回答均为 `456`，官方 GT 为 `2`：整数格式通过率 100%，答案准确率 **0%**。主动运维 PPS 缺少对应 need/time-window GT，记为 **N/A**。

## 主要结果

| Cache | 并发 | 请求 / 失败 | TTFT median (ms) | p95 (ms) | p99 (ms) | RPS | 输出 token/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OFF | 1 | 300 / 0 | 792.2 | 845.3 | 852.9 | 1.124 | 4.495 |
| ON | 1 | 300 / 0 | 63.0 | 72.9 | 762.4 | 5.022 | 20.088 |
| OFF | 4 | 300 / 0 | 1039.9 | 1051.7 | 1664.9 | 3.267 | 13.067 |
| ON | 4 | 300 / 0 | 140.1 | 996.2 | 1022.8 | 12.528 | 50.111 |
| OFF | 8 | 300 / 0 | 1972.9 | 2195.4 | 2456.1 | 3.660 | 14.640 |
| ON | 8 | 300 / 0 | 232.4 | 981.5 | 1144.4 | 16.339 | 65.358 |

并发 4：pooled median TTFT 降低 **86.5%**，RPS 提升 **3.83×**；p95 仅降低 **5.3%**。每轮 reset 后的首批请求保留冷缓存代价，长尾改善明显小于中位数改善。

这是完全重复、245 个 prompt token 的单轮参考负载；每次服务端 usage 报告 4 个 completion token。它反映本案例的高度前缀复用收益，不能直接代表 Pump3 或 Chiller6 多轮主动场景的收益。OFF/ON 输出逐字一致，维持了同样的答案错误。

![五次重复误差棒](error_bars.png)

误差棒为五个 repeat 统计量的 mean ± 一倍 sample SD；主表为 pooled 统计量。两者分别保留。

![每轮请求顺序与缓存复用](cache_reuse_curve.png)

横轴是每个 repeat 内独立会话的提交序号，不是会话深度。每个会话只有真实的 `seq_idx=0`，`by_depth.csv` 仅报告该点。阴影是五次重复的 sample SD。虚线标出最先提交的一批并发请求。

## Profiling 发现

正式计时结束后重启服务，分别采集 4 个请求，先预热并 reset，再 start/stop PyTorch profiler。

| Cache | Trace 事件 | CUDA kernel 事件 | Kernel duration 累计 (ms) | AWQ GEMM 累计 (ms) | AWQ 占 kernel 累计时间 |
| --- | --- | --- | --- | --- | --- |
| OFF | 280,913 | 7,544 | 3446.196 | 3128.744 | 90.8% |
| ON | 234,838 | 7,208 | 1273.110 | 1052.940 | 82.7% |

两个 profile 中，AWQ GEMM 均有 1,792 个 kernel 事件，累计耗时由 3,128.744ms 降到 1,052.940ms，是主要 GPU 热点和主要耗时下降来源。PagedAttention decode kernel 两边均为 336 次；ON 新增 84 次 prefix `_fwd_kernel` 事件，累计 52.288ms。CUTLASS attention 事件由 448 次变为 112 次。

结合相同输入、相同输出以及 cache 开关，这些变化与复用前缀、减少 prefill 工作相符。84 次 prefix 事件也与 3 个缓存已建立的请求 × 模型 28 层一致。此处属于基于协议和事件变化的归因；未把整个请求的 wall time 直接拆成 prefill/decode。Kernel duration 累计可能重叠，不能当作端到端延迟，也不能用于正式吞吐量表。

![GPU 热点](kernels.png)

## 配置与统计协议

单张 Tesla T4，15360 MiB，driver 580.82.07；Colab 主机 2 个逻辑 CPU、12975 MiB RAM。vLLM 0.10.2 / V0 / XFormers 0.0.32.post1，Torch 2.8.0 / CUDA 12.8，Triton 3.4.0，Python 3.13.18。模型为 Qwen2.5-7B-Instruct-AWQ，AWQ 权重、FP16 计算、eager、TP=1。

上下文与每批 token 上限均为 8192，max sequences 8，显存比例 .85；chunked prefill 关闭，swap/offload 0，OMP 2。请求 temperature=0、seed=42、max_tokens=2048，其余模型默认值来自固定 revision 的 generation_config。模型和 tokenizer revision 均为 `b25037543e9394b818fdfca67ab2a00ecc7dd641`。模型配置与 generation_config 已随包保存；[固定版本的官方模型配置](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/blob/b25037543e9394b818fdfca67ab2a00ecc7dd641/config.json)。

每个条件 3 个预热会话；每轮 60 个独立单请求会话，五次重复。每次重复前确认 engine 空闲及缓存重置成功；保留原始 prompt，不插入 epoch/clone 文本。HTTP KeepAlive，无自动重试；TTFT 为首个非空 content/reasoning 到达，role/usage 事件不计首 token。p95/p99 使用 nearest rank；RPS 为成功数除以实际计时 wall time；序列化、reset、metrics 与 profiler flush 排除在计时之外。

## T4 修复与汇总边界

Stock 0.10.2 在 ON 预热时触发 prefix 内核共享内存不足（需要 98304 bytes，T4 每线程块上限 65536 bytes）。SM75 的 M/N tile 调为 32/32 后，先在真实 T4 上与显式 FP32 GQA attention 对照，最大绝对误差 3.0517578125e−05，再让所有 OFF/ON 与 profiling 使用同一补丁。原失败尝试保存在 `compatibility/stock_attempt.zip`，与这 1800 个正式计时请求分开。

GPU、模型和主要引擎参数按场景二说明尽量对齐；场景二未提供完整软件快照及 tile 补丁内容。任务二保存实际版本、补丁 diff/hash、CPU/RAM 和统一环境 ID；跨场景汇总时请依据这些差异解释结果。历史 0.34 / TRITON / 4096 试跑另行保留。

完整 ZIP 内含 `summary.csv`、`trials.csv`、`by_depth.csv`、`behavior.csv`、`figures/`、`evidence/`、`protocol/`、`profiling/`、`servers/` 与 `SHA256SUMS.json`。CSV 中缺失的 cached-token/PPS 指标保留空值。`protocol/source-equivalence.json` 记录实测 commit 与公开等价源码树；`measured-source.bundle` 可恢复精确实测提交。
