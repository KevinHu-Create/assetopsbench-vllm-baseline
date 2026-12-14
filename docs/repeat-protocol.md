# 任务二新版重复实验协议

任务二保留 IBM `scenario_1` 的官方无工具 direct_llm 原题和 prompt。IBM revision 为 `0d044061ab3ffd4b213ddf6a0868c360d7e9667c`；任务一框架已更新至 `7902d637ba8f7c300d52d338b9fd19b4921967f0`。此文记录实验方法，不包含学习教程。

## 与场景二对齐的部分

| 项目 | 新版任务二 |
| --- | --- |
| GPU / 模型 | 单张 Tesla T4 15360 MiB / Qwen2.5-7B-Instruct-AWQ |
| 模型及 tokenizer revision | `b25037543e9394b818fdfca67ab2a00ecc7dd641` |
| 服务引擎 | vLLM 0.10.2 / V0 / XFormers / AWQ / FP16 / eager |
| 推理参数 | 上下文 8192；每批 token 上限 8192；max sequences 8；显存比例 .85；chunked prefill 关闭；swap/offload 0；OMP 2 |
| 请求参数 | temperature 0；seed 42；max output 2048 |
| 测量矩阵 | OFF/ON × concurrency 1/4/8 × 5 repeats；每轮 60 requests，共 1800 |
| 交付结构 | summary.csv、trials.csv、by_depth.csv、behavior.csv、figures、evidence、protocol，另加 profiling |

场景二包没有提供其“T4 tile patch”或完整依赖/驱动快照。任务二记录实际版本和 attention 源文件 hash，保留 `scope=candidate`。只有确认实际补丁、关键版本和参数一致后，才能作为全组三项任务的统一环境。Colab 与 GCP 的主机配置也需如实披露；相同 GPU 名称不足以证明完整硬件相同。

任务二实机复现 stock prefix prefill 内核需要 98304 bytes shared memory、超过 T4 的 65536 bytes 上限的问题。`task2.patch_t4` 校验官方 0.10.2 源文件 hash，仅在 SM75 把该内核的 M/N tile 改为 32/32；OFF/ON 和 profiling 全部使用同一补丁。打包提供 diff 和前后 hash。正式矩阵前，用 Qwen 的 28 个 query heads / 4 个 KV heads / head dimension 128、非连续物理页及多种 query/prefix 长度，与显式 FP32 因果 attention 作数值校验；校验记录随包交付。该补丁独立实现，不宣称与场景二未公开补丁逐字相同。

## 原版任务的适配

原题要求返回整数，不能经过任务一主动 Agent 的 action-JSON 解析器。HTTP/SSE 成功、整数格式和答案正确率分开报告；不向模型补入数据库、工单记录或 GT。PPS 需要主动 need/time-window ground truth，原版题不具备，填空值并标注 N/A。

原版仅有一个 seq_idx=0 请求。60 个独立会话复用同一原始请求；不制造六轮历史，不复制场景二的工具结果。这是短 prompt 重复、前缀高度可复用的模型基线，不能由其收益推断真实主动场景的缓存收益。

为保留官方 prompt 字节，不插入 epoch/clone 标签。改用每个 repeat 开始前的真实缓存重置：V0 禁用 frontend multiprocessing，同步检查每个 scheduler 无未完成请求，然后调用可返回成功状态的 scheduler reset。原生 `/reset_prefix_cache` 的空 HTTP 200 不能证明成功，因此由仅 loopback 的实验 middleware 返回正向确认；OFF 则核验空闲且 APC 确实关闭。每个 cache mode 和 profiling 阶段各用独立服务进程，避免跨条件和采集阶段复用。

## 计时与统计

每个条件先运行 3 个预热会话，排除后再 reset。每个 repeat 仅计线程池发出并完成 60 个请求的 wall time；输入日志序列化、metrics、reset、profiler flush 排除。流式客户端使用每线程 HTTP KeepAlive，无自动重试；首个非空 content/reasoning 为 TTFT，role/usage 事件不计首 token。缺少 `[DONE]` 或 finish reason、超时、空输出分别计失败；成功请求的 TTFT 单独统计。usage 缺失保留 null。

summary 的 pooled median/p95/p99 合并五轮请求；p95/p99 采用 nearest rank。mean±sample SD 基于五个 repeat 的统计量，标准差分母 n−1，不是置信区间；误差棒中心为 mean，不是 pooled median。RPS 使用成功数 / 实际 wall seconds，保留精度。run_log 原始记录会在打包时重新计算，与 repeat summary 逐项核对。

## 独立 profiling

正式时间测完后，重新启动带 `VLLM_TORCH_PROFILER_DIR` 的服务，OFF/ON 各预热、reset、start_profile，采集 4 个单轮请求并 stop_profile。实际 CUDA kernel 事件、trace hash 和耗时汇总必须存在才通过包验收。profile 请求不混入 1800 个正式计时请求。

`profiling/summary.json` 与 `figures/kernels.png` 报告真实 GPU kernel 事件和累计 duration。累计事件耗时可能重叠，不等于请求 wall time；不能只凭 kernel 名称把全部耗时归因于 prefill 或 decode。原始 trace 可用于进一步检查时间线。

## 复跑入口

```bash
bash scripts/bootstrap_gpu_v0102.sh
.venv-v0102/bin/python scripts/run_task2_repeats.py --out outputs/task2-refresh
```

只接受新的空输出目录。脚本记录所执行 Git commit 和 dirty 状态，保留服务日志，退出时停止子进程。`acceptance.json` 的实验完整性与 `team_config_confirmed` 分开，完成候选测量不会自动变成全组环境确认。历史 0.34 / TRITON / 4096 的结果不混入此矩阵。
