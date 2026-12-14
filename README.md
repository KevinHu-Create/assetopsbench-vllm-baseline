# AssetOpsBench Task 2 · 原版 vLLM 基线与 GPU profiling

**2026-12-14 新版实测已完成：Cache OFF/ON × 并发 1/4/8 × 五次重复，共 1,800 个计时请求；传输失败 0。OFF/ON 各取得独立的真实 CUDA trace。**

## 给汇总同学

[完整实验报告、CSV、图表与交付包](results/task2-original-20261214/README.md) · [下载完整 ZIP](results/task2-original-20261214/Task2_Original_Baseline_Team.zip)

交付包按场景二示例整理，含 `summary.csv`、`trials.csv`、`by_depth.csv`、`behavior.csv`、`figures/`、`evidence/`、`protocol/`，另有完整 `profiling/`、服务器日志、源码与 SHA256 校验记录。

| 并发 | OFF / ON median TTFT (ms) | OFF / ON RPS |
| --- | --- | --- |
| 1 | 792.2 / 63.0 | 1.124 / 5.022 |
| 4 | 1039.9 / 140.1 | 3.267 / 12.528 |
| 8 | 1972.9 / 232.4 | 3.660 / 16.339 |

并发 4 的中位 TTFT 降低 **86.5%**，RPS 提升 **3.83×**；p95 仅降低 **5.3%**，每轮冷缓存首批请求仍有较高延迟。原版是完全重复的短 prompt 单轮参考负载，这些收益适用于本案例。

场景选用 IBM 官方 `scenario_1` 的 **direct_llm 无工具模型基线**，原题和 prompt 保持不变，GT 与模型输入分离。1,800 个回答均为 `456`，官方 GT 为 `2`，答案准确率 **0%**；PPS 为 **N/A**。每个会话只有真实的 `seq_idx=0`。HTTP 成功率、答案准确率和主动运维评分分别处理。

## 实测配置与 profiling

单张 **Tesla T4 15360 MiB**，`Qwen/Qwen2.5-7B-Instruct-AWQ`，vLLM **0.10.2 / V0 / XFormers**，AWQ / FP16、eager、8192 上下文、max sequences 8、显存比例 .85、chunked prefill 关闭。模型与 tokenizer revision 固定。

原版 0.10.2 的 prefix 内核在 T4 上需要 96KB shared memory，超过 64KB 上限；SM75 tile 改为 32/32 后，通过了真实 GPU 上的 FP32 GQA attention 数值对照，最大绝对误差 `3.05e-05`。所有 OFF/ON 和 profiling 使用同一补丁，diff、hash 和验证结果随包保存。

独立 trace 分别包含 **7,544 / 7,208 个 CUDA kernel 事件**。AWQ GEMM 是主要 GPU 热点，累计耗时由 3,128.7ms 降至 1,052.9ms。完整分析见实验报告；trace 的 kernel duration 累计与端到端延迟分别报告。

GPU、模型和主要参数按场景二说明尽量对齐；其完整软件快照和 tile 补丁未提供，剩余差异已列入协议，供跨场景汇总使用。

## 复跑与验证

[打开 Colab T4 notebook](https://colab.research.google.com/github/KevinHu-Create/assetopsbench-vllm-baseline/blob/main/notebooks/task2_repeats_v0102.ipynb)

在独占 T4 环境、仓库根目录运行：

```bash
bash scripts/bootstrap_gpu_v0102.sh
.venv-v0102/bin/python scripts/run_task2_repeats.py --out outputs/task2-refresh
```

脚本先验证 T4 补丁数值，再测五次重复；每轮前确认缓存重置，正式计时与 profiling 使用不同服务进程。输出目录须为空，结束时停止子进程。完整口径见 [重复实验协议](docs/repeat-protocol.md)；实际硬件、依赖和推理参数在 ZIP 的 `protocol/` 中。

CPU 验证不需要 GPU：

```bash
python3 -m unittest discover -s tests -v
```

36 项 CPU 测试通过，另有真实 GPU 数值验证与实测证据验收。实验数据已下载并逐文件核验，临时 Colab T4 运行时已释放。

## 来源与历史

- 任务一框架更新至 [`7902d63`](https://github.com/HaochengLu/proactive-assetops-bench/commit/7902d637ba8f7c300d52d338b9fd19b4921967f0)，继承原提交历史与 PPS/replay 修复；[任务一说明](docs/task1-framework.md)。
- IBM 原题固定 revision `0d044061ab3ffd4b213ddf6a0868c360d7e9667c`；[第三方来源](THIRD_PARTY.md)。
- [2026-11-19 历史候选试跑](results/colab-t4-20261119/README.md) 使用 0.34 / TRITON / 4096，保留用于历史复现。
