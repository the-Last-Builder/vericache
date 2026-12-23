# Qwen-Bailian Trace A 单卡与双卡 pilot

两组均以约 2.64 req/s 回放同一窗口。双卡 TP=2 完整返回了 32 条请求，单卡完整返回了 44 条。两组都在回放过程中触及 16 个运行请求的并发上限。

## Trace 选取与回放

从 Trace A 的连续区间 `[2589.151, 2651.342]` 秒中保留 317 条纯文本请求，过滤 80 条其他类型请求。选窗比较各候选窗口与整个合格数据集的输入、输出长度 P50 和 P95。窗口中输入、输出长度的 P50 分别为 765、360 tokens，P95 分别约为 3,923、1,019 tokens。 [Trace A 数据说明](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/tree/5f7439c51ec248a0c585f7d90a41a6f57773b912#data-specification-of-the-traces)

保留相对到达间隔，并等比例将窗口跨度从 62.191 秒调整为 60 秒，以便沿用 ToolAgent pilot 的名义到达率。前 6 秒的 29 条请求以 1× warm-up，其余 288 条以 0.5× 回放。测量段的请求输出需求约为 1,112 tokens/s。使用 `request-sim --dataset bailian` 从每 16 tokens 的匿名 hash block 生成合成 prompt。317 条均通过离线长度校验，两个 pilot 共享同一个冻结 prompt cache。

## 结果

两组共同使用 Qwen3-30B-A3B BF16、vLLM 0.13.0、FLASH_ATTN、默认数值模式、eager、block size 64、3,328 个逻辑 HBM KV blocks（整实例 19.5 GiB）、`max_num_seqs=16` 和 `max_num_batched_tokens=8192`。两个 pilot 均绑定 NUMA 1。

| vLLM vanilla | 完整返回 | 超时率 | TTFT P50 / P95 | TPOT P50 / P95 | 达到 SLO | SLO Goodput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1× H20，TP=1 | 44/288 | 84.7% | 3.79 / 19.75 s | 32.5 / 34.3 ms | 20/288 | 0.105 req/s |
| 2× H20，TP=2 | 32/288 | 88.9% | 0.117 / 18.92 s | 35.6 / 36.6 ms | 19/288 | 0.095 req/s |

SLO 为 TTFT ≤ 2 s 且 TPOT ≤ 50 ms。延迟分位数按各组完整返回的请求计算。按窗口内唯一的输入、输出长度对匹配，双卡完整返回的 32 条请求都在单卡组完整返回。在这 32 条共同样本上，TTFT P50 从 167 ms 降至 117 ms，TPOT P50 从 32.1 ms 升至 35.6 ms。

两组服务日志均记录到 16 个运行请求和最多 60 条等待请求。单卡与双卡的 HBM KV 使用率峰值分别为 24.7% 和 25.4%，两组均未记录到 KV preemption。两组完整返回的响应均满足预期输出长度，服务端 prompt 长度相对离线长度多 12 个模板 token。

## 原始记录

- 冻结窗口、合成 prompt cache 和 SHA256 清单位于 `h20:/data/nvme2/zxw/vericache_phase3/traces/bailian_traceA/frozen/`。
- 单卡原始结果位于 `h20:/data/nvme2/zxw/vericache_phase3/results/stage1_run.j5H15a/`。
- 双卡原始结果位于 `h20:/data/nvme2/zxw/vericache_phase3/results/stage1_run.N4i9XJ/`。
- 两组的测量请求长度多重集都与冻结窗口一致，HTTP 400 数为 0。两次 claim 均已释放，运行目录已清理，TCB 审计通过。
