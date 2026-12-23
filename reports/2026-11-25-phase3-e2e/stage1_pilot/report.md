# Stage 1 预实验

Exp 1.1 已完成四个 ToolAgent 0.5× pilot。各运行使用同一冻结 trace、NUMA 1 和 3,328 个逻辑 HBM KV blocks（整实例 19.5 GiB）。单卡运行使用 GPU 5，双卡 TP=2 使用 GPU 6、7。共同设置为 vLLM 0.13.0、BF16、block size 64、FLASH_ATTN、eager mode、`max_num_seqs=16` 和 `max_num_batched_tokens=8192`。

| 系统 | TP | Batch invariant | 发送 | 完整返回 | 超时 | 超时率 | SLO Goodput（req/s） | TTFT P50（ms） | TPOT P50（ms） |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vLLM-Vanilla | 1 | 开 | 281 | 80 | 201 | 71.5% | 0 | 8,218 | 191.0 |
| vLLM-OffloadingConnector | 1 | 开 | 281 | 91 | 190 | 67.6% | 0 | 9,673 | 87.8 |
| vLLM-Vanilla | 1 | 关 | 281 | 103 | 178 | 63.3% | 0.0067 | 9,631 | 81.9 |
| vLLM-Vanilla | 2 | 关 | 281 | 167 | 114 | 40.6% | 0.0400 | 7,874 | 54.4 |

延迟分位数只统计完整返回的请求。开启 batch invariant 时，vanilla 完整返回组和超时组的请求输出长度中位数分别为 3 和 142 tokens。`OffloadingConnector` 对应为 3 和 165.5 tokens。Vanilla 的服务日志多次记录 16 个运行请求和 21–41 个排队请求。`request-sim` 的完整响应 deadline 为 15 秒与向下取整的 `2 + 0.05 × 请求输出 token 数` 秒两者中的较大值。Vanilla 超时耗时的中位数为 15.002 秒。

相同负载下关闭 batch invariant 后，vanilla 完整返回数增加了 23，达到 SLO 的请求从 0 增加到 1，超时率仍为 63.3%。一次配对 pilot 支持把默认模式作为性能校准的起点。建议先降低 offered load 以找出稳定点，再在同负载下对照 `max_num_seqs=16` 和 32。测量长尾时可以给客户端更长的 deadline，同时独立用 TTFT ≤ 2 s 且 TPOT ≤ 50 ms 计算 SLO Goodput。

在默认数值模式下，TP=2 将完整返回数从 103 提高到 167，输出吞吐从 9.26 提高到 23.96 token/s。TTFT P95 从 14.19 s 降至 11.89 s，TPOT P95 从 665 ms 降至 332 ms。双卡也只有 6/281 个请求达到 TTFT ≤ 2 s 且 TPOT ≤ 50 ms。这是一次配对 pilot，延迟分位数的统计对象为各自完整返回的请求。

## Mooncake FAST ’25 部署参考

Mooncake 的端到端复现实验在每个系统上配置 16 台节点，每台 8 张 A800 80 GB GPU，共 128 张，使用 dummy LLaMA3-70B。Mooncake 将 prefill 和 decode 分配给不同节点。论文主实验的 TTFT 门槛为 30 s，TBT 以每请求最慢 10% token 间隔的平均值定义。 [§5.1–5.2](https://www.usenix.org/system/files/fast25-qin.pdf#page=9)

同规模 Conversation 调度实验中，global cache-aware 调度的平均 TTFT 为 3.07 s。合成负载下，8 台 prefill 加 8 台 decode 的平均 TTFT 和 TBT 从图中估读为约 1.2 s 和 35 ms。卡数和延迟来自该模型、该负载和调度配置。 [Fig. 5](https://www.usenix.org/system/files/fast25-qin.pdf#page=8) · [Fig. 15](https://www.usenix.org/system/files/fast25-qin.pdf#page=14)

## 运行记录

四次 pilot 及一次 CLI 参数修正前的尝试均有释放凭据。批量 sweep 在无活动 claim 时暂停。Stage 1 尚未验收，Stage 2 尚未开始。

- Vanilla 原始数据位于 `h20:/data/nvme2/zxw/vericache_phase3/results/stage1_run.W5UaHM/`。
- OffloadingConnector 原始数据位于 `h20:/data/nvme2/zxw/vericache_phase3/results/stage1_run.hFN4Ga/`。
- 关闭 batch invariant 的 vanilla 原始数据位于 `h20:/data/nvme2/zxw/vericache_phase3/results/stage1_run.VUvOcR/`。
- Vanilla TP=2 原始数据位于 `h20:/data/nvme2/zxw/vericache_phase3/results/stage1_run.2hoCzf/`。
