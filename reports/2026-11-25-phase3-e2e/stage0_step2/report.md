---
base_git_sha: a45c22a2d7e4ca56db7068142dc40466592e8021
---

# Stage 0 Step 2 验收报告

**验收结果：通过。**

## 环境与硬件门槛

- `h20`，request-sim `3605393955418a144559545434751adefdc7a78f`。模型 16/16 个 shard 通过独立 SHA256 校验，两个原始 trace 校验通过。
- CPU 压测完成 3 次精确恢复。CPU 测试使用进程级 vLLM CPU platform，并缩短 Phase 3 临时目录路径，结果为 23 通过、2 个 CUDA 用例预期跳过。
- TCB 清单审计通过，包含 6 个 `ffi.rs`、2 个 C shim、1 个 `build.rs`。按批准口径，保留已有的 30 处 test-only `assume_new` 调用，Phase 3 零新增。
- GPU 5 的 19 项测试全部通过，两个 CUDA 用例均验证 slab pinning。64 MiB CUDA pressure 微基准取 3 次中位数，Phase 1 与 Phase 2 的 round trip 分别为 219.21 ms（0.61 GB/s）和 85.97 ms（1.56 GB/s），耗时比为 2.55×。
- GPU 6、7 使用 `mlx5_4` 的 RoCEv2 GID 3，3 项测试全部通过。2-GPU 用例断言 `REMOTE_GDR_GPU` 命中和 `torch.equal`。

## Qwen3-30B-A3B KV layout

TP=1、BF16。实测 48 层使用 `FLASH_ATTN`，一个 `FullAttentionSpec` group，block axis 为 1。下表的 stride 单位是 tensor 元素。

| Block size | HBM blocks | 每层 shape | 每层 stride | 每层 block 字节与 frame_size |
| --- | ---: | --- | --- | ---: |
| 64 | 4624 | `[2, 4624, 64, 4, 128]` | `[151519232, 32768, 512, 128, 1]` | 131,072 |
| 16 | 18498 | `[2, 18498, 16, 4, 128]` | `[151535616, 8192, 512, 128, 1]` | 32,768 |

## 20 个 ShareGPT prompt 的 bit-exact 检查

同一条 prompt 生成 16 个 greedy token，分别对比 token ID 序列和每步 top-1 logprob。每一行均以该模式下的 vanilla 冷跑为基准。

| 模式 | 路径 | Token ID 完全一致 | Top-1 logprob 完全一致 |
| --- | --- | ---: | ---: |
| 默认 | Vanilla HBM warm | 15/20 | 0/20 |
| 默认 | VeriCache DRAM warm | 15/20 | 0/20 |
| 默认 | VeriCache 晚淘汰重算 | 20/20 | 20/20 |
| 默认 | VeriCache NVMe warm | 15/20 | 0/20 |
| Batch invariant | Vanilla HBM warm | 20/20 | 20/20 |
| Batch invariant | VeriCache DRAM warm | 20/20 | 20/20 |
| Batch invariant | VeriCache 晚淘汰重算 | 20/20 | 20/20 |
| Batch invariant | VeriCache NVMe warm | 20/20 | 20/20 |

默认模式下，DRAM 与 NVMe warm 结果逐项等于 vanilla HBM warm，三条路径与冷跑的差异出现在同一组 prompt。验收复跑给 vanilla 和 VeriCache 同时设置 `VLLM_BATCH_INVARIANT=1`，显式指定 `FLASH_ATTN`，并录制同模式的 vanilla 冷跑基准。在两种模式下，注入的晚淘汰都由 load-error callback 报告。

## Trace 窗口与校准

按完整 prefix 去重后，至少 1,500 行的窗口会超出计划的工作集预算。各 trace 从 25%、50% 和 75% 三处开始构造连续候选窗口，增长至约 130 GiB，再取中位输入和输出长度最接近整个过滤后 trace 的候选窗口。超限判断预留 32 个 chat template token。

| Trace | 原始窗口 [start, stop) | 保留 | 过滤 | 估算 prefill KV 工作集 |
| --- | --- | ---: | ---: | ---: |
| toolagent_trace | [5902, 6236) | 317 | 17 (5.09%) | 130.02 GiB |
| conversation_trace | [9023, 9205) | 172 | 10 (5.49%) | 130.10 GiB |

两条 trace 共 14 条在线探测均返回 HTTP 200，每条的 `prompt_tokens` 都等于离线模板 tokenization，观测的模板增量为 12 token。`cached_tokens` 都等于按实发 token 序列计算的 block-aligned prefix 上界。窗口和 prompt cache 的 SHA256 清单保存在 `traces/frozen/SHA256SUMS`。

## 原始记录

- 汇总目录 `/data/nvme2/zxw/vericache_phase3/results/stage0_step2`。各子运行的参数与二进制 SHA256 见 `manifest.json`。
- 原始请求、layout 和验收结果见 `requests.jsonl` 与 `summary.json`。Prometheus 快照路径和 connector 计数见 `server_metrics.json`。
- 所有实验 claim 均核对为 `released`，运行目录均已 unlink。NVMe correctness 运行的实例 quota 为 64 GiB。
- 核心 crate、root Cargo 文件及 TCB 审计脚本经 Git 差异核对。
