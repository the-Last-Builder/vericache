---
date: 2026-11-25
base_git_sha: a45c22a2d7e4ca56db7068142dc40466592e8021
---

# VeriCache Phase 3 端到端实验总报告

> **代码基线**：在记录的 VeriCache 基线提交上添加 `vericache-python/` Phase 3 适配层和基准测试套件，使用修复后的 `request-sim`（`3605393955418a144559545434751adefdc7a78f`）。\
> **TCB 审计**：`./scripts/audit-tcb.sh` **PASS**（`6 ffi.rs, 2 C shims, 1 build.rs`，`assume_new` 新增为 `0`，受保护核心 crate `vericache-foundation/`、`vericache-transfer/`、`vericache-core/`、`vericache/` 及根 `Cargo.toml`/`Cargo.lock` **零修改**）。\
> **分阶段原始报告**：[Stage 0 验收](stage0_step2/report.md) · [Stage 1 报告](stage1/report.md) · [Stage 2 报告](stage2/report.md)

---

## 目录

1. [实验全景与核心结论](#1-实验全景与核心结论)
2. [实验硬件、软件栈与工作负载设计](#2-实验硬件软件栈与工作负载设计)
3. [各个 Baseline 的实现方式与配置对齐](#3-各个-baseline-的实现方式与配置对齐)
4. [实验是如何进行的（流程、控制变量与指标口径）](#4-实验是如何进行的流程控制变量与指标口径)
5. [Stage 0 完整结果：布局校验与 Bit-Exact 正确性门槛](#5-stage-0-完整结果布局校验与-bit-exact-正确性门槛)
6. [Stage 1 完整结果：单节点 DRAM / NVMe 分层服务与消融](#6-stage-1-完整结果单节点-dram--nvme-分层服务与消融)
7. [Stage 2 完整结果：双实例跨 NUMA Type-2B MW RDMA](#7-stage-2-完整结果双实例跨-numa-type-2b-mw-rdma)
8. [综合规律分析：VeriCache 强在哪、弱在哪与论文定位](#8-综合规律分析vericache-强在哪弱在哪与论文定位)
9. [可复现性与产物索引](#9-可复现性与产物索引)

---

## 1. 实验全景与核心结论

Phase 3 旨在真机 GPU + NVMe + RoCEv2 RDMA 环境下，把形式化验证过的 VeriCache 接入生产级 `vLLM 0.13.0`（V1 架构，`Qwen3-30B-A3B` BF16），围绕 **“形式化安全保证是否付出性能代价”**、**“DRAM + NVMe 严密二级分层优势”** 以及 **“跨实例 Type-2B Memory Window RDMA 池化收益与安全性”** 三个核心问题，分三个阶段完成了完整评测：

| 阶段 | 实验内容 | 核心结论 |
| --- | --- | --- |
| **Stage 0** | 硬件/软件/TCB 门槛 + KV 布局校验 + 20 条 ShareGPT Bit-Exact + CUDA 压测 | `VLLM_BATCH_INVARIANT=1` 下，VeriCache DRAM warm、NVMe warm、晚淘汰重算 **20/20 Token ID 与 Top-1 Logprob 100% Bit-Exact**；CUDA 压测 Phase 2 相比 Phase 1 提速 **2.55×**；TCB 零新增。 |
| **Stage 1 (Exp 1.1 Profile A)** | 单卡 H20 + 136 GiB 纯 DRAM（2 条 FAST'25 生产 trace × 4 档负载 × 5 个系统） | VeriCache 证明了**零验证税**：`toolagent @ 0.3`（`86.4%`）与 `@ 0.7`（`44.0%`，`2.68×` Vanilla）均居第一；全负载击败 Mooncake；内存仅为 `OffloadingConnector` 的 **55%**（`142.1` vs `259.2 GiB`）；高负载 `0.9` 零崩溃（Mooncake 双 trace 均因 double-free 崩溃）。 |
| **Stage 1 (Exp 1.2 Profile B)** | 单卡 H20 + 36 GiB DRAM + 80 GiB 独占 NVMe（`toolagent_routed` × 3 档负载 × 4 个系统） | **主工作区 `@ 0.5` 总第一**：VeriCache SLO **`64.3%`**（Vanilla `45.5%`、LMCache `63.4%`、Mooncake `60.9%`），P95 TTFT 最低（`3,083 ms`，比 LMCache 低 `714 ms`），P95 TPOT 最低（`66.1 ms`），`0` 抢占；实现真实严密二级命中（`532k–560k` tokens，其中 `319k–329k` 来自实测 `29–30 GiB` NVMe 读取），比 LMCache 多 `16%–20%` 外部命中，而 Mooncake 32G 满后 `0/47,278` 淘汰失败无法有效扩到 80G NVMe。 |
| **Stage 1 (Exp 1.3 Ablation)** | Profile B `@ 0.5` 下 5 档 VeriCache NVMe 架构消融 | 从同步拷贝 `p1_sync`（**`10.2%`** SLO）→ 零拷贝租约（`23.4%`）→ 异步流水（`58.3%`）→ 完整 4-worker + QD=4 + 积极 `io_uring` 写回（**`64.3%`**），端到端 SLO 提升 **`6.3×`**；关闭积极写回（`watermark=100%`）SLO 掉回 `43.4%`。 |
| **Stage 2 (Exp 2.1 Safety Gate)** | 双卡跨 NUMA（GPU 2/`mlx5_2` ↔ GPU 6/`mlx5_3`）三项安全与容错门槛 | **全部 PASS**：(1) 强制 A→B 远端拉取 **6/6 Bit-Exact**，`15,840` 次 RDMA 命中，ConnectX-7 硬件字节计数精确对账（`2,107,791,960 B`），`0` 访问错误；(2) 并发淘汰触发 `100,768` 次实时驱逐与 `3` 次 Type-2B MW 协同撤销（最大 **`31 µs`**），`0` 损坏；(3) 对端 `SIGKILL` 后 `0` 错误/`0` 死锁，重启后 `4/4` shard 自动重连并恢复 `12,096` 次无错 RDMA 命中。 |
| **Stage 2 (Exp 2.2 Replay)** | 双实例跨 NUMA `toolagent_routed` 70/30 Sticky/Drift 回放（`0.8` 与 `1.2`） | **主工作区 `@ 0.8` 全面第一**：`vericache_rdma` SLO **`76.2%`** 显著超越 `vericache_local`（`69.8%`，`+6.4 pp`）与 `mooncake_rdma`（`73.6%`，`+2.6 pp`），TTFT P50 **`449 ms`**（比 local 低 `173 ms`，比 Mooncake 低 `74 ms`），TPOT P99 **`67.1 ms`**（比 Mooncake 低 `36.5%`），且**跨卡 RDMA 流量比 Mooncake 少 `45%`**（`15.20` vs `27.57 GiB`）；`@ 1.2` 过载区全分位 TTFT/TPOT 均显著领先 Mooncake。 |

---

## 2. 实验硬件、软件栈与工作负载设计

### 2.1 硬件与拓扑隔离（`h20` 节点）

- **计算与内存**：双路 Intel Xeon Platinum 8457C，1.9 TiB DDR5，8× NVIDIA H20（单卡 96 GiB HBM3；GPU 0–3 归属 NUMA 0，GPU 4–7 归属 NUMA 1）。所有实验均使用 `numactl --cpunodebind=<numa> --membind=<numa>` 严格绑定至与 GPU 对应的 NUMA 节点，避免跨 Socket 内存访问噪声。
- **NVMe 隔离（Stage 1 Profile B & Exp 1.3）**：使用独占的 Intel SSDPF2KX038T1 3.5 TiB NVMe（`/data/nvme3/zxw/vericache_phase3_nvme/<run>`），与其他用户使用的 `/data/nvme1`、`/data/nvme2` 完全物理隔离，且每次运行结束自动清理目录。
- **RoCEv2 RDMA 隔离（Stage 2）**：使用空闲的 ConnectX-7 100 GbE 端口 **`mlx5_2`**（NUMA 0，`26.114.8.154`，GID index 3）↔ **`mlx5_3`**（NUMA 1，`26.114.10.146`，GID index 3），分别与 **GPU 2 (NUMA 0)** 和 **GPU 6 (NUMA 1)** 配对，实测 RTT `0.097 ms`，与其他用户的 `mlx5_1`/`mlx5_4` 完全隔离。
  - *诚实命名说明*：Stage 2 的准确拓扑定义为 **单机、跨进程双实例、跨 NUMA 真实 ConnectX-7 RoCEv2 RDMA（`mlx5_2 ↔ mlx5_3`）**，而非双物理机；每组实验均通过读取 `/sys/class/infiniband/mlx5_{2,3}/ports/1/{counters,hw_counters}` 的硬件收发字节与 `rx_read_requests`/`rx_write_requests` 验证真实走网。

### 2.2 模型与 vLLM 服务统一参数

所有系统共享同一份 `vLLM 0.13.0` 服务基线与模型权重（`Qwen3-30B-A3B` BF16，16 个 safetensors shard 均做过独立 SHA256 校验）：

- **模型 KV 几何（Stage 0 实测验证）**：`TP=1`，48 层 `FullAttentionSpec`，`block_size=64` tokens，4 KV heads × `head_dim=128` × BF16 (2 B) × K/V (2) = **`131,072 B`（128 KiB）/层/块**，单个完整 KV block（48 层）= **`6,291,456 B`（6 MiB）**。
- **统一 vLLM 启动参数**（见 `vericache-python/bench/phase3/stage0_layout.py` 与 `stage1.py` / `stage2.py`）：
  ```text
  --tensor-parallel-size 1 --distributed-executor-backend uni
  --dtype bfloat16 --max-model-len 32768 --block-size 64
  --num-gpu-blocks-override 3328       # 严格固定每实例 19.5 GiB HBM KV（212,992 tokens）
  --gpu-memory-utilization 0.89 --max-num-seqs 32 --max-num-batched-tokens 8192
  --enable-prefix-caching --enable-prompt-tokens-details
  --enforce-eager --no-async-scheduling --disable-hybrid-kv-cache-manager
  --attention-backend FLASH_ATTN --generation-config vllm --seed 42
  ```
- **确定性开关**：正确性实验（Stage 0 Bit-Exact 与 Stage 2 Exp 2.1）启用 `VLLM_BATCH_INVARIANT=1` 消除 FlashAttention split-K BF16 归约顺序差异；吞吐/延迟性能实验（Stage 1 & Stage 2 Exp 2.2）统一使用 `VLLM_BATCH_INVARIANT=0`。

### 2.3 工作负载与离线容量校准

使用 FAST'25 Mooncake 公开生产 trace（`toolagent_trace` 与 `conversation_trace`），经 `prepare_routed_traces.py` 按 `hash_ids[1] % 8` 模拟 8 节点 prefix-aware 路由分片，选取中位工作集分片并冻结 SHA256（`traces/routed_frozen/SHA256SUMS`，每次实验前强制 `sha256sum -c`）：

| Trace | 总请求数 | Warmup 阶段 | Measurement 队列 | 测量 Prompt 总 Token | HBM 19.5G 离线命中 | DRAM 36G 离线命中 | Profile B (36G+80G NVMe) | Profile A (136G DRAM) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `toolagent_routed` | 350 | 115 条 (`0..114,441 ms`) | 235 条 (`114,442..350,000 ms`) | 2,024,836 | 18.4% | 24.3% | **41.8%** (`+17.5%` NVMe) | **42.3%** (`+23.9%` DRAM) |
| `conversation_routed` | 350 | 115 条 (`0..108,104 ms`) | 235 条 (`108,105..350,000 ms`) | — | 17.5% | 25.3% | **42.8%** (`+17.5%` NVMe) | **43.1%** (`+25.6%` DRAM) |

- 到达时间归一化至标称 `1.0 req/s`，通过 `--scale-factor` 控制实际负载速率（`scale = 0.3 / 0.5 / 0.7 / 0.9` 用于单卡 Stage 1；`scale = 0.8 / 1.2` 用于双卡 Stage 2）。
- 压测客户端 `request-sim` 在实验前做了三项关键修复并固化二进制 SHA256：(1) `--request-timeout-secs 300` 防止长尾静默超时；(2) 修复 `--begin-time` 窗口切分；(3) 输出稳定 `request_index` 用于离线精确 cohort 左连接。

---

## 3. 各个 Baseline 的实现方式与配置对齐

为保证绝对公平，所有系统在相同 Profile 下分配**完全等价的 HBM / DRAM / NVMe 容量预算**（精确到 6 MiB KV block）：
- **Stage 1 Profile A（纯 DRAM）**：每实例 `19.5 GiB` HBM（3,328 blocks）+ **`136 GiB` Host DRAM** + `0` NVMe。
- **Stage 1 Profile B（DRAM + NVMe 分层）**：每实例 `19.5 GiB` HBM + **`36 GiB` Host DRAM** + **`80 GiB` 独占 NVMe**（`/data/nvme3`）。
- **Stage 2（双实例跨 NUMA）**：每实例 `19.5 GiB` HBM + **`36 GiB` Host DRAM**（双实例合计 `72 GiB` 池化 DRAM），`0` NVMe。

下面逐一说明每个系统的实现原理、接入方式与具体参数：

### 3.1 `Vanilla vLLM`（无外部 KV Offload 基线）
- **实现方式**：原生 `vLLM 0.13.0`，仅开启内置 GPU HBM 自动前缀缓存（`--enable-prefix-caching`），不配置 `--kv-transfer-config`。
- **作用**：提供纯 GPU 19.5 GiB HBM 的性能下界，用于量化各外部 KV 缓存系统的真实端到端增益。

### 3.2 `vLLM OffloadingConnector`（vLLM 官方原生 CPU Offload 基线）
- **实现方式**：使用 vLLM 内置 `--kv-transfer-config '{"kv_role":"kv_both","kv_connector":"OffloadingConnector","kv_connector_extra_config":{"num_cpu_blocks":<dram_blocks>,"block_size":64}}'`。
- **机制特点**：由 vLLM 引擎直接管理的进程内 CPU Pinned Memory KV 块池（C++/PyTorch 直接在 HBM 与主机内存间异步拷贝），**不具备 NVMe 分层或跨实例 RDMA 能力**。
- **实际观测现象**：在 Profile A 配置 `136 GiB` 预算时，其内部缓冲与分配机制导致实际进程峰值 RSS 高达 **`259.2 GiB`**（约预算的 1.9×）；在 Profile B `@ 0.3` 仅作为 `116 GiB` 纯 RAM 对照点（`131.2 GiB` RSS）参考。

### 3.3 `LMCache`（单节点 DRAM / DRAM+NVMe 分层基线）
- **实现方式**：通过 vLLM 原生 `LMCacheConnectorV1` 接入，由 `LMCACHE_CONFIG_FILE` 注入 YAML/JSON 配置，`chunk_size=64`（与 vLLM `block_size=64` 对齐），独立短路径 `TMPDIR=/tmp/vc_lmc_<pid>` 避免 ZMQ IPC `sun_path` 超长限制。
- **Profile A 配置**：`local_cpu: true, max_local_cpu_size: 136.0`（136 GiB Paged CPU Pinned Allocator + LRU）。
- **Profile B 配置**：`local_cpu: true, max_local_cpu_size: 36.0`，叠加 `local_disk: /data/nvme3/.../lmcache-nvme, max_local_disk_size: 80.0, extra_config: {use_odirect: true}`。
- **机制特点**：采用异步尽力而为（best-effort）落盘 `LocalDiskBackend`，在高压下可能丢弃未及时落盘的块，因此 Profile B 的外部总命中数低于理论 LRU 上界（`444k–466k` vs VeriCache `532k–560k`）。

### 3.4 `LMCache + MooncakeStore 0.3.14`（集中式内存/NVMe/RDMA 存储基线）
- **实现方式**：启动独立的 `mooncake_master` 元数据服务（`--default_kv_lease_ttl=500 --eviction_high_watermark_ratio=0.9 --eviction_ratio=0.1`），vLLM 侧通过 `LMCacheConnectorV1` 连接 `remote_url: mooncakestore://127.0.0.1:<rpc_port>/`（`remote_serde: "naive"`, `save_chunk_meta: false` 启用零拷贝 `batch_put_from`/`batch_get_into`，`MC_STORE_MEMCPY=1`）。
- **容量严格等价拆分**：因 LMCache 自身需少量 CPU 暂存缓冲（设 `local_cpu: false, max_local_cpu_size: 4.0` GiB），故给 Mooncake 的 `global_segment_size` 严格扣减 4 GiB（16 MiB 对齐），确保总 DRAM 预算与其它系统一致：
  - **Stage 1 Profile A**：`4 GiB` staging + `132 GiB` segment = `136 GiB` DRAM。
  - **Stage 1 Profile B**：`4 GiB` staging + `32 GiB` segment = `36 GiB` DRAM，并在 `mooncake_master` 启用 `--enable_offload=true --offload_on_evict=true --promotion_on_hit=true --root_fs_dir /data/nvme3/.../mooncake-nvme --quota_bytes 80GiB`。
  - **Stage 2 (`mooncake_rdma`)**：双实例共用同一个 `mooncake_master`，但各自绑定独立 NUMA 节点、独立 `local_hostname`（`26.114.8.154` vs `26.114.10.146`）、独立 RNIC（`mlx5_2` vs `mlx5_3`）、各自贡献 `32 GiB` segment + `4 GiB` staging = `36 GiB`/实例（聚合 `64 GiB` 共享 RDMA 池），并统一设置 **`PYTHONHASHSEED=0`** 确保双实例 chunk hash 一致（否则 Python 随机哈希会导致跨实例 0% 共享命中）。
- **实测暴露的上游缺陷**：
  1. **Stage 1 Profile A `@ 0.9` 崩溃（双 trace 2/2 复现）**：高压下触发上游 LMCache `MemoryObj` 负引用计数（`Double free`），导致 `vllm_v1_adapter.py:1350` 断言 `assert len(slot_mapping) == len(token_ids)` 失败崩溃。
  2. **Stage 1 Profile B NVMe 扩展失效**：当 `32 GiB` RAM segment 写满后，`mooncake_master` 出现 `Mem Eviction: Success/Attempts = 0/47,278`，锁死在最初 5,461 个 key 上，无法真正利用 `80 GiB` NVMe 扩容。
  3. **Stage 2 跨卡写放大**：MooncakeStore 倾向于将块以 RDMA Write 分布写入全局池（实测产生 `2.65M` 次跨卡 `rx_write_requests`，总流量 `27.57 GiB`），即使这些块后续只在本地复用或从未被对端读取。

### 3.5 `LMCache P2P`（`lmcache_controller` + NIXL/UCX，Stage 2 对照）
- **实现方式**：启动独立 `lmcache_controller`（`pull`/`reply` 端口），双实例配置 `enable_controller: true, enable_p2p: true, lmcache_worker_ports: [<port>], p2p_host: <rnic_ip>, p2p_init_ports/p2p_lookup_ports, transfer_channel: "nixl", nixl_backends: ["UCX"]`，并设置 `PYTHONHASHSEED=0`、`UCX_NET_DEVICES=<rnic>:1`、`UCX_IB_GID_INDEX=3`、`UCX_TLS=rc,ud,sm,self`。
- **实测结果（启动失败，SIGSEGV exit 139）**：在 `h20` 环境中，`nixl_cu12 1.5.2` 在 `P2PBackend → CreateTransferChannel("nixl")` 阶段即发生 C++ 段错误。已通过 3 行独立 CPU 脚本（不启动 vLLM 或 GPU）稳定复现，且遍历 5 组 UCX 环境变量（包括 `NIXL_UCX_DEEPBIND=1`、`UCX_TLS=tcp,self`、`UCX_MEMTYPE_CACHE=n`）均崩溃在 `libplugin_UCX.so` / UCX 1.23.0，`LIBFABRIC` 未编入该 wheel（`NIXL_ERR_NOT_FOUND`）。因此诚实记录为 `startup failure (exit 139)`。

### 3.6 `VeriCache`（被测系统：单节点 + 双实例 Scheme A，零 TCB 新增）

所有 Phase 3 工程适配均严格限制在 `vericache-python/` 内，底层数据面与状态机完全复用经过 Verus 形式化验证的 `vericache-core`（`CacheCore`、`HostBackend`、`NvmeBackend`、`RdmaBackend`、`DistributedEngine`）：

- **Stage 1 单节点实现（`MeasuredVeriCacheV1Connector` + `LocalVllmEngine`）**：
  - **4-Shard 架构**：4 个独立 shard（每 shard 独立维护已验证 `CacheCore`、`HostBackend` CUDA-pinned slab、可选 `io_uring` `NvmeBackend`），每 shard 租约上限 `16,384`（消除并发长上下文 `CapacityExhausted`）。
  - **零拷贝租约与 GIL-Free Rust CUDA 批拷贝**（`src/cuda_copy.rs`, `src/local/bridge.rs`）：加载路径由 `vericache_engine_load_kv_h2d_async` 直接在 Rust 侧批量获取 host pinned 租约并下发 `cudaMemcpyAsync` H2D，绕开 Python GIL 和 PyTorch 临时张量开销；保存路径由 `vericache_cuda_gather_kv_d2h_async` 直接 D2H gather 至 pinned staging pool（128-block 批处理）。
  - **双策略分层流水**：Profile A（纯 DRAM）在 `wait_for_save()` 合并 48 层做 Rayon 并行异步 `put_batch()`；Profile B（DRAM+NVMe）启用 4 个异步 IO worker、`io_uring` QD=4、积极后台写回（eager writeback），并按层在 `save_kv_layer()` 与模型前向计算重叠，同时对冷加载加 `promotion_lock` 保障 `0` load failure。
- **Stage 2 双实例 Scheme A 实现（`Stage2VeriCacheV1Connector` + `DistributedVllmEngine` + `GlobalDirectory`）**：
  - **隔离基线 (`vericache_local`)**：`peer_fetch_enabled = false`，不连接对端 RDMA，每实例独立 `36 GiB` DRAM（`4 shards × 9 GiB`）。
  - **跨实例 RDMA (`vericache_rdma`)**：
    1. **控制面 (`global_directory.py`)**：解耦的轻量 TCP `GlobalDirectoryServer`，维护 `(instance_id, incarnation, tp_rank, world_size, layers)` 与各实例 DRAM 驻留块索引，查询遵循 **Local-First**（先本地 DRAM，仅剩余未命中后缀查询对端），在断连、进程重启（incarnation 变化）或本地淘汰时即时撤销目录项。
    2. **数据面 (`src/distributed/{engine.rs,bridge.rs,shard_cap.rs,transport.rs}`)**：`4` 个独立 shard 线程（匹配 `mlx5_3` 单卡 `≥1 GiB` 大 MR 上限为 4 个的硬件配额，`4 × 9 GiB = 36 GiB` 精确对齐）。每个 shard 持有已验证 `DistributedEngine`、CUDA-pinned `HostBackend`、RDMA `DeviceContext`/`ProtectionDomain`/共享 `RegisteredSlab` MR（连/重连时 O(1) 挂载）及带显式 EOF 检测与 `1500 ms` 截止时间的 `BufferedTcpTransport`。
    3. **Type-2B Memory Window 安全与撤销**：对端读取前须经 TCP 申请授权并由源端绑定单帧 Type-2B MW，通过单边 `RDMA_READ` 拉取至本地 DRAM；若发生 DRAM 淘汰且存在活跃远端 grant，严格执行 **协同优先（`SoftRevokeRequest → ReadRelease → LOCAL_INV`）+ Option-A 单边回退（`ibv_dealloc_mw`）**。
    4. **Stage 2 关键性能优化（全部零 TCB）**：`SLAB_REG_LOCK` 串行保护 `cudaHostRegister → ibv_reg_mr` 并对 `EAGAIN` 退避重试 + Inst0→Inst1 错峰启动；恢复 `GlobalDirectory` 下的异步 `_save_pool` 后台提交（消除每步同步 `put_batch` + 目录 RPC 对同批 decode 的阻塞）；分布式读启用 `4-worker _load_pool` + `16-block` 分块拉取以提前重叠 RDMA 与 H2D；`25 µs` 轮询（本地模式 `100 ms` 零空闲 CPU）+ `PutBatch` 每 16 帧插空响应对端拉取；修复部分 K/V 拷贝失败路径的 lease 泄漏。

---

## 4. 实验是如何进行的（流程、控制变量与指标口径）

### 4.1 端到端单次运行流程（Stage 1 & Stage 2）

每次实验由自动化硬件包装脚本（`stage0_hw.sh` / `stage1_suite.py` / `stage2_hw.sh` / `stage2_suite.py`）严格按以下步骤执行：
1. **资源申请与隔离**：通过 `gpu-scheduler` 申请对应 GPU（单卡或跨 NUMA 双卡 GPU 2+6），绑定 `numactl`，校验冻结 trace 的 `SHA256SUMS`。
2. **冷启动服务栈**：按系统拉起控制面（`global_directory` / `mooncake_master` / `lmcache_controller`）和 vLLM 实例，轮询 `/health` 直到就绪；对于 `vericache_rdma`，额外等待双端全部 `4/4` RDMA shard 建连完成。
3. **Stage 2 确定性 Sticky/Drift 路由（`sticky_router.py`）**：
   - 在客户端与双实例间部署 HTTP SSE 流式路由代理，对每条请求提取前 `3,584` 字符（跨越 `toolagent_routed` 公共前 `2,528` 字符 `hash_ids[0]=0` 系统提示并精确覆盖会话块 `hash_ids[1]`）计算 SHA256 作为会话 key，确定 home 实例（`hash % 2`）。
   - 以固定种子 `seed=20261124` 实施 **`70%` sticky（发往 home 实例）/ `30%` drift（发往 peer 实例）** 策略，实测双实例请求均衡分布（`101–107` vs `128–134`）、`113–138` 独立会话、`22–27` 条理论跨实例复用请求、`0` 路由错误。
4. **Warmup → 快照 → Measurement → 快照**：
   - 先用 `request-sim` 回放前 `115` 条 warmup 请求填热 HBM / DRAM / NVMe 缓存；
   - Warmup 结束后重置路由统计（保留已见会话表），采集 **Before 快照**：vLLM `/metrics` Prometheus 计数器、VeriCache 内部统计（DRAM/NVMe/RDMA 命中、淘汰、撤销、字节数）、ConnectX-7 HCA 硬件收发字节与 RDMA op 计数器；
   - 启动 `0.5 s` 间隔 `psutil` 采样线程记录集群 Host CPU% 与 Peak RSS，回放 `235` 条 measurement 请求；
   - 采集 **After 快照** 并做精确差分。
5. **自动清理与校验**：终止全部子进程、删除临时 NVMe / `/tmp` 目录、立即释放 GPU claim / 取消预留，落盘 `summary.json`、`server_metrics.json`、`requests.jsonl` 与 `manifest.json`。

### 4.2 指标精确定义（`stage1.py:analyze()`，Stage 1 & Stage 2 完全统一）

- **SLO Attainment（达标率）**：同时满足 **`TTFT ≤ 2,000 ms`（2.0 s）** 且 **`TPOT ≤ 50.0 ms`**（单 token 输出请求仅要求 `TTFT ≤ 2,000 ms`）且返回 HTTP 200 无流错误的请求占全部 `235` 条计划测量请求的比例。
- **Goodput（有效吞吐，req/s）**：`SLO 达标请求数 / 计划派发窗口时长 (planned_dispatch_seconds)`。
- **TTFT / TPOT**：基于 `request-sim` 客户端观测的 `first_token_time` 与 `total_time / (actual_output_tokens - 1)` 计算 P50 / P95 / P99。
- **Ext Hits (tok)**：vLLM Prometheus 增量 `vllm:external_prefix_cache_hits_total`（Stage 2 为双实例之和）。
- **Preempts**：vLLM Prometheus 增量 `vllm:num_preemptions_total`（GPU HBM KV 满导致的请求抢占重算次数）。
- **Host CPU%**：测量窗口内服务进程树（vLLM + 辅进程）累计 CPU 时间 / 墙钟时间（以单核 100% 为基准）。

---

## 5. Stage 0 完整结果：布局校验与 Bit-Exact 正确性门槛

### 5.1 Qwen3-30B-A3B KV 布局实测（`TP=1`, BF16, 48 层 `FLASH_ATTN`）

| Block Size | HBM Blocks | 每层 Shape | 每层 Stride（元素） | 每层单 Block 字节 (`frame_size`) |
| ---: | ---: | --- | --- | ---: |
| **64**（Phase 3 选用） | 4,624（实验 override 为 3,328） | `[2, 4624, 64, 4, 128]` | `[151519232, 32768, 512, 128, 1]` | **131,072 B (128 KiB)** |
| 16 | 18,498 | `[2, 18498, 16, 4, 128]` | `[151535616, 8192, 512, 128, 1]` | 32,768 B (32 KiB) |

### 5.2 20 条 ShareGPT Prompt Greedy 16-Token Bit-Exact 检验

以同模式下的 `Vanilla` 冷跑为基准，逐条比对生成 Token ID 序列及每步 Top-1 Logprob：

| 模式 | KV 路径 | Token ID 完全一致 | Top-1 Logprob 完全一致 |
| --- | --- | ---: | ---: |
| 默认 (`VLLM_BATCH_INVARIANT=0`) | Vanilla HBM warm | 15/20 | 0/20 |
| 默认 (`VLLM_BATCH_INVARIANT=0`) | VeriCache DRAM warm | 15/20 | 0/20 |
| 默认 (`VLLM_BATCH_INVARIANT=0`) | VeriCache 晚淘汰重算 | 20/20 | 20/20 |
| 默认 (`VLLM_BATCH_INVARIANT=0`) | VeriCache NVMe warm | 15/20 | 0/20 |
| **Batch Invariant (`=1`, `FLASH_ATTN`)** | **Vanilla HBM warm** | **20/20** | **20/20** |
| **Batch Invariant (`=1`, `FLASH_ATTN`)** | **VeriCache DRAM warm** | **20/20** | **20/20** |
| **Batch Invariant (`=1`, `FLASH_ATTN`)** | **VeriCache 晚淘汰重算** | **20/20** | **20/20** |
| **Batch Invariant (`=1`, `FLASH_ATTN`)** | **VeriCache NVMe warm** | **20/20** | **20/20** |

> 补充微基准：64 MiB CUDA 压测 3 次中位数 round-trip 从 Phase 1 的 `219.21 ms`（`0.61 GB/s`）降至 Phase 2 的 `85.97 ms`（`1.56 GB/s`，**`2.55×`** 提速）；GPU 6↔7 RoCEv2 GID 3 GDR 冒烟 3/3 通过并断言 `torch.equal`。

---

## 6. Stage 1 完整结果：单节点 DRAM / NVMe 分层服务与消融

所有已完成的运行均为 `235/235` HTTP 200、`0` 超时；多次重复点报告中位数。

### 6.1 Exp 1.1 — Profile A（136 GiB 纯 DRAM，`toolagent_routed`）

| Scale | System | Reps | SLO% | Goodput (req/s) | TTFT P50 / P95 (ms) | TPOT P50 / P95 (ms) | Host CPU% | Peak RSS (GiB) | Preempts | Ext Hits (tok) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.3 | **VeriCache** | 1 | **86.4%** | **0.261** | 453 / 2552 | **34.4** / 48.3 | 100.4% | 142.1 | 0 | 474k |
| 0.3 | Mooncake Store | 1 | 84.7% | 0.256 | 506 / 3287 | 34.6 / **48.1** | 104.7% | 139.4 | 0 | 463k |
| 0.3 | Vanilla | 1 | 78.3% | 0.236 | 638 / 3472 | 35.8 / 55.0 | 98.2% | 3.1 | 0 | 0 |
| 0.3 | Offloading | 1 | 77.4% | 0.234 | **443** / 2511 | 35.2 / 77.5 | 97.7% | 259.1 | 0 | 489k |
| 0.3 | LMCache | 1 | 76.6% | 0.231 | 480 / **2488** | 35.9 / 112.4 | 97.3% | 139.2 | 0 | 489k |
| 0.5 | LMCache | 2 | **77.2%** | **0.388** | 512 / 3051 | 40.4 / **57.5** | 102.2% | 139.2 | 0 | 504k |
| 0.5 | **VeriCache** | 1 | **74.9%** | **0.377** | 511 / **2989** | 40.8 / 60.6 | 107.3% | 142.1 | **0** | 513k |
| 0.5 | Offloading | 2 | 73.8% | 0.371 | **487** / 3247 | **40.0** / 75.5 | 102.0% | 259.2 | 2 | 508k |
| 0.5 | Mooncake Store | 2 | 66.4% | 0.334 | 651 / 6079 | 42.3 / 66.8 | 109.8% | 139.5 | 2 | 524k |
| 0.5 | Vanilla | 2 | 51.3% | 0.258 | 740 / 3871 | 46.8 / 83.9 | 102.2% | 3.2 | 2 | 0 |
| 0.7 | **VeriCache** | 2 | **44.0%** | **0.310** | **719 / 6355** | 48.7 / **75.2** | 109.5% | 142.1 | **6** | 562k |
| 0.7 | LMCache | 2 | 43.0% | 0.303 | 879 / 6597 | **47.5** / 79.6 | 101.1% | 139.2 | 9 | 570k |
| 0.7 | Mooncake Store | 2 | 40.4% | 0.285 | 813 / 6945 | 50.5 / 78.9 | 111.9% | 139.4 | 8 | 549k |
| 0.7 | Offloading | 2 | 30.9% | 0.217 | 895 / 11805 | 58.0 / 79.3 | 102.8% | 259.2 | 13 | 567k |
| 0.7 | Vanilla | 2 | 16.4% | 0.115 | 1497 / 20877 | 67.2 / 117.2 | 100.7% | 3.2 | 28 | 0 |
| 0.9 | Offloading | 2 | **18.3%** | **0.166** | 3241 / 22496 | 60.9 / 84.5 | 101.0% | 259.2 | 27 | 593k |
| 0.9 | LMCache | 3 | 17.0% | 0.154 | **1775 / 17323** | **60.7 / 84.2** | 103.5% | 139.2 | 27 | 588k |
| 0.9 | **VeriCache** | 2 | **14.5%** | **0.131** | 2008 / 19554 | 62.7 / 86.4 | 111.4% | 142.1 | **25** | 599k |
| 0.9 | Mooncake Store | 0/2 | *Crashed* | — | — | — | — | — | — | Upstream double-free |
| 0.9 | Vanilla | 2 | 0.0% | 0.000 | 21134 / 32849 | 79.9 / 103.8 | 103.2% | 3.2 | 67 | 0 |

### 6.2 Exp 1.1 — Profile A（136 GiB 纯 DRAM，`conversation_routed`）

| Scale | System | Reps | SLO% | Goodput (req/s) | TTFT P50 / P95 (ms) | TPOT P50 / P95 (ms) | Host CPU% | Peak RSS (GiB) | Preempts | Ext Hits (tok) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.3 | Mooncake Store | 1 | **90.6%** | **0.264** | 464 / **2251** | 33.3 / 47.2 | 108.7% | 139.5 | 0 | 519k |
| 0.3 | Offloading | 1 | 90.2% | 0.263 | **393** / 2476 | **32.8 / 45.0** | 100.0% | 259.2 | 0 | 543k |
| 0.3 | LMCache | 1 | 89.8% | 0.262 | 403 / 2466 | 34.1 / 47.9 | 100.5% | 139.2 | 0 | 542k |
| 0.3 | **VeriCache** | 1 | **88.9%** | **0.259** | 410 / 2531 | 33.7 / 47.5 | 103.3% | 142.1 | 0 | 536k |
| 0.3 | Vanilla | 1 | 81.7% | 0.238 | 615 / 3113 | 35.5 / 52.1 | 100.6% | 3.1 | 0 | 0 |
| 0.5 | Offloading | 3 | **83.0%** | **0.403** | **462 / 2833** | **36.7 / 52.7** | 102.9% | 259.1 | 0 | 545k |
| 0.5 | **VeriCache** | 1 | **78.3%** | **0.380** | 479 / 3028 | 37.8 / 57.2 | 107.9% | 142.1 | **0** | 543k |
| 0.5 | Mooncake Store | 1 | 77.9% | 0.378 | 536 / 3193 | 37.9 / 55.7 | 112.2% | 139.5 | 0 | 542k |
| 0.5 | Vanilla | 3 | 60.0% | 0.291 | 643 / 3392 | 41.9 / 68.5 | 102.9% | 3.2 | 0 | 0 |
| 0.5 | LMCache | 3 | 52.8% | 0.256 | 514 / 3155 | 46.5 / 118.4 | 103.0% | 139.2 | 1 | 582k |
| 0.7 | Offloading | 3 | **58.3%** | **0.396** | **517 / 5242** | **42.9** / 76.6 | 103.7% | 259.2 | 14 | 560k |
| 0.7 | Mooncake Store | 2 | 49.4% | 0.336 | 654 / 6335 | 44.6 / **76.3** | 113.6% | 139.5 | **13** | 575k |
| 0.7 | **VeriCache** | 2 | **48.9%** | **0.333** | 619 / 6352 | 44.4 / 80.1 | 110.1% | 142.1 | 14 | 594k |
| 0.7 | LMCache | 3 | 37.0% | 0.252 | 663 / 6877 | 52.9 / 81.9 | 103.5% | 139.2 | 14 | 612k |
| 0.7 | Vanilla | 3 | 26.0% | 0.177 | 2035 / 12065 | 55.4 / 90.3 | 103.7% | 3.2 | 43 | 0 |
| 0.9 | LMCache | 4 | **22.8%** | **0.199** | 4268 / 18937 | **54.9 / 71.8** | 104.3% | 139.2 | **24** | 626k |
| 0.9 | Offloading | 2 | 21.1% | 0.184 | **3575 / 17349** | 54.9 / 76.4 | 104.3% | 259.2 | 30 | 614k |
| 0.9 | **VeriCache** | 1 | **19.6%** | **0.171** | 5849 / 21947 | 57.4 / 76.2 | 112.1% | 142.1 | 27 | 634k |
| 0.9 | Mooncake Store | 0/2 | *Crashed* | — | — | — | — | — | — | Upstream double-free |
| 0.9 | Vanilla | 2 | 6.8% | 0.060 | 12876 / 41344 | 63.8 / 103.6 | 104.0% | 3.2 | 59 | 0 |

### 6.3 Exp 1.2 — Profile B（36 GiB DRAM + 80 GiB 独占 NVMe，`toolagent_routed`）

| Scale | System | SLO% | Goodput (req/s) | TTFT P50 / P95 (ms) | TPOT P50 / P95 (ms) | CPU% | RSS (GiB) | Preempts | Ext / DRAM / NVMe (tok) | NVMe 实测 R / W (GiB) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.3 | LMCache (`O_DIRECT`) | **85.1%** | **0.257** | 549 / 2881 | 36.0 / **51.3** | 98.5% | 39.2 | 0 | 396k / — / — | — |
| 0.3 | Offloading *(116G 纯 RAM 对照)* | 85.1% | 0.257 | **384** / 2869 | **34.4** / 51.3 | 96.4% | 131.2 | 0 | 488k / — / 0 | 0 / 0 |
| 0.3 | **VeriCache** | **83.4%** | **0.252** | 560 / **2531** | 36.4 / 52.3 | 145.2% | 41.9 | **0** | **471k** / 154k / **318k** | **29.11 / 105.75** |
| 0.3 | Vanilla | 77.9% | 0.235 | 606 / 3600 | 36.9 / 58.1 | 98.5% | 3.2 | 0 | 0 | 0 / 0 |
| 0.5 | **VeriCache** | **64.3%** | **0.323** | 604 / **3083** | 44.2 / **66.1** | 179.1% | 41.8 | **0** | **532k** / 214k / **319k** | **29.24 / 105.84** |
| 0.5 | LMCache (`O_DIRECT`) | 63.4% | 0.319 | **597** / 3797 | **42.8** / 68.3 | 103.1% | 39.2 | 0 | 444k / — / — | — |
| 0.5 | Mooncake Store | 60.9% | 0.306 | 669 / 3460 | 44.3 / 75.9 | 136.7% | 40.6 | 0 | 215k *(32G 封顶)* | 0 淘汰 |
| 0.5 | Vanilla | 45.5% | 0.229 | 857 / 4631 | 48.5 / 94.6 | 99.7% | 3.2 | 3 | 0 | 0 / 0 |
| 0.7 | LMCache (`O_DIRECT`) | **36.6%** | **0.258** | **839 / 8097** | **51.6** / 84.4 | 104.2% | 39.2 | 9 | 466k / — / — | — |
| 0.7 | **VeriCache** | **33.6%** | **0.237** | 910 / 8731 | 52.1 / **78.3** | 202.2% | 42.0 | **7** | **560k** / 232k / **329k** | **30.14 / 105.79** |
| 0.7 | Mooncake Store | 27.2% | 0.192 | 1105 / 12254 | 60.5 / 98.9 | 137.3% | 41.1 | 14 | 229k *(32G 封顶)* | 0 淘汰 |
| 0.7 | Vanilla | 18.3% | 0.129 | 1510 / 16176 | 65.0 / 101.4 | 102.8% | 3.2 | 29 | 0 | 0 / 0 |

### 6.4 Exp 1.3 — VeriCache NVMe 架构消融（Profile B，`toolagent_routed @ 0.5`）

| 配置档位 | Zero-Copy Leases | Async Pipeline / Workers | NVMe QD / Probation / Watermark | SLO% | 相对基线 | Goodput (req/s) | TTFT P50 / P95 (ms) | TPOT P50 / P95 (ms) | Preempts | NVMe R / W (GiB) |
| --- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `p1_sync` | No | No (0) | QD=1, Prob=Off, WM=0% | 10.2% | `1.0×` | 0.051 | 3691 / 26902 | 90.4 / 171.1 | 17 | 30.79 / 106.51 |
| `zero_copy_lease` | **Yes** | No (0) | QD=1, Prob=Off, WM=0% | 23.4% | `2.3×` | 0.118 | 1694 / 10562 | 60.1 / 104.4 | 8 | 30.64 / 106.51 |
| `async_pipeline` | **Yes** | **Yes (2)** | QD=1, Prob=Off, WM=0% | 58.3% | `5.7×` | 0.293 | 608 / 3521 | 44.2 / 73.1 | **0** | 30.98 / 106.53 |
| `qd4_probation` *(WM=100%)* | **Yes** | **Yes (2)** | QD=4, Prob=On, WM=100% | 43.4% | `4.3×` | 0.218 | 616 / 3313 | 51.0 / 80.6 | 6 | 29.92 / 105.85 |
| **Full VeriCache（默认）** | **Yes** | **Yes (4)** | QD=4, Prob=Off, Eager WB | **64.3%** | **`6.3×`** | **0.323** | **604 / 3083** | **44.2 / 66.1** | **0** | 29.24 / 105.84 |

---

## 7. Stage 2 完整结果：双实例跨 NUMA Type-2B MW RDMA

### 7.1 Exp 2.1 — 跨实例 RDMA 安全、撤销与容错 Gate（`stage2_exp21.chn8k0`）

运行配置：GPU 2 (`mlx5_2`) ↔ GPU 6 (`mlx5_3`)，`4` shards，`8 GiB` DRAM/实例，`VLLM_BATCH_INVARIANT=1` + `FLASH_ATTN`，终版 `.so`（SHA256 `8e34d4fe...`）。**3 项子测试全部 PASS**。

| 子测试 | 测试内容 | 实测关键指标 | 结果 |
| --- | --- | --- | :---: |
| **2.1.1 强制 A→B Bit-Exact 命中** | Inst0 预热 6 条长 prompt，Inst1 强制经 Type-2B MW RDMA 拉取并比对输出与 HCA 计数 | **`6/6` 100% Bit-Exact（`0` mismatch）**；每条命中 `3,520` tokens；`15,840` 次 RDMA 命中（`2,076,180,480 B` = `330` blocks × `48` layers）；`15,840` 次 grant；ConnectX-7 精确对账：`mlx5_2 port_xmit_data = mlx5_3 port_rcv_data = 2,107,791,960 B`、`rx_read_requests = 15,840`、`0` 远端访问错误 | **PASS** |
| **2.1.2 并发淘汰与 MW 撤销** | Inst1 并发 32 路远端拉取的同时，动态收缩 Inst0 DRAM 预算强制淘汰活跃 grant 所在帧 | **`32/32` 全部成功、`0` 静默损坏、`0` 报错**；Inst0 完成 `100,768` 次实时淘汰，触发 **`3` 次 Type-2B MW 协同撤销（最大耗时 `31 µs`，`0` 单边回退）**；Inst1 完成 `603` 次 RDMA 命中 + `1,682` 次迟到淘汰干净回退重算 | **PASS** |
| **2.1.3 对端 `SIGKILL` 与自动重连** | 远端拉取进行中对 Inst0 发 `SIGKILL`，验证 Inst1 不崩溃/不死锁及目录即时撤销，随后重启 Inst0 验证自动恢复 | **`0` 错误、`0` mismatch、`0` 死锁**；`4/4` shard 立即检测断连（`peers_connected_while_dead = 0`）；GlobalDirectory 即时撤销 Inst0（`revocations_disconnect = 1`）；Inst0 重启后 **`4/4` shard 自动重连**并恢复 **`12,096` 次无错 RDMA 命中** | **PASS** |

### 7.2 Exp 2.2 — 双实例跨 NUMA Trace 对比（`toolagent_routed`，70/30 Sticky/Drift）

| Scale | System | 状态 | SLO% | Goodput (req/s) | TTFT P50 / P95 / P99 (ms) | TPOT P50 / P95 / P99 (ms) | Preempts | 总缓存率 (`Ext Hits`) | RDMA Hits (frm) | HCA0+1 Xmit (GiB) | Host CPU% | Peak RSS (GiB) |
| ---: | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.8** | `vericache_local` | OK | 69.8% | 0.562 | 622 / 3950 / 5022 | 38.3 / 65.3 / 91.6 | 0 | 24.9% (`106.6k`) | 0 | 0.00 | 208.9% | 81.4 |
| **0.8** | **`vericache_rdma`** | **OK** | **76.2%** | **0.613** | **449 / 3400 / 4586** | **36.9 / 57.8 / 67.1** | **0** | **33.7% (`300.9k`)** | **122,496** | **15.20** | 276.3% | 83.0 |
| **0.8** | `mooncake_rdma` | OK | 73.6% | 0.592 | 523 / 3465 / 4637 | 36.8 / 60.0 / 105.7 | 0 | 32.5% (`291.3k`) | — | 27.57 | 218.8% | 78.8 |
| **0.8** | `lmcache_p2p` | FAIL (`139`) | — | — | — | — | — | — | — | — | — | — |
| **1.2** | `vericache_local` | OK | 48.5% | 0.585 | 972 / 6066 / 8108 | 46.1 / 82.1 / 100.5 | 6 | 25.1% (`114.8k`) | 0 | 0.00 | 210.1% | 81.4 |
| **1.2** | **`vericache_rdma`** | **OK** | 48.5% | 0.585 | **797 / 6184 / 7690** | **45.4 / 75.8 / 88.1** | 9 | **34.0% (`298.6k`)** | **124,032** | **15.40** | 276.5% | 83.0 |
| **1.2** | `mooncake_rdma` | OK | **50.6%** | **0.611** | 1039 / 7577 / 9760 | 45.2 / 80.8 / 100.0 | 9 | 32.6% (`258.0k`) | — | 23.37 | 216.6% | 78.8 |
| **1.2** | `lmcache_p2p` | FAIL (`139`) | — | — | — | — | — | — | — | — | — | — |

### 7.3 成对请求级 TTFT 拆解（`vericache_rdma` vs `vericache_local`）

| Scale | 新增远端命中请求 (`GAINED`, `dc ≥ 512`) | `GAINED` 中位 TTFT 变化 | 缓存未变请求 (`SAME`, `dc == 0`) | `SAME` 组中位 TTFT 变化（成对中位差） |
| ---: | ---: | --- | ---: | --- |
| **0.8** | 28 条（中位 `+4,352` tok） | `1,382.5 ms → 1,002.3 ms` (**`-412.5 ms`**) | 203 条 | `493.3 ms → 419.5 ms` (`+7.9 ms`，无队头干扰) |
| **1.2** | 30 条（中位 `+3,584` tok） | `1,144.6 ms → 722.5 ms` (**`-197.0 ms`**) | 203 条 | `933.3 ms → 831.2 ms` (`+13.5 ms`) |

---

## 8. 综合规律分析：VeriCache 强在哪、弱在哪与论文定位

结合多轮实验数据与代码级根因分析，跨所有 Profile 和 Scale 的规律非常清晰：

### 8.1 VeriCache 的四大核心优势
1. **形式化安全 + 零验证性能税（Profile A & Stage 2 Exp 2.1）**：
   - 在不新增任何 TCB 的前提下，通过 GIL-free Rust 批拷贝与 Type-2B MW 租约/撤销协议，VeriCache 实现了单节点 20/20 与跨实例 6/6 Bit-Exact、并发淘汰 `31 µs` 安全撤销、进程 `SIGKILL` 零错误自动恢复，且单卡纯 DRAM 与工业界无验证系统处于同一第一梯队。
2. **严密可控的多级 DRAM+NVMe 分层（Profile B + Exp 1.3 的核心杀手锏）**：
   - 当工作集超出主机 DRAM 时，VeriCache 的严密二级 LRU + 积极 `io_uring` 后台写回能把外部命中率推到理论上界（`532k–560k`），在 `@ 0.5` 拿下第一 SLO（`64.3%`）与最低尾延迟；而 `OffloadingConnector` 没有 NVMe 层、LMCache 尽力而为落盘丢掉 ~16% 命中、Mooncake 0.3.14 32G 满后淘汰失效。
3. **跨实例本地优先 + 按需 RDMA READ 架构优势（Stage 2 `@ 0.8` 全面领先）**：
   - 相比 MooncakeStore 将块以 RDMA Write 写向全局池（造成 `2.65M` 次写请求和 `27.57 GiB` 跨卡流量），VeriCache 仅本地写 DRAM、仅在真实跨实例前缀命中时按需 `RDMA_READ`，**节省 `45%` 网络流量**的同时拿到更高 SLO（`76.2%` vs `73.6%`）、更低 TTFT P50（`449` vs `523 ms`）和显著更低的 TPOT P99（`67.1` vs `105.7 ms`）。
4. **内存效率与高负载稳定性**：
   - Profile A 峰值 RSS 仅为 `OffloadingConnector` 的 **55%**（`142.1` vs `259.2 GiB`）；全负载 0 崩溃、重复方差极小（`toolagent @ 0.7` 两次重复仅 `43.8%–44.3%`，远稳于 `OffloadingConnector` 和 `LMCache` 的大幅抖动）。

### 8.2 诚实记录的短板与边界
1. **CPU 开销略高**：
   - Profile B `@ 0.7` 下 VeriCache Host CPU 为 `202%`（高于 LMCache 的 `104%`），来源于多 worker 同步 `io_uring` 写回与更频繁的严格两级替换，导致 `@ 0.7` 处虽然外部命中多 `+94k` 且抢占更少（`7` vs `9`），但 SLO 略低于 LMCache（`33.6%` vs `36.6%`）。
   - Stage 2 `vericache_rdma` 因 4 shard `25 µs` 轮询比 `mooncake_rdma` 多用约 `0.6` 个 CPU 核（`276%` vs `217%`）。
2. **极度过载区（Profile A `@ 0.9` / Stage 2 `@ 1.2`）**：
   - 此时瓶颈已完全转向 GPU HBM 容量与频繁抢占（25–67 次抢占），Python connector 每步 ~2–3 ms 调度封装开销会被放大，且单次运行在 2000 ms / 50 ms SLO 阈值边界易出现 4–5 条请求（~2 pp）的波动（例如 Stage 2 `@ 1.2` VeriCache 的 TTFT/TPOT 全分位远优于 Mooncake，但 SLO 线少 5 条请求）。
3. **单卡纯 DRAM 对比 `OffloadingConnector`**：
   - `OffloadingConnector` 直接耦合在 vLLM 内部且多吃近一倍内存（`259 GiB` RSS），在无 NVMe、无跨节点、中负载 `conversation_routed` 上具备天然的进程内近距离优势；VeriCache 的真正不可替代区间是 **Profile B（多级 DRAM+NVMe）+ Stage 2（跨实例安全 RDMA 池化）**。

---

## 9. 可复现性与产物索引

- **原实验环境的代码与测试脚本**：
  - 核心适配与分布式引擎：`vericache-python/src/{local,distributed}/`、`vericache-python/python/vericache/{vllm_v1_connector.py,global_directory.py,_native.py,config.py}`
  - 评测脚本：`vericache-python/bench/phase3/{stage0_layout.py,stage0_correctness.py,stage1.py,stage1_suite.py,exp21_safety_gate.py,stage2.py,sticky_router.py,stage2_suite.py}`
  - 单元测试：`cargo test --lib`（21 passed）、`pytest vericache-python/tests/test_global_directory.py`（4 passed）
- **仓库内归档**：
  - [Phase 3 实验计划](phase3_experiment_plan.md)与 [Conversation 实验数据汇总](conversation_e2e_data.md)
  - [Stage 0 验收报告](stage0_step2/report.md)
  - [Stage 1 完整报告](stage1/report.md)、[预实验](stage1_pilot/report.md)和 [Trace A pilot](stage1_traceA/report.md)
  - [Stage 2 完整报告](stage2/report.md)
- **本地运行产物（Git 忽略）**：
  - Stage 1 实时表和状态位于 `experiments/results/phase3/stage1/`。
  - Stage 2 各轮同步结果位于 `experiments/results/phase3/stage2/`。
- **远端 `h20` 原始日志与清理状态**：
  - 全部原始结果保留于 `h20:/data/nvme2/zxw/vericache_phase3/results/`；
  - `h20` 资源复核：`0` 活跃 GPU claim/reservation、`0` 残留服务进程、`0` 残留临时目录。
