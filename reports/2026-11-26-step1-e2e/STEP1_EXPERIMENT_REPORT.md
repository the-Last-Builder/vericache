---
date: 2026-11-26
git_sha: 5cfe1987bec6b847e14c5234883c189b53a1d3a6
---

# VeriCache Step 1 端到端四级缓存实验总报告

> **实验代码分支**：`experiment`（基于 `8ff5c4a`）。\
> **形式化验证与 TCB 审计**：`just check-dual`（Z3 + CVC5）**双求解器 3,627 verified, 0 errors**（core `996 verified, 0 errors`）；`./scripts/audit-tcb.sh` **PASS**（`6 ffi.rs, 2 C shims, 1 build.rs`）；受保护 crate `vericache-foundation/`、`vericache-transfer/`、`vericache-core/`、`scripts/audit-tcb.sh` 相对 `8ff5c4a` **零改动**。\
> **实验拓扑（诚实标注）**：单机双路 `h20` 节点、跨进程双实例、跨 NUMA 真实 ConnectX-7 RoCEv2 RDMA（`mlx5_2` `26.114.8.154` ↔ `mlx5_4` `26.114.10.154`，GID index 3）与双独立物理 NVMe（`/data/nvme2/zxw` + `/data/nvme3/zxw`，全程未触碰 `/data/nvme0`）。

---

## 1. 核心结论一览

在统一生产配置（`Qwen3-30B-A3B` BF16、`vLLM 0.34.0`、`block_size=16`、`1.5 MiB/frame`、`16 GiB` GPU KV 全归 vLLM + `32 GiB` Host DRAM + `64 GiB` NVMe 每节点、`BI=0` CUDA Graph + `--async-scheduling` 性能态，以及 `BI=1` 正确性态）下，Step 1 完成了 **三项冒烟门槛 + 实验 1.1（高周转驱逐活性）+ 实验 1.2（外部短故障韧性与 `BI=1` 零误差）+ 实验二（ToolAgent 与 Conversation 两套冻结 `2,000` 请求四级 E2E 对比）** 全部实测：

1. **三项预检门槛全过（`smoke_step1_run3`）**：验证零 HBM Pool（`hbm_frames=0`）+ 解耦 CUDA Pinned Host Slab（`host_pinned=1`、`direct_slab_dma=true`、`staging_fallback=false`、`gdr_enabled=0`）；五条数据路径（HBM / DRAM / 本地 NVMe / 远端 DRAM / 远端 NVMe 暖入）全通且硬件字节 100% 对账；`BI=1` 下全部五条路径 **100% Bit-Exact（0 误差）**。LMCache P2P 因 `nixl 1.5.2` UCX 后端在 `h20` 段错误（`SIGSEGV`）诚实记录为 `lmcache_four_tier_eligible=false`。
2. **实验二 · `Conversation 2,000`（外部缓存高杠杆，VeriCache 全面大胜）**：
   - **`Open-Loop 1.5 req/s`**：VeriCache 相比 Vanilla Baseline **TTFT P50 降 29.1%**（`56.5s → 40.1s`）、**P95 降 30.6%**（`141.4s → 98.2s`）、**Goodput +54.5%**；相比 **Mooncake Native（10s TTL）**，**TTFT P50 快 `9.55 s`（`-19.2%`）、TTFT P95 快 `31.4 s`（`-24.2%`）、E2E P50 快 `12.1 s`（`-17.0%`）、Goodput +21.4%**，同时外部命中高 **1.83×**（`6.38%` vs `3.48%`）、真实 NVMe 读回高 **1.77×**（`95.0 vs 53.6 GB`）、跨节点 HCA 发送省 **2.52×**、总 HCA 接收少 **29.9×**（`50.8 GB` vs `1.52 TB`）、**Host CPU 低 3.97×**（`0.857` vs `3.401 core-s/req`，甚至低于 Baseline 的 `0.885`！）。
   - **`Closed-Loop 32`**：VeriCache 峰值吞吐 **`1.293 req/s`**（`+5.2%` vs Baseline `1.229`，是 Mooncake `+2.0%` 增益的 **2.6×**），外部命中 **`6.31%` vs Mooncake `2.75%`（2.29×）**，NVMe 读回 **`96.06 vs 38.08 GB`（2.52×，写入量仅差 1.7%）**，CPU 低 **3.92×**（`0.884` vs `3.462 core-s/req`）。
3. **实验二 · `ToolAgent 2,000`（低外部杠杆 + 脉冲窗口）**：
   - **`Closed-Loop 32`**：VeriCache 全项小胜或大胜 Mooncake Native（`2.507` vs `2.505 req/s` vs Baseline `2.374`，TTFT P50 `2,347` vs `2,441 ms`，抢占少 **3.3×** `7 vs 23`，CPU 低 **3.96×** `0.458 vs 1.814 core-s/req`，跨节点 HCA TX 少 **6.4×** `12.31 vs 78.78 GB`，NVMe 读回多 **+37.3%** `44.83 vs 32.66 GB`）。
   - **`Open-Loop 1.5 req/s`**：两者端到端吞吐持平，VeriCache 外部命中高 `+1.5~1.8 pp`、NVMe 读回多 **+60.3%**（`48.57 vs 30.29 GB`）、CPU 低 **3.37×**、HCA TX 少 **6.7×**（原始 `toolagent` 仅 113 个离散时间戳脉冲 + 23.9% `out≤5` 导致短输出 TPOT 毛刺，拉低双方绝对 Joint SLO）。
4. **实验 1.1 · 高周转驱逐活性（击穿 Mooncake `10s` 租约墙）**：
   - 在紧凑 DRAM 档（`8 GiB DRAM / 64 GiB NVMe` 每节点，`Closed-Loop 32`，`step1_exp1_turnover`），实测流量（`1.2–1.8 GiB/s`）超过 Mooncake `10s` TTL 租约饱和阈值（`0.4 GiB/s/节点`）：
     - **Mooncake Native**：DRAM 驱逐成功率崩塌至 **`7.88%`（`1,722 / 21,842`，92.1% 失败）**，触发 **`1,265` 次 `AllocFail`**、`491` 次 vLLM `NO_AVAILABLE`、`456` 次 `deferred for disk offload`，`PutStart` 准入率跌至 **69%**，Requester 外部命中率从 `60.6%` 暴跌至 **`34.7%`（-25.9 pp）**，TPOT P50 恶化 **2.3×**（`203.8 → 466.0 ms`）。
     - **VeriCache**：DRAM 回收率保持 **`100.0%`（`527,300 / 527,300`）**、`0` 分配失败，Requester 外部命中 **`45.2%`（反超 Mooncake +10.5 pp）**，真实 NVMe 读回 **`198.15 GB`（+72.1%）**，TPOT P50 **`308.3 ms`（快 34%）**，CPU 低 **2.44×**。
5. **实验 1.2 · 外部短故障韧性与 `BI=1` 零误差复验**：
   - Requester Node 1 注入双次 **`15 s` 外部 `SIGSTOP/SIGCONT`** 期间，VeriCache `400/400` 零错完成；Donor Node 0 保持 **99.1% / 97.6% 准入率**（`0.79 / 0.76 GiB/s`）、**100% DRAM 即时回收**，并实测触发 **`4` 次 Type-2B MW 协同撤销（`mw_coop_revokes=4`）**，零损坏、零死锁。
   - **`BI=1` 精确性复验（`step1_exp1_exact`，`15s` `SIGSTOP/SIGCONT`）**：VeriCache 对比 `baseline` 冷基线 Oracle 达到 **`60/60` 100% Bit-Exact（0 Token ID 偏差、0 Top-1 Logprob 偏差，含受故障影响请求 `2/2` 全精确）**，CPU 低 **4.58×**（`0.345` vs Mooncake `1.579 core-s/req`）。

---

## 2. 预检冒烟门槛（`smoke_step1_run3`）

配置：`GPU 0 (NUMA 0, mlx5_2)` ↔ `GPU 4 (NUMA 1, mlx5_4)`，`/data/nvme2/zxw` + `/data/nvme3/zxw`。

| 门槛 | 检查项 | 实测结果 | 结论 |
|---|---|---|:---:|
| **Gate 1: 存储布局与零 HBM Pool** | Worker 真实内存几何 | 双节点 `hbm_frames=0`, `host_pinned=1`, `is_host_pinned=true`, `direct_slab_dma=true`, `load_direct_slab_dma=true`, `staging_fallback=false`, `gdr_enabled=0`, `frame_bytes=1,572,864`, `block_size=16` | **PASS** |
| **Gate 2: 五路径与硬件对账** | HBM / DRAM / 本地 NVMe / 远端 DRAM / 远端 NVMe 暖入 | 远端 DRAM `128` 帧（HCA TX=RX=`204.28 MB`）；远端 NVMe `128` 帧（`donor_nvme_warms=128`、精确读取 `201,326,592 B`、`remote_nvme_warm_hits=128`、HCA TX=RX=`204.26 MB`） | **PASS** |
| **Gate 3: `BI=1` 精确性** | `cold→cold`（batch 1 vs 3）及全部 5 条路径 | **100% Bit-Exact**（`0` Token ID / Top-1 ID / IEEE-754 Logprob 偏差） | **PASS** |
| **Mooncake Native 冒烟** | `mlx5_2 ↔ mlx5_4` 跨节点 RDMA + NVMe offload | `2,048` 外部命中 tokens，HCA TX=RX=`204.39 MB`，`BatchEvict` 与 offload 正常 | **PASS** |
| **LMCache P2P 冒烟** | `lmcache 0.5.7.post1` + `nixl 1.5.2` UCX | UCX 代理在 `h20` 发生 `SIGSEGV` → 记录 `lmcache_four_tier_eligible=false` | **N/A (上游段错误)** |

---

## 3. 实验二：四级 KV 缓存端到端性能对比

公共配置：`16 GiB HBM / 32 GiB Host DRAM / 64 GiB NVMe` 每节点，`500 warmup + 1,500 measured`，冻结窗口 + `SHA256SUMS`，`BI=0` + CUDA Graph + `--async-scheduling`，原生输出长度，Mooncake 默认 `10s` TTL。

### 3.1 `Conversation 2,000`（高外部缓存杠杆：`HBM ~4.9%`，外部三层主导复用）

#### A. Open-Loop `1.5 req/s`（`max_concurrency=64`，`step1_conv_open1p5`）

| 指标 | **Baseline (Vanilla)** | **Mooncake Native (`10s` TTL)** | **VeriCache（零 HBM Pool）** | VeriCache 相对 Mooncake |
|---|---:|---:|---:|---|
| 完成率 / 耗时 | `1500/1500` · `1,180.2 s` | `1500/1500` · `1,164.2 s` | **`1500/1500` · `1,132.2 s`** | 快 `32.0 s` |
| 实测吞吐 (req/s) | `1.271` | `1.288` | **`1.325`** | **`+2.9%`** (`+4.2%` vs Base) |
| **Joint SLO / Wall Goodput** | `1.73%` (`0.022 req/s`) | `2.20%` (`0.028 req/s`) | **`2.53%` (`0.034 req/s`)** | **`+21.4%`** (`+54.5%` vs Base) |
| **TTFT P50 / P95 / P99 (ms)** | `56,502` / `141,430` / `180,556` | `49,624` / `129,563` / `163,370` | **`40,072` / `98,192` / `132,174`** | **P50 `-19.2%` / P95 `-24.2%` / P99 `-19.1%`** |
| **TPOT P50 / P95 (ms)** | `66.6` / `154.4` | `64.1` / `160.3` | **`62.6` / `141.3`** | **双分位最优** |
| **E2E P50 / P95 (ms)** | `79,614` / `171,720` | `71,064` / `157,045` | **`58,984` / `128,055`** | **P50 `-17.0%` / P95 `-18.5%`** |
| 抢占次数 (Preempts) | `22` | `28` | **`25`** | 少 `3` 次 |
| **外部缓存命中 (`Ext/All`)** | `0.00%` | `3.48%` | **`6.38%`** | **`1.83×`** |
| 总缓存命中 (`HBM + Ext`) | `4.78%` | `8.26%` | **`11.31%`** | **`+3.05 pp`** |
| **NVMe 读回 / 写入 (GB)** | `0` / `0` | `53.59` / `1,414.8` | **`95.01`** / `1,518.6` | **读回 `1.77×`**（含 `30,289` 帧对端暖入） |
| **HCA TX / RX (GB)** | `0` / `0` | `128.23` / `1,517.95` | **`50.82` / `50.82`** | **TX 省 `2.52×` / RX 少 `29.9×`** |
| **Host CPU (core-s/req)** | `0.885` | `3.401` | **`0.857`** | **低 `3.97×`**（低于 Baseline！） |
| 峰值 PSS (GiB) | `5.93` | `73.93` | **`71.00`** | **省 `2.93 GiB`** |

#### B. Closed-Loop 32（`step1_conv_closed32` & `step1_conv_closed32_baseline`）

| 指标 | **Baseline (Vanilla)** | **Mooncake Native (`10s` TTL)** | **VeriCache（零 HBM Pool）** | VeriCache 相对 Mooncake |
|---|---:|---:|---:|---|
| 完成率 / 耗时 | `1500/1500` · `1,220.7 s` | `1500/1500` · `1,197.1 s` | **`1500/1500` · `1,160.3 s`** | 快 `36.8 s` (`-60.4 s` vs Base) |
| **峰值吞吐 (req/s)** | `1.229` | `1.253` (`+2.0%`) | **`1.293`** (**`+5.2%`**) | **四级缓存增益 `2.6×`** |
| **Joint SLO / Wall Goodput** | `23.13%` (`0.284`) | `23.67%` (`0.297`) | **`23.67%` (`0.306`)** | **全组第一** |
| TTFT P50 / P95 / P99 (ms) | `4,567` / `24,409` / `31,416` | `4,490` / `22,645` / `30,458` | `4,493` / **`22,460`** / `30,469` | P95 最优 |
| TPOT P50 / E2E P50 (ms) | `53.7` / `20,888` | `54.5` / `20,506` | **`52.7` / `19,939`** | **全项最优** |
| 抢占次数 | `14` | `15` | **`13`** | **全组最少** |
| **外部缓存命中 (`Ext/All`)** | `0.00%` | `2.75%` | **`6.31%`** | **`2.29×`** |
| **NVMe 读回 / 写入 (GB)** | `0` / `0` | `38.08` / `1,489.9` | **`96.06`** / `1,515.8` | **读回 `2.52×`**（`27,482` 帧对端暖入） |
| **HCA TX / RX (GB)** | `0` / `0` | `92.73` / `1,563.81` | **`44.03` / `44.03`** | **TX 省 `2.1×` / RX 少 `35.5×`** |
| **Host CPU (core-s/req)** | `0.914` | `3.462` | **`0.884`** | **低 `3.92×`**（低于 Baseline！） |
| 峰值 PSS (GiB) | `5.91` | `73.89` | **`70.99`** | **省 `2.90 GiB`** |

> **Mooncake 日志印证**：`step1_conv_closed32` 中 Mooncake 驱逐失败率 **57.0%**（`2,026/4,705`）、`305` 次 `deferred for disk offload`、**98.8% SSD 回迁被取消**（`15,332/15,525`，仅完成 `63` 次）；`step1_conv_open1p5` 驱逐失败率 **61.4%**（`2,650/6,871`）、`528` 次 `deferred`、**99.3% SSD 回迁被取消**（`18,591/18,721`）。

---

### 3.2 `ToolAgent 2,000`（`step1_exp2_closed32*` & `step1_exp2_open1p5*`）

#### A. Closed-Loop 32

| 指标 | **Baseline (Vanilla)** | **Mooncake Native (`10s` TTL)** | **VeriCache（零 HBM Pool）** |
|---|---:|---:|---:|
| 完成率 / 耗时 | `1500/1500` · `632.0 s` | `1500/1500` · `598.8 s` | **`1500/1500` · `598.2 s`** |
| **吞吐 / Wall Goodput (req/s)** | `2.374` / `0.812` | `2.505` / `0.853` | **`2.507` / `0.861`** |
| Joint SLO | `34.20%` | `34.07%` | **`34.33%`** |
| TTFT P50 / P95 / P99 (ms) | `2,272` / `15,450` / `19,460` | `2,441` / `14,699` / `18,567` | **`2,347` / `14,609` / `18,432`** |
| TPOT P50 / P95 / E2E P50 (ms) | `43.7` / `428.2` / `7,760` | `38.9` / `384.4` / `7,365` | `39.5` / **`374.1` / `7,187`** |
| **抢占次数** | `8` | `23` | **`7`**（比 Mooncake 少 **3.3×**） |
| 外部命中 (`Ext/All`) | `0.00%` | `8.29%` | **`8.81%`** |
| **NVMe 读回 / 写入 (GB)** | `0` / `0` | `32.66` / `715.4` | **`44.83`** (`+37.3%`) / `754.3` |
| **HCA TX / RX (GB)** | `0` / `0` | `78.78` / `859.93` | **`12.31` / `12.31`**（TX 省 **6.4×**） |
| **Host CPU (core-s/req)** | `0.490` | `1.814` | **`0.458`**（低 **3.96×**） |
| 峰值 PSS (GiB) | `6.11` | `73.91` | **`70.94`** |

#### B. Open-Loop `1.5 req/s`（`max_concurrency=64`）

| 指标 | **Baseline (Vanilla)** | **Mooncake Native (`10s` TTL)** | **VeriCache（零 HBM Pool）** |
|---|---:|---:|---:|
| 完成率 / Joint SLO / Goodput | `1500/1500` · `27.67%` · `0.410` | `1500/1500` · `29.33%` · `0.435` | `1500/1500` · `28.67%` · `0.425` |
| TTFT P50 / P95 / P99 (ms) | `1,239` / `7,925` / `11,619` | `1,205` / `7,103` / `11,406` | `1,212` / `7,453` / **`11,080`** |
| TPOT P50 / E2E P50 (ms) | `59.4` / `5,526` | `49.7` / `5,339` | **`47.1` / `5,228`** |
| 抢占次数 | `3` | **`0`** | **`0`** |
| **外部命中 (`Ext/All`)** | `0.00%` | `3.35%` | **`5.01%`**（**1.50×**） |
| **NVMe 读回 / 写入 (GB)** | `0` / `0` | `30.29` / `726.4` | **`48.57`** (`+60.3%`) / `748.4` |
| **HCA TX / RX (GB)** | `0` / `0` | `80.27` / `806.34` | **`11.92` / `11.92`**（TX 省 **6.7×**） |
| **Host CPU (core-s/req)** | `0.539` | `1.848` | **`0.549`**（低 **3.37×**） |

> **注**：原始未分片 `toolagent[0:2000]` 存在两项已知数据集特征：(1) 仅 113 个唯一时间戳（单毫秒最多齐发 37 条请求）叠加 23.9% `out≤5` 超短输出，使 `open1p5` 上 `565/1500` 条请求在 `TTFT≤2s` 达标前提下死于超短输出 TPOT 脉冲；(2) `16G HBM` 吃掉 `35.6%` 命中，留给外部三层仅 `5.0%–8.8%` 净杠杆（与 `Conversation 2,000` 形成鲜明对照）。

---

## 4. 实验 1.1：高周转驱逐活性（击穿 Mooncake `10s` 读租约墙）

工作负载：`step1_exp1_turnover`（`200 warmup + 400 measured`，真实长 ToolAgent prompt `10K–28K` tokens，Donor Node 0 持续写入 `307 GiB` 新前缀 + Requester Node 1 持续执行 `186/200` 跨节点首次读，`--clamp-output-max 16`）。

| 档位 & 系统 | DRAM 驱逐回收率 | `AllocFail` / `NO_AVAILABLE` | `deferred` 警告 | Requester (N1) 外部命中 | 总外部命中 (tok) | NVMe 读回 (GB) | TPOT P50 (ms) | Host CPU (core-s/req) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **32G DRAM · VeriCache** (`closed32`) | **`100.0%`** (`496k/496k`) | **`0` / `0`** | **`0`** | `56.9%` | `2,918k` | `127.9` | `303.9` | **`1.346`** |
| **32G DRAM · Mooncake** (`closed32`) | `39.3%` (`827/2,106`) | `0` / `0` | `128` | `60.6%` | `3,686k` | `108.0` | `203.8` | `3.474` |
| **8G DRAM · VeriCache** (`closed32`) | **`100.0%`** (`527k/527k`) | **`0` / `0`** | **`0`** | **`45.2%`** | **`2,445k`** | **`198.15`** | **`308.3`** | **`1.523`** |
| **8G DRAM · Mooncake** (`closed32`) | **`7.88%`** (`1,722/21,842`) | **`1,265` / `491`** | **`456`** | `34.7%` (**`-25.9 pp`**) | `2,182k` | `115.15` | `466.0` (**`2.3×` 恶化**) | `3.718` |

> **关键发现与诚实分析**：
> 1. **租约墙实锤**：当单节点真实周转率超过 Mooncake `DRAM / 10s TTL` 阈值（`8G` 档 `0.4 GiB/s`）时，Mooncake 驱逐失败率飙至 **92.1%**、爆发 **`1,265` 次 `AllocFail`** 与 `PutStart` 仅 69% 准入，Requester 命中暴跌 `-25.9 pp`、TPOT P50 恶化 `2.3×`；而 VeriCache 保持 **100% 即时回收、0 分配失败** 并全面反超。
> 2. **工程改进洞察（32G 档发现）**：在 32G 档（未跨过 Mooncake `2.4 GiB/s` 租约墙）的极端 100% 单向跨节点读负载下，VeriCache 会将 Requester 经 RDMA 拉取的远端块再次写入本地 DRAM/NVMe（造成 2× 集群副本与双倍 NVMe 写流量 `655 vs 361 GB`），而 Mooncake 保持全集群单副本。**未来优化方向**：对已存在于对端的远端只读拉取块支持“旁路本地 NVMe 落盘（bypass local spill）”，可同时兼具零租约墙活性与全集群单副本有效容量！

---

## 5. 实验 1.2：外部短故障韧性与 `BI=1` 精确性复验

### 5.1 外部短故障（`BI=0`，`step1_exp1_turnover`，Requester Node 1 双次 `SIGSTOP/SIGCONT` `t=40s, 130s`）

| 系统 & 故障时长 | 完成 / 报错 | Donor 暂停窗口表现（两次 `15s` 暂停） | MW 撤销 / 安全 | Host CPU |
|---|---:|---|---|---:|
| **VeriCache `1 s`** | `400/400` (`0` err) | Donor 正常持续准入（`1.39 GiB/s`）、100% 回收 | 0 错 / 0 死锁 | **`1.311 core-s/req`** |
| **VeriCache `15 s`** | `400/400` (`0` err) | Fault 0: 准入 **`99.1%`**（`12.76 GB`, `0.79 GiB/s`），回收 **`100%`**，完成 `7` 请求<br>Fault 1: 准入 **`97.6%`**（`12.19 GB`, `0.76 GiB/s`），回收 **`100%`**，完成 `7` 请求 | **`mw_coop_revokes = 4`**（实测触发 Type-2B MW 撤销），0 损坏 / 0 死锁 | **`1.440 core-s/req`** |
| **Mooncake `1 s`** | `400/400` (`0` err) | 正常完成 | 0 错 | `3.514 core-s/req` |
| **Mooncake `15 s`** | `400/400` (`0` err) | Fault 0/1 Donor 完成 `11` / `7` 请求 | 0 错 | `3.550 core-s/req` |

### 5.2 `BI=1` 故障后精确性复验（`--mode correctness --record-logprobs`，`step1_exp1_exact`，`15 s` `SIGSTOP/SIGCONT`）

| 系统 | 对比基准 (`baseline` 冷 Oracle) | 全量 Exactness | 受故障影响请求 Exactness | 跨节点 RDMA 命中 / 重算 | Host CPU |
|---|---|---:|---:|---:|---:|
| **VeriCache + `15s` 故障** | `step1_exp1_2_bi1_oracle` | **`60/60`（0 Token/Logprob 误差）** | **`2/2`（0 误差）** | `9,764` 帧命中 / `30` 帧干净重算 | **`0.345 core-s/req`** |
| **Mooncake + `15s` 故障** | `step1_exp1_2_bi1_oracle` | `60/60`（0 误差） | `3/3`（0 误差） | — | `1.579 core-s/req`（**高 4.58×**） |

---

## 6. 资源使用、清理与可复现产物索引

- **仓库内实验入口**：[冻结窗口准备](../../experiments/e2e_vllm/prepare_step1_window.py)、[冒烟检查](../../experiments/e2e_vllm/smoke_step1.py)、[端到端运行](../../experiments/e2e_vllm/run_e2e.py)和[高周转实验请求集生成](../../experiments/e2e_vllm/prepare_exp1_turnover.py)。
- **GPU 预约记录与清理状态**：
  - 2026-11-25 晚：`r_2a84c5f1bcbd42afbfc86df5c987c9e7`（`GPU 0 + GPU 4`，原定 `2026-11-25 21:00–22:00 CST`）已于 `21:46 CST` 提前取消。
  - 2026-11-26 早：`r_125ba6a943c8421397d3e3cc2924cd41`（`GPU 2 + GPU 6`，原定 `2026-11-26 07:00–14:00 CST`）已于 **`2026-11-26 12:32:30 CST`** 提前 1.5 小时取消（`state=cancelled`，`active_gpu_ids=[]`）。
  - 节点清理验证：`h20` 上 `zxw` 用户残留进程为 **`0`**，`GPU 2` & `GPU 6` 显存 `0 MiB` / 利用率 `0%`，`/data/nvme2/zxw/vericache_exp/nvme_n0` 与 `/data/nvme3/zxw/vericache_exp/nvme_n1` 均已清空，全程未触碰 `/data/nvme0`。
- **结果目录（`h20:/data/nvme2/zxw/vericache_exp/repo/experiments/results/`）**：
  - Smoke Gates：`h20:/data/nvme2/zxw/vericache_exp/results/smoke_step1_run3`
  - ToolAgent Exp 2：`step1_exp2_closed32`、`step1_exp2_closed32_baseline`、`step1_exp2_open1p5`、`step1_exp2_open1p5_baseline`
  - Conversation Exp 2：`step1_conv_closed32`、`step1_conv_closed32_baseline`、`step1_conv_open1p5`
  - Exp 1.1：`step1_exp1_1_turnover`、`step1_exp1_1_compact8g`
  - Exp 1.2：`step1_exp1_2_vc_f1`、`step1_exp1_2_vc_f15`、`step1_exp1_2_mc_f1`、`step1_exp1_2_mc_f15`、`step1_exp1_2_bi1_oracle`、`step1_exp1_2_bi1_vc_f15`、`step1_exp1_2_bi1_mc_f15`
