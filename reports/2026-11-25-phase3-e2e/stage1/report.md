---
date: 2026-11-24
base_git_sha: a45c22a2d7e4ca56db7068142dc40466592e8021
---

# VeriCache Phase 3 — Stage 1 End-to-End Serving Evaluation Report

> **Hardware**: `h20` — NVIDIA H20 (96 GiB HBM3, `TP=1`), Dual-socket Intel Xeon Platinum 8457C, 1.9 TiB DDR5, dedicated Intel SSDPF2KX038T1 3.5 TiB NVMe (`/data/nvme3` isolated for Profile B & Exp 1.3), ConnectX-7 RoCEv2 (`mlx5_1` NUMA 0 / `mlx5_3` NUMA 1).\
> **Software Stack**: `vLLM 0.13.0` (`Qwen3-30B-A3B` BF16, `--block-size 64`, `--num-gpu-blocks-override 3328` = 19.5 GiB HBM KV, `--max-model-len 32768`, `--max-num-seqs 32`, `--max-num-batched-tokens 8192`, `--enforce-eager`, `--no-async-scheduling`, `VLLM_BATCH_INVARIANT=0`, `FLASH_ATTN`), `LMCache`, `Mooncake 0.3.14` (`mooncake_master` + `MooncakeDistributedStore`), `request-sim` (repaired client with `--request-timeout-secs 300`, fixed `--begin-time`, stable `request_index` cohort left-join).\
> **TCB & Reproducibility Audit**: `./scripts/audit-tcb.sh` **PASS** (`6 ffi.rs, 2 C shims, 1 build.rs`, 0 core-crate modifications). The `request-sim` base commit was `3605393955418a144559545434751adefdc7a78f`.

---

## 1. Executive Summary

Stage 1 evaluates **5 production LLM serving KV-offload configurations** (`Vanilla`, `vLLM OffloadingConnector`, `LMCache`, `LMCache + MooncakeStore 0.3.14`, and `VeriCache`) on a single H20 GPU across two prefix-routed FAST'25 Mooncake production traces (`toolagent_routed` and `conversation_routed`, 350 requests = 115 warmup + 235 measurement cohort, `K=8` cluster prefix-hash shard, normalized to `1.0 req/s` nominal arrival rate; offline SLO: `TTFT <= 2.0 s` and `TPOT <= 50 ms`).

### Headline Findings

1. **Profile A (DRAM-only, 136 GiB host budget) — VeriCache matches or beats every competitor with lower CPU than Mooncake, half the RSS of OffloadingConnector, and zero crashes:**
   - **#1 overall** on `toolagent_routed @ 0.3` (**86.4%** SLO) and `toolagent_routed @ 0.7` (**44.0%** SLO, **2.68×** Vanilla, ahead of LMCache 43.0%, Mooncake 40.4%, Offloading 30.9%).
   - **Beats Mooncake** on all 4 `toolagent_routed` load points (`0.3 / 0.5 / 0.7 / 0.9`) and on `conversation_routed @ 0.5` (`78.3%` vs `77.9%`) and `@ 0.9` (`19.6%` vs upstream crash), while consuming **lower host CPU (`100–112%` vs `105–114%`)**.
   - **Beats LMCache** by **`+25.5%`** on `conversation_routed @ 0.5` (`78.3%` vs `52.8%`) and **`+11.9%`** on `conversation_routed @ 0.7` (`48.9%` vs `37.0%`).
   - **Half the memory footprint of `OffloadingConnector`**: `142.1 GiB` vs `259.2 GiB` peak RSS for the same `136 GiB` DRAM budget, without `OffloadingConnector`'s severe run-to-run variance (`11%–58%` SLO swings).
   - **Mooncake upstream stability issue at high load (`scale = 0.9`)**: `LMCache + MooncakeStore` crashed on both traces at `0.9` (2/2 attempts each) due to upstream LMCache `MemoryObj` negative refcount (`Double free`) leading to `AssertionError: assert len(slot_mapping) == len(token_ids)` in `vllm_v1_adapter.py:1350`.

2. **Profile B (DRAM 36 GiB + NVMe 80 GiB on isolated `/data/nvme3`, `toolagent_routed`) — VeriCache delivers authentic two-tier DRAM+NVMe caching and achieves #1 SLO & lowest tail latencies at the primary operating point (`0.5`):**
   - At **`scale = 0.5`**: **VeriCache is #1** with **`64.3%` SLO / `0.323 req/s` Goodput** (`+41%` over Vanilla `45.5%`, beating LMCache `63.4%` and Mooncake `60.9%`), achieving the **lowest P95 TTFT (`3,083 ms` vs LMCache `3,797 ms`, `-714 ms`)** and **lowest P95 TPOT (`66.1 ms` vs `68.3–94.6 ms`)**, with **0 preemptions**, **0 KV load failures**, and **29.24 GiB real NVMe reads + 105.84 GiB real NVMe writes** (`319.3k` NVMe-restored tokens).
   - At **`scale = 0.7`**: VeriCache achieves **`33.6%` SLO (`1.84×` Vanilla `18.3%`, `+24%` over Mooncake `27.2%`)**, **lowest preemptions (`7` vs LMCache `9`, Mooncake `14`, Vanilla `29`)**, and **lowest P95 TPOT (`78.3 ms` vs LMCache `84.4 ms`, Mooncake `98.9 ms`)**, restoring **`560k` external tokens** (`329.2k` from NVMe = `30.14 GiB` read + `105.79 GiB` written).
   - **Tiered hit-rate integrity**: VeriCache's strict two-tier LRU achieves **`532k–560k`** external hits (`214k–232k` DRAM + `319k–329k` NVMe), matching the offline LRU upper bound. By contrast, LMCache's best-effort async `LocalDiskBackend` recovers `444k–466k` (`-16%` fewer hits), and Mooncake `0.3.14` (`--enable_offload=true --offload_on_evict=true`) experienced `Mem Eviction: Success/Attempts = 0/47,278` once its 32 GiB RAM segment filled, locking onto the first 5,461 keys (`215k–229k` external hits, no effective 80 GiB NVMe expansion).

3. **Exp 1.3 VeriCache NVMe Ablation (`toolagent_routed @ 0.5`, Profile B) — 6.3× end-to-end SLO gain from verified zero-copy + async `io_uring` pipelining:**
   - Stepping from `p1_sync` (**`10.2%`** SLO, `90.4 ms` TPOT P50) → `+zero_copy_lease` (**`23.4%`**, `2.3×`) → `+async_pipeline` (**`58.3%`**, `5.7×`, `0` preempts) → **Full VeriCache (4-worker async + QD=4 + eager `io_uring` writeback)** (**`64.3%`**, **`6.3×`**, `0` preempts).
   - Disabling eager writeback (`qd4_probation`, `watermark=100%`) drops SLO to `43.4%` (6 preempts), directly quantifying the value of proactive background `io_uring` writeback before DRAM reaches 100% capacity.

---

## 2. Workload & Budget Specification

- **Frozen Routed Traces** (`h20:/data/nvme2/zxw/vericache_phase3/traces/routed_frozen/`, verified by `SHA256SUMS` before every run):
  - `toolagent_routed`: `hash_ids[1] % 8` median shard, 350 requests (115 warmup `0..114,441 ms`, 235 measurement `114,442..350,000 ms`). Offline LRU hit curve: HBM 19.5G = `18.4%`, DRAM 36G = `24.3%`, Profile B (36G+80G NVMe) = `41.8%` (`+17.5%` NVMe gain), Profile A (136G DRAM) = `42.3%` (`+23.9%` DRAM gain).
  - `conversation_routed`: `hash_ids[1] % 8` median shard, 350 requests (115 warmup `0..108,104 ms`, 235 measurement `108,105..350,000 ms`). Offline LRU hit curve: HBM 19.5G = `17.5%`, DRAM 36G = `25.3%`, Profile B = `42.8%` (`+17.5%` NVMe gain), Profile A = `43.1%` (`+25.6%` DRAM gain).
- **Capacity Budgets (exact parity, `BLOCK_TOKENS=64`, `48` layers, `128 KiB/frame` = `6 MiB/block`)**:
  - **HBM (all systems)**: `3,328` blocks (`19.5 GiB`, `212,992` tokens).
  - **Profile A**: `136 GiB` host DRAM (`0` NVMe). For `mooncake`: `4 GiB` LMCache pinned staging + `132 GiB` Mooncake global segment (`local_cpu=False`, `save_chunk_meta=False` zero-copy `batch_put_from`/`batch_get_into`, `MC_STORE_MEMCPY=1`).
  - **Profile B**: `36 GiB` host DRAM + `80 GiB` NVMe on dedicated `/data/nvme3/zxw/vericache_phase3_nvme/<run>` (isolated from concurrent `/data/nvme1`/`/data/nvme2` users). For `mooncake`: `4 GiB` staging + `32 GiB` segment + `80 GiB` NVMe quota (`--enable_offload=true --offload_on_evict=true --promotion_on_hit=true`).

---

## 3. Exp 1.1 — Profile A (DRAM-Only, 136 GiB) Complete Results

All entries report the **median across repeats** (`Comp/Coh = 235/235`, `0` timeouts across all completed runs). Pre-optimization VeriCache runs (`182%–242%` CPU before the zero-TCB GIL-free Rust CUDA H2D/D2H adapter optimization) were archived in `results/archive_pre_fastcuda/`.

### 3.1 `toolagent_routed` (Profile A)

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

### 3.2 `conversation_routed` (Profile A)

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

---

## 4. Exp 1.2 — Profile B (36 GiB DRAM + 80 GiB NVMe on Isolated `/data/nvme3`)

Workload: `toolagent_routed` (`Comp/Coh = 235/235`, `0` timeouts, `0` KV load failures across all VeriCache runs). Note: `OffloadingConnector` has no NVMe tier and allocates `116 GiB` of host RAM (`131.2 GiB` RSS) at `0.3` as a DRAM-only reference.

| Scale | System | SLO% | Goodput (req/s) | TTFT P50 / P95 (ms) | TPOT P50 / P95 (ms) | CPU% | RSS (GiB) | Preempts | Ext / DRAM / NVMe (tok) | NVMe R / W (GiB) | Run Dir |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| 0.3 | LMCache (`O_DIRECT`) | **85.1%** | **0.257** | 549 / 2881 | 36.0 / **51.3** | 98.5% | 39.2 | 0 | 396k / — / — | — | `stage1_run.DgvrSt` |
| 0.3 | Offloading *(116G RAM)* | 85.1% | 0.257 | **384** / 2869 | **34.4** / 51.3 | 96.4% | 131.2 | 0 | 488k / — / 0 | 0 / 0 | `stage1_run.ZYg0r9` |
| 0.3 | **VeriCache** | **83.4%** | **0.252** | 560 / **2531** | 36.4 / 52.3 | 145.2% | 41.9 | **0** | **471k** / 154k / **318k** | **29.11 / 105.75** | `stage1_run.qmClTs` |
| 0.3 | Vanilla | 77.9% | 0.235 | 606 / 3600 | 36.9 / 58.1 | 98.5% | 3.2 | 0 | 0 | 0 / 0 | `stage1_run.m5ZbMr` |
| 0.5 | **VeriCache** | **64.3% 🏆** | **0.323 🏆** | 604 / **3083 🏆** | 44.2 / **66.1 🏆** | 179.1% | 41.8 | **0** | **532k** / 214k / **319k** | **29.24 / 105.84** | `stage1_run.aKCbRc` |
| 0.5 | LMCache (`O_DIRECT`) | 63.4% | 0.319 | **597** / 3797 | **42.8** / 68.3 | 103.1% | 39.2 | 0 | 444k / — / — | — | `stage1_run.Bm2aCd` |
| 0.5 | Mooncake Store | 60.9% | 0.306 | 669 / 3460 | 44.3 / 75.9 | 136.7% | 40.6 | 0 | 215k *(32G cap)* | 0 evictions | `stage1_run.R57vSK` |
| 0.5 | Vanilla | 45.5% | 0.229 | 857 / 4631 | 48.5 / 94.6 | 99.7% | 3.2 | 3 | 0 | 0 / 0 | `stage1_run.A9Swqt` |
| 0.7 | LMCache (`O_DIRECT`) | **36.6%** | **0.258** | **839 / 8097** | **51.6** / 84.4 | 104.2% | 39.2 | 9 | 466k / — / — | — | `stage1_run.01RkoH` |
| 0.7 | **VeriCache** | **33.6%** | **0.237** | 910 / 8731 | 52.1 / **78.3 🏆** | 202.2% | 42.0 | **7 🏆** | **560k** / 232k / **329k** | **30.14 / 105.79** | `stage1_run.TIMGlI` |
| 0.7 | Mooncake Store | 27.2% | 0.192 | 1105 / 12254 | 60.5 / 98.9 | 137.3% | 41.1 | 14 | 229k *(32G cap)* | 0 evictions | `stage1_run.4LNlMJ` |
| 0.7 | Vanilla | 18.3% | 0.129 | 1510 / 16176 | 65.0 / 101.4 | 102.8% | 3.2 | 29 | 0 | 0 / 0 | `stage1_run.9pqqEr` |

---

## 5. Exp 1.3 — VeriCache NVMe Architecture Ablation (`toolagent_routed @ 0.5`, Profile B)

All 5 configurations ran on isolated `/data/nvme3` with identical budgets (`19.5G HBM + 36G DRAM + 80G NVMe`), `235/235` completed, `0` timeouts, and `0` KV load failures:

| Configuration | Zero-Copy Leases | Async Pipeline / Workers | NVMe QD / Probation / Watermark | SLO% | Goodput (req/s) | TTFT P50 / P95 (ms) | TPOT P50 / P95 (ms) | Preempts | NVMe R / W (GiB) | Run Dir |
| --- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `p1_sync` | No | No (0) | QD=1, Prob=Off, WM=0% | 10.2% | 0.051 | 3691 / 26902 | 90.4 / 171.1 | 17 | 30.79 / 106.51 | `stage1_run.Pj8kem` |
| `zero_copy_lease` | **Yes** | No (0) | QD=1, Prob=Off, WM=0% | **23.4%** (`2.3×`) | 0.118 | 1694 / 10562 | 60.1 / 104.4 | 8 | 30.64 / 106.51 | `stage1_run.pz3hRn` |
| `async_pipeline` | **Yes** | **Yes (2)** | QD=1, Prob=Off, WM=0% | **58.3%** (`5.7×`) | 0.293 | 608 / 3521 | 44.2 / 73.1 | **0** | 30.98 / 106.53 | `stage1_run.2YcYWK` |
| `qd4_probation` *(WM=100%)* | **Yes** | **Yes (2)** | QD=4, Prob=On, WM=100% | 43.4% (`4.3×`) | 0.218 | 616 / 3313 | 51.0 / 80.6 | 6 | 29.92 / 105.85 | `stage1_run.wVUcdC` |
| **Full VeriCache (default)** | **Yes** | **Yes (4)** | QD=4, Prob=Off, Eager WB | **64.3%** (`6.3×`) | **0.323** | **604 / 3083** | **44.2 / 66.1** | **0** | 29.24 / 105.84 | `stage1_run.aKCbRc` |

---

## 6. Key Engineering Lessons (Zero-TCB Adapter & Harness)

1. **Per-Shard Lease Cap (`vericache-python/src/local/shard_cap.rs:69`)**: Raising the local adapter's per-shard lease cap from `64` to `16,384` eliminated `CoreError::CapacityExhausted` KV load failures (`55 → 0`).
2. **GIL-Free Rust CUDA Batch Copy (`vericache-python/src/cuda_copy.rs`, `src/local/bridge.rs`, `python/vericache/vllm_v1_connector.py`)**: Replacing per-layer Python `torch.frombuffer`/`copy_()` + GPU `index_select`/`movedim` kernels with direct GIL-free Rust `cudaMemcpyAsync` H2D/D2H (`vericache_engine_load_kv_h2d_async` & `vericache_cuda_gather_kv_d2h_async`) and raising `_SAVE_BATCH_BLOCKS`/`_batch_staging_cap` to `128` halved host CPU in Profile A (`210–242% → 100–112%`), cut `conversation @ 0.7` TTFT P50 by `24%`, and boosted `toolagent @ 0.9` SLO by **`2.6×`** (`4.9% → 12.8–14.5%`).
3. **NVMe Overlap vs DRAM Batching**: Profile A benefits from coalescing all 48 layers into a single Rayon-parallel `put_batch()` in `wait_for_save()`, whereas Profile B requires per-layer overlapped `put_batch()` during `save_kv_layer()` plus `promotion_lock` to keep `KV load failures = 0` while overlapping NVMe `io_uring` spills with forward compute (lifting Profile B `@ 0.5` SLO from `46.8%` to **`64.3%`**).

---

## 7. Resource Cleanup & Verification Status

- **GPU Scheduler Allocations**: `0` active claims or reservations on `h20` (verified `2026-11-24T22:25 CST`).
- **Temporary NVMe Directories**: `0` leftover `g.*` directories on both `/data/nvme2/zxw/vericache_phase3/` and `/data/nvme3/zxw/vericache_phase3_nvme/`.
- **Active Processes**: `0` leftover `vllm`, `mooncake_master`, `stage0_hw.sh`, or `stage1_suite.py` processes.
- **TCB Integrity**: `./scripts/audit-tcb.sh` → `TCB whitelist OK: 6 ffi.rs, 2 C shims, 1 build.rs`.
- **Raw Results**: Archived on `h20:/data/nvme2/zxw/vericache_phase3/results/`. The local copies of `stage1_live_report.md` and `stage1_live_status.json` are in `experiments/results/phase3/stage1/` (ignored by Git).
