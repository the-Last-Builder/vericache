# VeriCache Phase 3 End-to-End Experimental Plan (Codex Execution Spec)

> **Purpose**: Self-contained execution specification for running publication-grade end-to-end LLM serving evaluations of `vericache-python` (`VeriCacheV1Connector`) on `h20` with `Qwen3-30B-A3B` (vLLM `0.13.0`) and repaired `request-sim` (FAST'25 Mooncake traces).

---

## 0. Hard Constraints & Guardrails (NON-NEGOTIABLE)

1. **Zero TCB & Core-Crate Integrity**:
   - **DO NOT modify** `vericache-foundation/`, `vericache-transfer/`, `vericache-core/`, `vericache/`, `scripts/audit-tcb.sh`, or root `Cargo.toml` / `Cargo.lock`.
   - Any Phase 3 code additions (e.g., Scheme A global directory or RDMA adapter) MUST live strictly inside `vericache-python/` and keep `./scripts/audit-tcb.sh` passing (`6 ffi.rs, 2 C shims, 1 build.rs`) with **0** `assume_new(` calls outside `target/`.
2. **Strict `gpu-scheduler` Hygiene on `h20`**:
   - Never run GPU workloads without an active `/usr/local/bin/scheduler` claim or reservation.
   - Always pass exact allocated physical GPU IDs via `CUDA_VISIBLE_DEVICES=...`.
   - Wrap every GPU job script with `trap '/usr/local/bin/scheduler claim-release <LEASE_ID> || true' EXIT INT TERM` so GPUs are released immediately upon completion or failure.
   - Bind CPU & DRAM to the matching NUMA node (`numactl --cpunodebind=0 --membind=0` for GPUs `0–3`; `numactl --cpunodebind=1 --membind=1` for GPUs `4–7`).
3. **Strict NVMe Space Quota & Cleanup**:
   - **Never touch `/data/nvme0`** (93% full).
   - Keep ALL staging, caches, and temporary NVMe files under `/data/nvme2/zxw/vericache_phase3/` (2.1 TiB free).
   - Cap every instance's NVMe cache allocation to **64–100 GiB** (`nvme_frames_per_shard * num_shards * aligned_frame_size <= 100 GiB`).
   - Assert NVMe run directories are empty / unlinked in `finally` after every single run.
4. **Scope Exclusions**:
   - **Exp 2.3 (8-GPU / 4-instance scale-out and direct GDR-to-vLLM-HBM rewrite) is explicitly OUT OF SCOPE** for this phase.

---

## 1. Environment & Fixed Experimental Configuration

- **Host**: `h20` (`iv-yexl3scidcxjd1ui20lh`, Dual Xeon 8457C 180 threads, 2× 964 GiB DDR5 NUMA, 8× NVIDIA H20 96 GiB HBM3, 4× 3.5 TB Intel NVMe DC SSD, 5× ConnectX-7 RoCEv2 HCAs).
  - NUMA 0: CPUs `0–89`, GPUs `0–3`, RNICs `mlx5_1` (PIX GPU 0/1), `mlx5_2` (PIX GPU 2/3).
  - NUMA 1: CPUs `90–179`, GPUs `4–7`, RNICs `mlx5_3` (PIX GPU 4/5), `mlx5_4` (PIX GPU 6/7).
- **Staged Workspace on `h20`** (prepared in Step 1):
  - Root: `/data/nvme2/zxw/vericache_phase3/`
  - Env activation: `source /data/nvme2/zxw/vericache_phase3/env.sh`
  - Unified crate: `/data/nvme2/zxw/vericache_phase3/vericache-python/`
  - Load generator: `/data/nvme2/zxw/vericache_phase3/bin/request-sim` (commit `3605393`: ms timestamps, send-to-first-token TTFT, OpenAI `stream_options.include_usage`, `cached_tokens`, `--ignore-eos`, `--disable-thinking`)
  - Traces: `/data/nvme2/zxw/vericache_phase3/traces/{toolagent_trace.jsonl,conversation_trace.jsonl}`
  - Model: `/data/nvme2/zxw/models/Qwen3-30B-A3B` (BF16, 48 layers, homogeneous GQA with 4 KV heads, MoE FFN; ~61 GiB weights)
  - Results root: `/data/nvme2/zxw/vericache_phase3/results/<stage>_<timestamp>/`
- **Primary Deployment Parallelism**:
  - **`TP=1` (1× H20 per instance)** is the primary configuration for both Stage 1 (1× H20) and Stage 2 (2× H20 across NUMA 0 and NUMA 1):
    - On 96 GiB H20, `Qwen3-30B-A3B` BF16 weights use ~61 GiB, naturally leaving ~20–25 GiB HBM for KV cache (authentic offloading pressure without artificial over-starvation).
    - Full 4 KV heads stay on one GPU, doubling per-layer KV block size (`block_size=16` → 32 KiB/layer; `block_size=64` → 128 KiB/layer) for better PCIe/NVMe/RDMA efficiency.
  - Optional lightweight `TP=2` check (2× H20) is reserved as a focused multi-process IPC scalability check in Exp 1.3b.

---

## 2. Stage 0 — Step 2: GPU Verification, Layout Calibration & Trace Freezing

> **GPU Claim**: 1× H20 (then 2× H20 briefly for upstream 2-GPU GDR test), released immediately after verification.

### 2.1 Existing GPU & 2-GPU GDR Test Gate
1. Claim 1× H20 on NUMA 1 (e.g., GPU 5), run:
   ```bash
   python3 -m pytest -v /data/nvme2/zxw/vericache_phase3/vericache-python/tests/test_local_vllm_connector.py
   ```
   - **Gate**: Both `[cuda-module]` and `[cuda-registry]` tests MUST PASS (0 skipped), and `engine.is_slab_cuda_pinned` MUST be `True`.
   - Run `python3 bench/bench_phase2.py --device cuda --pressure --repeats 3` and record real H20 CUDA pinned Phase 2 vs Phase 1 throughput.
2. Briefly claim 2× H20 on the same NUMA or cross-NUMA with active RoCE RNIC, run:
   ```bash
   python3 -m pytest -v /data/nvme2/zxw/vericache_phase3/vericache-python/tests/test_vllm_connector.py
   ```
   - **Gate**: 4-tier PyTorch test and 2-node GDR test (`HitLocation.REMOTE_GDR_GPU`, bit-exact `torch.equal`) MUST PASS.

### 2.2 Real `Qwen3-30B-A3B` (`TP=1`) vLLM 0.13.0 Layout & Correctness Gate
1. Launch `vllm serve /data/nvme2/zxw/models/Qwen3-30B-A3B` (`TP=1`, `--dtype bfloat16`, `--max-model-len 32768`, `--enforce-eager`, `--no-async-scheduling`, `--disable-hybrid-kv-cache-manager`, `--enable-prompt-tokens-details`, `--block-size 64` and check `16` vs `64`) with `VeriCacheV1Connector`.
2. Log and record the exact runtime KV geometry:
   - Attention backend name, `kv_cache_groups` count (must be 1 `FullAttentionSpec`), per-layer tensor `shape`, `stride`, `dtype`, inferred `block_axis`, and exact **bytes per layer per block**.
   - Set `frame_size` to the **exact** measured per-layer block byte size (zero 4× padding waste!).
3. **Bit-Exact Correctness Gate (`temperature=0`, greedy decoding)**:
   - Run 20 multi-turn/long prompts from ShareGPT (`/home/zxw/.cache/huggingface/hub/datasets--anon8231489123--ShareGPT_Vicuna_unfiltered`) across:
     1. `vLLM-Vanilla` (golden reference)
     2. `VeriCache` Cold Save → Warm Local DRAM Hit
     3. `VeriCache` Spill → Warm Local NVMe Hit
     4. `VeriCache` Injected Late Eviction (evict 1 layer block after scheduler match, verify `get_block_ids_with_load_errors()` triggers safe recomputation and produces **100% identical output tokens and top-1 logprobs**).

### 2.3 Freeze Reproducible FAST'25 Benchmark Trace Windows
1. Write a deterministic prep script `/data/nvme2/zxw/vericache_phase3/bin/prepare_traces.py`:
   - Take a contiguous representative window from `toolagent_trace.jsonl` and `conversation_trace.jsonl` (e.g., 1,500–3,000 requests targeting ~100–160 GiB unique KV working set on `Qwen3-30B-A3B`).
   - Filter or truncate requests whose templated prompt length + output length exceeds `max_model_len=32768` (recording exact count and percentage affected; note raw `conversation_trace` contains up to 87k-token requests).
   - Run a short calibration pass with `request-sim --dataset mooncake --api openai --stream --ignore-eos --disable-thinking --context-length 32768` against `vllm serve --enable-prompt-tokens-details` and verify:
     - Actual server `prompt_tokens` & `cached_tokens` match expected prefix-sharing upper bound (accounting for Qwen3 chat template header offset);
     - Zero HTTP 400 errors from `min_tokens > max_tokens`.
   - Save frozen trace slices + `SHA256SUMS` under `/data/nvme2/zxw/vericache_phase3/traces/frozen/`.

---

## 3. Stage 1 (Milestone 3A): Single-Instance `TP=1` End-to-End Offloading Benchmarks

> **GPU Claim**: 1× H20 (pinned to its NUMA node with `numactl`).
> **Controlled Variables (Identical across all systems)**:
> - Same `Qwen3-30B-A3B` weights, `vLLM 0.13.0`, `TP=1`, `--dtype bfloat16`, `--max-model-len 32768`, `--block-size 64` (or calibrated optimal block size from Stage 0), `--enforce-eager`, `--no-async-scheduling`, `--enable-prompt-tokens-details`, `--max-num-seqs`, `--max-num-batched-tokens`.
> - Same `--gpu-memory-utilization` locking identical HBM KV block count (`~15%` of unique working set, e.g., ~16–20 GiB HBM KV).
> - Same frozen FAST'25 request trace slices, `request-sim` flags (`--ignore-eos --disable-thinking --stream`), warm-up window, measurement window, and repeat count (`>= 2` repeats per point).
> - **Capacity Parity**: Match systems by **recoverable full KV tokens** (DRAM + NVMe capacity budget), while separately reporting physical RSS, padding, and staging bytes.

### Baselines (4-Step Ladder)
1. **`vLLM-Vanilla`**: HBM APC only (`--enable-prefix-caching`, no KV connector) — lower-bound no-offload reference.
2. **`vLLM-OffloadingConnector`**: vLLM `0.13.0` built-in CPU offloading (`OffloadingConnector`) — **MUST explicitly configure `num_cpu_blocks` in `kv_connector_extra_config`** (do NOT use `--kv-offloading-size` shorthand which sets `num_cpu_blocks=0` in vLLM `0.13.0`!).
3. **`vLLM + LMCache`**: `LMCacheConnectorV1` configured with matched CPU DRAM budget (Profile A) and matched CPU DRAM + Local Disk (`use_odirect=True`) budget (Profile B). Record exact `lmcache` version.
4. **`vLLM + VeriCache`**: `vericache.vllm_v1_connector.VeriCacheV1Connector` (Local multi-shard engine, CUDA slab pinning enabled, zero-copy `ReadLease`, layer-wise async pipeline, QD=4 `io_uring`, Probation).

### Experiments
- **Exp 1.1 — Profile A (DRAM-Offload Main Comparison)**:
  - Capacity: HBM KV ~15–20 GiB; External DRAM >= 100% of working set (e.g., 128–160 GiB); NVMe disabled (`0`).
  - Workloads: Frozen `toolagent_trace` and `conversation_trace`.
  - Sweep: 4–5 offered-load points via `request-sim --mode trace-replay --scale-factor {0.5, 1.0, 1.5, 2.0, 3.0}` (plus 1 closed-loop `--mode feedback --tpot-limit 50 --stream` point).
  - Primary Metrics: **SLO Goodput** (`TTFT <= 2.0s` AND `TPOT <= 50ms`), TTFT/TPOT/E2E P50/P95/P99, actual output TPS, restored prefix token hit rate (HBM vs DRAM), Host CPU% & RSS.
- **Exp 1.2 — Profile B (DRAM + NVMe Pressure Comparison)**:
  - Capacity: HBM KV ~15–20 GiB; External DRAM ~25–30% of working set (e.g., 32–40 GiB); Local NVMe capped at **80 GiB** under `/data/nvme2/zxw/vericache_phase3/nvme_run/` (cleaned after every run).
  - Systems: `vLLM-Vanilla`, `vLLM-OffloadingConnector` (CPU-only reference), `vLLM + LMCache` (DRAM+Disk), `vLLM + VeriCache` (DRAM+NVMe).
  - Sweep: Same offered-load points on both traces; additionally log NVMe hit rate, NVMe spill/read bytes, and P99/P99.9 tail latency under heavy eviction pressure.
- **Exp 1.3 — VeriCache End-to-End Ablation (on Profile B, `toolagent_trace` at peak stable QPS)**:
  - Run 4 controlled configurations of `VeriCacheV1Connector` on real `Qwen3-30B-A3B`:
    1. `P1-Sync`: `use_zero_copy_load=False, enable_async_pipeline=False, io_workers=0` + `writeback=0`
    2. `+ZeroCopyLease`: `use_zero_copy_load=True` (CUDA-pinned slab `ReadLease`)
    3. `+AsyncPipeline`: `+ enable_async_pipeline=True, io_workers=2`
    4. `+QD4_Probation` (Full Phase 2): `+ QD=4 io_uring + Probation scan-resistance`
  - **Exp 1.3b (Quick Sanity Checks)**:
    - 1 short run with `TP=2` (2× H20) confirming multi-process `ipc.py` works cleanly with real `Qwen3-30B-A3B`;
    - 1 short check with vLLM default piecewise CUDA Graph (logging whether `wait_for_layer_load` / `save_kv_layer` execute cleanly on replay steps).

---

## 4. Stage 2 (Milestone 3B): Scheme A Dual-Instance Cross-NUMA Type-2B MW RDMA

> **GPU Claim**: 2× H20 across BOTH NUMA nodes — **Instance 0**: NUMA 0 (`GPU 0/1`, `mlx5_1`, `numactl --cpunodebind=0 --membind=0`, NVMe quota ≤ 64 GiB) and **Instance 1**: NUMA 1 (`GPU 4/5`, `mlx5_3`, `numactl --cpunodebind=1 --membind=1`, NVMe quota ≤ 64 GiB).
> **Honest Naming**: Report all results as *single-host, cross-instance RoCEv2 RDMA* (`mlx5_1 ↔ mlx5_3`), verified with HCA hardware counters.

### 4.1 Minimal Scheme A Engineering Additions (Strictly Inside `vericache-python/`, Zero TCB Additions)
Before running Exp 2.1/2.2, implement and unit-test the following inside `vericache-python/`:
1. **Global Directory Service (`python/vericache/global_directory.py` or extended `ipc.py`)**:
   - Decoupled from individual Scheduler lifetimes; workers register by `(instance_id, incarnation, tp_rank, layers)`.
   - Tracks 256-bit `(compat_namespace, prefix_hash)` → complete owner instances (only eligible when all layers & all TP ranks of the same `(instance_id, incarnation)` are resident in RDMA-servable DRAM).
   - `query_prefix_plan(local_instance_id, block_hashes)` returns contiguous matched blocks with per-block `owner_instance` (`local-first`, single owner per block), revoking stale generations on disconnect/restart/eviction.
2. **Distributed RDMA Worker Path (`src/` + `vllm_v1_connector.py`)**:
   - Each instance runs in `Distributed` backend mode (`backend_mode.rs`), assigning distinct `u16`-safe `node_id`s (`0` and `1`), dedicated RDMA device (`mlx5_1` / `mlx5_3`), RoCEv2 GID index `3`, and symmetric peer TCP endpoint.
   - Dedicated background Rust progress thread continuously pumps TCP control, RDMA CQ, grants, and cooperative-first MW revocation independent of local serving traffic.
   - Harden peripheral TCP transport framing (complete frame buffering + explicit EOF/timeout deadlines so peer disconnects never hang progress).
   - Support bounded concurrent/batched remote fetches into Host-DRAM (via `DistributedEngine` Type-2B MW RDMA) and map any late remote miss cleanly to `get_block_ids_with_load_errors()` before forward.
   - Verify `./scripts/audit-tcb.sh` PASS and zero `assume_new(` before launching on `h20`.

### 4.2 Experiments
- **Exp 2.1 — Deterministic Cross-Instance RDMA & Fault/Eviction Safety Gate**:
  1. **Forced A→B Hit**: Warm a set of multi-turn ShareGPT & synthetic prompts on Instance 0 only; send the same prompts to Instance 1 (`temperature=0`).
     - Verify Instance 1 reports `RemoteRdmaHost` hits, HCA counters on `mlx5_1` & `mlx5_3` increase by the expected payload bytes, and Instance 1 outputs are **100% bit-exact** with Instance 0 and `vLLM-Vanilla`.
  2. **Forced Concurrent Eviction & MW Revocation**: Shrink Instance 0's DRAM capacity while Instance 1 continuously pulls blocks over RDMA; log cooperative-first (`SoftRevokeRequest → ReadRelease → LOCAL_INV`) vs unilateral fallback (`ibv_dealloc_mw` + QP reset/reconnect) counts, recovery latency, and assert **0 silent corruptions** (all outputs match golden reference; any revoked-in-flight block cleanly falls back via `get_block_ids_with_load_errors()`).
  3. **Peer Disconnect Fault Tolerance**: Kill/restart Instance 0 mid-stream; assert Instance 1 does not deadlock, revokes stale directory entries, falls back to local recomputation cleanly, and resumes RDMA after peer reconnect.
- **Exp 2.2 — Dual-Instance Trace Replay Comparison (Scheme A)**:
  - Frontend: Lightweight deterministic Session-Sticky HTTP Router in `/data/nvme2/zxw/vericache_phase3/bin/sticky_router.py` (fixed seed, 70% sticky / 30% cross-instance drift by deterministic prefix/session key; logs theoretical remote-reuse opportunity vs actual remote RDMA hits).
  - Compare 4 configurations under identical router, HBM/DRAM/NVMe capacity budgets, and frozen FAST'25 traces:
    1. **`vLLM + VeriCache (peer_fetch=off)`** (isolated 2-instance baseline)
    2. **`vLLM + VeriCache (peer_fetch=on, Type-2B MW RDMA)`** (quantifies net end-to-end gain of verified cross-instance RDMA!)
    3. **`vLLM + LMCache (P2P / NIXL)`** (cross-instance P2P over `mlx5_1 ↔ mlx5_3`)
    4. **`vLLM + LMCache (Mooncake Store backend)`** (explicitly named as `LMCache + MooncakeStore` on vLLM `0.13.0`)
  - Record: SLO Goodput, TTFT/TPOT P50/P95/P99, per-tier restored prefix token breakdown (HBM / Local DRAM / Local NVMe / Remote RDMA), recompute ratio, HCA RDMA bytes, cooperative/unilateral MW revocation counts, Host CPU%, and RSS.

---

## 5. Standardized Artifacts & Reporting Format

Every experiment writes into `/data/nvme2/zxw/vericache_phase3/results/<exp_id>/`:
- `manifest.json`: git SHAs (`vericache`, `request-sim`), exact package versions (`vllm`, `torch`, `lmcache`, `mooncake`), GPU IDs, NUMA binding, model path, exact CLI args, capacity budgets (in blocks, GiB, and recoverable KV tokens).
- `requests.jsonl` & `summary.json`: raw per-request and aggregate outputs from `request-sim`.
- `server_metrics.json`: scraped vLLM/connector stats (per-tier restored prefix tokens, recompute tokens, NVMe/RDMA bytes, MW revocations, `psutil` CPU% & peak RSS, HCA counter deltas).
- `report.md`: auto-generated Markdown tables comparing all baselines for direct inclusion in the paper.

### Suggested Execution Order for Codex
1. Verify Step 1 completion (`vericache_phase3/venv`, `Qwen3-30B-A3B` 16/16 shards SHA256 OK, 23 CPU tests + `bench_phase2.py --pressure` PASS).
2. Execute **Stage 0 — Step 2** (GPU tests + 2-GPU GDR + `Qwen3-30B-A3B` layout calibration + bit-exactness + frozen traces).
3. Execute **Stage 1 (Exp 1.1 → Exp 1.2 → Exp 1.3)** and generate `Stage1_Report.md`.
4. Implement **Stage 2.1** (Scheme A global directory + Distributed RDMA worker path inside `vericache-python/`, audit TCB), then execute **Exp 2.1 → Exp 2.2** and generate `Stage2_Report.md`.
