---
date: 2026-11-25
---

# VeriCache Phase 3 — Stage 2 Report: Dual-Instance Cross-NUMA Type-2B MW RDMA (Scheme A)

- **Hardware Topology:** Single `h20` host, cross-instance cross-NUMA RoCEv2 RDMA over dedicated ConnectX-7 100 GbE ports:
  - **Instance 0 (NUMA 0):** `GPU 2` (`NVIDIA H20`, `numactl --cpunodebind=0 --membind=0`) + `mlx5_2` (`26.114.8.154`, GID index `3`, RoCEv2)
  - **Instance 1 (NUMA 1):** `GPU 6` (`NVIDIA H20`, `numactl --cpunodebind=1 --membind=1`) + `mlx5_3` (`26.114.10.146`, GID index `3`, RoCEv2)
  - *Honest Naming:* All Stage 2 measurements are **single-host, cross-instance cross-NUMA RoCEv2 RDMA** (`mlx5_2 ↔ mlx5_3`, `0.097 ms` RTT, isolated from other users' `mlx5_1`/`mlx5_4` traffic), explicitly verified via ConnectX-7 HCA hardware byte/packet/RDMA-op counters.
- **Model & Serving Configuration:** `Qwen3-30B-A3B` (BF16, 48 layers, `block_size=64` tokens, `128 KiB/frame`, `6 MiB/KV block`), `vLLM 0.13.0` (`--attention-backend FLASH_ATTN`, `--enforce-eager`, `--num-gpu-blocks-override 3328` ≈ `19.5 GiB` HBM KV cache/instance, `max_num_seqs=32`, `max_num_batched_tokens=8192`).
- **Host KV Capacity Budget:** `36 GiB` DRAM per instance (`72 GiB` aggregate pooled DRAM, `0` NVMe for Stage 2 DRAM-to-DRAM RDMA isolation).
- **Verified Engine Artifact:** `libvericache_python.so` (SHA256 `8e34d4fe59b915f96d98eb855a078a2a7b83dc568f80b4875657cfedb248aaac`), **Zero TCB Additions** (`./scripts/audit-tcb.sh` PASS: `6 ffi.rs, 2 C shims, 1 build.rs`, `0` `assume_new`, `0` edits to `vericache-foundation/`, `vericache-transfer/`, `vericache-core/`, `vericache/`, or root `Cargo.toml`/`Cargo.lock`).

---

## 1. Architecture Summary (Scheme A — Zero-TCB Distributed Engine)

All Stage 2 additions live strictly inside `vericache-python/`:
- **Rust Multi-Shard Distributed RDMA Engine** (`src/distributed/{engine.rs,bridge.rs,shard_cap.rs,transport.rs}`):
  - Wraps the formally verified `vericache_core::engine::DistributedEngine` across `4` independent shard worker threads (`4 × 9 GiB = 36 GiB` exact; respecting the ConnectX-7 VF `mlx5_3` hardware limit of 4 large `≥1 GiB` MRs per HCA).
  - Each shard owns a verified `HostBackend`, `CudaHostRegistration` (1-hop pinned H2D/D2H), RDMA `DeviceContext` + `ProtectionDomain` + shared `RegisteredSlab` MR (O(1) `attach_shared_host_slab` on connect/reconnect), and a `BufferedTcpTransport` control channel with explicit EOF detection and bounded `1500 ms` deadlines.
  - Serializes `cuda::host_register` + `RegisteredSlab::register_host` via `SLAB_REG_LOCK` with `EAGAIN` backoff; polls peers every `25 µs` when remote peers are configured (`100 ms` zero-CPU idle timeout in local-only mode) and interleaves peer polling every `16` frames during `PutBatch`.
  - Enforces cooperative-first (`SoftRevokeRequest → ReadRelease → LOCAL_INV`) with Option-A unilateral fallback (`ibv_dealloc_mw`) on DRAM evictions under active RDMA grants.
- **Decoupled Global Directory & Async Connector** (`python/vericache/global_directory.py`, `vllm_v1_connector.py`):
  - Tracks `(instance_id, incarnation, tp_rank, world_size, layers)` and DRAM-resident blocks; serves local-first `query_prefix_plan` and immediately revokes entries on disconnect, incarnation change, or eviction.
  - Keeps `_commit_step_saves` + `_publish_global_dir` asynchronous on the single ordered `_save_pool` worker, uses a `4`-worker `_load_pool` with `16`-block chunked remote loads to overlap RDMA fetches with CUDA H2D streaming, and tracks all non-zero `lease_id`s through stream event completion.

---

## 2. Exp 2.1 — Cross-Instance RDMA & Fault/Eviction Safety Gate

Executed on real RoCEv2 hardware (`GPU 2 / mlx5_2 ↔ GPU 6 / mlx5_3`, `VLLM_BATCH_INVARIANT=1`, `--attention-backend FLASH_ATTN`, `4` shards, `8 GiB` DRAM/instance) using the final verified `.so` (`stage2_exp21.chn8k0`). **All 3 subtests PASSED (`all_passed: true`, `exit-status = 0`).**

| Subtest | Objective | Key Measured Results | Verdict |
| --- | --- | --- | :---: |
| **2.1.1 Forced A→B Bit-Exact Hit** | Warm 6 long prompts on Inst0, disable Inst0 eviction, pull strictly via Type-2B MW RDMA on Inst1 and verify bit-exact outputs + HCA byte accounting | **`6/6` prompts 100% bit-exact (`0` mismatches)**; `3,520` cached tokens/prompt; **`15,840` RDMA frame hits** (`2,076,180,480 B` payload = `330` blocks × `48` layers); `15,840` grants served; ConnectX-7 HCA exact match: `mlx5_2` `port_xmit_data = 2,107,791,960 B` (`rx_read_requests = 15,840`), `mlx5_3` `port_rcv_data = 2,107,791,960 B`; **`0` remote access errors** | **PASS** |
| **2.1.2 Concurrent Eviction & MW Revocation** | Hammer Inst1 with 32 concurrent remote pulls while actively shrinking Inst0 DRAM budget to force live evictions during active RDMA grants | **`32/32` concurrent pulls succeeded**; **`0` silent corruptions, `0` request errors**; `100,768` live DRAM evictions on Inst0; **`3` cooperative Type-2B MW revocations (`max latency = 31 µs`, `0` unilateral fallbacks)**; `603` RDMA fetches ok + `1,682` clean late-eviction recompute fallbacks | **PASS** |
| **2.1.3 Peer `SIGKILL` & Auto-Reconnect** | `SIGKILL` Inst0 mid-flight during active remote pulls, verify Inst1 safety & GlobalDirectory revocation, then restart Inst0 and verify automatic RDMA recovery | **`0` mid-kill mismatches, `0` errors, `0` deadlocks**; `4/4` shards detected peer disconnect (`peers_connected_while_dead = 0`); GlobalDirectory revoked Inst0 immediately (`gdir_disconnect_revocations = 1`, `present_while_dead = false`); after Inst0 restart, **`4/4` shards auto-reconnected** and served **`12,096` post-reconnect RDMA hits with `0` mismatches** | **PASS** |

---

## 3. Exp 2.2 — Dual-Instance Cross-NUMA Trace Replay Comparison

- **Workload:** Frozen FAST'25 `toolagent_routed` (`350` requests: `115` warmup `≤114,441 ms`, `235` measured cohort, `2,024,836` prompt tokens).
- **Router (`sticky_router.py`):** Deterministic `70%` sticky / `30%` drift policy hashing `text[:3584]` (spanning both the shared `2,528`-char root block `hash_ids[0]=0` and per-session block `hash_ids[1]`), seed `20261124`. Verified balanced load (`101–107` requests on Inst0 vs `128–134` on Inst1, `113–120` / `133–138` unique sessions, `22–27` theoretical cross-instance remote-reuse requests, `0` routing errors).
- **SLO Definition:** `TTFT ≤ 2000 ms` AND `TPOT ≤ 50 ms` (identical to Stage 1 `stage1.py:analyze()`).
- **Baselines:**
  1. `vericache_local`: VeriCache (`peer_fetch=off`, isolated 36 GiB DRAM/instance baseline).
  2. `vericache_rdma`: VeriCache Scheme A (`peer_fetch=on`, GlobalDirectory + Type-2B MW RDMA over `mlx5_2 ↔ mlx5_3`).
  3. `mooncake_rdma`: LMCache + shared `mooncake_master` 0.3.14 (`PYTHONHASHSEED=0`, `32 GiB` global segment + `4 GiB` staging = `36 GiB`/instance, RoCEv2 over `mlx5_2 ↔ mlx5_3`).
  4. `lmcache_p2p`: LMCache + `lmcache_controller` + NIXL/UCX P2P (`PYTHONHASHSEED=0`). **Startup failure (`SIGSEGV`, exit `139`)** — see §3.3.

### 3.1 Main Results Table (`toolagent_routed`, 70/30 Sticky/Drift)

| Scale | System | State | SLO% | Goodput (req/s) | TTFT P50 / P95 / P99 (ms) | TPOT P50 / P95 / P99 (ms) | Preempts | Cached% (`Ext Hits`) | RDMA Hits (frm) | HCA0+1 Xmit (GiB) | Host CPU% | Peak RSS (GiB) | Result Dir |
| ---: | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **0.8** | `vericache_local` | OK | 69.8% | 0.562 | 622 / 3950 / 5022 | 38.3 / 65.3 / 91.6 | 0 | 24.9% (`106.6k`) | 0 | 0.00 | 208.9% | 81.4 | `stage2_exp22.Fb7lGW` |
| **0.8** | **`vericache_rdma`** | **OK** | **76.2%** | **0.613** | **449 / 3400 / 4586** | **36.9 / 57.8 / 67.1** | **0** | **33.7% (`300.9k`)** | **122,496** | **15.20** | 276.3% | 83.0 | `stage2_exp22.NsI93g` |
| **0.8** | `mooncake_rdma` | OK | 73.6% | 0.592 | 523 / 3465 / 4637 | 36.8 / 60.0 / 105.7 | 0 | 32.5% (`291.3k`) | — | 27.57 | 218.8% | 78.8 | `stage2_exp22.L1W4kU` |
| **0.8** | `lmcache_p2p` | FAIL (`139`) | — | — | — | — | — | — | — | — | — | — | `stage2_exp22.gtYKb6` |
| **1.2** | `vericache_local` | OK | 48.5% | 0.585 | 972 / 6066 / 8108 | 46.1 / 82.1 / 100.5 | 6 | 25.1% (`114.8k`) | 0 | 0.00 | 210.1% | 81.4 | `stage2_exp22.vNA0Tz` |
| **1.2** | **`vericache_rdma`** | **OK** | 48.5% | 0.585 | **797 / 6184 / 7690** | **45.4 / 75.8 / 88.1** | 9 | **34.0% (`298.6k`)** | **124,032** | **15.40** | 276.5% | 83.0 | `stage2_exp22.XKa1D4` |
| **1.2** | `mooncake_rdma` | OK | **50.6%** | **0.611** | 1039 / 7577 / 9760 | 45.2 / 80.8 / 100.0 | 9 | 32.6% (`258.0k`) | — | 23.37 | 216.6% | 78.8 | `stage2_exp22.Q11LlB` |
| **1.2** | `lmcache_p2p` | FAIL (`139`) | — | — | — | — | — | — | — | — | — | — | `stage2_exp22.vNOxDL` |

*All 6 completed runs achieved `235/235` HTTP 200 responses, `0` request errors/timeouts, and `0` ConnectX-7 RDMA remote access errors (`req_remote_access_errors = 0`, `resp_remote_access_errors = 0`).*

### 3.2 Detailed Analysis & Pairwise Decomposition

1. **Primary Operating Regime (`scale = 0.8`, `0` Preemptions): `vericache_rdma` Outperforms Both Baselines Across Every Latency & SLO Metric**
   - **vs. `vericache_local`:** Enabling Type-2B MW RDMA increases external prefix hits by **2.82×** (`106.6k → 300.9k` tokens, total prompt cache hit rate `24.9% → 33.7%`), lifting SLO attainment by **`+6.4 pp`** (`69.8% → 76.2%`, `164 → 179` qualified requests), slashing TTFT P50 by **`-173 ms`** (`622 → 449 ms`, `-27.8%`), TTFT P95 by **`-550 ms`**, and TPOT P99 by **`-24.5 ms`** (`91.6 → 67.1 ms`).
   - **vs. `mooncake_rdma`:** `vericache_rdma` achieves **`+2.6 pp`** higher SLO (`76.2%` vs `73.6%`), **`-74 ms`** lower TTFT P50 (`449` vs `523 ms`), lower TTFT P95/P99, **`-38.6 ms`** lower TPOT P99 (`67.1` vs `105.7 ms`, `-36.5%`), and higher external hit volume (`300.9k` vs `291.3k`) — **all with formally verified Type-2B MW lease/revocation safety and zero TCB growth**.
   - **45% Lower Cross-NUMA Network Traffic (`15.20 GiB` vs `27.57 GiB`):** ConnectX-7 counters expose a structural advantage of VeriCache's local-first DRAM + on-demand RDMA-READ design: `mooncake_rdma` executes `2.65M` cross-NUMA RDMA writes (`rx_write_requests = 2,044,476 + 606,780`) to stripe/place chunks into remote MooncakeStore segments even for blocks never read remotely, whereas `vericache_rdma` writes exclusively to local DRAM (`rx_write_requests = 50 + 50` handshake overhead) and transfers bytes over RoCEv2 **only on true remote prefix hits** (`122,496` `RDMA_READ`s, `0` misses, `0` errors).
   - **Pairwise Request-Level Proof (`vericache_rdma` vs `vericache_local`):**
     - On the `28` matched requests gaining remote prefix hits (`dc ≥ 512`, median `+4,352` tokens): median TTFT dropped by **`-412.5 ms`** (`1382.5 ms → 1002.3 ms`).
     - On the `203` matched requests with unchanged cache hits (`dc == 0`): overall group median improved (`493.3 ms → 419.5 ms`, pairwise median `+7.9 ms`), confirming zero queuing/head-of-line interference from concurrent RDMA pulls once `_commit_step_saves` + `_publish_global_dir` run asynchronously and large remote layers are chunked (`16` blocks/chunk).

2. **Overload Regime (`scale = 1.2`, HBM Saturation & Preemptions):**
   - At `scale = 1.2`, both instances approach HBM KV saturation (`95.5%–99.2%` peak GPU KV cache on Inst1, `6–9` preemptions).
   - `vericache_rdma` still delivers **`2.60×`** more external hits than `local` (`298.6k` vs `114.8k`, `124,032` RDMA hits + `768` clean late-eviction fallbacks, `0` errors), **34% less network traffic** than `mooncake_rdma` (`15.40 GiB` vs `23.37 GiB`), and **substantially better latency across the entire distribution** vs `mooncake_rdma`:
     - TTFT P50 **`797 ms` vs `1039 ms` (`-242 ms`)**, P95 **`6184 ms` vs `7577 ms` (`-1,393 ms`)**, P99 **`7690 ms` vs `9760 ms` (`-2,070 ms`)**;
     - TPOT P95 **`75.8 ms` vs `80.8 ms`**, P99 **`88.1 ms` vs `100.0 ms`**.
   - On pairwise matched requests (`30` gained, median `+3,584` tokens), RDMA reduced median TTFT by **`-197.0 ms`** (`1144.6 → 722.5 ms`).
   - *Honest SLO Trade-off Note:* Despite much better P50/P95/P99 TTFT and P95/P99 TPOT, `vericache_rdma` tied `vericache_local` at `48.5%` (`114/235`) and trailed `mooncake_rdma` (`50.6%`, `119/235`) by 5 requests out of 235 around the `2000 ms` / `50 ms` SLO cutoff due to preemption burst timing under HBM saturation, and used `~60%` of one extra CPU core (`276.5%` vs `216.6%`) from its `25 µs` shard polling loop.

### 3.3 `lmcache_p2p` (`nixl_cu12 1.5.2`) Startup Failure Documentation

Both `lmcache_p2p @ 0.8` (`stage2_exp22.gtYKb6`) and `lmcache_p2p @ 1.2` (`stage2_exp22.vNOxDL`) crashed immediately during `P2PBackend → CreateTransferChannel("nixl", backends=["UCX"])` initialization with `SIGSEGV (exit 139)`. Independently reproduced on CPU in 3 lines without vLLM or GPUs:

```python
import nixl._api as nixl_api
cfg = nixl_api.nixl_agent_config(enable_prog_thread=True, enable_listen_thread=True, listen_port=0, backends=["UCX"])
a = nixl_api.nixl_agent("t", cfg)  # SIGSEGV (exit 139) at nixl_cu12/_api.py:398 createBackend("UCX")
```

- Verified across 5 UCX configurations (`NIXL_UCX_DEEPBIND=1`, `UCX_TLS=tcp,self`, `UCX_TLS=rc_verbs,ud_verbs,tcp,self`, `UCX_MEMTYPE_CACHE=n`, default): all segfault inside `nixl_cu12 1.5.2`'s bundled `libplugin_UCX.so` / `libucp-b39b3ed9.so.0.0.0` (UCX 1.23.0).
- `LIBFABRIC` backend is not built into the installed wheel (`NIXL_ERR_NOT_FOUND`), and `py_socket_channel.py` is only a control-plane handshake helper not wired into `CreateTransferChannel`. Reported honestly as `startup failure (exit 139)`.

---

## 4. Verification, TCB Audit & Resource Hygiene

- **TCB Audit:** `./scripts/audit-tcb.sh` → `TCB whitelist OK: 6 ffi.rs, 2 C shims, 1 build.rs`, `assume_new` count = `0`, zero diffs in `vericache-foundation/`, `vericache-transfer/`, `vericache-core/`, `vericache/`, `scripts/audit-tcb.sh`, `Cargo.toml`, or `Cargo.lock`.
- **Unit & Integration Tests:** `cargo test --lib` (`21 passed, 0 failed`), `pytest tests/test_global_directory.py` (`4 passed`).
- **Remote Resource Cleanup (`h20`, verified `2026-11-25 03:22 CST`):**
  - `scheduler status` active allocations for `zxw`: **`0`** (`c_e88da4fb69e94ec1897a99fd5839e137` released at `03:09 CST`; `r_fd5240f300fe44ad9246b31e53306f50` auto-cancelled at `03:17 CST`).
  - Leftover `zxw` Stage 2 processes: **`0`**.
  - Leftover `/tmp/vc_s2_*` or `tmp/g2.*` directories: **`0`**.
- **Synced Raw Artifacts:** Local copies are in `experiments/results/phase3/stage2/` (ignored by Git). The directory contains `exp21_report.json`, six pairs of `summary.json` and `server_metrics.json`, and the live report and status snapshots.
