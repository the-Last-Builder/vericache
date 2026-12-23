# VeriCache

Verus-verified, location-transparent distributed KV cache spanning GPU VRAM, pinned Host DRAM, local NVMe (`io_uring`), and RDMA / GPUDirect RDMA pools. Every proof across the workspace is cross-verified under both **Z3 4.16.0** and **CVC5 1.3.4** (`Z3 ∧ CVC5`), backed by strict AST/TCB audits and real-hardware E2E tests.

## Verified Workspace and Serving Crate

| Crate | Layer | Role | TCB Status |
|---|---|---|---|
| `vericache-foundation` | Layer 0 | Abstract asynchronous access `History`, race-freedom & read-value theorems, `HistoryTokens` & `WriteOnceTokens` PCMs | **Zero TCB** (92 verified) |
| `vericache-transfer-core`, `vericache-transfer` | Layer 1 | `SlotLoc`/`SlotRef`/`Seq<u8>` domain, linear single-key slot tokens, Host/CUDA/NVMe/RDMA wrappers, Option-A IBTA/GDR conformance, `Channel<T, M>` | 6 `src/*/ffi.rs` files, 2 C shims, and 1 `build.rs` |
| `vericache-kernel`, `vericache-core` | Layer 2 | Hardware-free `CacheCore`, pluggable storage backends, `PeerSession`, `LocalEngine`, and four-tier `DistributedEngine` | **Zero TCB**, `--no-cheating` enforced |
| `vericache-python` | Serving | Cache policy, location-transparent runtime, C ABI, and Python/vLLM integration | Unverified serving crate, built separately from the verified workspace |

## Quickstart

All verification, audits, formatting, and builds run inside the pinned `/opt/vericache` container (`localhost/vericache-dev:13.0.2`) via `image/dev.sh`:

```bash
# Daily fast gate (Z3 verify + --no-cheating on core + AST/TCB audit + verusfmt)
./image/dev.sh exec just check

# High-assurance dual-SMT gate (Z3 AND CVC5 + AST/TCB audit + verusfmt)
./image/dev.sh exec just check-dual

# Audit TCB whitelist and tree-sitter-verus ast-grep rules only
./image/dev.sh exec just audit

# Real-hardware E2E suites (GPU + ConnectX RDMA + NVMe, zero silent skips)
./image/dev.sh hw <gpu0,gpu1> <uverbs_dev> <rdma_dev> cargo test --workspace --offline
./image/dev.sh hw <gpu0,gpu1> <uverbs_dev> <rdma_dev> cargo test --manifest-path vericache-python/Cargo.toml --offline
```

For erased Rust compilation only:

```bash
./image/dev.sh exec just cargo-check
```

Build the Python shared library with `cargo build --release --manifest-path vericache-python/Cargo.toml`. Add `--no-default-features` for a CPU-only build with NVMe and RDMA support.

## Documentation

The source code and Verus `requires`/`ensures` contracts are the canonical specification. The docs below cover architecture, trust boundaries, tooling, and upcoming milestones:

- [Technical Report (PDF)](docs/tech-report/vericache-tech-report.pdf) ([LaTeX source](docs/tech-report/vericache-tech-report.tex)) — formal model, Option-A Type-2B MW isolation protocol, 9-file TCB audit, and historical storage microbenchmark results.
- [End-to-End vLLM Benchmarks](experiments/README.md) — trace replay with vLLM prefix caching, VeriCache, LMCache, and Mooncake.
- [Architecture & Memory Model](docs/architecture.md) — serving and verification boundaries, `SlotLoc + SlotRef + Value = Seq<u8>`, service guarantees, and `core_transition`.
- [TCB & Audit Gates](docs/tcb-and-audit.md) — dual-SMT + `--no-cheating`, all 10 `tree-sitter-verus` `ast-grep` rules, and the exact FFI/C TCB whitelist.
- [Development & Hardware Testing](docs/development.md) — container toolchain, `just` recipes, DevContainer setup, and GPU/RDMA device pairing.
- [Roadmap](docs/roadmap.md) — local multi-tier and Milestone 3 distributed RDMA/GDR stack, plus the serving layer in `vericache-python`.

## Citation

If you use VeriCache in your research or engineering work, please cite our technical report:

```bibtex
@misc{lyu2026vericache,
  title        = {{VeriCache}: Formally Verified, Location-Transparent Distributed {KV} Caching Across {GPU} {HBM}, Host {DRAM}, {NVMe}, and {GPUDirect} {RDMA}},
  author       = {Lyu, Junfeng},
  year         = {2026},
  month        = nov,
  howpublished = {\url{https://github.com/the-Last-Builder/vericache}},
  note         = {Technical Report}
}
```
