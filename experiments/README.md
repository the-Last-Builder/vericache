# End-to-End vLLM Benchmarks

[`e2e_vllm/run_e2e.py`](e2e_vllm/run_e2e.py) replays Mooncake FAST’25 request traces against two vLLM servers. It compares vLLM prefix caching with VeriCache, LMCache, and Mooncake configurations.

Build the benchmark image and the Python binding used by the VeriCache configuration.

```bash
./image/dev.sh bench-build
./image/dev.sh bench-exec cargo build --release --offline --manifest-path vericache-python/Cargo.toml
```

Set `MODEL_PATH` to a local Hugging Face model directory visible inside the container. Set `GPUS` to two comma-separated GPU IDs, `UVERBS` to the matching device names (for example, `uverbs0,uverbs1`), and `RDMA_DEVICE` to the host RDMA device name. Place `toolagent_trace.jsonl` under `target/bench-traces/` for this example. To replay `conversation_trace.jsonl`, use `--traces conversation`. [Mooncake FAST’25 traces](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release/traces)

```bash
./image/dev.sh bench-hw "$GPUS" "$UVERBS" "$RDMA_DEVICE" \
  python3 experiments/e2e_vllm/run_e2e.py --model-path "$MODEL_PATH" --traces toolagent
```

Use `--help` to see options for the per-node GPU, NUMA, RDMA, and NVMe mapping, system selection, and request rates. Each run writes `results.jsonl`, `summary.md`, and logs under `experiments/results/<run-id>/`.
