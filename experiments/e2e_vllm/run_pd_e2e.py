#!/usr/bin/env python3
"""Launch an XpYd vLLM cluster and run smoke, frozen trace replay, or an abort drill."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import ExitStack, suppress
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
from typing import Callable

import aiohttp

import replayer
from pd_router import Node
from run_e2e import (
    E2E_DIR, RESULTS_ROOT, ROOT, _bytes_per_vllm_block, _numa_cmd, _sha256,
    _tail_file, _vericache_frames, _versions, _vllm_flags,
)
from step1_metrics import GIB, numeric_delta, read_hca, sum_metrics
from trace_tokens import build_safe_vocab, hash_id_to_tokens

SYSTEMS = (
    "vericache_gdr", "vericache_dram", "vericache_auto",
    "mooncake_p2p", "mooncake_store", "mooncake_multi",
)
STORE_SYSTEMS = ("mooncake_store", "mooncake_multi")
VC_PYTHON = ROOT / "vericache-python" / "python"
DEFAULT_OVERLAY = Path("/data/nvme3/zxw/vllm_vericache_overlay")
LOCAL = "127.0.0.1"


@dataclass(frozen=True)
class GPU:
    numa_node: int
    rdma_device: str
    rdma_ip: str | None = None


H20_GPU_MAP = {
    gpu_id: GPU(0 if gpu_id < 4 else 1, f"mlx5_{gpu_id // 2 + 1}")
    for gpu_id in range(8)
}


@dataclass
class Server:
    role: str
    gpu_id: int
    gpu: GPU
    node: Node
    http_port: int
    bootstrap_port: int | None = None
    peers: list[dict] = field(default_factory=list)
    stats_socket: str | None = None
    nvme_dir: str | None = None


class Ports:
    """Reserve distinct local ports until the corresponding processes are launched."""

    def __init__(self) -> None:
        self.reserved: dict[int, socket.socket] = {}
        self.used: set[int] = set()

    def __call__(self) -> int:
        while True:
            with socket.socket() as sock:
                # Reserve the port on every IPv4 address (Mooncake bootstrap uses 0.0.0.0).
                sock.bind(("0.0.0.0", 0))
                port = sock.getsockname()[1]
                if port not in self.used:
                    self.used.add(port)
                    self.reserved[port] = sock.dup()
                    return port

    def release(self, port: int) -> None:
        self.reserved.pop(port).close()

    def close(self) -> None:
        for sock in self.reserved.values():
            sock.close()
        self.reserved.clear()


def build_topology(
    prefill_gpus: list[int], decode_gpus: list[int], gpu_map: dict[int, GPU],
    alloc_port: Callable[[], int],
) -> list[Server]:
    gpu_ids = prefill_gpus + decode_gpus
    if not prefill_gpus or not decode_gpus or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("Select at least one GPU per role and use each physical GPU once")
    missing = set(gpu_ids) - gpu_map.keys()
    if missing:
        raise ValueError(f"Missing --gpu-map entries for GPUs {sorted(missing)}")
    servers = []
    seen_ports: set[int] = set()

    def take_port() -> int:
        port = alloc_port()
        if not 0 < port < 65536 or port in seen_ports:
            raise ValueError(f"Invalid or reused topology port: {port}")
        seen_ports.add(port)
        return port

    for node_id, gpu_id in enumerate(gpu_ids):
        is_prefill = node_id < len(prefill_gpus)
        role = "prefill" if is_prefill else "decode"
        port = take_port()
        bootstrap_port = take_port() if is_prefill else None
        node = Node(f"http://{LOCAL}:{port}", node_id, f"pd-{role}-{node_id}",
                    f"http://{LOCAL}:{bootstrap_port}" if is_prefill else None)
        servers.append(Server(role, gpu_id, gpu_map[gpu_id], node, port, bootstrap_port))

    # Each native worker connects to its configured peers serially. Keep the
    # same global edge order at both ends to prevent circular startup waits.
    for p in servers[:len(prefill_gpus)]:
        for d in servers[len(prefill_gpus):]:
            port = take_port()
            p.peers.append(peer_spec(d, port, listener=False))
            d.peers.append(peer_spec(p, port, listener=True))
    return servers


def peer_spec(peer: Server, port: int, *, listener: bool) -> dict:
    return {
        "peer_node_id": peer.node.node_id,
        "tcp_addr": f"{LOCAL}:{port}",
        "is_listener": listener,
        "psn_hint": 0x1000,
    }


def select_gpus(args: argparse.Namespace) -> tuple[list[int], list[int], dict[int, str]]:
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None and any(item.startswith(("GPU-", "MIG-")) for item in mask.split(",")):
        result = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"], text=True,
        )
        devices = {int(index): uuid.strip() for index, uuid in
                   (line.split(",") for line in result.splitlines())}
        visible = {}
        for item in mask.split(","):
            matches = [idx for idx, uuid in devices.items() if uuid.startswith(item)]
            if len(matches) != 1:
                raise ValueError(f"Unsupported or ambiguous GPU in CUDA_VISIBLE_DEVICES: {item}")
            visible[matches[0]] = devices[matches[0]]
    elif mask is not None:
        visible = {}
        for item in mask.split(","):
            if not item.isdecimal():
                break
            visible[int(item)] = item
    else:
        visible = {}

    prefill = args.prefill_gpus
    decode = args.decode_gpus
    if prefill is None and decode is None:
        defaults = list(visible)[:2] if mask is not None else [0, 1]
        prefill, decode = defaults[:1], defaults[1:]
    if not prefill or not decode:
        raise ValueError("Provide both --prefill-gpus and --decode-gpus, or expose at least two GPUs")
    if mask is not None and (missing := set(prefill + decode) - visible.keys()):
        raise ValueError(f"Physical GPUs {sorted(missing)} are outside CUDA_VISIBLE_DEVICES={mask}")
    return prefill, decode, {gpu: visible.get(gpu, str(gpu)) for gpu in prefill + decode}


def serving_env(
    system: str, overlay: Path, inherited: dict[str, str], *, correctness: bool = False,
) -> dict[str, str]:
    env = dict(inherited)
    overlay = overlay.resolve()
    overlays = (overlay, DEFAULT_OVERLAY.resolve())
    paths = [Path(part).resolve() for part in env.get("PYTHONPATH", "").split(os.pathsep) if part]
    common = [VC_PYTHON, *(p for p in paths if p != VC_PYTHON and
                          not any(p.is_relative_to(path) for path in overlays))]
    python_path = [overlay, *common] if system.startswith("vericache_") else common
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, python_path)),
        PYTHONHASHSEED="0",
        VLLM_ENABLE_V1_MULTIPROCESSING="1",
        VLLM_BATCH_INVARIANT="1" if correctness else "0",
        VLLM_SERVER_DEV_MODE="1",
        VLLM_USAGE_STATS_DISABLED="1",
        DO_NOT_TRACK="1",
        HF_HUB_OFFLINE="1",
    )
    # Give each multiprocess API its own Prometheus directory.
    env.pop("PROMETHEUS_MULTIPROC_DIR", None)
    return env


def kv_transfer_config(args: argparse.Namespace, server: Server, frame_bytes: int,
                       directory_addr: str | None = None) -> dict:
    role = "kv_producer" if server.role == "prefill" else "kv_consumer"
    common = {
        "engine_id": server.node.engine_id, "kv_role": role, "kv_load_failure_policy": "fail",
    }
    if args.system.startswith("vericache_"):
        hbm, dram, nvme = _vericache_frames(args, frame_bytes)
        if not hbm or not dram or (args.nvme_gb_per_node > 0 and not nvme):
            raise ValueError("VeriCache capacity must include whole HBM, DRAM and configured NVMe frames")
        extra = {
            "node_id": server.node.node_id, "unified_hbm": True, "pd_role": server.role,
            "pd_push_mode": args.system.removeprefix("vericache_"),
            "hbm_frames": hbm, "dram_frames": dram, "nvme_frames": nvme,
            "nvme_dir": server.nvme_dir, "max_cached_blocks": hbm + dram + nvme,
            "rdma_device": server.gpu.rdma_device, "rdma_gid_index": args.rdma_gid_index,
            "rdma_windows_per_peer": args.rdma_windows_per_peer,
            "peers": server.peers, "local_lookup_socket": server.stats_socket,
            "async_io": True, "store_chunk_size": args.store_chunk_size,
            "save_decode_cache": False,
        }
        if directory_addr:
            extra["directory_addr"] = directory_addr
        return dict(common, kv_connector="VeriCacheConnector",
                    kv_connector_module_path="vericache.vllm_connector",
                    kv_connector_extra_config=extra)

    p2p = dict(common, kv_connector="MooncakeConnector", kv_connector_extra_config={
        "mooncake_protocol": "rdma", "device_name": server.gpu.rdma_device,
    })
    store = dict(common, kv_connector="MooncakeStoreConnector", kv_connector_extra_config={
        "load_async": True,
    })
    if args.system == "mooncake_p2p":
        return p2p
    if args.system == "mooncake_store":
        return store
    if args.system == "mooncake_multi":
        # MultiConnector asks children in order which one will supply the prefix.
        # vLLM 0.34's MultiConnector passes engine_id=... alongside **ktc, so child
        # configs must inherit the outer engine_id instead of repeating the key.
        sub_p2p = {k: v for k, v in p2p.items() if k != "engine_id"}
        sub_store = {k: v for k, v in store.items() if k != "engine_id"}
        sub_store["kv_role"] = "kv_both" if server.role == "prefill" else "kv_consumer"
        return dict(common, kv_connector="MultiConnector",
                    kv_connector_extra_config={"connectors": [sub_p2p, sub_store]})
    raise ValueError(f"Unknown system: {args.system}")


def server_command(args: argparse.Namespace, port: int, kv_bytes: int,
                   config: dict | None = None) -> list[str]:
    common_args = argparse.Namespace(**vars(args))
    common_args.mode = "performance" if args.mode == "benchmark" else "correctness"
    command = [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(args.model_path),
        "--served-model-name", args.served_model_name, "--host", LOCAL, "--port", str(port),
        *_vllm_flags(common_args, kv_bytes),
    ]
    if config is not None:
        command += ["--kv-transfer-config", json.dumps(config, separators=(",", ":"))]
    return command


def writable_path(path: Path) -> Path:
    resolved = path.resolve()
    if resolved.is_relative_to(Path("/data/nvme0")) or resolved.is_relative_to(
        Path("/data/nvme0").resolve()
    ):
        raise ValueError(f"PD runs may not write to /data/nvme0: {path}")
    return resolved


class Cluster:
    def __init__(self, args: argparse.Namespace, work_dir: Path, report: dict):
        self.args = args
        self.work_dir = work_dir
        self.report = report
        self.resources = ExitStack()
        self.ports = Ports()
        self.resources.callback(self.ports.close)
        self.processes: dict[str, subprocess.Popen] = {}
        self.master_metrics: list[str] = []
        self.numa_commands: dict[int, list[str]] = {}

    def __enter__(self) -> Cluster:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            self.stop(*self.processes)
        finally:
            self.resources.close()

    def stop(self, *names: str) -> None:
        groups = {name: self.processes[name] for name in names}

        def send(sig: int) -> None:
            for proc in groups.values():
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, sig)

        send(signal.SIGTERM)
        deadline = time.monotonic() + 8
        while groups:
            for name, proc in list(groups.items()):
                proc.poll()
                try:
                    os.killpg(proc.pid, 0)
                except ProcessLookupError:
                    del groups[name]
                    del self.processes[name]
            if not groups or time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        send(signal.SIGKILL)
        for name, proc in groups.items():
            proc.wait(timeout=5)
            del self.processes[name]

    def spawn(self, name: str, command: list[str], env: dict[str, str]) -> None:
        log_path = self.work_dir / f"{name}.log"
        with log_path.open("w", encoding="utf-8") as log:
            self.processes[name] = subprocess.Popen(
                command, env=env, cwd=self.work_dir, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    def check_processes(self) -> None:
        for name, proc in self.processes.items():
            if proc.poll() is not None:
                log = self.work_dir / f"{name}.log"
                raise RuntimeError(f"{name} exited with {proc.returncode}\n{_tail_file(log)}")

    def prepare(self) -> None:
        args = self.args
        prefill, decode, self.gpu_selectors = select_gpus(args)
        gpu_map = dict(H20_GPU_MAP)
        if args.gpu_map:
            gpu_map.update({int(key): GPU(**value) for key, value in json.loads(args.gpu_map).items()})
        self.servers = build_topology(prefill, decode, gpu_map, self.ports)
        self.prefill = self.servers[:len(prefill)]
        self.decode = self.servers[len(prefill):]
        self.hca_devices = sorted({server.gpu.rdma_device for server in self.servers})
        read_hca(self.hca_devices)
        for numa in sorted({server.gpu.numa_node for server in self.servers}):
            self.numa_commands[numa] = [] if args.no_numa_bind else _numa_cmd(numa)
        self.frame_bytes = _bytes_per_vllm_block(str(args.model_path), args.block_size)
        self.kv_bytes = int(args.gpu_kv_gb_per_node * GIB) // self.frame_bytes * self.frame_bytes
        if self.kv_bytes <= 0:
            raise ValueError("GPU KV capacity must fit at least one block")
        self.vc = args.system.startswith("vericache_")
        self.base_env = serving_env("cold", args.vericache_vllm_overlay, os.environ,
                                    correctness=args.mode != "benchmark")
        self.server_env = serving_env(args.system, args.vericache_vllm_overlay, os.environ,
                                      correctness=args.mode != "benchmark")
        if self.vc:
            overlay_package = args.vericache_vllm_overlay / "vllm" / "__init__.py"
            if not overlay_package.is_file():
                raise FileNotFoundError(f"Missing patched vLLM package: {overlay_package}")
        package = VC_PYTHON.parent
        explicit = os.environ.get("VERICACHE_PYTHON_LIB")
        candidates = [Path(explicit)] if explicit else [
            VC_PYTHON / "vericache" / "libvericache_python.so",
            package / "target" / "release" / "libvericache_python.so",
            package / "target" / "debug" / "libvericache_python.so",
        ]
        library = next((candidate.resolve() for candidate in candidates if candidate.is_file()), None)
        if self.vc and library is None:
            raise FileNotFoundError(f"VeriCache native library missing: {candidates}")
        if library is not None:
            self.base_env["VERICACHE_PYTHON_LIB"] = str(library)
            self.server_env["VERICACHE_PYTHON_LIB"] = str(library)
        if self.vc:
            self.report["vericache_library"] = {"path": str(library), "sha256": _sha256(library)}

    async def wait_ready(self, *, urls: tuple[str, ...] = (), port: int | None = None) -> None:
        timeout = self.args.startup_timeout_s
        deadline = time.monotonic() + timeout
        pending = set(urls)

        async def healthy(url: str) -> bool:
            try:
                async with session.get(url + "/health") as response:
                    return response.status == 200
            except (aiohttp.ClientError, asyncio.TimeoutError):
                return False

        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=2)) as session:
            while time.monotonic() < deadline:
                self.check_processes()
                if port is not None:
                    try:
                        _, writer = await asyncio.wait_for(
                            asyncio.open_connection(LOCAL, port), timeout=1,
                        )
                    except (OSError, asyncio.TimeoutError):
                        await asyncio.sleep(0.1)
                        continue
                    writer.close()
                    await writer.wait_closed()
                    return
                paths = list(pending)
                ready = await asyncio.gather(*(healthy(url) for url in paths))
                pending.difference_update(url for url, is_ready in zip(paths, ready) if is_ready)
                if not pending:
                    return
                await asyncio.sleep(0.5)
        raise TimeoutError(f"Startup timed out waiting for {pending or port}")

    def gpu_env(self, base: dict[str, str], server: Server, store_config: Path) -> dict[str, str]:
        env = dict(base, CUDA_VISIBLE_DEVICES=self.gpu_selectors[server.gpu_id],
                   CUDA_DEVICE_ORDER=os.environ.get("CUDA_DEVICE_ORDER", "PCI_BUS_ID"),
                   MC_GID_INDEX=str(self.args.rdma_gid_index),
                   MOONCAKE_CONFIG_PATH=str(store_config))
        if server.bootstrap_port is not None:
            env["VLLM_MOONCAKE_BOOTSTRAP_PORT"] = str(server.bootstrap_port)
        if server.gpu.rdma_ip:
            env["VLLM_HOST_IP"] = server.gpu.rdma_ip
            env["MOONCAKE_REQUESTER_LOCAL_HOSTNAME"] = server.gpu.rdma_ip
        return env

    async def start_cold(self) -> str:
        server = self.prefill[0]
        port = self.ports()
        self.ports.release(port)
        self.spawn("cold", [
            *self.numa_commands[server.gpu.numa_node], *server_command(self.args, port, self.kv_bytes),
        ], self.gpu_env(self.base_env, server, self.work_dir / "cold-store.json"))
        url = f"http://{LOCAL}:{port}"
        await self.wait_ready(urls=(url,))
        return url

    async def start(self) -> None:
        args = self.args
        directory_addr = None
        if self.vc and args.cluster_directory:
            port = self.ports()
            self.ports.release(port)
            directory_addr = f"{LOCAL}:{port}"
            self.spawn("directory", [
                sys.executable, "-m", "vericache.directory", "--host", LOCAL, "--port", str(port),
                "--max-keys-per-node", str(sum(_vericache_frames(args, self.frame_bytes))),
            ], self.base_env)
            await self.wait_ready(port=port)

        # Set the same Mooncake environment on every server. Only Store connectors use it.
        master_port, metrics_port = self.ports(), self.ports()
        master_addr = args.mooncake_master_addr or f"{LOCAL}:{master_port}"
        if args.system in STORE_SYSTEMS and not args.mooncake_master_addr:
            self.ports.release(master_port)
            self.ports.release(metrics_port)
            self.spawn("mooncake_master", [
                args.mooncake_master, "--rpc_port", str(master_port), "--metrics_port", str(metrics_port),
                "--enable_http_metadata_server=false",
            ], self.base_env)
            await self.wait_ready(port=master_port)
            self.master_metrics.append(f"http://{LOCAL}:{metrics_port}")

        if self.vc:
            socket_dir = Path(self.resources.enter_context(tempfile.TemporaryDirectory(prefix="vc-pd-")))
            if args.nvme_gb_per_node > 0:
                nvme_root = writable_path(args.nvme_root)
                nvme_root.mkdir(parents=True, exist_ok=True)
                nvme_parent = Path(self.resources.enter_context(tempfile.TemporaryDirectory(
                    prefix="vericache-pd-", dir=nvme_root,
                )))
            for server in self.servers:
                node_id = server.node.node_id
                server.stats_socket = str(socket_dir / f"node-{node_id}.sock")
                if args.nvme_gb_per_node > 0:
                    directory = nvme_parent / f"node-{node_id}"
                    directory.mkdir()
                    server.nvme_dir = str(directory)

        configs = {
            server.node.node_id: kv_transfer_config(args, server, self.frame_bytes, directory_addr)
            for server in self.servers
        }
        self.report.update(topology=[asdict(server) for server in self.servers], kv_transfer=configs)
        # Do not connect to these ports to test readiness. Each connection is a
        # protocol handshake. Native peer startup and /health provide the barrier.
        if self.vc:
            for server in self.decode:
                for peer in server.peers:
                    self.ports.release(int(peer["tcp_addr"].rsplit(":", 1)[1]))

        for server in self.decode + self.prefill:
            nid = server.node.node_id
            store_config = self.work_dir / f"store-{nid}.json"
            store_config.write_text(json.dumps({
                "mode": "embedded", "metadata_server": "P2PHANDSHAKE", "protocol": "rdma",
                "master_server_address": master_addr, "device_name": server.gpu.rdma_device,
                "global_segment_size": int(args.dram_gb_per_node * GIB),
                "local_buffer_size": int(args.mooncake_local_buffer_gb * GIB),
                "enable_offload": False,
            }, indent=2) + "\n")
            env = self.gpu_env(self.server_env, server, store_config)
            command = server_command(args, server.http_port, self.kv_bytes, configs[nid])
            self.ports.release(server.http_port)
            if server.bootstrap_port is not None:
                self.ports.release(server.bootstrap_port)
            self.spawn(f"{server.role}-{nid}", [*self.numa_commands[server.gpu.numa_node], *command], env)
        self.urls = [server.node.url for server in self.servers]
        self.report["common_vllm_command"] = server_command(args, 0, self.kv_bytes)
        await self.wait_ready(urls=tuple(self.urls))

        port = self.ports()
        self.ports.release(port)
        self.router_url = f"http://{LOCAL}:{port}"
        self.spawn("router", [
            sys.executable, str(E2E_DIR / "pd_router.py"), "--port", str(port),
            "--prefill-nodes", json.dumps([asdict(server.node) for server in self.prefill]),
            "--decode-nodes", json.dumps([asdict(server.node) for server in self.decode]),
            "--routing-policy", args.routing_policy, "--block-size", str(args.block_size),
            "--prefill-overload-tokens", str(args.prefill_overload_tokens),
            "--prefix-cache-blocks", str(args.prefix_cache_blocks),
            "--timeout-s", str(args.timeout_s),
            "--history-size", str(max(10000, args.warmup_requests + args.measure_requests)),
        ], self.base_env)
        await self.wait_ready(urls=(self.router_url,))

    async def stats(self, session: aiohttp.ClientSession, *, history: bool = True) -> dict:
        async with session.get(self.router_url + "/router_stats", params={"history": int(history)},
                               timeout=aiohttp.ClientTimeout(total=5)) as response:
            response.raise_for_status()
            return await response.json()

    async def drain(self, session: aiohttp.ClientSession) -> None:
        await replayer.wait_idle(session, self.urls)
        deadline = time.monotonic() + 30
        while (await self.stats(session, history=False))["active"]:
            if time.monotonic() >= deadline:
                raise TimeoutError("Router still has active requests after vLLM drained")
            await asyncio.sleep(0.05)

    async def snapshot(self, session: aiohttp.ClientSession, on_drained=None) -> dict:
        self.check_processes()
        metrics_args = argparse.Namespace(
            vllm_drain=True, stats_socket=[s.stats_socket for s in self.servers] if self.vc else None,
            nvme_dir=[s.nvme_dir for s in self.servers] if self.servers[0].nvme_dir else None,
            hca_device=self.hca_devices, aux_metrics_url=self.master_metrics,
        )
        await self.drain(session)
        return await replayer.drained_snapshot(session, self.urls, metrics_args, on_drained)


async def benchmark(cluster: Cluster, session: aiohttp.ClientSession, rows: list[dict]) -> None:
    args = cluster.args
    warm, measured = rows[:args.warmup_requests], rows[args.warmup_requests:]
    warm_offsets = replayer.arrival_offsets(warm, args.qps, args.time_scale) if warm else []
    offsets = replayer.arrival_offsets(measured, args.qps, args.time_scale)
    args.deployment_id = json.dumps({
        "topology": [len(cluster.prefill), len(cluster.decode)], "policy": args.routing_policy,
        "prefill_overload_tokens": args.prefill_overload_tokens,
        "prefix_cache_blocks": args.prefix_cache_blocks, "block_size": args.block_size,
        "warmup_requests": len(warm),
    }, sort_keys=True)
    args.record_logprobs = False
    urls = [cluster.router_url] * 2
    # dest_node remains part of the frozen Step 1 format. Both replay slots
    # enter the same proxy, so it has no effect on PD node selection.
    warm_results = await replayer.run_cohort(
        session, urls, args, warm, warm_offsets, "warmup", time.perf_counter(),
    ) if warm else []
    before = await cluster.snapshot(session)
    router_before = await cluster.stats(session)
    started = time.perf_counter()
    results = await replayer.run_cohort(session, urls, args, measured, offsets, "measure", started)
    request_wall_s = time.perf_counter() - started
    for result in results:
        result["trace_dest_node"] = result.pop("node_id")
    completed = [result for result in results if not result["error"]]
    report = cluster.report
    report.update(
        plan_id=replayer.replay_plan_id(rows, warm_offsets + offsets, args),
        frozen_window_sha256=_sha256(args.frozen_window),
        warmup_requests=len(warm), warmup_errors=[r for r in warm_results if r["error"]],
        requests=results, completed=len(completed), errors=len(results) - len(completed),
        output_tokens=sum(r["output_tokens"] for r in completed), before=before,
        request_wall_s=request_wall_s,
    )
    drained_s = None

    def mark_drained(when: float) -> None:
        nonlocal drained_s
        drained_s = when - started

    after = await cluster.snapshot(session, on_drained=mark_drained)
    router_after = await cluster.stats(session)
    warm_ids = {r["transfer_id"] for r in router_before["requests"]}
    report.update(
        after=after, delta=replayer.snapshot_delta(before, after), wall_s=drained_s,
        req_per_s=len(completed) / drained_s, output_tokens_per_s=report["output_tokens"] / drained_s,
        joint_slo_met=sum(r["joint_slo_met"] for r in completed),
        router_stats={**router_after, "requests": [
            r for r in router_after["requests"] if r["transfer_id"] not in warm_ids
        ]},
    )
    report.update({key: replayer.percentiles(r[key] for r in completed)
                   for key in ("ttft_sched_ms", "ttft_send_ms", "tpot_ms", "e2e_ms")})
    if report["errors"] or report["warmup_errors"]:
        raise RuntimeError("Replay recorded request failures")


def probe_request(index: int, length: int, output_tokens: int, vocab: list[int]) -> dict:
    return {
        "req_idx": index, "prompt_token_ids": hash_id_to_tokens(index + 1, length, vocab),
        "input_tokens": length, "max_tokens": output_tokens,
    }


async def complete_probe(cluster: Cluster, session: aiohttp.ClientSession, url: str, row: dict) -> dict:
    return await replayer.send_streaming_completion(
        session, url, cluster.args.served_model_name, row, 0, record_logprobs=True,
        timeout_s=cluster.args.timeout_s,
    )


async def cold_oracles(cluster: Cluster, session: aiohttp.ClientSession, rows: list[dict]) -> dict[int, dict]:
    cold = await cluster.start_cold()
    try:
        results = {}
        for row in rows:
            result = await complete_probe(cluster, session, cold, row)
            if result["error"]:
                raise RuntimeError(f"Cold oracle request {row['req_idx']} failed: {result['error']}")
            results[row["req_idx"]] = result
        return results
    finally:
        cluster.stop("cold")


def decode_hit_check(
    deltas: list[dict],
    expected_prompt_tokens: int,
    expected_external: int,
    *,
    allow_zero_copy_hbm_hit: bool = False,
) -> dict:
    sources = {"external_kv_transfer": 0, "local_cache_hit": 0, "local_compute": 0}
    seen = set()
    preemptions = 0
    prompt_tokens = 0
    for delta in deltas:
        for name, value in delta.items():
            if name.startswith("vllm:prompt_tokens_by_source_total{"):
                for source in sources:
                    if f'source="{source}"' in name:
                        sources[source] += value
                        seen.add(source)
        totals = sum_metrics(delta)
        preemptions += totals.get("vllm:num_preemptions_total", 0)
        prompt_tokens += totals.get("vllm:prompt_tokens_total", 0)
    expected_tail = expected_prompt_tokens - expected_external
    # With block-aligned prefix sharing, vLLM still runs the prompt tail to
    # produce logits for the first generated token. In unified-HBM GDR mode,
    # Prefill writes directly into Decode's VeriCache HBM slab so fresh prompts
    # hit zero-copy as local_cache_hit with zero H2D transfer and zero recompute.
    delivered = (
        sources["external_kv_transfer"] + sources["local_cache_hit"]
        if allow_zero_copy_hbm_hit
        else sources["external_kv_transfer"]
    )
    passed = (
        seen == sources.keys()
        and prompt_tokens == expected_prompt_tokens
        and preemptions == 0
        and expected_external <= delivered <= expected_prompt_tokens
        and sources["local_compute"] == expected_prompt_tokens - delivered
        and (allow_zero_copy_hbm_hit or sources["local_cache_hit"] == 0)
    )
    return dict(
        passed=passed,
        expected_external_tokens=expected_external,
        expected_tail_tokens=expected_tail,
        decode_prompt_tokens=prompt_tokens,
        preemptions=preemptions,
        **sources,
        delivered_prefix_tokens=delivered,
        decode_hit_rate=min(1.0, delivered / expected_external),
        recomputed_prefix_tokens=max(0, sources["local_compute"] - expected_tail),
    )


async def smoke(cluster: Cluster, session: aiohttp.ClientSession, vocab: list[int]) -> None:
    args = cluster.args
    length = min(8 * args.block_size + 1, args.max_model_len - args.probe_output_tokens)
    rows = [probe_request(i, length, args.probe_output_tokens, vocab)
            for i in range(max(args.smoke_requests, len(cluster.servers)))]
    cold = await cold_oracles(cluster, session, rows)
    await cluster.start()
    before = await cluster.snapshot(session)
    actual = await asyncio.gather(
        *(complete_probe(cluster, session, cluster.router_url, row) for row in rows),
    )
    exactness = [replayer.exactness(cold[r["req_idx"]], r) for r in actual]
    cluster.report.update(cold_oracle=cold, requests=actual, exactness=exactness, before=before)
    after = await cluster.snapshot(session)
    delta = replayer.snapshot_delta(before, after)
    eligible = ((length - 1) // args.block_size) * args.block_size
    allow_hbm_hit = args.system in ("vericache_gdr", "vericache_auto")
    hit_check = decode_hit_check(
        [delta["nodes"][s.node.node_id]["vllm"] for s in cluster.decode],
        len(rows) * length,
        len(rows) * eligible,
        allow_zero_copy_hbm_hit=allow_hbm_hit,
    )
    cluster.report.update(after=after, delta=delta, decode_hit_check=hit_check,
                          router_stats=await cluster.stats(session))
    if not all(result["exact"] for result in exactness) or not hit_check["passed"]:
        raise RuntimeError("Smoke failed the bit-exactness or Decode hit/recompute gate")


def revoke_writes(decode: Server, prefill_id: int, unilateral: bool) -> tuple[int, int]:
    # Imported here so the launcher, router and CPU-only topology tests do not
    # need vLLM or the VeriCache Python package on their import path.
    from vericache.vllm_connector import _LocalLookupClient

    client = _LocalLookupClient(decode.stats_socket)
    try:
        return client.revoke_writes(prefill_id, unilateral_only=unilateral)
    finally:
        client.close()


async def tagged_probe(cluster: Cluster, row: dict, request_id: str) -> dict:
    async with aiohttp.ClientSession(headers={"X-Request-Id": request_id}) as session:
        return await complete_probe(cluster, session, cluster.router_url, row)


async def run_abort_wave(cluster: Cluster, session: aiohttp.ClientSession, victim: dict,
                         controls: list[dict], event: dict) -> list[dict]:
    args = cluster.args
    request_id = f"abort-{victim['req_idx']}"
    victim_task = asyncio.create_task(tagged_probe(cluster, victim, request_id))
    control_tasks = []
    event.update(client_request_id=request_id, revoke_probes=0, cooperative=0, unilateral=0,
                 concurrent_requests=0, client_cancelled=False)
    try:
        # Give the victim a route first. The controls then overlap its Prefill
        # and exercise the remaining serving capacity during the injection.
        deadline = time.monotonic() + args.timeout_s
        while not victim_task.done() and time.monotonic() < deadline:
            active = (await cluster.stats(session, history=False))["active"]
            route = next((r for r in active if r["client_request_id"] == request_id), None)
            if route:
                break
            await asyncio.sleep(0.005)
        else:
            route = None

        control_tasks = [
            asyncio.create_task(tagged_probe(cluster, row, f"control-{row['req_idx']}"))
            for row in controls
        ]
        if route is not None:
            p_id, d_id = route["prefill_node_id"], route["decode_node_id"]
            event.update(prefill_node_id=p_id, decode_node_id=d_id)
            while not victim_task.done() and time.monotonic() < deadline:
                active = (await cluster.stats(session, history=False))["active"]
                if not any(r["client_request_id"] == request_id and r["phase"] == "prefill"
                           for r in active):
                    break
                concurrent = sum((r["client_request_id"] or "").startswith("control-") for r in active)
                if concurrent:
                    event["revoke_probes"] += 1
                    coop, unilateral = await asyncio.to_thread(
                        revoke_writes, cluster.servers[d_id], p_id, args.unilateral_revoke,
                    )
                    if coop or unilateral:
                        event.update(cooperative=coop, unilateral=unilateral,
                                     concurrent_requests=concurrent)
                        break
                await asyncio.sleep(args.fault_poll_ms / 1000)
        was_pending = not victim_task.done()
        if was_pending:
            victim_task.cancel()
        try:
            event["completed_victim"] = await victim_task
        except asyncio.CancelledError:
            # A launcher cancellation must still unwind the whole cluster.
            if asyncio.current_task().cancelling():
                raise
            event["client_cancelled"] = was_pending
        return await asyncio.gather(*control_tasks)
    finally:
        for task in [victim_task, *control_tasks]:
            if not task.done():
                task.cancel()
        await asyncio.gather(victim_task, *control_tasks, return_exceptions=True)


def route_for(stats: dict, request_id: str) -> dict | None:
    return next((r for r in reversed(stats["requests"]) if r["client_request_id"] == request_id), None)


def pair(route: dict) -> tuple[int, int]:
    return route["prefill_node_id"], route["decode_node_id"]


async def verify_recovery(cluster: Cluster, session: aiohttp.ClientSession, cold: dict,
                          event: dict, victim: dict, recovery: list[dict]) -> None:
    event["recovery"] = []
    same_peer = False
    decode_url = cluster.servers[event["decode_node_id"]].node.url
    for row in [*recovery, victim]:
        request_id = f"recovery-{row['req_idx']}"
        metrics_before = await replayer.scrape_vllm_metrics(session, decode_url)
        result = await tagged_probe(cluster, row, request_id)
        await cluster.drain(session)
        route = route_for(await cluster.stats(session), request_id)
        exact = replayer.exactness(cold[row["req_idx"]], result)
        record = dict(route=route, exactness=exact, result=result)
        event["recovery"].append(record)
        if not exact["exact"] or not route or route["status"] != "ok":
            raise RuntimeError("Post-abort request differed from the cold oracle")
        if row is not victim and pair(route) == pair(event):
            metrics_after = await replayer.scrape_vllm_metrics(session, decode_url)
            block_size = cluster.args.block_size
            eligible = (row["input_tokens"] - 1) // block_size * block_size
            evidence = decode_hit_check(
                [numeric_delta(metrics_before, metrics_after)],
                row["input_tokens"],
                eligible,
                allow_zero_copy_hbm_hit=cluster.args.system in ("vericache_gdr", "vericache_auto"),
            )
            record["decode_hit_check"] = evidence
            same_peer |= evidence["passed"]
    if not same_peer:
        raise RuntimeError("Recovery did not exercise the revoked peer with a fresh prompt")
    event["recovered_on_same_peer"] = True


async def abort_fault_injection(cluster: Cluster, session: aiohttp.ClientSession, vocab: list[int]) -> None:
    args = cluster.args
    max_input = args.max_model_len - args.probe_output_tokens
    length = min(args.fault_prompt_tokens, max_input)
    waves = []
    next_id = 0
    # Recovery needs enough fresh requests to revisit the victim's pair even
    # with round_robin, whose period is lcm(number of Prefill, number of Decode).
    period = math.lcm(len(cluster.prefill), len(cluster.decode))
    recovery_count = period if args.routing_policy == "round_robin" else 1
    for _ in range(args.fault_attempts):
        rows = [probe_request(i, length, args.probe_output_tokens, vocab)
                for i in range(next_id, next_id + args.fault_concurrency + recovery_count)]
        next_id += len(rows)
        waves.append((rows[0], rows[1:args.fault_concurrency], rows[args.fault_concurrency:]))
    cold = await cold_oracles(cluster, session, [row for group in waves for row in
                                                 [group[0], *group[1], *group[2]]])
    await cluster.start()
    before = await cluster.snapshot(session)
    events: list[dict] = []
    cluster.report.update(fault_events=events, before=before)
    confirmed = 0
    for victim, controls, recovery in waves:
        event: dict = {}
        events.append(event)
        results = await run_abort_wave(cluster, session, victim, controls, event)
        await cluster.drain(session)
        cluster.check_processes()
        router_stats = await cluster.stats(session)
        event["router_victim"] = route_for(router_stats, event["client_request_id"])
        checks = [replayer.exactness(cold[r["req_idx"]], r) for r in results]
        if (finished := event.get("completed_victim")) is not None:
            checks.append(replayer.exactness(cold[victim["req_idx"]], finished))
        event.update(control_results=results, exactness=checks)
        if not all(r["exact"] for r in checks):
            raise RuntimeError("A completed request during the fault wave differed from the cold oracle")
        if (event["cooperative"] or event["unilateral"]) and event["client_cancelled"]:
            routed = event["router_victim"]
            if routed and routed["status"] == "aborted" and routed["phase"] == "prefill":
                confirmed += 1
                cluster.report["confirmed_revocations"] = confirmed
                await verify_recovery(cluster, session, cold, event, victim, recovery)
                if confirmed == args.fault_revocations:
                    break
    if confirmed < args.fault_revocations:
        raise RuntimeError(f"Confirmed {confirmed}/{args.fault_revocations} requested in-flight revocations")
    after = await cluster.snapshot(session)
    router = await cluster.stats(session)
    load_drained = not router["active"] and all(
        not node["active_requests"] and not node[token_metric]
        for role, token_metric in (("prefill", "inflight_prefill_tokens"),
                                   ("decode", "estimated_active_kv_tokens"))
        for node in router[role]
    )
    cluster.report.update(
        after=after, delta=replayer.snapshot_delta(before, after), router_stats=router,
        recovered_on_same_peer=True,
        observed_kv_corruption=0, router_load_drained=load_drained,
    )
    if not load_drained:
        raise RuntimeError("Router load reservations leaked after the fault waves")


def gpu_list(values: list[str] | None) -> list[int] | None:
    if values is None:
        return None
    gpu_ids = [int(item) for value in values for item in value.split(",")]
    if any(gpu < 0 for gpu in gpu_ids):
        raise ValueError("Physical GPU IDs must be nonnegative")
    return gpu_ids


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--system", choices=SYSTEMS, required=True)
    ap.add_argument("--mode", choices=("smoke", "benchmark", "abort_fault_injection"), default="smoke")
    ap.add_argument("--model-path", type=Path, required=True, help="Local vLLM model directory")
    ap.add_argument("--served-model-name", default="pd-model")
    ap.add_argument("--prefill-gpus", nargs="+", help="Physical IDs, space or comma separated")
    ap.add_argument("--decode-gpus", nargs="+", help="Physical IDs, space or comma separated")
    ap.add_argument("--gpu-map", help='JSON overrides, e.g. {"0":{"numa_node":0,"rdma_device":"mlx5_1","rdma_ip":"10.0.0.1"}}')
    ap.add_argument("--no-numa-bind", action="store_true")
    ap.add_argument("--rdma-gid-index", type=int, default=3)
    ap.add_argument("--rdma-windows-per-peer", type=int, default=32)
    ap.add_argument("--vericache-vllm-overlay", type=Path, default=DEFAULT_OVERLAY)
    ap.add_argument("--nvme-root", type=Path, default=Path("/data/nvme3"))
    ap.add_argument("--gpu-kv-gb-per-node", type=float, default=16)
    ap.add_argument("--dram-gb-per-node", type=float, default=16)
    ap.add_argument("--nvme-gb-per-node", type=float, default=32)
    ap.add_argument("--store-chunk-size", type=int, default=64)
    ap.add_argument("--cluster-directory", action=argparse.BooleanOptionalAction, default=False,
                    help="Enable VeriCache directory lookup in addition to direct PD delivery")
    ap.add_argument("--mooncake-master", default="mooncake_master", help="Mooncake master executable")
    ap.add_argument("--mooncake-master-addr", help="Use an existing Store master instead of launching one")
    ap.add_argument("--mooncake-local-buffer-gb", type=float, default=4)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--routing-policy", choices=("mooncake", "round_robin"), default="mooncake")
    ap.add_argument("--prefill-overload-tokens", type=int, default=8192)
    ap.add_argument("--prefix-cache-blocks", type=int, default=8192)
    ap.add_argument("--startup-timeout-s", type=float, default=300)
    ap.add_argument("--timeout-s", type=float, default=300)
    ap.add_argument("--frozen-window", type=Path, help="Step 1 frozen FAST'25 JSONL")
    ap.add_argument("--warmup-requests", type=int, default=replayer.WARMUP_REQUESTS)
    ap.add_argument("--measure-requests", type=int, default=replayer.MEASUREMENT_REQUESTS)
    ap.add_argument("--clamp-output-max", type=int)
    ap.add_argument("--max-concurrency", type=int, default=32)
    ap.add_argument("--progress-interval-reqs", type=int, default=200)
    load = ap.add_mutually_exclusive_group()
    load.add_argument("--qps", type=float)
    load.add_argument("--time-scale", type=float, help="Replay rate relative to frozen timestamps")
    load.add_argument("--closed-loop", action="store_true")
    ap.add_argument("--smoke-requests", type=int, default=4)
    ap.add_argument("--probe-output-tokens", type=int, default=8)
    ap.add_argument("--fault-attempts", type=int, default=4)
    ap.add_argument("--fault-revocations", type=int, default=1,
                    help="Number of confirmed abort and revocation events required to pass")
    ap.add_argument("--fault-concurrency", type=int, default=4)
    ap.add_argument("--fault-prompt-tokens", type=int, default=8193)
    ap.add_argument("--fault-poll-ms", type=float, default=5)
    ap.add_argument("--unilateral-revoke", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--work-dir", type=Path, default=RESULTS_ROOT / "pd",
                    help="Parent for a unique run directory containing JSON and process logs")
    ap.add_argument("--output-json", type=Path, help="Also write report to this path")
    return ap


def validate_args(ap: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    try:
        args.prefill_gpus, args.decode_gpus = gpu_list(args.prefill_gpus), gpu_list(args.decode_gpus)
        args.work_dir = writable_path(args.work_dir)
        if args.system.startswith("vericache_") and args.nvme_gb_per_node > 0:
            args.nvme_root = writable_path(args.nvme_root)
        if args.output_json:
            args.output_json = writable_path(args.output_json)
    except ValueError as exc:
        ap.error(str(exc))
    args.model_path = args.model_path.resolve()
    args.vericache_vllm_overlay = args.vericache_vllm_overlay.resolve()
    args.vericache_hbm_gb_per_node = args.gpu_kv_gb_per_node
    positive = (
        args.gpu_kv_gb_per_node, args.dram_gb_per_node, args.mooncake_local_buffer_gb,
        args.store_chunk_size, args.rdma_windows_per_peer, args.startup_timeout_s, args.timeout_s,
        args.measure_requests, args.clamp_output_max, args.max_concurrency, args.progress_interval_reqs,
        args.qps, args.time_scale, args.max_model_len, args.block_size, args.max_num_seqs,
        args.prefill_overload_tokens, args.smoke_requests, args.probe_output_tokens,
        args.fault_attempts, args.fault_revocations, args.fault_prompt_tokens, args.fault_poll_ms,
    )
    if any(value is not None and (not math.isfinite(value) or value <= 0) for value in positive):
        ap.error("Capacity, timeout, token limits and rates must be finite and positive")
    if not math.isfinite(args.nvme_gb_per_node) or min(
        args.nvme_gb_per_node, args.prefix_cache_blocks, args.rdma_gid_index, args.warmup_requests,
    ) < 0:
        ap.error("NVMe capacity, prefix index size, GID and warmup count must be nonnegative")
    if args.mode == "benchmark":
        if args.frozen_window is None:
            ap.error("--mode benchmark requires --frozen-window")
        args.frozen_window = args.frozen_window.resolve()
        if args.qps is None and args.time_scale is None and not args.closed_loop:
            args.time_scale = 1.0
    elif args.max_model_len - args.probe_output_tokens <= args.block_size:
        ap.error("The correctness probe needs room for a full prompt block, tail and output")
    if args.mode == "abort_fault_injection":
        if not args.system.startswith("vericache_"):
            ap.error("abort_fault_injection requires a VeriCache Decode write-revocation RPC")
        if args.fault_concurrency < 2 or args.fault_prompt_tokens <= args.block_size:
            ap.error("Fault injection needs concurrent traffic and a transferable prompt block")
        if args.fault_revocations > args.fault_attempts:
            ap.error("--fault-revocations cannot exceed --fault-attempts")


async def run(args: argparse.Namespace, work_dir: Path, report: dict) -> None:
    rows = replayer._prepare_requests(args) if args.mode == "benchmark" else None
    with Cluster(args, work_dir, report) as cluster:
        cluster.prepare()
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as session:
            if args.mode == "benchmark":
                await cluster.start()
                await benchmark(cluster, session, rows)
            else:
                vocab = await asyncio.to_thread(build_safe_vocab, args.model_path)
                if args.mode == "smoke":
                    await smoke(cluster, session, vocab)
                else:
                    # Local-only import for the existing worker's control RPC.
                    sys.path.insert(0, str(VC_PYTHON))
                    try:
                        await abort_fault_injection(cluster, session, vocab)
                    finally:
                        sys.path.remove(str(VC_PYTHON))


def main() -> None:
    ap = parser()
    args = ap.parse_args()
    validate_args(ap, args)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix=f"{args.mode}-{args.system}-", dir=args.work_dir))
    output = work_dir / "report.json"
    print(f"[pd] Logs and report in {work_dir}", flush=True)
    report = dict(
        system=args.system, mode=args.mode, routing_policy=args.routing_policy,
        versions=_versions(), started_unix_ns=time.time_ns(), success=False,
        arguments={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    )

    async def run_until_signal() -> None:
        loop = asyncio.get_running_loop()
        task = asyncio.current_task()
        loop.add_signal_handler(signal.SIGTERM, task.cancel, "SIGTERM")
        try:
            await run(args, work_dir, report)
        except asyncio.CancelledError as exc:
            if exc.args == ("SIGTERM",):
                raise SystemExit(128 + signal.SIGTERM) from exc
            raise
        finally:
            loop.remove_signal_handler(signal.SIGTERM)

    try:
        asyncio.run(run_until_signal())
        report["success"] = True
    except (Exception, KeyboardInterrupt, SystemExit) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["finished_unix_ns"] = time.time_ns()
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_bytes(output.read_bytes())


if __name__ == "__main__":
    main()
