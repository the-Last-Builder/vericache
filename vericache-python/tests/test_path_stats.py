from __future__ import annotations

import ctypes
import json
import socket
import sys
from types import SimpleNamespace

import pytest
import torch

from vericache import HitLocation, VeriCacheClient, VeriCacheError, WriteStats, key_from_u64
from vericache import vllm_connector
from vericache._ffi import VeriCacheStatsC
from vericache.vllm_connector import (
    KVConnectorRole,
    _LOOKUP_HDR,
    _STATS_DRAIN,
    _VeriCacheHmaWorker,
    _LocalLookupServer,
    VeriCacheConnector,
    object_key_from_vllm_block_hash,
)


def test_native_cpu_stats_and_udsocket_drain(tmp_path):
    try:
        client = VeriCacheClient(node_id=0, frame_size=4096, dram_frames=2)
    except FileNotFoundError as error:
        pytest.skip(str(error))
    with client:
        for idx in range(3):
            client.put_host(key_from_u64(idx), bytes([idx]) * 4096)
        # Construct only telemetry's worker geometry. The native cache and UDS server are real.
        config = SimpleNamespace(kv_cache_groups=[
            SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=16)),
        ])
        worker = _VeriCacheHmaWorker(None, config, {})
        worker.client = client
        worker._frame_size = 4096
        server = _LocalLookupServer(str(tmp_path / "vc.sock"), client.contains_batch_local,
                                    stats_fn=worker._stats_snapshot)
        server.start()
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(2)
                sock.connect(server.sock_path)
                sock.sendall(_LOOKUP_HDR.pack(_STATS_DRAIN))
                with sock.makefile("rb") as response:
                    size, = _LOOKUP_HDR.unpack(response.read(_LOOKUP_HDR.size))
                    stats = json.loads(response.read(size))
            assert stats["puts"] == stats["put_attempts"] == 3
            assert stats["dram_evictions"] == stats["dram_reclaims"] == 1
            assert stats["dram_frames"] == 2
            assert stats["hbm_frames"] == stats["host_pinned"] == 0
            assert not stats["direct_slab_dma"]
            assert stats["num_kv_groups"] == 1 and stats["block_size"] == 16
        finally:
            server.close()


def test_path_stats_legacy_layout():
    assert ctypes.sizeof(VeriCacheStatsC) == 160
    assert VeriCacheStatsC.remote_nvme_warm_hits.offset == 64
    assert VeriCacheStatsC.host_pinned.offset == 136
    assert VeriCacheStatsC.gdr_enabled.offset == 152


def test_native_cpu_peer_write_calls():
    with VeriCacheClient(node_id=0, frame_size=4096, dram_frames=2) as client:
        assert client.write_stats() == WriteStats(0, 0, 0, 0)
        assert client.push_batch_to_peer([], 23) == 0
        with pytest.raises(VeriCacheError, match="unknown peer node 23"):
            client.push_batch_to_peer([key_from_u64(7)], 23)
        for unilateral_only in (False, True):
            with pytest.raises(VeriCacheError, match="unknown peer node 23"):
                client.revoke_peer_writes(23, unilateral_only=unilateral_only)
        assert client.write_stats() == WriteStats(0, 0, 0, 0)


@pytest.mark.parametrize(("kv_role", "extra", "expected"), [
    ("kv_both", {}, (None, None)),
    ("kv_both", {"pd_decode_peer_node_id": 7}, (None, None)),
    ("kv_producer", {"pd_decode_peer_node_id": 7}, ("prefill", 7)),
    ("kv_producer", {}, ("prefill", None)),
    ("kv_consumer", {"pd_decode_peer_node_id": 7}, ("decode", None)),
    ("kv_consumer", {"pd_role": "prefill", "pd_decode_peer_node_id": 7}, ("prefill", 7)),
])
def test_pd_role_config(monkeypatch, kv_role, extra, expected):
    monkeypatch.setattr(vllm_connector, "_HAS_VLLM", False)
    config = SimpleNamespace(kv_transfer_config=SimpleNamespace(
        kv_role=kv_role, kv_connector_extra_config=extra,
    ))
    connector = VeriCacheConnector(config, KVConnectorRole.WORKER, client=SimpleNamespace())
    assert (connector._pd_role, connector._pd_decode_peer_node_id) == expected


@pytest.mark.parametrize("extra", [
    {"pd_role": "producer"},
    {"pd_decode_peer_node_id": True},
    {"pd_decode_peer_node_id": -1},
    {"pd_decode_peer_node_id": 1 << 64},
])
def test_invalid_pd_config(monkeypatch, extra):
    monkeypatch.setattr(vllm_connector, "_HAS_VLLM", False)
    config = SimpleNamespace(kv_transfer_config=SimpleNamespace(kv_connector_extra_config=extra))
    with pytest.raises(ValueError, match="pd_"):
        VeriCacheConnector(config, KVConnectorRole.WORKER, client=SimpleNamespace())


def test_prefill_pushes_resident_prefix_after_store(monkeypatch):
    monkeypatch.setattr(torch.cuda, "set_device", lambda *_: None)
    config = SimpleNamespace(kv_cache_groups=[])
    worker = _VeriCacheHmaWorker(None, config, {
        "pd_role": "prefill", "pd_decode_peer_node_id": 7,
    })
    worker.device = 0
    worker._d2h_stream = SimpleNamespace(cuda_stream=42)
    keys = [key_from_u64(i) for i in range(3)]
    calls = []

    def put(batch, *_args, cuda_stream):
        assert cuda_stream == 42
        calls.append(("put", batch))
        return 2

    def push(batch, peer):
        assert peer == 7
        calls.append(("push", batch))
        return 2

    worker.client = SimpleNamespace(put_gpu_paged_dram_batch=put, push_batch_to_peer=push)
    worker._execute_store_job(0, [3, 4, 5], keys, None)
    assert calls == [("put", keys), ("push", keys[:2])]
    assert worker._store_committed_counts[0] == 2


def test_decode_schedules_locally_pushed_prefix_without_directory(monkeypatch):
    monkeypatch.setattr(vllm_connector, "_HAS_VLLM", False)
    monkeypatch.setitem(sys.modules, "vllm.v1.core.kv_cache_utils", SimpleNamespace(
        make_block_hash_with_group_id=lambda block_hash, _group: block_hash,
    ))
    config = SimpleNamespace(kv_transfer_config=SimpleNamespace(kv_role="kv_consumer"))
    connector = VeriCacheConnector(config, KVConnectorRole.SCHEDULER, client=SimpleNamespace())
    connector._standalone_mode = False
    connector._hma_scheduler = SimpleNamespace(
        get_num_new_matched_tokens=lambda *_: (0, False),
        cpu_kv_cache_config=SimpleNamespace(kv_cache_groups=[object()]),
        block_size=16, fa_block_size=16, hash_block_size=16, fa_gidx=0,
    )
    hashes = [bytes([i]) * 32 for i in range(3)]
    keys = [object_key_from_vllm_block_hash(block_hash) for block_hash in hashes]

    def lookup(candidates):
        assert candidates == keys
        return [True, True, False]

    connector._local_lookup_client = SimpleNamespace(contains_batch_local=lookup)
    request = SimpleNamespace(request_id="req", num_tokens=49, block_hashes=hashes)
    assert connector.get_num_new_matched_tokens(request, 0) == (32, True)
    assert connector._pending_remote_hits["req"] == (0, keys[:2], 0)
    assert connector._sched_remote_hit_blocks == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for pinned DMA")
def test_zero_hbm_paged_dma_round_trip():
    with VeriCacheClient(node_id=0, frame_size=4096, dram_frames=4, gpu_device_id=0) as client:
        stats = client.stats()
        assert stats.hbm_frames == 0 and stats.host_pinned == 1
        buf = torch.arange(4096, device="cuda", dtype=torch.int16).to(torch.uint8).repeat(2, 1)
        buf[1].zero_()
        stream = torch.cuda.current_stream().cuda_stream
        args = ([key_from_u64(9)], [buf.data_ptr()], [4096], [0], [4096])
        assert client.put_gpu_paged_dram_batch(*args, [0], cuda_stream=stream) == 1
        flags = client.get_gpu_paged_batch_flags(*args, [1], cuda_stream=stream)
        assert list(flags) == [HitLocation.LOCAL_DRAM]
        assert torch.equal(buf[0], buf[1])



def test_hma_capacity_matches_dram_plus_nvme_even_with_padding(monkeypatch):
    class Scheduler:
        def __init__(self, _config, gpu_config, cpu_capacity_bytes, *, scheduler_block_size,
                     hash_block_size, lazy_offload, disk_capacity_bytes, use_page_cache,
                     num_cpu_blocks):
            assert scheduler_block_size == hash_block_size == 16
            assert cpu_capacity_bytes == disk_capacity_bytes
            allocation_bytes = gpu_config.kv_cache_tensors[0].size
            self.num_cpu_blocks = gpu_config.num_blocks * disk_capacity_bytes // allocation_bytes
            assert self.num_cpu_blocks == num_cpu_blocks == 6

    monkeypatch.setitem(sys.modules, "vllm.v1.core.kv_cache_utils", SimpleNamespace(
        resolve_kv_cache_block_sizes=lambda *_: (16, 16),
    ))
    monkeypatch.setitem(sys.modules, "vllm.v1.simple_kv_offload.manager", SimpleNamespace(
        SimpleCPUOffloadScheduler=Scheduler,
    ))
    connector = SimpleNamespace()
    VeriCacheConnector._init_hma_scheduler(
        connector,
        SimpleNamespace(cache_config=SimpleNamespace(enable_prefix_caching=True)),
        SimpleNamespace(num_blocks=3, kv_cache_tensors=[SimpleNamespace(size=100)]),
        {"hbm_frames": 0, "dram_frames": 4, "nvme_frames": 2,
         "nvme_dir": "scratch", "enable_local_lookup": False},
    )
    assert connector._hma_scheduler.num_cpu_blocks == 6
