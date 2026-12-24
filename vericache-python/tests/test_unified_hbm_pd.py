"""CPU tests for the serving IPC and exact vLLM 0.34 patch."""

from __future__ import annotations

from collections import Counter
import ctypes
import gc
import importlib.util
import logging
import multiprocessing
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace as NS
import weakref

import pytest
import torch

import vericache
from vericache import HitLocation, key_from_u64
from vericache import vllm_connector as connector


ROOT = Path(__file__).resolve().parents[2]
PATCH = ROOT / "patches/vllm-0.34-vericache-unified-hbm.patch"
REFS = {
    "block_pool.py": "vllm/v1/core/block_pool.py",
    "kv_cache_manager.py": "vllm/v1/core/kv_cache_manager.py",
    "model_runner.py": "vllm/v1/worker/gpu/model_runner.py",
}


class Arena:
    """CPU backend for testing RPC ownership independently of CUDA hardware."""

    def __init__(self):
        self.free = [5, 3, 1]
        self.writes = set()
        self.published = {}
        self.pins = Counter()

    def contains_batch_local(self, keys):
        return [
            HitLocation.LOCAL_GPU if k in self.published else HitLocation.MISS
            for k in keys
        ]

    def hbm_free_count(self):
        return len(self.free) + sum(self.pins[b] == 0 for b in self.published.values())

    def hbm_acquire_batch(self, count):
        result = []
        for _ in range(count):
            if self.free:
                block = self.free.pop(0)
            else:
                victim = next(
                    (k for k, b in self.published.items() if not self.pins[b]), None
                )
                if victim is None:
                    break
                block = self.published.pop(victim)
            result.append(block)
            self.writes.add(block)
        return result

    def hbm_commit_batch(self, blocks, keys, *, keep_pinned=True):
        for block, key in zip(blocks, keys, strict=True):
            self.writes.remove(block)
            self.published[key] = block
            self.pins[block] += int(keep_pinned)
        return len(blocks)

    def hbm_pin_batch(self, blocks):
        pinned = 0
        for block in blocks:
            if block not in self.published.values():
                break
            self.pins[block] += 1
            pinned += 1
        return pinned

    def hbm_lookup_blocks(self, keys):
        blocks = [self.published.get(key, 0) for key in keys]
        self.hbm_pin_batch([b for b in blocks if b])
        return blocks

    def hbm_release_batch(self, blocks):
        for block in blocks:
            if self.pins[block]:
                self.pins[block] -= 1
            elif block in self.writes:
                self.writes.remove(block)
                self.free.append(block)
            else:
                raise ValueError(f"block {block} has no lease or reservation")

    def hbm_reset_prefix_cache(self):
        assert not self.writes and not any(self.pins.values())
        self.free.extend(self.published.values())
        self.published.clear()

    def push_batch_to_peer(self, keys, peer, *, mode):
        assert peer in (12, 23)
        assert mode in ("dram", "gdr", "auto")
        return sum(key in self.published for key in keys)

    def revoke_peer_writes(self, node, unilateral):
        return (0, node) if unilateral else (node, 0)


def serve_arena(path, signal):
    arena = Arena()
    server = connector._LocalLookupServer(
        path, arena.contains_batch_local, cache_client=arena
    )
    server.start()
    try:
        signal.send(True)
        signal.recv()
    finally:
        server.close()
        signal.close()


def test_batch_rpc_across_processes(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    owner, worker = ctx.Pipe()
    path = str(tmp_path / "m2.sock")
    process = ctx.Process(target=serve_arena, args=(path, worker))
    process.start()
    worker.close()
    rpc = connector._LocalLookupClient(path)
    try:
        assert owner.poll(10) and owner.recv()
        assert rpc.hbm_free_count() == 3
        assert rpc.hbm_acquire_batch(5) == [5, 3, 1]
        first, second, miss = [key_from_u64(i) for i in range(3)]
        assert rpc.hbm_commit_batch([5, 3], [first, second]) == 2
        assert rpc.hbm_lookup_blocks([first, miss, second]) == [5, 0, 3]
        assert rpc.hbm_pin_batch([5, 1]) == 1
        assert rpc.contains_batch_local([first, second, miss]) == [True, True, False]
        for mode in ("dram", "gdr", "auto"):
            assert rpc.push_sync([first, second, miss], 23, mode) == 2
        assert rpc.revoke_writes(12) == (12, 0)
        assert rpc.revoke_writes(23, unilateral_only=True) == (0, 23)
        assert rpc.hbm_free_count() == 0
        rpc.hbm_release_batch([5, 5, 3, 1])
        assert rpc.hbm_free_count() == 1
        assert rpc.hbm_acquire_batch(2) == [1]
        rpc.hbm_release_batch([5, 3, 1])
        assert rpc.hbm_free_count() == 3
        with pytest.raises(RuntimeError, match="no lease or reservation"):
            rpc.hbm_release_batch([9])
        assert rpc.hbm_free_count() == 3
    finally:
        rpc.close()
        if process.is_alive():
            owner.send(None)
        owner.close()
        process.join(10)
        if process.is_alive():
            process.terminate()
            process.join()
    assert process.exitcode == 0


@pytest.mark.parametrize(("mode", "tag"), [("dram", 0), ("gdr", 1), ("auto", 2)])
def test_python_push_mode_abi(mode, tag):
    calls = []

    def native(handle, keys, count, peer, mode_bits, committed):
        calls.append((handle, list(keys), count, peer, mode_bits))
        committed._obj.value = count
        return 0

    client = object.__new__(vericache.VeriCacheClient)
    client._handle = 7
    client._lib = NS(vericache_push_batch_to_peer_mode=native)
    try:
        key = key_from_u64(31)
        assert client.push_batch_to_peer([key], 12, mode) == 1
        assert calls == [(7, list(key), 1, 12, tag)]
        with pytest.raises(ValueError, match="push mode"):
            client.push_batch_to_peer([key], 12, "host")
    finally:
        client._handle = None


def test_dlpack_linux64_layout_and_owner(monkeypatch):
    from vericache import _DLManagedTensor, _DLTensor

    assert ctypes.sizeof(_DLTensor) == 48 and ctypes.sizeof(_DLManagedTensor) == 64
    assert [
        _DLTensor.dtype.offset,
        _DLTensor.shape.offset,
        _DLTensor.byte_offset.offset,
    ] == [20, 24, 40]
    assert _DLManagedTensor.deleter.offset == 56

    class Owner:
        pass

    owner = Owner()
    ref = weakref.ref(owner)
    holder = []

    def from_dlpack(capsule):
        addr = vericache._capsule_ptr(id(capsule), b"dltensor")
        managed = ctypes.cast(addr, ctypes.POINTER(_DLManagedTensor))
        dlt = managed.contents.dl_tensor
        assert (dlt.data, dlt.device.device_type, dlt.device.device_id) == (
            0x2000,
            2,
            4,
        )
        assert (dlt.ndim, dlt.dtype.code, dlt.dtype.bits, dlt.dtype.lanes) == (
            1,
            0,
            8,
            1,
        )
        assert dlt.shape[0] == 8192 and not dlt.strides and dlt.byte_offset == 0
        rename = ctypes.pythonapi.PyCapsule_SetName
        rename.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        rename.restype = ctypes.c_int
        assert rename(id(capsule), b"used_dltensor") == 0
        holder.append(managed)
        return "tensor"

    monkeypatch.setattr(torch.utils.dlpack, "from_dlpack", from_dlpack)
    assert vericache.wrap_cuda_ptr_as_int8_tensor(0x2000, 8192, 4, owner) == "tensor"
    del owner
    gc.collect()
    assert ref() is not None
    managed = holder.pop()
    managed.contents.deleter(managed)
    gc.collect()
    assert ref() is None

    def fail(_capsule):
        raise RuntimeError("consumer rejected the capsule")

    monkeypatch.setattr(torch.utils.dlpack, "from_dlpack", fail)
    with pytest.raises(RuntimeError, match="consumer rejected"):
        vericache.wrap_cuda_ptr_as_int8_tensor(0x2000, 8192, 0, Owner())
    assert not vericache._DLPACK_OWNERS


def test_allocator_hands_the_exact_slab_to_worker(monkeypatch, tmp_path):
    config = NS(
        kv_transfer_config=NS(
            kv_role="kv_both",
            kv_connector_extra_config={
                "unified_hbm": True,
                "async_io": False,
                "local_lookup_socket": str(tmp_path / "alloc.sock"),
            },
        )
    )
    cache_config = NS(
        num_blocks=6, kv_cache_tensors=[NS(block_stride=4096)], kv_cache_groups=[]
    )
    device = NS(index=4)
    calls = []
    client = NS(
        hbm_reserve_null_block=lambda: calls.append("reserve"),
        device_slab_info=lambda: (0x4000, 4096, 6, 20),
        contains_batch_local=lambda keys: [HitLocation.MISS for _ in keys],
        stats=lambda: None,
    )
    tensor = NS(device=device, untyped_storage=lambda: NS(data_ptr=lambda: 0x4000))

    def new_client(**kwargs):
        assert kwargs["gpu_device_id"] == 4 and kwargs["unified_hbm"]
        assert kwargs["hbm_frames"] == 6 and kwargs["frame_size"] == 4096
        calls.append("create")
        return client

    def wrap(base, size, gpu, owner):
        assert (base, size, gpu, owner) == (0x4000, 6 * 4096, 4, client)
        calls.append("wrap")
        return tensor

    class Stream:
        def __init__(self, **_kw):
            pass

        @staticmethod
        def priority_range():
            return 0, -1

    monkeypatch.setattr(connector, "VeriCacheClient", new_client)
    monkeypatch.setattr(connector, "wrap_cuda_ptr_as_int8_tensor", wrap)
    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    assert (
        connector.allocate_unified_hbm_buffer(config, cache_config, device, 6 * 4096)
        is tensor
    )
    worker = connector._VeriCacheHmaWorker(
        config, cache_config, config.kv_transfer_config.kv_connector_extra_config
    )
    monkeypatch.setattr(worker, "_stats_snapshot", lambda _: {})
    try:
        worker.register_kv_caches({"layer": tensor})
        assert worker.client is client and not connector._WORKER_SLABS
        assert worker._region_block_strides == [4096]
        assert calls == ["create", "reserve", "wrap"]
    finally:
        worker.shutdown()


@pytest.fixture
def patched_vllm(tmp_path):
    assert len(PATCH.read_text().splitlines()) < 200
    for name, path in REFS.items():
        dst = tmp_path / path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / ".scratch/vllm_ref" / name, dst)
    for args in (["--dry-run"], []):
        subprocess.run(
            ["patch", "-p1", *args, "-i", str(PATCH)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
    return {name: tmp_path / path for name, path in REFS.items()}


def test_patch_applies_and_compiles(patched_vllm):
    for path in patched_vllm.values():
        compile(path.read_bytes(), str(path), "exec")


def stub(monkeypatch, name, **exports):
    module = ModuleType(name)
    vars(module).update(exports)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def hash_group(block_hash, group):
    return block_hash + group.to_bytes(2, "big")


def resolve_hashes(hashes, hash_size, size):
    factor = size // hash_size
    return hashes[factor - 1 :: factor]


def load_patched_pool(monkeypatch, patched_vllm):
    class Block:
        def __init__(self, block_id, pool):
            self.block_id, self.pool = block_id, pool
            self.ref_cnt, self.is_null = 0, False
            self.reset_hash()

        def reset_hash(self):
            self.block_hash = self.block_hash_num_tokens = None

        def set_block_hash(self, block_hash, *, num_tokens):
            self.block_hash, self.block_hash_num_tokens = block_hash, num_tokens

    class FreeQueue:
        def __init__(self, blocks):
            self.free = list(blocks)

        @property
        def num_free_blocks(self):
            return len(self.free)

        def popleft(self):
            return self.free.pop(0)

        def popleft_n(self, n):
            return [self.popleft() for _ in range(n)]

        def append_n(self, blocks):
            self.free.extend(blocks)

        def prepend_n(self, blocks):
            self.free[:0] = blocks

        def remove(self, block):
            self.free.remove(block)

    stub(
        monkeypatch,
        "vllm.distributed.kv_events",
        MEDIUM_GPU="GPU",
        AllBlocksCleared=object,
        BlockRemoved=object,
        BlockStored=object,
        KVCacheEvent=object,
    )
    stub(monkeypatch, "vllm.logger", init_logger=logging.getLogger)
    stub(monkeypatch, "vllm.multimodal.utils", get_mm_features_in_window=lambda *_: [])
    stub(monkeypatch, "vllm.utils.gc_utils", gc_untrack=lambda value: value)
    stub(monkeypatch, "vllm.v1.core.kv_cache_metrics", KVCacheMetricsCollector=object)
    stub(monkeypatch, "vllm.v1.request", Request=object)
    stub(
        monkeypatch,
        "vllm.v1.core.kv_cache_utils",
        BlockHash=bytes,
        BlockHashWithGroupId=bytes,
        ExternalBlockHash=bytes,
        FreeKVCacheBlockQueue=FreeQueue,
        KVCacheBlock=Block,
        make_block_hash_with_group_id=hash_group,
        resolve_block_hashes=resolve_hashes,
        generate_block_hash_extra_keys=None,
        generate_lookahead_block_hash_extra_keys=None,
        get_block_hash=lambda h: h[:-2],
        get_group_id=lambda h: int.from_bytes(h[-2:], "big"),
        maybe_convert_block_hash=lambda h: h,
        to_event_extra_keys=None,
    )
    spec = importlib.util.spec_from_file_location(
        "patched_block_pool", patched_vllm["block_pool.py"]
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BlockPool


def test_block_pool_uses_verified_ids_and_adopts_zero_copy_hit(
    monkeypatch, patched_vllm, tmp_path
):
    pool_type = load_patched_pool(monkeypatch, patched_vllm)
    pool = pool_type(6, True, 16)
    arena = Arena()
    arena.free.extend([4, 2])
    server = connector._LocalLookupServer(
        str(tmp_path / "pool.sock"),
        arena.contains_batch_local,
        cache_client=arena,
    )
    server.start()
    rpc = connector._LocalLookupClient(server.sock_path)
    guard = connector.VeriCacheHbmBlockGuard(rpc, pool)
    try:
        pool.vericache_hbm_guard = guard
        assert pool.null_block.block_id == 0 and pool.get_num_free_blocks() == 5
        (block,) = pool.get_new_blocks(1)
        assert block.block_id == 5
        bh = b"full hash"
        pool.cache_full_blocks(NS(block_hashes=[bh]), [block], 0, 1, 16, 0)
        commits = guard.take_commits()
        assert list(commits) == [5]
        guard.commit_ready([5])
        pool.free_blocks([block])
        assert arena.pins[5] == 0

        # Lookup proves the physical bytes before vLLM sees the block.
        guard.begin_lookup({hash_group(bh, 0): 16})
        (hit,) = pool.get_cached_block(bh, [0])
        guard.finish_lookup([hit.block_id])
        assert hit is block and arena.pins[5] == 1
        pool.touch([hit, hit])
        assert hit.ref_cnt == 2 and arena.pins[5] == 1
        pool.free_blocks([hit])
        assert hit.ref_cnt == 1 and arena.pins[5] == 1
        pool.free_blocks([hit])
        assert arena.pins[5] == 0

        # The scheduler can free a block while its post-forward commit is in flight.
        (later,) = pool.get_new_blocks(1)
        later_id = later.block_id
        pool.cache_full_blocks(NS(block_hashes=[b"later"]), [later], 0, 1, 16, 0)
        commits = guard.take_commits()
        step = guard.take_step([later_id])
        pool.free_blocks([later])
        assert later_id in arena.writes
        assert list(commits) == [later_id]
        guard.commit_ready([later_id])
        assert arena.pins[later_id] == 1
        guard.complete_steps([step])
        assert not arena.pins[later_id]
        assert pool.reset_prefix_cache()
        assert not arena.published

        other_pool = pool_type(3, True, 16)
        assert [b.block_id for b in other_pool.get_new_blocks(2)] == [1, 2]
    finally:
        rpc.close()
        server.close()


def make_prefill_connector(monkeypatch, unified):
    monkeypatch.setattr(connector, "_HAS_VLLM", False)
    stub(
        monkeypatch,
        "vllm.v1.core.kv_cache_utils",
        make_block_hash_with_group_id=hash_group,
        resolve_block_hashes=resolve_hashes,
    )
    extra = {
        "pd_push_mode": "auto",
        "pd_decode_peer_node_id": 9,
        "unified_hbm": unified,
    }
    config = NS(
        kv_transfer_config=NS(kv_role="kv_producer", kv_connector_extra_config=extra)
    )
    sched = connector.VeriCacheConnector(
        config, connector.KVConnectorRole.SCHEDULER, client=NS()
    )
    sched._standalone_mode = False
    sched._kv_cache_manager = NS(
        block_pool=NS(
            hash_block_size=16,
            blocks=[
                NS(block_id=i, is_null=i == 0, block_hash=hash_group(bytes([i]) * 32, 0))
                for i in range(4)
            ],
        ),
        coordinator=NS(single_type_managers=[NS(block_size=16)]),
    )
    worker = connector._VeriCacheHmaWorker(config, NS(kv_cache_groups=[]), extra)
    worker.device = 0
    worker._d2h_stream = NS(cuda_stream=42)
    return sched, worker


@pytest.mark.parametrize("unified", [False, True])
def test_dynamic_pd_prefill_push_is_synchronous(monkeypatch, unified):
    scheduler, worker = make_prefill_connector(monkeypatch, unified)
    assert scheduler.requires_kv_delivery
    assert scheduler.get_required_kvcache_layout(scheduler._vllm_config) == (
        "BLNHC" if unified else None
    )
    events = []
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda device: events.append(("retire", device))
    )

    def put(keys, *args, cuda_stream):
        events.append(("store", args[-1], cuda_stream))
        return len(keys)

    def push(keys, peer, *, mode):
        events.append(("published", peer, mode, keys))
        return len(keys)

    worker.client = NS(put_gpu_paged_dram_batch=put, push_batch_to_peer=push)
    routes = [
        {"target_decode_node_id": 12, "transfer_id": "pre-a"},
        {"decode_node_id": 23, "transfer_id": "pre-b"},
        {},
    ]
    reqs = {}
    for i, params in enumerate(routes, 1):
        req = NS(
            request_id=f"req-{i}",
            block_hashes=[bytes([i]) * 32],
            num_computed_tokens=8,
            num_prompt_tokens=17,
            kv_transfer_params=params,
        )
        reqs[req.request_id] = req
        scheduler.update_state_after_alloc(req, None, 0)
    tables = {rid: ([i],) for i, rid in enumerate(reqs, 1)}
    out = NS(
        num_scheduled_tokens={rid: 8 for rid in reqs},
        kv_connector_block_state=NS(get_block_ids=tables.get),
    )
    assert not scheduler.build_connector_meta(out).pd_pushes
    out.num_scheduled_tokens = {rid: 9 for rid in reqs}
    meta = scheduler.build_connector_meta(out)
    assert [p.transfer_id for p in meta.pd_pushes] == ["pre-a", "pre-b", None]
    worker.bind_connector_metadata(meta)
    worker.wait_for_save()
    events.append(("step-returned",))
    assert [e[1] for e in events if e[0] == "published"] == [12, 23, 9]
    assert all(e[2] == "auto" for e in events if e[0] == "published")
    assert events[0] == ("retire", 0) and events[-2][0] == "published"
    assert sum(e[0] == "store" for e in events) == (0 if unified else 3)

    for rid, req in reqs.items():
        assert scheduler.request_finished_all_groups(req, tables[rid]) == (True, None)
    out.num_scheduled_tokens = {}
    worker.bind_connector_metadata(scheduler.build_connector_meta(out))
    worker.wait_for_save()
    assert worker.get_finished(set(reqs)) == (set(reqs), None)
    assert scheduler.has_pending_push_work()
    scheduler.update_connector_output(NS(finished_sending=set(reqs)))
    assert not scheduler.has_pending_push_work()
    assert sum(e[0] == "published" for e in events) == 3


def test_incomplete_push_cannot_return_a_prefill_step(monkeypatch):
    _, worker = make_prefill_connector(monkeypatch, True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: None)
    worker.client = NS(push_batch_to_peer=lambda *_args, **_kw: 0)
    push = connector.VeriCachePush("req", 12, "transfer", [1], [key_from_u64(1)])
    # Strict mode raises so misconfigured peers fail fast.
    worker.extra_config["strict_pd_delivery"] = True
    worker.bind_connector_metadata(connector.VeriCacheV1Metadata(pd_pushes=[push]))
    with pytest.raises(RuntimeError, match="published 0/1 frames"):
        worker.wait_for_save()
    assert worker.get_finished({"req"}) == (None, None)
    # Default serving mode survives mid-transfer write revocation without crashing EngineCore.
    worker.extra_config["strict_pd_delivery"] = False
    worker.bind_connector_metadata(connector.VeriCacheV1Metadata(pd_finishes=[push]))
    worker.wait_for_save()
    assert worker.get_finished({"req"}) == ({"req"}, None)


@pytest.mark.parametrize("save", [False, True])
def test_decode_store_suppression_and_dram_load(monkeypatch, save):
    monkeypatch.setattr(torch.cuda, "set_device", lambda *_: None)
    worker = connector._VeriCacheHmaWorker(
        None,
        NS(kv_cache_groups=[]),
        {
            "pd_role": "decode",
            "unified_hbm": True,
            "save_decode_cache": save,
            "async_io": False,
        },
    )
    worker.device = 0
    worker._load_stream = NS(cuda_stream=23)
    key = key_from_u64(11)
    worker.client = NS(
        get_gpu_paged_batch_flags=lambda *_a, **_kw: bytes([HitLocation.LOCAL_DRAM])
    )
    worker._execute_load_job(0, [3], [], [key], ["decode"], None)
    assert worker.get_finished(set()) == (None, {"decode"})
    assert not worker.get_block_ids_with_load_errors()

    events = []
    worker._execute_store_job = lambda *args: events.append(args)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: NS())
    monkeypatch.setattr(torch.cuda, "Event", lambda **_kw: NS(record=lambda *_: None))
    worker.bind_connector_metadata(
        connector.VeriCacheV1Metadata(
            store_event=42,
            store_gpu_blocks=[3],
            store_keys=[key],
        )
    )
    worker.wait_for_save()
    assert bool(events) is save
    if not save:
        assert worker.build_connector_worker_meta().store_committed_counts == {42: 0}
