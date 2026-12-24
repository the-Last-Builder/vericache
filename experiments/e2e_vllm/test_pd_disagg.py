"""CPU tests for the shared PD router and its experiment configurations."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass, field
from itertools import count
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import aiohttp
from aiohttp import web
import pytest

import run_pd_e2e
from pd_router import Node, PrefixIndex, create_app, parse_nodes
from run_pd_e2e import (
    Cluster, H20_GPU_MAP, SYSTEMS, benchmark, build_topology, decode_hit_check,
    kv_transfer_config, parser, run_abort_wave, select_gpus, server_command, serving_env,
    validate_args, writable_path,
)

SSE = (
    b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
    b'data: {"choices":[{"token_ids":[11],"text":"a",'
    b'"logprobs":{"top_logprobs":[{"token_id:11":-0.25}]}}]}\r\n\r\n'
    b'data: {"choices":[{"token_ids":[12],"text":"b","finish_reason":"length",'
    b'"logprobs":{"top_logprobs":[{"token_id:12":-0.25}]}}]}\n\n'
    b'data: {"choices":[],"usage":{"completion_tokens":2}}\n\n'
    b'data: [DONE]\n\n'
)


@dataclass
class Gate:
    arrived: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)
    cancelled: asyncio.Event = field(default_factory=asyncio.Event)


class MockNodes:
    def __init__(self):
        self.requests: list[tuple[str, int, str, dict]] = []
        self.gates: dict[tuple[str, str], Gate] = {}
        self.extra = {"connector_metadata": {"opaque": [1, 2]}, "remote_block_ids": [42],
                      "transfer_id": "must-not-overwrite", "do_remote_prefill": False}
        self.tokenizations = []

    def app(self, role: str, node_id: int) -> web.Application:
        async def tokenize(request):
            self.tokenizations.append(await request.json())
            return web.json_response({"tokens": [1, 2, 3, 4, 5]})

        async def complete(request):
            body = await request.json()
            self.requests.append((role, node_id, request.path, body))
            gate = self.gates.get((role, body.get("request_id")))
            try:
                if gate:
                    gate.arrived.set()
                if role == "prefill" or not body.get("stream"):
                    if gate:
                        await gate.release.wait()
                    if body.get("request_id") == "prefill-failure" and role == "prefill":
                        return web.json_response({"error": {"message": "test failure"}}, status=503)
                    if role == "prefill":
                        return web.json_response({"kv_transfer_params": self.extra})
                    return web.json_response({
                        "node_id": node_id,
                        "choices": [{"text": "ab", "finish_reason": "length"}],
                        "usage": {"completion_tokens": 2},
                    })
                response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await response.prepare(request)
                # Split a semantic token, CRLF, and the final delimiter across writes.
                first_end = SSE.index(b'{"token_ids":[12]')
                await response.write(SSE[:first_end])
                if gate:
                    await gate.release.wait()
                else:
                    await asyncio.sleep(0.002)
                await response.write(SSE[first_end:-1])
                await asyncio.sleep(0)
                await response.write(SSE[-1:])
                return response
            except asyncio.CancelledError:
                if gate:
                    gate.cancelled.set()
                raise

        app = web.Application()
        app.router.add_post("/tokenize", tokenize)
        app.router.add_post("/v1/completions", complete)
        app.router.add_post("/v1/chat/completions", complete)
        return app


async def serve(stack: AsyncExitStack, app: web.Application) -> str:
    runner = web.AppRunner(app, handler_cancellation=True, shutdown_timeout=0.2)
    await runner.setup()
    stack.push_async_callback(runner.cleanup)
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return f"http://127.0.0.1:{runner.addresses[0][1]}"


@asynccontextmanager
async def pd_cluster(decode_count=2, **options):
    async with AsyncExitStack() as stack:
        mock = MockNodes()
        prefill = [
            Node(await serve(stack, mock.app("prefill", i)), i, f"P{i}", f"http://localhost:{9700 + i}")
            for i in range(2)
        ]
        decode = [
            Node(await serve(stack, mock.app("decode", i)), i, f"D{i}")
            for i in range(2, 2 + decode_count)
        ]
        url = await serve(stack, create_app(prefill, decode, block_size=4, **options))
        session = await stack.enter_async_context(
            aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)),
        )
        yield mock, prefill, decode, url, session


async def request(session, url, name, prompt, *, stream=False, max_tokens=5, client_request_id=None):
    async with session.post(
        url + "/v1/completions",
        json={"model": "model", "prompt": prompt, "request_id": name,
              "max_tokens": max_tokens, "stream": stream},
        headers={"X-Request-Id": client_request_id or name},
    ) as response:
        response.raise_for_status()
        return await (response.read() if stream else response.json())


async def stats(session, url):
    async with session.get(url + "/router_stats") as response:
        response.raise_for_status()
        return await response.json()


async def wait_event(event):
    await asyncio.wait_for(event.wait(), timeout=3)


async def wait_for_stats(session, url, predicate):
    async with asyncio.timeout(3):
        while not predicate(current := await stats(session, url)):
            await asyncio.sleep(0.005)
        return current


def assert_idle(telemetry):
    assert not telemetry["active"]
    assert all(node["active_requests"] == 0 for node in telemetry["prefill"] + telemetry["decode"])
    assert all(node["inflight_prefill_tokens"] == 0 for node in telemetry["prefill"])
    assert all(node["estimated_active_kv_tokens"] == 0 for node in telemetry["decode"])


def test_mooncake_prefers_longest_available_prefix_and_falls_back_on_overload():
    async def scenario():
        async with pd_cluster(prefill_overload_tokens=8) as (mock, _, _, url, session):
            a = [1] * 4 + [2] * 4 + [3]
            b = [1] * 4 + [4] * 4 + [3]
            await request(session, url, "warm", a)
            hold = mock.gates["prefill", "hold"] = Gate()
            task = asyncio.create_task(request(session, url, "hold", a))
            await wait_event(hold.arrived)
            active = await stats(session, url)
            assert active["active"][0]["prefill_node_id"] == 0
            assert active["active"][0]["predicted_prefix_hit_tokens"] == 8
            assert active["prefill"][0]["inflight_prefill_tokens"] == len(a)
            await request(session, url, "fallback", b)
            hold.release.set()
            await task
            await request(session, url, "longest", b)
            telemetry = await stats(session, url)
            by_name = {item["client_request_id"]: item for item in telemetry["requests"]}
            assert by_name["warm"]["predicted_prefix_hit_tokens"] == 0
            assert by_name["fallback"]["prefill_node_id"] == 1
            assert by_name["fallback"]["predicted_prefix_hit_tokens"] == 0
            assert by_name["fallback"]["decode_node_id"] == 3
            assert by_name["longest"]["prefill_node_id"] == 1
            assert by_name["longest"]["predicted_prefix_hit_tokens"] == 8
            assert_idle(telemetry)

    asyncio.run(scenario())


def test_prefix_index_lru_and_contiguous_matches():
    index = PrefixIndex([1, 2], capacity=2)
    a, b, c = [("model", "", bytes([i])) for i in range(3)]
    index.record(1, [a, b])
    index.record(2, [a, b])
    index.record(1, [a, c])
    assert index.matches([a, b]) == {1: 1, 2: 2}
    index.record(2, [c])
    assert index.matches([a, b]) == {1: 1}
    assert index.locations[b] == {2}
    assert index.matches([b, c]) == {2: 2}


@pytest.mark.parametrize("decode_count", [2, 4])
def test_decode_least_loaded_and_kv_token_tiebreak(decode_count):
    async def scenario():
        async with pd_cluster(decode_count) as (mock, _, decodes, url, session):
            tasks = []
            for i in range(decode_count):
                name = f"hold{i}"
                gate = mock.gates["decode", name] = Gate()
                tasks.append(asyncio.create_task(request(
                    session, url, name, [10 + i] * (12 - i), max_tokens=10 - i,
                )))
                await wait_event(gate.arrived)
            active = await stats(session, url)
            assert [node["active_requests"] for node in active["decode"]] == [1] * decode_count
            assert [node["estimated_active_kv_tokens"] for node in active["decode"]] == [
                22 - 2 * i for i in range(decode_count)
            ]
            result = await request(session, url, "tie", [21] * 8)
            assert result["node_id"] == decodes[-1].node_id
            for gate in mock.gates.values():
                gate.release.set()
            assert [result["node_id"] for result in await asyncio.gather(*tasks)] == [
                node.node_id for node in decodes
            ]
            assert_idle(await stats(session, url))

    asyncio.run(scenario())


@pytest.mark.parametrize("chat", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_two_phase_params_streaming_and_telemetry(chat, stream):
    async def scenario():
        async with pd_cluster(4) as (mock, prefill, decodes, url, session):
            endpoint = "/v1/chat/completions" if chat else "/v1/completions"
            body = {
                "model": "model", "max_tokens": 5, "temperature": 0, "stream": stream,
                "kv_transfer_params": {"target_decode_node_id": 99},
            }
            if chat:
                body.update(messages=[{"role": "user", "content": "Show an example"}],
                            max_completion_tokens=7, chat_template_kwargs={"enable_thinking": False})
            else:
                body["prompt"] = [1, 2, 3, 4, 5]
            if stream:
                body["stream_options"] = {"include_usage": True}
            for _ in range(2):
                async with session.post(url + endpoint, json=body) as response:
                    assert response.status == 200
                    if stream:
                        assert response.content_type == "text/event-stream"
                        assert await response.read() == SSE
                    else:
                        assert (await response.json())["choices"][0]["text"] == "ab"
            assert len(mock.requests) == 4
            assert len(mock.tokenizations) == (2 if chat else 0)
            for i in (0, 2):
                role, prefill_id, path, phase1 = mock.requests[i]
                role2, decode_id, path2, phase2 = mock.requests[i + 1]
                assert (role, role2, path, path2) == ("prefill", "decode", endpoint, endpoint)
                assert phase1["stream"] is False and phase1["max_tokens"] == 1
                assert "stream_options" not in phase1
                if chat:
                    assert phase1["max_completion_tokens"] == 1
                    assert phase2["max_completion_tokens"] == 7
                    assert mock.tokenizations[0]["chat_template_kwargs"] == body["chat_template_kwargs"]
                assert {k: v for k, v in phase2.items() if k != "kv_transfer_params"} == {
                    k: v for k, v in body.items() if k != "kv_transfer_params"
                }
                transfer_id = phase1["kv_transfer_params"]["transfer_id"]
                assert phase1["kv_transfer_params"] == {
                    "transfer_id": transfer_id, "do_remote_decode": True, "do_remote_prefill": False,
                    "target_decode_node_id": decode_id, "decode_node_id": decode_id,
                }
                p = next(node for node in prefill if node.node_id == prefill_id)
                assert phase2["kv_transfer_params"] == {
                    "connector_metadata": mock.extra["connector_metadata"], "remote_block_ids": [42],
                    "do_remote_decode": False, "do_remote_prefill": True, "transfer_id": transfer_id,
                    "remote_engine_id": p.engine_id, "remote_bootstrap_addr": p.bootstrap_addr,
                    "source_prefill_node_id": p.node_id,
                }
            telemetry = await stats(session, url)
            assert telemetry["totals"]["ok"] == 2
            assert len({r["transfer_id"] for r in telemetry["requests"]}) == 2
            assert telemetry["requests"][-1]["predicted_prefix_hit_tokens"] == 4
            for row in telemetry["requests"]:
                assert row["prefill_node_id"] == prefill[0].node_id
                assert row["decode_node_id"] == decodes[0].node_id
                assert row["output_tokens"] == 2
                assert row["e2e_ms"] >= row["prefill_ms"] + row["decode_ms"] > 0
                assert row["prefill_ms"] == row["ttft_prefill_ms"]
                if stream:
                    assert row["e2e_ms"] >= row["ttft_ms"] >= row["prefill_ms"]
                    assert row["tpot_ms"] > 0
                else:
                    assert row["ttft_ms"] is None and row["tpot_ms"] is None
            async with session.get(url + "/health") as response:
                assert await response.json() == {"status": "ok"}
            async with session.get(url + "/metrics") as response:
                content = await response.text()
                assert 'pd_router_requests_total{status="ok"} 2' in content
                assert 'pd_router_estimated_active_kv_tokens{role="decode",node_id="2"} 0' in content
            assert_idle(telemetry)

    asyncio.run(scenario())


def test_round_robin_uses_configured_topology_without_using_prefix_scores():
    async def scenario():
        async with pd_cluster(4, routing_policy="round_robin") as (_, _, _, url, session):
            for i in range(5):
                await request(session, url, str(i), [42] * 9)
            telemetry = await stats(session, url)
            assert [(r["prefill_node_id"], r["decode_node_id"]) for r in telemetry["requests"]] == [
                (0, 2), (1, 3), (0, 4), (1, 5), (0, 2),
            ]

    asyncio.run(scenario())


@pytest.mark.parametrize(("phase", "stream"), [("prefill", False), ("decode", False), ("decode", True)])
def test_client_disconnect_cancels_active_backend_and_releases_load(phase, stream):
    async def scenario():
        async with pd_cluster() as (mock, _, _, url, session):
            gate = mock.gates[phase, "aborted"] = Gate()
            if stream:
                response = await session.post(url + "/v1/completions", json={
                    "model": "model", "prompt": [7] * 13, "request_id": "aborted", "stream": True,
                })
                await wait_event(gate.arrived)
                assert (await response.content.readuntil(b"\n")).startswith(b"data:")
                response.close()
            else:
                task = asyncio.create_task(request(session, url, "aborted", [7] * 13))
                await wait_event(gate.arrived)
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
            await wait_event(gate.cancelled)
            telemetry = await wait_for_stats(session, url, lambda s: s["totals"].get("aborted") == 1)
            assert_idle(telemetry)
            assert telemetry["requests"][-1]["phase"] == phase
            assert telemetry["requests"][-1]["status"] == "aborted"
            assert telemetry["prefill"][0]["prefix_blocks"] == (0 if phase == "prefill" else 3)
            if phase == "prefill":
                assert [role for role, *_ in mock.requests] == ["prefill"]
            assert (await request(session, url, "recovery", [7] * 13))["node_id"] == 2

    asyncio.run(scenario())


def test_prefill_failure_releases_reservations_and_does_not_seed_prefix():
    async def scenario():
        async with pd_cluster() as (mock, _, _, url, session):
            with pytest.raises(aiohttp.ClientResponseError) as failure:
                await request(session, url, "prefill-failure", [7] * 13)
            assert failure.value.status == 503
            telemetry = await stats(session, url)
            assert telemetry["totals"]["error"] == 1
            assert telemetry["prefill"][0]["prefix_blocks"] == 0
            assert_idle(telemetry)
            assert [role for role, *_ in mock.requests] == ["prefill"]

    asyncio.run(scenario())


@pytest.mark.parametrize(("p_count", "d_count"), [(1, 1), (2, 2), (2, 4), (4, 4)])
def test_full_mesh_has_one_listener_per_pair_and_no_ports_collide(p_count, d_count):
    servers = build_topology(
        list(range(p_count)), list(range(p_count, p_count + d_count)), H20_GPU_MAP, count(17000).__next__,
    )
    prefill, decode = servers[:p_count], servers[p_count:]
    http_ports = {server.http_port for server in servers}
    bootstrap_ports = {server.bootstrap_port for server in prefill}
    assert len(http_ports | bootstrap_ports) == p_count + d_count + p_count
    listeners = {}
    for d in decode:
        assert [peer["peer_node_id"] for peer in d.peers] == [p.node.node_id for p in prefill]
        for peer in d.peers:
            assert peer["is_listener"]
            addr = peer["tcp_addr"]
            assert addr not in listeners
            listeners[addr] = (peer["peer_node_id"], d.node.node_id)
    assert len(listeners) == p_count * d_count
    for p in prefill:
        assert [peer["peer_node_id"] for peer in p.peers] == [d.node.node_id for d in decode]
        for peer in p.peers:
            assert not peer["is_listener"]
            addr = peer["tcp_addr"]
            assert listeners[addr] == (p.node.node_id, peer["peer_node_id"])
            assert int(addr.split(":")[-1]) not in http_ports | bootstrap_ports
    assert [(H20_GPU_MAP[i].numa_node, H20_GPU_MAP[i].rdma_device) for i in range(8)] == [
        (0, "mlx5_1"), (0, "mlx5_1"), (0, "mlx5_2"), (0, "mlx5_2"),
        (1, "mlx5_3"), (1, "mlx5_3"), (1, "mlx5_4"), (1, "mlx5_4"),
    ]


def configured_args(system):
    ap = parser()
    args = ap.parse_args(["--system", system, "--model-path", "/models/local"])
    validate_args(ap, args)
    return args


@pytest.mark.parametrize("system", SYSTEMS)
def test_connector_config_json_and_common_serving_flags(system):
    args = configured_args(system)
    generic = server_command(configured_args("mooncake_p2p"), 17000, 65536)
    for server in build_topology([0], [4], H20_GPU_MAP, count(17000).__next__):
        server.stats_socket = f"/tmp/stats-{server.node.node_id}.sock"
        server.nvme_dir = f"/data/nvme3/pd-{server.node.node_id}"
        config = kv_transfer_config(args, server, 4096, "127.0.0.1:18000")
        command = server_command(args, 17000, 65536, config)
        assert command[:-2] == generic and command[-2] == "--kv-transfer-config"
        assert json.loads(command[-1]) == config
        role = "kv_producer" if server.role == "prefill" else "kv_consumer"
        assert config["engine_id"] == server.node.engine_id
        assert config["kv_role"] == role and config["kv_load_failure_policy"] == "fail"
        extra = config["kv_connector_extra_config"]
        if system.startswith("vericache_"):
            assert config["kv_connector"] == "VeriCacheConnector"
            assert config["kv_connector_module_path"] == "vericache.vllm_connector"
            assert extra["unified_hbm"] and extra["pd_role"] == server.role
            assert extra["pd_push_mode"] == system.removeprefix("vericache_")
            assert extra["peers"] == server.peers and extra["node_id"] == server.node.node_id
            assert extra["nvme_dir"] == server.nvme_dir
            assert extra["local_lookup_socket"] == server.stats_socket
            assert extra["directory_addr"] == "127.0.0.1:18000"
            assert extra["hbm_frames"] == extra["dram_frames"] > 0 and extra["nvme_frames"] > 0
        elif system == "mooncake_p2p":
            assert config["kv_connector"] == "MooncakeConnector"
            assert extra == {"mooncake_protocol": "rdma", "device_name": server.gpu.rdma_device}
        elif system == "mooncake_store":
            assert config["kv_connector"] == "MooncakeStoreConnector"
            assert extra == {"load_async": True}
        else:
            assert config["kv_connector"] == "MultiConnector"
            p2p, store = extra["connectors"]
            assert p2p["kv_connector"] == "MooncakeConnector" and p2p["kv_role"] == role
            assert store["kv_connector"] == "MooncakeStoreConnector"
            assert store["kv_role"] == ("kv_both" if server.role == "prefill" else "kv_consumer")
            assert p2p["engine_id"] == store["engine_id"] == server.node.engine_id


def test_only_vericache_workers_resolve_the_overlay(tmp_path):
    overlay, stock = tmp_path / "overlay", tmp_path / "stock"
    overlay_alias = tmp_path / "overlay_alias"
    overlay_alias.symlink_to(overlay, target_is_directory=True)
    for package in (overlay, stock):
        (package / "vllm").mkdir(parents=True)
        (package / "vllm" / "__init__.py").write_text("")
    inherited = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (overlay_alias, stock))),
                     VLLM_ENABLE_V1_MULTIPROCESSING="0", PROMETHEUS_MULTIPROC_DIR="/inherited")

    def origin(env):
        result = subprocess.check_output(
            [sys.executable, "-c", "import vllm; print(vllm.__file__)"],
            cwd=tmp_path, env=env, text=True,
        )
        return Path(result.strip()).parent.parent

    for system in (*SYSTEMS, "cold"):
        env = serving_env(system, overlay, inherited, correctness=True)
        assert env["VLLM_ENABLE_V1_MULTIPROCESSING"] == env["VLLM_BATCH_INVARIANT"] == "1"
        assert "PROMETHEUS_MULTIPROC_DIR" not in env
        assert origin(env) == (overlay if system.startswith("vericache_") else stock)


def test_gpu_selection_respects_physical_ids_and_inherited_visibility(monkeypatch):
    args = configured_args("mooncake_p2p")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,2,7")
    assert select_gpus(args) == ([4], [2], {4: "4", 2: "2"})
    args.prefill_gpus, args.decode_gpus = [7], [4, 2]
    assert select_gpus(args) == ([7], [4, 2], {7: "7", 4: "4", 2: "2"})
    args.decode_gpus = [0]
    with pytest.raises(ValueError, match="outside CUDA_VISIBLE_DEVICES"):
        select_gpus(args)


def test_nvme_path_guard_catches_aliases(tmp_path):
    alias = tmp_path / "forbidden"
    alias.symlink_to("/data/nvme0", target_is_directory=True)
    with pytest.raises(ValueError, match="may not write"):
        writable_path(alias / "test")
    assert writable_path(tmp_path / "safe") == tmp_path / "safe"


def test_decode_hit_gate_checks_remote_sources_and_allows_only_decode_tail_compute():
    metrics = {
        'vllm:prompt_tokens_by_source_total{source="external_kv_transfer"}': 32,
        'vllm:prompt_tokens_by_source_total{source="local_compute"}': 2,
        'vllm:prompt_tokens_by_source_total{source="local_cache_hit"}': 0,
        "vllm:prompt_tokens_total": 34, "vllm:num_preemptions_total": 0,
    }
    assert decode_hit_check([metrics], 34, 32)["passed"]
    assert not decode_hit_check([dict(metrics, **{"vllm:num_preemptions_total": 1})], 34, 32)["passed"]
    assert not decode_hit_check([{"vllm:prompt_tokens_total": 34}], 34, 32)["passed"]
    metrics['vllm:prompt_tokens_by_source_total{source="local_compute"}'] += 16
    evidence = decode_hit_check([metrics], 34, 32)
    assert evidence["recomputed_prefix_tokens"] == 16 and not evidence["passed"]


def test_node_specs_accept_json_and_cli_forms():
    p = Node("http://localhost:8001/", 0, "p", "http://localhost:9001")
    d = Node("http://localhost:8002", 1, "d")
    assert parse_nodes(' [{"url":"http://localhost:8001","node_id":0,"engine_id":"p",'
                       '"bootstrap_addr":"http://localhost:9001"}]') == [p]
    assert parse_nodes("http://localhost:8002,1,d") == [d]


def test_abort_wave_requires_overlapping_router_load_and_calls_decode_rpc(tmp_path, monkeypatch):
    async def scenario():
        async with pd_cluster() as (mock, _, _, url, session):
            args = SimpleNamespace(timeout_s=5, served_model_name="model", unilateral_revoke=True,
                                   fault_poll_ms=2)
            victim_gate = mock.gates["prefill", "victim"] = Gate()
            control_gate = mock.gates["prefill", "control"] = Gate()
            loop = asyncio.get_running_loop()
            rpc_calls = []

            def revoke(decode, prefill_id, unilateral):
                rpc_calls.append((decode.node.node_id, prefill_id, unilateral))
                loop.call_soon_threadsafe(control_gate.release.set)
                return 0, 1

            async def named_probe(cluster, row, request_id):
                name = "victim" if request_id.startswith("abort-") else "control"
                async with aiohttp.ClientSession(headers={"X-Request-Id": request_id}) as tagged:
                    data = await request(tagged, url, name, row["prompt_token_ids"], stream=True,
                                         client_request_id=request_id)
                    return {"req_idx": row["req_idx"], "finished": data.endswith(b"[DONE]\n\n")}

            monkeypatch.setattr(run_pd_e2e, "revoke_writes", revoke)
            monkeypatch.setattr(run_pd_e2e, "tagged_probe", named_probe)
            with Cluster(args, tmp_path, {}) as cluster:
                cluster.router_url = url
                cluster.servers = build_topology([0, 1], [2, 3], H20_GPU_MAP, count(17000).__next__)
                event = {}
                result = await run_abort_wave(
                    cluster, session, {"req_idx": 0, "prompt_token_ids": [3] * 17},
                    [{"req_idx": 1, "prompt_token_ids": [4] * 17}], event,
                )
                await wait_event(victim_gate.cancelled)
                telemetry = await wait_for_stats(
                    session, url, lambda stat: stat["totals"].get("aborted") == 1,
                )
                assert rpc_calls == [(2, 0, True)]
                assert event["unilateral"] == 1 and event["client_cancelled"]
                assert event["concurrent_requests"] == 1
                assert result == [{"req_idx": 1, "finished": True}]
                assert_idle(telemetry)

    asyncio.run(scenario())


def test_benchmark_replays_both_frozen_destinations_via_router(tmp_path, monkeypatch):
    async def scenario():
        async with pd_cluster(4) as (mock, prefill, decodes, url, session):
            args = configured_args("mooncake_multi")
            args.warmup_requests = 1
            args.frozen_window = tmp_path / "frozen.jsonl"
            args.frozen_window.write_text("fixture\n")
            report = {}
            rows = [
                {"req_idx": i, "timestamp_ms": i * 10, "prompt_token_ids": [i + 1] * 9,
                 "dest_node": i % 2, "max_tokens": 2, "input_tokens": 9}
                for i in range(5)
            ]
            with Cluster(args, tmp_path, report) as cluster:
                cluster.router_url, cluster.prefill, cluster.decode = url, prefill, decodes

                async def snapshot(_, on_drained=None):
                    if on_drained:
                        on_drained(run_pd_e2e.time.perf_counter())
                    return {"hca": {"mlx5_1": {"port_xmit_bytes": len(mock.requests)}},
                            "nodes": [], "aux_metrics": {}}

                monkeypatch.setattr(cluster, "snapshot", snapshot)
                await benchmark(cluster, session, rows)
            assert report["completed"] == 4 and report["errors"] == 0
            assert report["output_tokens"] == 8 and report["req_per_s"] > 0
            assert report["ttft_sched_ms"]["p50"] > 0 and report["tpot_ms"]["p50"] > 0
            assert len(report["router_stats"]["requests"]) == 4
            assert report["delta"]["hca"]["mlx5_1"]["port_xmit_bytes"] == 8
            assert [r["trace_dest_node"] for r in report["requests"]] == [1, 0, 1, 0]
            assert [role for role, *_ in mock.requests].count("prefill") == len(rows)
            assert [role for role, *_ in mock.requests].count("decode") == len(rows)

    asyncio.run(scenario())
