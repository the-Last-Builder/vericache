#!/usr/bin/env python3
"""Connector-independent OpenAI proxy for disaggregated vLLM serving."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import dataclass
import json
import time
from typing import Any
from uuid import uuid4

import aiohttp
from aiohttp import web
from yarl import URL

from trace_tokens import prefix_block_keys


@dataclass(frozen=True)
class Node:
    url: str
    node_id: int
    engine_id: str
    bootstrap_addr: str | None = None

    def __post_init__(self) -> None:
        url = URL(self.url)
        if url.scheme not in ("http", "https") or not url.host:
            raise ValueError(f"Invalid HTTP node URL: {self.url}")
        if type(self.node_id) is not int or not 0 <= self.node_id < 1 << 64:
            raise ValueError("node_id must be a uint64 integer")
        if not isinstance(self.engine_id, str) or not self.engine_id:
            raise ValueError("engine_id must be a nonempty string")
        object.__setattr__(self, "url", self.url.rstrip("/"))


@dataclass
class Load:
    requests: int = 0
    tokens: int = 0

    def reserve(self, tokens: int) -> None:
        self.requests += 1
        self.tokens += tokens

    def release(self, tokens: int) -> None:
        self.requests -= 1
        self.tokens -= tokens


PrefixKey = tuple[str, str, bytes]


class PrefixIndex:
    def __init__(self, node_ids: list[int], capacity: int):
        self.capacity = capacity
        self.lru: dict[int, OrderedDict[PrefixKey, None]] = {
            node_id: OrderedDict() for node_id in node_ids
        }
        self.locations: dict[PrefixKey, set[int]] = defaultdict(set)

    def matches(self, keys: list[PrefixKey]) -> Counter:
        lengths: Counter = Counter()
        for i, key in enumerate(keys):
            for node_id in self.locations.get(key, ()):
                if lengths[node_id] == i:
                    lengths[node_id] += 1
        return lengths

    def record(self, node_id: int, keys: list[PrefixKey]) -> None:
        cache = self.lru[node_id]
        for key in keys:
            cache[key] = None
            cache.move_to_end(key)
            self.locations[key].add(node_id)
            if len(cache) > self.capacity:
                evicted, _ = cache.popitem(last=False)
                locations = self.locations[evicted]
                locations.remove(node_id)
                if not locations:
                    del self.locations[evicted]


@dataclass
class RequestStats:
    transfer_id: str
    client_request_id: str | None
    prefill_node_id: int
    decode_node_id: int
    prompt_tokens: int
    predicted_prefix_hit_tokens: int
    start_s: float
    phase: str = "prefill"
    decode_start_s: float | None = None
    first_token_s: float | None = None
    last_token_s: float | None = None
    completion_tokens: int = 0
    output_tokens_estimated: bool = False
    ttft_prefill_ms: float | None = None
    status: str = "error"

    def as_json(self, end_s: float | None = None) -> dict:
        return {
            "transfer_id": self.transfer_id,
            "client_request_id": self.client_request_id,
            "prefill_node_id": self.prefill_node_id,
            "decode_node_id": self.decode_node_id,
            "prompt_tokens": self.prompt_tokens,
            "predicted_prefix_hit_tokens": self.predicted_prefix_hit_tokens,
            "phase": self.phase,
            "status": self.status if end_s is not None else "active",
            "prefill_ms": self.ttft_prefill_ms if self.ttft_prefill_ms is not None
            else elapsed_ms(self.start_s, end_s),
            "ttft_prefill_ms": self.ttft_prefill_ms,
            "decode_ms": elapsed_ms(self.decode_start_s, end_s),
            "e2e_ms": elapsed_ms(self.start_s, end_s),
            "ttft_ms": elapsed_ms(self.start_s, self.first_token_s),
            "tpot_ms": (
                elapsed_ms(self.first_token_s, self.last_token_s) / (self.completion_tokens - 1)
                if self.completion_tokens > 1 and self.last_token_s is not None else None
            ),
            "output_tokens": self.completion_tokens,
            "output_tokens_estimated": self.output_tokens_estimated,
        }


def elapsed_ms(start: float | None, end: float | None) -> float | None:
    return (end - start) * 1000 if start is not None and end is not None else None


class StreamStats:
    """Observe complete SSE events while relaying the original bytes."""

    def __init__(self, stats: RequestStats):
        self.stats = stats
        self.pending = b""
        self.data_lines: list[bytes] = []
        self.done = False
        self.error = False
        self.token_ids_seen = 0
        self.unmeasured_events = 0

    def feed(self, chunk: bytes, now: float) -> None:
        *lines, self.pending = (self.pending + chunk).split(b"\n")
        for raw_line in lines:
            line = raw_line.removesuffix(b"\r")
            if line.startswith(b"data:"):
                self.data_lines.append(line[5:].lstrip(b" "))
            elif not line and self.data_lines:
                self.event(b"\n".join(self.data_lines), now)
                self.data_lines.clear()

    def event(self, data: bytes, now: float) -> None:
        if data == b"[DONE]":
            self.done = True
            return
        try:
            event = json.loads(data)
        except (UnicodeError, ValueError):
            self.error = True
            return
        if not isinstance(event, dict) or event.get("error") or event.get("object") == "error":
            self.error = True
            return
        for choice in event.get("choices") or ():
            token_ids = choice.get("token_ids") or ()
            delta = choice.get("delta") or {}
            if token_ids or choice.get("text") or any(
                delta.get(key) for key in ("content", "reasoning", "reasoning_content",
                                           "tool_calls", "function_call")
            ):
                if self.stats.first_token_s is None:
                    self.stats.first_token_s = now
                self.stats.last_token_s = now
                self.token_ids_seen += len(token_ids)
                self.unmeasured_events += not token_ids
                self.stats.completion_tokens = self.token_ids_seen + self.unmeasured_events
                self.stats.output_tokens_estimated = self.unmeasured_events > 0
        usage = event.get("usage") or {}
        if type(usage.get("completion_tokens")) is int:
            self.stats.completion_tokens = usage["completion_tokens"]
            self.stats.output_tokens_estimated = False


class PDRouter:
    def __init__(
        self, prefill: list[Node], decode: list[Node], *, routing_policy: str = "mooncake",
        block_size: int = 16, prefill_overload_tokens: int = 8192,
        prefix_cache_blocks: int = 8192, default_output_tokens: int = 16,
        history_size: int = 10000, timeout_s: float = 300,
    ):
        if not prefill or not decode or any(not node.bootstrap_addr for node in prefill):
            raise ValueError("Provide at least one Prefill (with bootstrap_addr) and one Decode node")
        ids = [node.node_id for node in prefill + decode]
        if len(set(ids)) != len(ids):
            raise ValueError("Node IDs must be globally unique")
        if routing_policy not in ("mooncake", "round_robin"):
            raise ValueError(f"Unknown routing policy: {routing_policy}")
        if min(block_size, prefill_overload_tokens, default_output_tokens, history_size,
               timeout_s) <= 0 or prefix_cache_blocks < 0:
            raise ValueError("Invalid routing limits")
        self.prefill = sorted(prefill, key=lambda node: node.node_id)
        self.decode = sorted(decode, key=lambda node: node.node_id)
        self.routing_policy = routing_policy
        self.block_size = block_size
        self.overload = prefill_overload_tokens
        self.default_output_tokens = default_output_tokens
        self.timeout_s = timeout_s
        self.prefix = PrefixIndex([node.node_id for node in prefill], prefix_cache_blocks)
        self.loads = {node_id: Load() for node_id in ids}
        self.active: dict[str, RequestStats] = {}
        self.history: deque[dict] = deque(maxlen=history_size)
        self.totals: Counter = Counter()
        self.routed: Counter = Counter()
        self.sequence = 0
        self.session: aiohttp.ClientSession

    async def client(self, app: web.Application):
        async with aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=0),
            timeout=aiohttp.ClientTimeout(total=self.timeout_s),
        ) as session:
            self.session = session
            yield

    def route(self, keys: list[PrefixKey]) -> tuple[Node, Node, int]:
        matches = self.prefix.matches(keys)
        if self.routing_policy == "round_robin":
            p = self.prefill[self.sequence % len(self.prefill)]
            d = self.decode[self.sequence % len(self.decode)]
            self.sequence += 1
        else:
            def load_key(node: Node) -> tuple[int, int, int]:
                load = self.loads[node.node_id]
                return load.tokens, load.requests, node.node_id

            available_hits = [
                node for node in self.prefill
                if matches[node.node_id] and self.loads[node.node_id].tokens < self.overload
            ]
            if available_hits:
                p = min(available_hits, key=lambda node: (-matches[node.node_id], *load_key(node)))
            else:
                p = min(self.prefill, key=load_key)
            d = min(self.decode, key=lambda node: (
                self.loads[node.node_id].requests, self.loads[node.node_id].tokens, node.node_id,
            ))
        return p, d, matches[p.node_id] * self.block_size

    async def tokenize(self, endpoint: str, payload: dict, headers: dict) -> list[int]:
        prompt = payload.get("prompt")
        if endpoint == "/v1/completions":
            if isinstance(prompt, list) and prompt and all(type(value) is int for value in prompt):
                truncate = payload.get("truncate_prompt_tokens")
                return prompt[-truncate:] if type(truncate) is int and truncate > 0 else prompt
            if not isinstance(prompt, str):
                raise BadRequest("Pass a text prompt or one list of token IDs per request")
        elif not isinstance(payload.get("messages"), list):
            raise BadRequest("messages must be a list")
        fields = (
            "model", "prompt", "messages", "add_special_tokens", "add_generation_prompt",
            "continue_final_message", "chat_template", "chat_template_kwargs", "media_io_kwargs",
            "mm_processor_kwargs", "tools",
        )
        tokenize_payload = {key: payload[key] for key in fields if key in payload}
        async with self.session.post(
            self.prefill[0].url + "/tokenize", json=tokenize_payload,
            headers=headers, allow_redirects=False,
        ) as response:
            if response.status != 200:
                raise UpstreamError(await relay_response(response))
            tokens = (await response.json()).get("tokens")
        if not isinstance(tokens, list) or not all(type(value) is int for value in tokens):
            raise ValueError("Invalid /tokenize response")
        truncate = payload.get("truncate_prompt_tokens")
        return tokens[-truncate:] if type(truncate) is int and truncate > 0 else tokens

    async def complete(self, request: web.Request) -> web.StreamResponse:
        start = time.perf_counter()
        stats = None
        response = None
        p_load, d_load = None, None
        try:
            try:
                payload = await request.json()
            except (ValueError, UnicodeError) as exc:
                raise BadRequest("Expected a JSON object") from exc
            if not isinstance(payload, dict):
                raise BadRequest("Expected a JSON object")
            output_tokens = payload.get("max_completion_tokens")
            if output_tokens is None:
                output_tokens = payload.get("max_tokens")
            if output_tokens is None:
                output_tokens = self.default_output_tokens
            if type(output_tokens) is not int or output_tokens < 0:
                raise BadRequest("max_tokens or max_completion_tokens must be a nonnegative integer")

            transfer_id = f"xfer-{uuid4().hex}"
            headers = {"X-Request-Id": transfer_id}
            if "Authorization" in request.headers:
                headers["Authorization"] = request.headers["Authorization"]
            tokens = await self.tokenize(request.path, payload, headers)
            namespace = str(payload.get("model", "")), str(payload.get("cache_salt", ""))
            keys = [(*namespace, key) for key in prefix_block_keys(tokens, self.block_size)]
            p, d, hit = self.route(keys)
            p_load, d_load = self.loads[p.node_id], self.loads[d.node_id]
            decode_tokens = len(tokens) + output_tokens
            p_load.reserve(len(tokens))
            # Reserve Decode during Prefill so simultaneous long prefills spread out.
            d_load.reserve(decode_tokens)
            stats = RequestStats(transfer_id, request.headers.get("X-Request-Id"),
                                 p.node_id, d.node_id, len(tokens), hit, start)
            self.active[transfer_id] = stats
            self.routed["prefill", p.node_id] += 1
            self.routed["decode", d.node_id] += 1
            self.totals["predicted_prefix_hit_tokens"] += hit

            prefill_payload = dict(payload, max_tokens=1, stream=False, n=1)
            for field in ("stream_options", "min_tokens"):
                prefill_payload.pop(field, None)
            if "max_completion_tokens" in payload:
                prefill_payload["max_completion_tokens"] = 1
            prefill_payload["kv_transfer_params"] = {
                "do_remote_decode": True, "do_remote_prefill": False,
                "transfer_id": transfer_id, "target_decode_node_id": d.node_id,
                "decode_node_id": d.node_id,
            }
            prefill_start = time.perf_counter()
            async with self.session.post(
                p.url + request.path, json=prefill_payload, headers=headers, allow_redirects=False,
            ) as prefill:
                if prefill.status != 200:
                    raise UpstreamError(await relay_response(prefill))
                prefill_body = await prefill.json()
            stats.ttft_prefill_ms = elapsed_ms(prefill_start, time.perf_counter())
            extra = prefill_body.get("kv_transfer_params")
            if extra is not None and not isinstance(extra, dict):
                raise ValueError("Invalid Prefill kv_transfer_params")
            if prefill_body.get("error") or prefill_body.get("object") == "error":
                raise ValueError("Prefill returned an error")
            self.prefix.record(p.node_id, keys)
            p_load.release(len(tokens))
            p_load = None

            decode_payload = dict(payload, kv_transfer_params={
                **(extra or {}),
                "do_remote_prefill": True, "do_remote_decode": False,
                "transfer_id": transfer_id, "remote_engine_id": p.engine_id,
                "remote_bootstrap_addr": p.bootstrap_addr, "source_prefill_node_id": p.node_id,
            })
            stats.phase = "decode"
            stats.decode_start_s = time.perf_counter()
            async with self.session.post(
                d.url + request.path, json=decode_payload, headers=headers, allow_redirects=False,
            ) as decode:
                if decode.status != 200:
                    raise UpstreamError(await relay_response(decode))
                if not payload.get("stream"):
                    response = await relay_response(decode)
                    body = json.loads(response.body)
                    if body.get("error") or body.get("object") == "error":
                        raise UpstreamError(response)
                    stats.completion_tokens = (body.get("usage") or {}).get("completion_tokens", 0)
                    if stats.completion_tokens == 1:
                        stats.first_token_s = stats.last_token_s = time.perf_counter()
                    stats.status = "ok"
                    return response
                response = web.StreamResponse(headers=response_headers(decode))
                await response.prepare(request)
                stream = StreamStats(stats)
                async for chunk in decode.content.iter_any():
                    stream.feed(chunk, time.perf_counter())
                    await response.write(chunk)
                    if stream.done:
                        break
                await response.write_eof()
                stats.status = "ok" if stream.done and not stream.error else "error"
                return response
        except (asyncio.CancelledError, ConnectionResetError):
            if stats:
                stats.status = "aborted"
            raise
        except BadRequest as exc:
            return error_response(str(exc), 400)
        except UpstreamError as exc:
            return exc.response
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, AttributeError) as exc:
            if response is not None and response.prepared:
                if request.transport is not None:
                    request.transport.close()
                return response
            return error_response(f"Upstream {type(exc).__name__}: {exc}",
                                  504 if isinstance(exc, asyncio.TimeoutError) else 502)
        finally:
            if p_load is not None:
                p_load.release(len(tokens))
            if d_load is not None:
                d_load.release(decode_tokens)
            if stats is not None:
                self.active.pop(stats.transfer_id)
                self.history.append(stats.as_json(time.perf_counter()))
                self.totals[stats.status] += 1

    def node_stats(self, nodes: list[Node], role: str) -> list[dict]:
        return [
            {
                "node_id": node.node_id,
                "active_requests": self.loads[node.node_id].requests,
                "inflight_prefill_tokens" if role == "prefill" else "estimated_active_kv_tokens":
                    self.loads[node.node_id].tokens,
                "routed_requests": self.routed[role, node.node_id],
                **({"prefix_blocks": len(self.prefix.lru[node.node_id])} if role == "prefill" else {}),
            }
            for node in nodes
        ]

    async def router_stats(self, request: web.Request) -> web.Response:
        return web.json_response({
            "routing_policy": self.routing_policy,
            "prefill": self.node_stats(self.prefill, "prefill"),
            "decode": self.node_stats(self.decode, "decode"),
            "totals": dict(self.totals),
            "active": [stats.as_json() for stats in self.active.values()],
            "requests": list(self.history) if request.query.get("history") != "0" else [],
        })

    async def metrics(self, request: web.Request) -> web.Response:
        lines = [
            f'pd_router_requests_total{{status="{status}"}} {self.totals[status]}'
            for status in ("ok", "error", "aborted")
        ]
        lines.append(f"pd_router_predicted_prefix_hit_tokens_total "
                     f"{self.totals['predicted_prefix_hit_tokens']}")
        for role, nodes in (("prefill", self.prefill), ("decode", self.decode)):
            for node in self.node_stats(nodes, role):
                labels = f'role="{role}",node_id="{node["node_id"]}"'
                for name, value in node.items():
                    if name != "node_id":
                        metric = "routed_requests_total" if name == "routed_requests" else name
                        lines.append(f"pd_router_{metric}{{{labels}}} {value}")
        return web.Response(text="\n".join(lines) + "\n", content_type="text/plain")


class BadRequest(Exception):
    pass


class UpstreamError(Exception):
    def __init__(self, response: web.Response):
        self.response = response


def error_response(message: str, status: int) -> web.Response:
    return web.json_response({"error": {
        "message": message,
        "type": "invalid_request_error" if status < 500 else "upstream_error",
    }}, status=status)


def response_headers(response: aiohttp.ClientResponse) -> dict:
    return {name: response.headers[name] for name in ("Content-Type", "X-Request-Id", "Retry-After")
            if name in response.headers}


async def relay_response(response: aiohttp.ClientResponse) -> web.Response:
    return web.Response(body=await response.read(), status=response.status,
                        headers=response_headers(response))


async def health(request: web.Request) -> web.Response:
    return web.json_response({"status": "ok"})


def create_app(prefill: list[Node], decode: list[Node], **settings: Any) -> web.Application:
    router = PDRouter(prefill, decode, **settings)
    app = web.Application(client_max_size=32 * 1024 * 1024)
    app.cleanup_ctx.append(router.client)
    app.add_routes([
        web.post("/v1/completions", router.complete),
        web.post("/v1/chat/completions", router.complete),
        web.get("/health", health),
        web.get("/metrics", router.metrics),
        web.get("/router_stats", router.router_stats),
    ])
    return app


def parse_nodes(spec: str) -> list[Node]:
    """Accept a JSON array or repeated URL,NODE_ID,ENGINE_ID[,BOOTSTRAP_ADDR] specs."""
    if spec.lstrip().startswith("["):
        return [Node(**item) for item in json.loads(spec)]
    url, node_id, engine_id, *bootstrap = spec.split(",")
    if len(bootstrap) > 1:
        raise ValueError("Expected URL,NODE_ID,ENGINE_ID[,BOOTSTRAP_ADDR]")
    return [Node(url, int(node_id), engine_id, bootstrap[0] if bootstrap else None)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefill-nodes", nargs="+", required=True)
    parser.add_argument("--decode-nodes", nargs="+", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--routing-policy", choices=("mooncake", "round_robin"), default="mooncake")
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--prefill-overload-tokens", type=int, default=8192)
    parser.add_argument("--prefix-cache-blocks", type=int, default=8192)
    parser.add_argument("--default-output-tokens", type=int, default=16)
    parser.add_argument("--history-size", type=int, default=10000)
    parser.add_argument("--timeout-s", type=float, default=300)
    args = vars(parser.parse_args())
    host, port = args.pop("host"), args.pop("port")
    try:
        prefill = [node for spec in args.pop("prefill_nodes") for node in parse_nodes(spec)]
        decode = [node for spec in args.pop("decode_nodes") for node in parse_nodes(spec)]
        app = create_app(prefill, decode, **args)
    except (ValueError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    web.run_app(app, host=host, port=port, handler_cancellation=True)


if __name__ == "__main__":
    main()
