# -*- coding: utf-8 -*-
"""End-to-end proxy test with a mock upstream, run via `pytest` or directly."""
import asyncio
import json
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from calibration_proxy.config import ProxyConfig
from calibration_proxy.proxy import ProxyApp


async def _models(request):
    return web.json_response({"data": [{"id": "fixture-model"}]})


async def _chat(request):
    body = await request.json()
    if body.get("stream"):
        return web.Response(
            body="data: {\"id\":\"chatcmpl-test\",\"object\":\"chat.completion.chunk\","
                 "\"created\":1,\"model\":\"fixture-model\",\"choices\":"
                 "[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hello\"}}]}\n\n"
                 "data: [DONE]\n\n",
            content_type="text/event-stream",
        )
    with open("research/fixtures/chat_logprobs_test.json", encoding="utf-8-sig") as f:
        data = json.load(f)
    data["model"] = "fixture-model"
    return web.json_response(data)


async def _test_non_streaming():
    mock = web.Application()
    mock.router.add_get("/v1/models", _models)
    mock.router.add_post("/v1/chat/completions", _chat)
    mock_server = TestServer(mock)
    async with mock_server:
        cfg = ProxyConfig(
            upstream_url=str(mock_server.make_url("")).rstrip("/"),
            profile_path="examples/qwen60_profile.json",
            listen_port=0,
            log_path=None,
        )
        app = ProxyApp(cfg).build_app()
        client = TestClient(TestServer(app))
        async with client:
            resp = await client.post("/v1/chat/completions", json={
                "model": "fixture-model",
                "messages": [{"role": "user", "content": "write fib"}],
                "max_tokens": 64,
            })
            assert resp.status == 200
            assert "X-Calibration-Verdict" in resp.headers
            assert resp.headers["X-Calibration-Request-Id"]
            data = await resp.json()
            choice = data["choices"][0]
            assert "calibration" in choice
            print("calibration:", choice["calibration"]["verdict"])

            rid = resp.headers["X-Calibration-Request-Id"]
            lookup = await client.get(f"/v1/calibration/request/{rid}")
            assert lookup.status == 200
            rec = await lookup.json()
            assert rec["request_id"] == rid


async def _test_streaming():
    mock = web.Application()
    mock.router.add_get("/v1/models", _models)
    mock.router.add_post("/v1/chat/completions", _chat)
    mock_server = TestServer(mock)
    async with mock_server:
        cfg = ProxyConfig(
            upstream_url=str(mock_server.make_url("")).rstrip("/"),
            profile_path="examples/qwen60_profile.json",
            listen_port=0,
            log_path=None,
        )
        app = ProxyApp(cfg).build_app()
        client = TestClient(TestServer(app))
        async with client:
            resp = await client.post("/v1/chat/completions", json={
                "model": "fixture-model",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "max_tokens": 5,
            })
            assert resp.status == 200
            assert "X-Calibration-Stream-Lookup" in resp.headers
            assert "X-Calibration-Request-Id" in resp.headers
            text = await resp.text()
            assert "data:" in text


if __name__ == "__main__":
    print("non-streaming:")
    asyncio.run(_test_non_streaming())
    print("\nstreaming:")
    asyncio.run(_test_streaming())
