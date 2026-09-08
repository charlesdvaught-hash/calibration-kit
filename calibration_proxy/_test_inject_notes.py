# -*- coding: utf-8 -*-
"""Verify opt-in content injection appends a note for non-ok verdicts."""
import asyncio
import json
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from calibration_proxy.config import ProxyConfig
from calibration_proxy.proxy import ProxyApp


async def _models(request):
    return web.json_response({"data": [{"id": "fixture-model"}]})


async def _chat(request):
    with open("research/fixtures/chat_logprobs_test.json", encoding="utf-8-sig") as f:
        data = json.load(f)
    data["model"] = "fixture-model"
    data["choices"][0]["message"]["content"] = "def fib(n): return n"
    return web.json_response(data)


async def _test_inject_note():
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
            inject_notes=True,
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
            data = await resp.json()
            content = data["choices"][0]["message"]["content"]
            verdict = data["choices"][0]["calibration"]["verdict"]
            assert verdict == "likely_wrong", f"expected likely_wrong, got {verdict}"
            assert "[calibration: likely_wrong" in content, f"note missing: {content}"
    print("content injection: ok")


if __name__ == "__main__":
    asyncio.run(_test_inject_note())
