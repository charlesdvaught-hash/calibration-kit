# -*- coding: utf-8 -*-
"""Test gate mode: a `likely_wrong` response triggers a regeneration."""
import asyncio
import json
import math
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from calibration_proxy.config import ProxyConfig
from calibration_proxy.proxy import ProxyApp


def _make_fine_response():
    """Build a low-entropy chat completion that the qwen60 rule calls fine."""
    n = 10
    content = "a" * n
    logprobs_content = []
    for i, _ in enumerate(content):
        token = "a" if i < n - 1 else "b"
        top = [
            {"token": token, "logprob": 0.0},
            {"token": "x", "logprob": -10.0},
        ]
        logprobs_content.append({"token": token, "logprob": 0.0,
                                  "top_logprobs": top})
    return {
        "id": "chatcmpl-fine",
        "object": "chat.completion",
        "created": 2,
        "model": "fixture-model",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
            "logprobs": {"content": logprobs_content},
        }],
        "usage": {"prompt_tokens": 5, "completion_tokens": n},
    }


async def _test_gate():
    calls = []

    async def _models(request):
        return web.json_response({"data": [{"id": "fixture-model"}]})

    async def _chat(request):
        body = await request.json()
        # Ignore the backend-probe chat calls; they have tiny max_tokens.
        if body.get("max_tokens") == 3:
            return web.json_response(_make_fine_response())
        calls.append(body)
        if len(calls) == 1:
            with open("research/fixtures/chat_logprobs_test.json", encoding="utf-8-sig") as f:
                data = json.load(f)
            data["model"] = "fixture-model"
            return web.json_response(data)
        return web.json_response(_make_fine_response())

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
            mode="gate",
            max_regenerations=1,
            regen_temp_bump=0.2,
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
            choice = data["choices"][0]
            calibration = choice.get("calibration")
            print("final verdict:", calibration.get("verdict"))
            print("regenerated:", calibration.get("regenerated"))
            print("regeneration_count:", calibration.get("regeneration_count"))
            print("temperature calls:", [c.get("temperature") for c in calls])
            print("seed calls:", [c.get("seed") for c in calls])
            assert len(calls) == 2, "gate should have made exactly 2 upstream calls"
            assert calls[1].get("temperature") == calls[0].get("temperature", 0.6) + 0.2
            assert calibration.get("verdict") == "probably_fine"
            assert calibration.get("regenerated") is True
            assert calibration.get("regeneration_count") == 1


if __name__ == "__main__":
    asyncio.run(_test_gate())
