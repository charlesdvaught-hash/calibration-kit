# -*- coding: utf-8 -*-
"""Verify the proxy handles tool-call responses without crashing."""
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
    data = {
        "id": "chatcmpl-tool",
        "object": "chat.completion",
        "created": 1,
        "model": body.get("model", "fixture-model"),
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "run_tests",
                        "arguments": '{"command": "pytest test_fib.py"}',
                    },
                }],
            },
            "finish_reason": "tool_calls",
            "logprobs": {
                "content": [
                    {"token": "{", "logprob": -0.1, "top_logprobs": []},
                ] * 30,
            },
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 30, "total_tokens": 40},
    }
    return web.json_response(data)


async def _test_tool_calls():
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
        proxy_app = ProxyApp(cfg)
        app = proxy_app.build_app()
        client = TestClient(TestServer(app))
        async with client:
            resp = await client.post("/v1/chat/completions", json={
                "model": "fixture-model",
                "messages": [{"role": "user", "content": "test the file"}],
                "tools": [{
                    "type": "function",
                    "function": {"name": "run_tests", "parameters": {"type": "object"}},
                }],
            })
            assert resp.status == 200
            data = await resp.json()
            choice = data["choices"][0]
            assert "calibration" in choice
            assert "tool_calls" in choice["message"]
            # Log record must reflect the tool-call generation string.
            records = list(proxy_app.store.iter_records())
            chat = [r for r in records if r.get("event") == "chat_completion"][-1]
            assert "run_tests" in (chat.get("calibration") or {}).get("generation", "")
    print("tool calls: ok")


if __name__ == "__main__":
    asyncio.run(_test_tool_calls())
