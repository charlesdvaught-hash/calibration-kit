# -*- coding: utf-8 -*-
"""Check that the proxy emits a final SSE calibration event."""
import asyncio
import json
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from calibration_proxy.config import ProxyConfig
from calibration_proxy.proxy import ProxyApp


async def _models(request):
    return web.json_response({"data": [{"id": "fixture-model"}]})


async def _chat(request):
    chunk = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "fixture-model",
        "choices": [{
            "index": 0,
            "delta": {"role": "assistant", "content": "Hello"},
            "logprobs": {
                "content": [
                    {"token": "Hello", "logprob": -0.1,
                     "top_logprobs": [{"token": "Hello", "logprob": -0.1}] * 20},
                ],
            },
        }],
    }
    body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
    return web.Response(body=body, content_type="text/event-stream")


async def _test_stream_event():
    mock = web.Application()
    mock.router.add_get("/v1/models", _models)
    mock.router.add_post("/v1/chat/completions", _chat)
    mock_server = TestServer(mock)
    async with mock_server:
        cfg = ProxyConfig(
            upstream_url=str(mock_server.make_url("")).rstrip("/"),
            profile_path="examples/qwen60_profile.json",
            listen_port=0,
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
            text = await resp.text()
            assert "event: calibration" in text, "final calibration event missing"
            assert "X-Calibration-Stream-Lookup" in resp.headers
    print("stream event: ok")


if __name__ == "__main__":
    asyncio.run(_test_stream_event())
