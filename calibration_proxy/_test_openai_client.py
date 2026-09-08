# -*- coding: utf-8 -*-
"""Client-tolerance smoke test: openai-python talking to the proxy.

Goal: prove a real OpenAI SDK client can point `base_url` at the proxy,
ignore the extra `calibration` field, and send feedback for the closed loop.
"""
import asyncio
import json
import tempfile
from pathlib import Path

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from calibration_proxy.config import ProxyConfig
from calibration_proxy.proxy import ProxyApp


async def _models(request):
    return web.json_response({"data": [{"id": "fixture-model"}]})


async def _chat(request):
    body = await request.json()
    if body.get("stream"):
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
        out = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
        return web.Response(body=out, content_type="text/event-stream")
    with open("research/fixtures/chat_logprobs_test.json", encoding="utf-8-sig") as f:
        data = json.load(f)
    data["model"] = "fixture-model"
    data["choices"][0]["message"]["content"] = "def fib(n): return n if n < 2 else fib(n-1)+fib(n-2)"
    return web.json_response(data)


async def _test_openai_client():
    from openai import AsyncOpenAI

    mock = web.Application()
    mock.router.add_get("/v1/models", _models)
    mock.router.add_post("/v1/chat/completions", _chat)
    mock_server = TestServer(mock)

    with tempfile.TemporaryDirectory() as tmp:
        log_path = str(Path(tmp) / "proxy.jsonl")
        async with mock_server:
            cfg = ProxyConfig(
                upstream_url=str(mock_server.make_url("")).rstrip("/"),
                profiles_dir=None,
                profile_path="examples/qwen60_profile.json",
                listen_port=0,
                log_path=log_path,
            )
            proxy_app = ProxyApp(cfg)
            app = proxy_app.build_app()
            client = TestClient(TestServer(app))
            async with client:
                base = f"http://{client.host}:{client.port}/v1"
                openai_client = AsyncOpenAI(
                    api_key="unused",
                    base_url=base,
                    timeout=30.0,
                )

                completion = await openai_client.chat.completions.create(
                    model="fixture-model",
                    messages=[{"role": "user", "content": "write fib"}],
                    max_tokens=64,
                    extra_headers={"X-Calibration-Task-Id": "task-001"},
                )

                # The SDK must deliver the assistant message.
                content = completion.choices[0].message.content
                assert content, "message content missing"
                # It must not choke on the extra calibration field.
                assert not hasattr(completion, "calibration"), "SDK parsed unknown field"

                request_id = completion.id

                # Feedback via plain HTTP so we don't depend on SDK route support.
                async with aiohttp.ClientSession() as s:
                    async with s.post(
                        f"{base}/calibration/feedback",
                        json={
                            "request_id": request_id,
                            "passed": False,
                            "error_type": "syntax",
                        },
                    ) as fb:
                        fb_json = await fb.json()
                        assert fb_json.get("status") == "ok"

                records = list(proxy_app.store.iter_records())
                chat_records = [r for r in records if r.get("event") == "chat_completion"]
                outcome_records = [r for r in records if r.get("event") == "outcome"]
                assert chat_records, "chat request not logged"
                assert chat_records[-1].get("task_id") == "task-001"
                assert outcome_records, "feedback not logged"
                assert outcome_records[-1]["outcome"]["passed"] is False

    print(f"OpenAI SDK client tolerated proxy response. request_id: {request_id}")


async def _test_openai_streaming():
    from openai import AsyncOpenAI

    mock = web.Application()
    mock.router.add_get("/v1/models", _models)
    mock.router.add_post("/v1/chat/completions", _chat)
    mock_server = TestServer(mock)

    with tempfile.TemporaryDirectory() as tmp:
        log_path = str(Path(tmp) / "proxy.jsonl")
        async with mock_server:
            cfg = ProxyConfig(
                upstream_url=str(mock_server.make_url("")).rstrip("/"),
                profiles_dir=None,
                profile_path="examples/qwen60_profile.json",
                listen_port=0,
                log_path=log_path,
            )
            proxy_app = ProxyApp(cfg)
            app = proxy_app.build_app()
            client = TestClient(TestServer(app))
            async with client:
                base = f"http://{client.host}:{client.port}/v1"
                openai_client = AsyncOpenAI(
                    api_key="unused",
                    base_url=base,
                    timeout=30.0,
                )

                stream = await openai_client.chat.completions.create(
                    model="fixture-model",
                    messages=[{"role": "user", "content": "hi"}],
                    stream=True,
                    max_tokens=5,
                )
                text_parts = []
                async for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content:
                        text_parts.append(chunk.choices[0].delta.content)
                assert "Hello" in "".join(text_parts)

                # Verify the final SSE calibration event was written to the log.
                records = list(proxy_app.store.iter_records())
                stream_records = [r for r in records if r.get("event") == "chat_completion_stream"]
                assert stream_records
                assert stream_records[-1].get("verdict")
                request_id = stream_records[-1]["request_id"]

    print(f"OpenAI SDK streaming tolerated proxy. request_id: {request_id}")


if __name__ == "__main__":
    asyncio.run(_test_openai_client())
    asyncio.run(_test_openai_streaming())
