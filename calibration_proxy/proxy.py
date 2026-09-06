# -*- coding: utf-8 -*-
"""OpenAI-compatible calibration proxy."""
import asyncio
import json
import time
import uuid
from typing import Any, Dict, Optional

import aiohttp
from aiohttp import web

from calibration_proxy.config import ProxyConfig
from calibration_proxy.feature_extract import from_logprobs
from calibration_proxy.verdict import VerdictEvaluator
from calibration_proxy.log_store import LogStore
from calibration_proxy.profile_manager import ProfileManager
from calibration_proxy.backend_probe import BackendProbe
from calibration_proxy.client_sniff import sniff


class ProxyApp:
    """HTTP proxy that forwards OpenAI requests and scores responses."""

    def __init__(self, config: ProxyConfig):
        self.cfg = config
        self.session: Optional[aiohttp.ClientSession] = None
        self.store = LogStore(config.log_path, config.max_log_size_mb)
        self.evaluator = (VerdictEvaluator(config.profile_path)
                          if config.profile_path else None)
        self.profile_manager = (ProfileManager(
            self.store, config.profile_path,
            min_samples_for_refresh=config.min_samples_for_reanalyze,
            refresh_interval_s=config.reanalyze_interval_s)
            if config.profile_path else None)
        self.probe = BackendProbe(config.upstream_url)
        self.info: Optional[Dict[str, Any]] = None
        self._stream_parsers: Dict[str, "_StreamParser"] = {}

    async def _start(self, _app: web.Application):
        self.session = aiohttp.ClientSession(
            headers={"Accept": "application/json"},
        )
        try:
            self.info = await self.probe.probe(self.session)
        except Exception as e:
            self.info = {"reachable": False, "error": str(e)}

    async def _stop(self, _app: web.Application):
        if self.session:
            await self.session.close()
        if self.profile_manager:
            self.profile_manager.close()

    def build_app(self) -> web.Application:
        app = web.Application(client_max_size=50 * 1024 * 1024)
        app.on_startup.append(self._start)
        app.on_cleanup.append(self._stop)
        app.router.add_get("/", self.dashboard)
        app.router.add_get("/health", self.health)
        app.router.add_get("/v1/models", self.proxy_models)
        app.router.add_post("/v1/chat/completions", self.chat_completions)
        app.router.add_post("/v1/calibration/feedback", self.feedback)
        app.router.add_post("/v1/calibration/thumbs", self.thumbs)
        app.router.add_get("/v1/calibration/history", self.history)
        app.router.add_get("/v1/calibration/status", self.status)
        return app

    async def dashboard(self, request: web.Request) -> web.Response:
        recent = self.store.last_n(10)
        return web.json_response({
            "status": "ok",
            "mode": self.cfg.mode,
            "upstream": self.info,
            "recent_requests": [r.get("request_id") for r in recent],
        })

    async def health(self, request: web.Request) -> web.Response:
        return web.json_response({
            "status": "ok",
            "upstream_reachable": self.info and self.info.get("reachable"),
            "logprobs": self.info and self.info.get("logprobs"),
        })

    async def status(self, request: web.Request) -> web.Response:
        return web.json_response({
            "mode": self.cfg.mode,
            "upstream": self.info,
            "profile": (self.profile_manager.active_profile().get("model_label")
                        if self.profile_manager else None),
        })

    async def proxy_models(self, request: web.Request) -> web.Response:
        if not self.session:
            return web.json_response({"error": "not started"}, status=503)
        async with self.session.get(
            f"{self.cfg.upstream_url}/v1/models"
        ) as resp:
            body = await resp.text()
            return web.Response(
                body=body,
                status=resp.status,
                content_type=resp.headers.get("Content-Type", "application/json"),
            )

    async def _maybe_refresh(self):
        if self.profile_manager:
            try:
                await self.profile_manager.maybe_refresh(asyncio.get_event_loop())
            except Exception:
                pass

    def _request_id(self, request: web.Request) -> str:
        return (request.headers.get("X-Calibration-Request-Id") or
                request.headers.get("X-Request-Id") or
                str(uuid.uuid4()))

    def _task_id(self, request: web.Request, body: Dict[str, Any]) -> Optional[str]:
        return (request.headers.get(self.cfg.task_id_header) or
                request.headers.get("X-Calibration-Task-Id") or
                body.get("task_id"))

    def _client_verbose(self, request: web.Request) -> bool:
        h = request.headers.get("X-Calibration-Verbose")
        if h is not None:
            return h.lower() in ("1", "true", "yes")
        return self.cfg.verbose

    def _effective_top_logprobs(self, body: Dict[str, Any]) -> int:
        cap = self.info.get("top_logprobs_cap") if self.info else 0
        cap = cap or 20
        user = body.get("top_logprobs", self.cfg.top_logprobs)
        return min(user, cap, 20)

    async def chat_completions(self, request: web.Request) -> web.Response:
        if not self.session:
            return web.json_response({"error": "not started"}, status=503)

        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "invalid JSON"}, status=400)

        request_id = self._request_id(request)
        task_id = self._task_id(request, body)
        verbose = self._client_verbose(request)
        sniff_info = sniff(dict(request.headers), body)

        # Inject logprobs unless the client disabled them.
        injected = False
        if self.cfg.logprobs and self.info and self.info.get("logprobs"):
            body["logprobs"] = True
            body["top_logprobs"] = self._effective_top_logprobs(body)
            injected = True

        start = time.time()
        upstream_headers = {"Content-Type": "application/json"}
        auth = request.headers.get("Authorization")
        if auth:
            upstream_headers["Authorization"] = auth

        if body.get("stream"):
            return await self._stream_chat(request, body, request_id, task_id,
                                           sniff_info, injected, start)

        async with self.session.post(
            f"{self.cfg.upstream_url}/v1/chat/completions",
            json=body,
            headers=upstream_headers,
        ) as resp:
            try:
                data = await resp.json()
            except Exception:
                text = await resp.text()
                return web.Response(body=text, status=resp.status,
                                    content_type=resp.headers.get("Content-Type"))

            if resp.status != 200:
                return web.json_response(data, status=resp.status)

            choice = data.get("choices", [{}])[0]
            logprobs = choice.get("logprobs") or {}
            content = logprobs.get("content") or []
            generation = (choice.get("message", {}).get("content") or "")

            calibration = self._calibrate(content, generation)
            if verbose and calibration:
                choice["calibration"] = calibration

            record = {
                "event": "chat_completion",
                "request_id": request_id,
                "task_id": task_id,
                "model": body.get("model"),
                "generation_config": {
                    "temperature": body.get("temperature"),
                    "top_p": body.get("top_p"),
                    "max_tokens": body.get("max_tokens"),
                },
                "injected_logprobs": injected,
                "top_logprobs": body.get("top_logprobs"),
                "latency_ms": round((time.time() - start) * 1000, 2),
                "entropy": calibration.get("_entropy") if calibration else None,
                "verdict": calibration.get("verdict") if calibration else None,
                "harness_guess": sniff_info.get("harness_guess"),
                "upstream_backend": (self.info or {}).get("selected_model"),
                "calibration": calibration,
            }
            self.store.append(record)
            asyncio.create_task(self._maybe_refresh())

            return web.json_response(data)

    async def _stream_chat(self, request, body, request_id, task_id, sniff_info,
                           injected, start):
        if not self.session:
            return web.json_response({"error": "not started"}, status=503)

        logprobs_buffer: List[Dict[str, Any]] = []
        generation_parts: List[str] = []

        async with self.session.post(
            f"{self.cfg.upstream_url}/v1/chat/completions",
            json=body,
            headers={"Content-Type": "application/json",
                     "Accept": "text/event-stream"},
        ) as resp:
            if resp.status != 200:
                text = await resp.text()
                return web.Response(body=text, status=resp.status,
                                    content_type=resp.headers.get("Content-Type"))

            response = web.StreamResponse(status=200)
            response.headers["Content-Type"] = "text/event-stream"
            response.headers["Cache-Control"] = "no-cache"
            response.headers["X-Calibration-Request-Id"] = request_id
            await response.prepare(request)

            async for chunk in resp.content.iter_any():
                await response.write(chunk)
                # Best-effort logprob accumulation without blocking the stream.
                try:
                    text = chunk.decode("utf-8", errors="ignore")
                    for line in text.split("\n"):
                        if line.startswith("data:"):
                            data_part = line[len("data:"):].strip()
                            if data_part == "[DONE]":
                                continue
                            if data_part:
                                ev = json.loads(data_part)
                                deltas = (ev.get("choices") or [{}])[0].get("delta", {})
                                content_delta = deltas.get("content") or ""
                                if content_delta:
                                    generation_parts.append(content_delta)
                                lp = ev.get("choices", [{}])[0].get("logprobs")
                                if lp:
                                    for tok in (lp.get("content") or []):
                                        logprobs_buffer.append(tok)
                except Exception:
                    pass

            await response.write_eof()

        generation = "".join(generation_parts)
        calibration = self._calibrate(logprobs_buffer, generation)
        record = {
            "event": "chat_completion_stream",
            "request_id": request_id,
            "task_id": task_id,
            "model": body.get("model"),
            "injected_logprobs": injected,
            "top_logprobs": body.get("top_logprobs"),
            "latency_ms": round((time.time() - start) * 1000, 2),
            "entropy": calibration.get("_entropy") if calibration else None,
            "verdict": calibration.get("verdict") if calibration else None,
            "harness_guess": sniff_info.get("harness_guess"),
            "upstream_backend": (self.info or {}).get("selected_model"),
            "calibration": calibration,
        }
        self.store.append(record)
        asyncio.create_task(self._maybe_refresh())

        # For streaming we do not attach calibration to the SSE body.
        return response

    def _calibrate(self, logprobs_content: list, generation: str) -> Dict[str, Any]:
        """Compute features and verdict; return calibration payload."""
        entropy = from_logprobs(
            logprobs_content,
            topk=self.cfg.top_logprobs,
            thinking_markers=self._thinking_markers(),
        )
        if not self.profile_manager:
            return {"verdict": "no_signal", "reason": "no profile",
                    "_entropy": entropy}
        verdict = self.profile_manager.evaluate(entropy)
        verdict["_entropy"] = entropy
        return verdict

    def _thinking_markers(self) -> set:
        return (self.profile_manager.thinking_markers()
                if self.profile_manager else set())

    async def feedback(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "invalid JSON"}, status=400)
        rid = body.get("request_id")
        if not rid:
            return web.json_response({"error": "missing request_id"}, status=400)
        self.store.add_outcome(rid, {
            "type": body.get("type", "feedback"),
            "passed": body.get("passed"),
            "thumbs": body.get("thumbs"),
            "error_type": body.get("error_type"),
            "test_results": body.get("test_results"),
            "notes": body.get("notes"),
        })
        return web.json_response({"status": "ok", "request_id": rid})

    async def thumbs(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "invalid JSON"}, status=400)
        rid = body.get("request_id")
        if not rid:
            return web.json_response({"error": "missing request_id"}, status=400)
        self.store.add_outcome(rid, {
            "type": "thumbs",
            "thumbs": body.get("thumbs"),
        })
        return web.json_response({"status": "ok", "request_id": rid})

    async def history(self, request: web.Request) -> web.Response:
        n = int(request.query.get("n", "50"))
        return web.json_response(self.store.last_n(n))

    def run(self):
        app = self.build_app()
        web.run_app(app, host=self.cfg.listen_host, port=self.cfg.listen_port)


def main(argv=None):
    from calibration_proxy.config import load_from_args
    cfg = load_from_args(argv)
    ProxyApp(cfg).run()


if __name__ == "__main__":
    main()
