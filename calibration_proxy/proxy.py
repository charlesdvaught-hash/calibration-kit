# -*- coding: utf-8 -*-
"""OpenAI-compatible calibration proxy."""
import asyncio
import json
import time
import uuid
from typing import Any, Dict, List, Optional

import aiohttp
from aiohttp import web

from calibration_proxy.config import ProxyConfig
from calibration_proxy.feature_extract import detect_mode, from_logprobs
from calibration_proxy.log_store import LogStore
from calibration_proxy.profile_manager import ProfileManager
from calibration_proxy.backend_probe import BackendProbe
from calibration_proxy.client_sniff import sniff


class _UpstreamError(Exception):
    """Raised when the upstream returns a non-200 status."""
    def __init__(self, status: int, body: str, content_type: Optional[str]):
        self.status = status
        self.body = body
        self.content_type = content_type or "text/plain"

    def as_response(self) -> web.Response:
        return web.Response(body=self.body, status=self.status,
                            content_type=self.content_type)


class ProxyApp:
    """HTTP proxy that forwards OpenAI requests and scores responses."""

    def __init__(self, config: ProxyConfig):
        self.cfg = config
        self.session: Optional[aiohttp.ClientSession] = None
        log_path = config.log_path
        if not log_path and config.log_dir:
            import datetime
            fname = f"proxy_{datetime.date.today().isoformat()}.jsonl"
            log_path = str(Path(config.log_dir) / fname)
        self.store = LogStore(log_path, config.max_log_size_mb)
        self._profile_managers: Dict[str, ProfileManager] = {}
        self._default_manager: Optional[ProfileManager] = None
        if config.profile_path and not config.profiles_dir:
            self._default_manager = ProfileManager(
                self.store, config.profile_path,
                min_samples_for_refresh=config.min_samples_for_reanalyze,
                min_failures_for_refresh=config.min_failures_for_reanalyze,
                refresh_interval_s=config.reanalyze_interval_s,
                window_tasks=config.window_tasks,
                window_hours=config.window_hours)
        self.probe = BackendProbe(config.upstream_url)
        self.info: Optional[Dict[str, Any]] = None
        self._stream_parsers: Dict[str, "_StreamParser"] = {}

    def _get_profile_manager(self, model_id: Optional[str]) -> Optional[ProfileManager]:
        """Return the right ProfileManager for the current upstream model."""
        if not model_id:
            return self._default_manager
        if self._default_manager and not self.cfg.profiles_dir:
            return self._default_manager
        if not self.cfg.profiles_dir:
            return None
        # Normalize and cache.
        key = model_id.lower()
        if key not in self._profile_managers:
            pm = ProfileManager.load_for(
                model_id, self.cfg.profiles_dir, self.store,
                min_samples_for_refresh=self.cfg.min_samples_for_reanalyze,
                min_failures_for_refresh=self.cfg.min_failures_for_reanalyze,
                refresh_interval_s=self.cfg.reanalyze_interval_s,
                window_tasks=self.cfg.window_tasks,
                window_hours=self.cfg.window_hours)
            if pm:
                self._profile_managers[key] = pm
        return self._profile_managers.get(key)

    async def _start(self, _app: web.Application):
        self.session = aiohttp.ClientSession(
            headers={"Accept": "application/json"},
        )
        try:
            self.info = await self.probe.probe(self.session)
        except Exception as e:
            self.info = {"reachable": False, "error": str(e)}
        # If the probe auto-discovered a fallback, forward requests there.
        if self.info and self.info.get("url"):
            self.cfg.upstream_url = self.info["url"]
        if self.cfg.reanalyze_at:
            asyncio.create_task(self._nightly_refresh_loop())

    async def _nightly_refresh_loop(self):
        """Trigger a profile refresh every night at reanalyze_at HH:MM."""
        from datetime import datetime, time as dtime, timedelta
        while True:
            try:
                now = datetime.now()
                hh, mm = self.cfg.reanalyze_at.split(":")
                target = datetime.combine(now.date(), dtime(int(hh), int(mm)))
                if target <= now:
                    target = datetime.combine(
                        now.date() + timedelta(days=1),
                        dtime(int(hh), int(mm)))
                wait = (target - now).total_seconds()
                await asyncio.sleep(wait)
                for pm in list(self._profile_managers.values()):
                    await pm.maybe_refresh()
                if self._default_manager:
                    await self._default_manager.maybe_refresh()
            except asyncio.CancelledError:
                break
            except Exception:
                # The loop must never crash the proxy.
                await asyncio.sleep(3600)

    async def _stop(self, _app: web.Application):
        if self.session:
            await self.session.close()
        for pm in self._profile_managers.values():
            pm.close()
        if self._default_manager:
            self._default_manager.close()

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
        app.router.add_get("/v1/calibration/request/{request_id}", self.request_record)
        app.router.add_get("/v1/calibration/status", self.status)
        return app

    async def dashboard(self, request: web.Request) -> web.Response:
        recent = self.store.last_n(10)
        profiles = []
        for pm in self._profile_managers.values():
            prof = pm.active_profile() or {}
            profiles.append(prof.get("model_label") or prof.get("model_file"))
        if self._default_manager:
            prof = self._default_manager.active_profile() or {}
            profiles.append(prof.get("model_label") or prof.get("model_file"))
        return web.json_response({
            "status": "ok",
            "mode": self.cfg.mode,
            "profiles_dir": self.cfg.profiles_dir,
            "loaded_profiles": profiles,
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
        profiles = {}
        for model_id, pm in self._profile_managers.items():
            prof = pm.active_profile() or {}
            profiles[model_id] = (prof.get("model_label") or
                                  prof.get("model_file"))
        if self._default_manager:
            prof = self._default_manager.active_profile() or {}
            profiles["default"] = (prof.get("model_label") or
                                   prof.get("model_file"))
        return web.json_response({
            "mode": self.cfg.mode,
            "profiles_dir": self.cfg.profiles_dir,
            "profiles": profiles,
            "upstream": self.info,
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
        for pm in list(self._profile_managers.values()):
            try:
                await pm.maybe_refresh()
            except Exception:
                pass
        if self._default_manager:
            try:
                await self._default_manager.maybe_refresh()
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

    def _request_model_id(self, body: Dict[str, Any]) -> Optional[str]:
        return body.get("model") or (self.info or {}).get("selected_model")

    def _effective_top_logprobs(self, body: Dict[str, Any]) -> int:
        cap = self.info.get("top_logprobs_cap") if self.info else 0
        cap = cap or 20
        user = body.get("top_logprobs", self.cfg.top_logprobs)
        return min(user, cap, 20)

    async def _complete_once(self, body: Dict[str, Any],
                              headers: Dict[str, str]) -> Dict[str, Any]:
        """Send one non-streaming chat completion upstream and return JSON."""
        async with self.session.post(
            f"{self.cfg.upstream_url}/v1/chat/completions",
            json=body,
            headers=headers,
        ) as resp:
            if resp.status != 200:
                text = await resp.text()
                raise _UpstreamError(resp.status, text,
                                     resp.headers.get("Content-Type"))
            return await resp.json()

    def _regen_body(self, body: Dict[str, Any], attempt: int) -> Dict[str, Any]:
        """Create a slightly different generation request for a retry."""
        new = dict(body)
        new["stream"] = False
        temp = new.get("temperature")
        if temp is None:
            temp = 0.6
        new["temperature"] = min(temp + self.cfg.regen_temp_bump, 1.0)
        seed = new.get("seed")
        if seed is not None:
            new["seed"] = seed + attempt
        else:
            new["seed"] = attempt
        return new

    def _maybe_inject_note(self, choice: Dict[str, Any],
                           calibration: Dict[str, Any]) -> None:
        """Opt-in: append a short calibration note to the assistant content.

        This makes the verdict visible in clients that only show message text.
        """
        msg = choice.get("message") or {}
        content = msg.get("content")
        if not isinstance(content, str) or not content.strip():
            return
        verdict = calibration.get("verdict") or "no_signal"
        if verdict == "probably_fine":
            return
        intervention = calibration.get("recommended_intervention") or ""
        note = f"\n\n[calibration: {verdict}"
        if intervention:
            note += f"; recommended: {intervention}"
        note += "]"
        msg["content"] = content.rstrip() + note

    def _generation_text(self, choice: Dict[str, Any]) -> str:
        """Extract a calibration string from a choice, handling tool calls."""
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        if content:
            return content
        tool_calls = msg.get("tool_calls") or []
        parts = []
        for tc in tool_calls:
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            args = fn.get("arguments") or ""
            parts.append(f"{name}({args})")
        return "\n".join(parts) if parts else ""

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

        attempts: List[Dict[str, Any]] = []
        current_body = body
        regen_count = 0
        final_calibration = None

        while True:
            t0 = time.time()
            attempt_id = f"{request_id}-r{regen_count}" if regen_count else request_id
            try:
                data = await self._complete_once(current_body, upstream_headers)
            except _UpstreamError as e:
                return e.as_response()

            choice = data.get("choices", [{}])[0]
            logprobs = choice.get("logprobs") or {}
            content = logprobs.get("content") or []
            generation = self._generation_text(choice)
            model_id = self._request_model_id(current_body)
            calibration = self._calibrate(content, generation, model_id)

            attempts.append({
                "request_id": attempt_id,
                "regen_count": regen_count,
                "latency_ms": round((time.time() - t0) * 1000, 2),
                "verdict": calibration.get("verdict"),
                "entropy": calibration.get("_entropy"),
                "generation_config": {
                    "temperature": current_body.get("temperature"),
                    "top_p": current_body.get("top_p"),
                    "max_tokens": current_body.get("max_tokens"),
                    "seed": current_body.get("seed"),
                },
            })

            gate = (self.cfg.mode == "gate" and
                    calibration.get("verdict") == "likely_wrong" and
                    regen_count < self.cfg.max_regenerations)
            if gate:
                regen_count += 1
                current_body = self._regen_body(body, regen_count)
                continue

            final_calibration = calibration
            break

        if final_calibration and verbose:
            if regen_count:
                final_calibration["regenerated"] = True
                final_calibration["regeneration_count"] = regen_count
                final_calibration["regeneration_history"] = attempts
            choice["calibration"] = final_calibration
            if self.cfg.inject_notes:
                self._maybe_inject_note(choice, final_calibration)

        record = {
            "event": "chat_completion",
            "request_id": request_id,
            "task_id": task_id,
            "model": body.get("model"),
            "generation_config": attempts[0]["generation_config"] if attempts else {},
            "injected_logprobs": injected,
            "top_logprobs": body.get("top_logprobs"),
            "regenerated": regen_count > 0,
            "regeneration_count": regen_count,
            "latency_ms": round((time.time() - start) * 1000, 2),
            "entropy": (final_calibration.get("_entropy") if final_calibration
                        else None),
            # Thinking vs non-thinking generations have different fingerprints
            # — tag the mode now so reanalysis never pools them into one
            # profile. Detected from what the model emitted, not what was
            # requested.
            "generation_mode": detect_mode(
                final_calibration.get("_entropy") if final_calibration else None),
            "verdict": (final_calibration.get("verdict") if final_calibration
                       else None),
            "harness_guess": sniff_info.get("harness_guess"),
            "upstream_backend": (self.info or {}).get("selected_model"),
            "calibration": final_calibration,
            "regeneration_attempts": attempts,
        }
        self.store.append(record)
        asyncio.create_task(self._maybe_refresh())

        headers = {
            "X-Calibration-Request-Id": request_id,
            "X-Calibration-Verdict": (final_calibration or {}).get("verdict") or "no_signal",
            "X-Calibration-Regenerated": str(regen_count > 0).lower(),
            "X-Calibration-Model": str(body.get("model") or ""),
        }
        pm = self._get_profile_manager(model_id)
        if pm and pm.active_profile():
            prof = pm.active_profile()
            headers["X-Calibration-Profile"] = (prof.get("model_label") or
                                                prof.get("model_file") or "")
        if regen_count:
            headers["X-Calibration-Regeneration-Count"] = str(regen_count)
        if task_id:
            headers["X-Calibration-Task-Id"] = str(task_id)
        return web.json_response(data, headers=headers)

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
            if body.get("model"):
                response.headers["X-Calibration-Model"] = body["model"]
            if task_id:
                response.headers["X-Calibration-Task-Id"] = str(task_id)
            # A harness can poll this endpoint after the stream for the verdict.
            response.headers["X-Calibration-Stream-Lookup"] = f"/v1/calibration/request/{request_id}"
            await response.prepare(request)

            calibration_written = False

            async for chunk in resp.content.iter_any():
                # Best-effort logprob accumulation first, so the [DONE] event
                # includes the same chunk's tokens.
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

                done = b"[DONE]" in chunk
                if done and not calibration_written:
                    # Emit a final SSE calibration event before [DONE].
                    generation = "".join(generation_parts)
                    model_id = self._request_model_id(body)
                    cal = self._calibrate(logprobs_buffer, generation, model_id)
                    try:
                        cal_payload = json.dumps({
                            "request_id": request_id,
                            "task_id": task_id,
                            "verdict": cal.get("verdict") or "no_signal",
                            "signal": cal.get("signal"),
                            "recommended_intervention": cal.get("recommended_intervention"),
                            "regenerated": False,
                        })
                        await response.write(
                            f"\nevent: calibration\ndata: {cal_payload}\n\n".encode("utf-8"))
                        calibration_written = True
                    except Exception:
                        pass

                await response.write(chunk)

            await response.write_eof()

        generation = "".join(generation_parts)
        model_id = self._request_model_id(body)
        calibration = self._calibrate(logprobs_buffer, generation, model_id)
        record = {
            "event": "chat_completion_stream",
            "request_id": request_id,
            "task_id": task_id,
            "model": body.get("model"),
            "injected_logprobs": injected,
            "top_logprobs": body.get("top_logprobs"),
            "latency_ms": round((time.time() - start) * 1000, 2),
            "entropy": calibration.get("_entropy") if calibration else None,
            "generation_mode": detect_mode(
                calibration.get("_entropy") if calibration else None),
            "verdict": calibration.get("verdict") if calibration else None,
            "harness_guess": sniff_info.get("harness_guess"),
            "upstream_backend": (self.info or {}).get("selected_model"),
            "calibration": calibration,
        }
        self.store.append(record)
        asyncio.create_task(self._maybe_refresh())

        # For streaming we do not attach calibration to the SSE body.
        return response

    def _calibrate(self, logprobs_content: list, generation: str,
                   model_id: Optional[str] = None) -> Dict[str, Any]:
        """Compute features and verdict for the current model."""
        pm = self._get_profile_manager(model_id)
        entropy = from_logprobs(
            logprobs_content,
            topk=self.cfg.top_logprobs,
            thinking_markers=pm.thinking_markers() if pm else None,
            structural_tokens=pm.structural_tokens() if pm else None,
        )
        if not pm:
            return {"verdict": "no_signal", "reason": "no profile",
                    "_entropy": entropy, "generation": generation}
        verdict = pm.evaluate(entropy)
        verdict["_entropy"] = entropy
        verdict["generation"] = generation
        return verdict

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

    async def request_record(self, request: web.Request) -> web.Response:
        rid = request.match_info["request_id"]
        for r in self.store.iter_records():
            if r.get("request_id") == rid:
                return web.json_response(r)
        return web.json_response({"error": "not found"}, status=404)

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
