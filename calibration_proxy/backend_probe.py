# -*- coding: utf-8 -*-
"""Probe an upstream OpenAI-compatible server and report what it can do."""
import asyncio
import json
from typing import Any, Dict, Optional

import aiohttp


class BackendProbe:
    """Discover logprobs, top_logprobs cap, and streaming support."""

    # Common local OpenAI-compatible endpoints to try if the primary is down.
    COMMON_ENDPOINTS = [
        "http://127.0.0.1:8080",   # llama-server default
        "http://127.0.0.1:1234",   # LM Studio default
        "http://127.0.0.1:11434",  # Ollama OpenAI-compatible endpoint
        "http://127.0.0.1:8000",   # vLLM default
        "http://127.0.0.1:5000",   # generic fallback
    ]

    def __init__(self, upstream_url: str, model: Optional[str] = None,
                 timeout: int = 30, fallback_urls: Optional[list] = None):
        self.upstream_url = upstream_url.rstrip("/")
        self.model = model
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        self.fallback_urls = fallback_urls or []
        self.info: Optional[Dict[str, Any]] = None

    async def probe(self, session: aiohttp.ClientSession) -> Dict[str, Any]:
        """Return capability information, or a degraded report on failure.

        Tries the primary URL first, then any configured fallbacks, then the
        common local endpoints.
        """
        urls = [self.upstream_url] + self.fallback_urls + self.COMMON_ENDPOINTS
        last_error = None
        for url in urls:
            info = await self._probe_one(session, url)
            if info.get("reachable"):
                self.info = info
                return info
            last_error = info.get("error")
        # Return the last failed report with a summary error.
        info["error"] = f"no backend reachable. Last error: {last_error}"
        self.info = info
        return info

        return info

    async def _probe_one(self, session: aiohttp.ClientSession,
                         url: str) -> Dict[str, Any]:
        """Probe a single upstream URL and return a capability report."""
        info = {
            "url": url,
            "reachable": False,
            "logprobs": False,
            "top_logprobs_cap": 0,
            "streaming": False,
            "models": [],
            "selected_model": None,
            "error": None,
        }

        # Try to discover the model name.
        try:
            async with session.get(
                f"{url}/v1/models",
                timeout=self.timeout,
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    info["models"] = [m.get("id") for m in data.get("data", [])]
                    if not self.model and info["models"]:
                        self.model = info["models"][0]
        except Exception as e:
            info["error"] = f"/v1/models probe failed: {e}"
            return info

        selected = self.model or "local-model"
        info["selected_model"] = selected

        # Probe logprobs support with a tiny chat completion.
        payload = {
            "model": selected,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 3,
            "logprobs": True,
            "top_logprobs": 20,
            "temperature": 0.0,
        }
        try:
            async with session.post(
                f"{url}/v1/chat/completions",
                json=payload,
                timeout=self.timeout,
            ) as resp:
                info["reachable"] = True
                if resp.status == 200:
                    data = await resp.json()
                    choice = data.get("choices", [{}])[0]
                    lp = choice.get("logprobs") or {}
                    content = lp.get("content") or []
                    if content:
                        info["logprobs"] = True
                        top = content[0].get("top_logprobs") or []
                        info["top_logprobs_cap"] = len(top)
                    else:
                        info["logprobs"] = False
                else:
                    try:
                        err = await resp.text()
                        info["error"] = f"logprobs probe HTTP {resp.status}: {err[:200]}"
                    except Exception:
                        info["error"] = f"logprobs probe HTTP {resp.status}"
        except Exception as e:
            info["error"] = f"logprobs probe failed: {e}"
            return info

        # Probe streaming.
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
        try:
            async with session.post(
                f"{url}/v1/chat/completions",
                json=payload,
                timeout=self.timeout,
            ) as resp:
                if resp.status == 200:
                    info["streaming"] = True
        except Exception as e:
            info["streaming"] = False
            info.setdefault("error", f"streaming probe failed: {e}")

        return info
