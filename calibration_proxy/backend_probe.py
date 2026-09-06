# -*- coding: utf-8 -*-
"""Probe an upstream OpenAI-compatible server and report what it can do."""
import asyncio
import json
from typing import Any, Dict, Optional

import aiohttp


class BackendProbe:
    """Discover logprobs, top_logprobs cap, and streaming support."""

    def __init__(self, upstream_url: str, model: Optional[str] = None,
                 timeout: int = 30):
        self.upstream_url = upstream_url.rstrip("/")
        self.model = model
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        self.info: Optional[Dict[str, Any]] = None

    async def probe(self, session: aiohttp.ClientSession) -> Dict[str, Any]:
        """Return capability information, or a degraded report on failure."""
        info = {
            "url": self.upstream_url,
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
                f"{self.upstream_url}/v1/models",
                timeout=self.timeout,
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    info["models"] = [m.get("id") for m in data.get("data", [])]
                    if not self.model and info["models"]:
                        self.model = info["models"][0]
        except Exception as e:
            info["error"] = f"/v1/models probe failed: {e}"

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
                f"{self.upstream_url}/v1/chat/completions",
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

        # Probe streaming.
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
        try:
            async with session.post(
                f"{self.upstream_url}/v1/chat/completions",
                json=payload,
                timeout=self.timeout,
            ) as resp:
                if resp.status == 200:
                    info["streaming"] = True
        except Exception as e:
            info["streaming"] = False
            info.setdefault("error", f"streaming probe failed: {e}")

        self.info = info
        return info
