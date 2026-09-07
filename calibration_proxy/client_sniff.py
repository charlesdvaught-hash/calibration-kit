# -*- coding: utf-8 -*-
"""Lightweight, non-invasive client/harness heuristics for telemetry.

These are used only for analytics and default config. The proxy never breaks
if a client is not recognized.
"""
from typing import Any, Dict, Optional


_KNOWN_UA = {
    "aider": "aider",
    "localharness": "localharness",
    "minisweagent": "mini-swe-agent",
    "openclaw": "openclaw",
    "opencode": "opencode",
    "continue": "continue",
    "openai": "openai-python",
    "litellm": "litellm",
    "ollama": "ollama",
}


def sniff(request_headers: Dict[str, Any], body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return a guess of which harness/app sent the request."""
    ua = (request_headers.get("User-Agent") or "").lower()
    for hint, name in _KNOWN_UA.items():
        if hint in ua:
            return {"user_agent": ua, "harness_guess": name, "method": "user-agent"}

    # LiteLLM / mini-swe-agent sometimes use a bare `api_base` and no UA.
    body = body or {}
    model = (body.get("model") or "").lower()
    if model.startswith("custom_llm_provider") or "litellm" in str(body.get("extra_body", {})).lower():
        return {"user_agent": ua, "harness_guess": "litellm", "method": "body"}

    return {"user_agent": ua, "harness_guess": None, "method": None}
