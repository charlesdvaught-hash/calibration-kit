# -*- coding: utf-8 -*-
"""Proxy configuration — env vars and CLI flags."""
import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ProxyConfig:
    upstream_url: str = "http://127.0.0.1:8080"
    listen_host: str = "127.0.0.1"
    listen_port: int = 9090
    profile_path: Optional[str] = None
    log_path: Optional[str] = None
    mode: str = "observe"  # observe | gate
    verbose: bool = True
    logprobs: bool = True
    top_logprobs: int = 20
    reanalyze_interval_s: int = 3600
    min_samples_for_reanalyze: int = 60
    max_log_size_mb: int = 100
    feedback_enabled: bool = True
    dashboard_enabled: bool = True
    task_id_header: str = "X-Calibration-Task-Id"
    feedback_header: str = "X-Calibration-Feedback"


def env_or(name, default, type_fn=str):
    """Read an env var, with optional type conversion."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    if type_fn is bool:
        return raw.lower() in ("1", "true", "yes", "on")
    return type_fn(raw)


def load_from_env():
    """Build a config from environment variables.

    Recognized variables:
      CALIBRATION_KIT_PROXY_UPSTREAM
      CALIBRATION_KIT_PROXY_HOST
      CALIBRATION_KIT_PROXY_PORT
      CALIBRATION_KIT_PROXY_PROFILE
      CALIBRATION_KIT_PROXY_LOG
      CALIBRATION_KIT_PROXY_MODE
      CALIBRATION_KIT_PROXY_VERBOSE
      CALIBRATION_KIT_PROXY_TOP_LOGPROBS
      CALIBRATION_KIT_PROXY_REANALYZE_INTERVAL
      CALIBRATION_KIT_PROXY_MIN_SAMPLES
      CALIBRATION_KIT_PROXY_DASHBOARD
    """
    return ProxyConfig(
        upstream_url=env_or("CALIBRATION_KIT_PROXY_UPSTREAM", "http://127.0.0.1:8080"),
        listen_host=env_or("CALIBRATION_KIT_PROXY_HOST", "127.0.0.1"),
        listen_port=env_or("CALIBRATION_KIT_PROXY_PORT", 9090, int),
        profile_path=env_or("CALIBRATION_KIT_PROXY_PROFILE", None),
        log_path=env_or("CALIBRATION_KIT_PROXY_LOG", None),
        mode=env_or("CALIBRATION_KIT_PROXY_MODE", "observe"),
        verbose=env_or("CALIBRATION_KIT_PROXY_VERBOSE", True, bool),
        top_logprobs=env_or("CALIBRATION_KIT_PROXY_TOP_LOGPROBS", 20, int),
        reanalyze_interval_s=env_or("CALIBRATION_KIT_PROXY_REANALYZE_INTERVAL", 3600, int),
        min_samples_for_reanalyze=env_or("CALIBRATION_KIT_PROXY_MIN_SAMPLES", 60, int),
        dashboard_enabled=env_or("CALIBRATION_KIT_PROXY_DASHBOARD", True, bool),
    )


def load_from_args(argv=None):
    import argparse
    cfg = load_from_env()
    p = argparse.ArgumentParser(description="Calibration proxy")
    p.add_argument("--upstream", default=cfg.upstream_url, help="Upstream OpenAI-compatible server URL")
    p.add_argument("--host", default=cfg.listen_host, help="Host to listen on")
    p.add_argument("--port", type=int, default=cfg.listen_port, help="Port to listen on")
    p.add_argument("--profile", default=cfg.profile_path, help="Profile JSON to load")
    p.add_argument("--log", default=cfg.log_path, help="Path to append-only request log")
    p.add_argument("--mode", choices=("observe", "gate"), default=cfg.mode)
    p.add_argument("--top-logprobs", type=int, default=cfg.top_logprobs)
    p.add_argument("--no-dashboard", action="store_true", help="Disable the local dashboard")
    args = p.parse_args(argv)
    cfg.upstream_url = args.upstream
    cfg.listen_host = args.host
    cfg.listen_port = args.port
    cfg.profile_path = args.profile
    cfg.log_path = args.log
    cfg.mode = args.mode
    cfg.top_logprobs = args.top_logprobs
    if args.no_dashboard:
        cfg.dashboard_enabled = False
    return cfg
