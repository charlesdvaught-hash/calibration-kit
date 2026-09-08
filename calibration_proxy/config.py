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
    profiles_dir: Optional[str] = None
    log_path: Optional[str] = None
    log_dir: Optional[str] = None
    mode: str = "observe"  # observe | gate
    verbose: bool = True
    logprobs: bool = True
    top_logprobs: int = 20
    max_regenerations: int = 1
    regen_temp_bump: float = 0.2
    reanalyze_interval_s: int = 3600
    min_samples_for_reanalyze: int = 60
    min_failures_for_reanalyze: int = 10
    max_log_size_mb: int = 100
    feedback_enabled: bool = True
    dashboard_enabled: bool = True
    inject_notes: bool = False
    window_tasks: int = 0
    window_hours: int = 0
    reanalyze_at: Optional[str] = None  # e.g. "02:00" UTC/local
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
      CALIBRATION_KIT_PROXY_PROFILES_DIR
      CALIBRATION_KIT_PROXY_LOG
      CALIBRATION_KIT_PROXY_LOG_DIR
      CALIBRATION_KIT_PROXY_MODE
      CALIBRATION_KIT_PROXY_VERBOSE
      CALIBRATION_KIT_PROXY_TOP_LOGPROBS
      CALIBRATION_KIT_PROXY_MAX_REGENERATIONS
      CALIBRATION_KIT_PROXY_REGEN_TEMP_BUMP
      CALIBRATION_KIT_PROXY_REANALYZE_INTERVAL
      CALIBRATION_KIT_PROXY_MIN_SAMPLES
      CALIBRATION_KIT_PROXY_MIN_FAILURES
      CALIBRATION_KIT_PROXY_DASHBOARD
    """
    return ProxyConfig(
        upstream_url=env_or("CALIBRATION_KIT_PROXY_UPSTREAM", "http://127.0.0.1:8080"),
        listen_host=env_or("CALIBRATION_KIT_PROXY_HOST", "127.0.0.1"),
        listen_port=env_or("CALIBRATION_KIT_PROXY_PORT", 9090, int),
        profile_path=env_or("CALIBRATION_KIT_PROXY_PROFILE", None),
        profiles_dir=env_or("CALIBRATION_KIT_PROXY_PROFILES_DIR", None),
        log_path=env_or("CALIBRATION_KIT_PROXY_LOG", None),
        log_dir=env_or("CALIBRATION_KIT_PROXY_LOG_DIR", None),
        mode=env_or("CALIBRATION_KIT_PROXY_MODE", "observe"),
        verbose=env_or("CALIBRATION_KIT_PROXY_VERBOSE", True, bool),
        top_logprobs=env_or("CALIBRATION_KIT_PROXY_TOP_LOGPROBS", 20, int),
        max_regenerations=env_or("CALIBRATION_KIT_PROXY_MAX_REGENERATIONS", 1, int),
        regen_temp_bump=env_or("CALIBRATION_KIT_PROXY_REGEN_TEMP_BUMP", 0.2, float),
        reanalyze_interval_s=env_or("CALIBRATION_KIT_PROXY_REANALYZE_INTERVAL", 3600, int),
        min_samples_for_reanalyze=env_or("CALIBRATION_KIT_PROXY_MIN_SAMPLES", 60, int),
        min_failures_for_reanalyze=env_or("CALIBRATION_KIT_PROXY_MIN_FAILURES", 10, int),
        dashboard_enabled=env_or("CALIBRATION_KIT_PROXY_DASHBOARD", True, bool),
        inject_notes=env_or("CALIBRATION_KIT_PROXY_INJECT_NOTES", False, bool),
        window_tasks=env_or("CALIBRATION_KIT_PROXY_WINDOW_TASKS", 0, int),
        window_hours=env_or("CALIBRATION_KIT_PROXY_WINDOW_HOURS", 0, int),
        reanalyze_at=env_or("CALIBRATION_KIT_PROXY_REANALYZE_AT", None),
    )


def load_from_args(argv=None):
    import argparse
    cfg = load_from_env()
    p = argparse.ArgumentParser(description="Calibration proxy")
    p.add_argument("--upstream", default=cfg.upstream_url, help="Upstream OpenAI-compatible server URL")
    p.add_argument("--host", default=cfg.listen_host, help="Host to listen on")
    p.add_argument("--port", type=int, default=cfg.listen_port, help="Port to listen on")
    p.add_argument("--profile", default=cfg.profile_path, help="Profile JSON to load")
    p.add_argument("--profiles-dir", default=cfg.profiles_dir, help="Directory of profiles, auto-selected by model")
    p.add_argument("--log", default=cfg.log_path, help="Path to append-only request log")
    p.add_argument("--log-dir", default=cfg.log_dir, help="Directory for dated proxy logs")
    p.add_argument("--mode", choices=("observe", "gate"), default=cfg.mode)
    p.add_argument("--top-logprobs", type=int, default=cfg.top_logprobs)
    p.add_argument("--max-regenerations", type=int, default=cfg.max_regenerations,
                   help="Maximum regeneration attempts in gate mode (default 1)")
    p.add_argument("--regen-temp-bump", type=float, default=cfg.regen_temp_bump,
                   help="Temperature increase for regeneration (default 0.2)")
    p.add_argument("--no-dashboard", action="store_true", help="Disable the local dashboard")
    p.add_argument("--inject-notes", action="store_true",
                   help="Append a short calibration note to assistant message content")
    p.add_argument("--window-tasks", type=int, default=cfg.window_tasks,
                   help="Rolling window size in unique tasks for reanalysis (0 = all)")
    p.add_argument("--window-hours", type=int, default=cfg.window_hours,
                   help="Rolling window age in hours for reanalysis (0 = all)")
    p.add_argument("--reanalyze-at", default=cfg.reanalyze_at,
                   help="Nightly reanalysis time as HH:MM (e.g. 02:00). Disabled if not set.")
    args = p.parse_args(argv)
    cfg.upstream_url = args.upstream
    cfg.listen_host = args.host
    cfg.listen_port = args.port
    cfg.profile_path = args.profile
    cfg.profiles_dir = args.profiles_dir
    cfg.log_path = args.log
    cfg.log_dir = args.log_dir
    cfg.mode = args.mode
    cfg.top_logprobs = args.top_logprobs
    cfg.max_regenerations = args.max_regenerations
    cfg.regen_temp_bump = args.regen_temp_bump
    if args.no_dashboard:
        cfg.dashboard_enabled = False
    if args.inject_notes:
        cfg.inject_notes = True
    cfg.window_tasks = args.window_tasks
    cfg.window_hours = args.window_hours
    cfg.reanalyze_at = args.reanalyze_at
    return cfg
