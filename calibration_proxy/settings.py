# -*- coding: utf-8 -*-
"""Persistent user settings for the calibration proxy.

Reads from (in order of priority):
  1. Environment variable CALIBRATION_KIT_CONFIG (a JSON file path)
  2. ./calibration-kit.json in the current working directory
  3. ~/.config/calibration-kit/settings.json

The file can be hand-edited or updated with `calibrate.py config --set key value`.
"""
import json
import os
import platform
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

from calibration_proxy.config import ProxyConfig


_DEFAULTS = {
    "upstream_url": "http://127.0.0.1:8080",
    "listen_host": "127.0.0.1",
    "listen_port": 9090,
    "profiles_dir": None,
    "log_dir": None,
    "mode": "observe",
    "verbose": True,
    "logprobs": True,
    "top_logprobs": 20,
    "max_regenerations": 1,
    "regen_temp_bump": 0.2,
    "reanalyze_interval_s": 3600,
    "min_samples_for_reanalyze": 60,
    "min_failures_for_reanalyze": 10,
    "max_log_size_mb": 100,
    "feedback_enabled": True,
    "dashboard_enabled": True,
    "inject_notes": False,
    "window_tasks": 0,
    "window_hours": 0,
    "reanalyze_at": None,
}


def _default_config_path() -> Path:
    """Default user config path, cross-platform."""
    if platform.system() == "Windows":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "calibration-kit" / "settings.json"


def _resolve_config_path(explicit: Optional[str] = None) -> Path:
    """Find the active settings file."""
    if explicit:
        return Path(explicit)
    env = os.environ.get("CALIBRATION_KIT_CONFIG")
    if env:
        return Path(env)
    cwd = Path.cwd() / "calibration-kit.json"
    if cwd.exists():
        return cwd
    return _default_config_path()


def load_settings(path: Optional[str] = None) -> Dict[str, Any]:
    """Load user settings, merging with defaults."""
    cfg_path = _resolve_config_path(path)
    settings = dict(_DEFAULTS)
    if cfg_path.exists():
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                settings.update(loaded)
        except (json.JSONDecodeError, OSError):
            pass
    return settings


def save_settings(settings: Dict[str, Any], path: Optional[str] = None) -> Path:
    """Save settings to the resolved config file."""
    cfg_path = _resolve_config_path(path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2, sort_keys=True)
    return cfg_path


def init_settings(path: Optional[str] = None) -> Path:
    """Write a default settings file if it doesn't exist."""
    cfg_path = _resolve_config_path(path)
    if not cfg_path.exists():
        return save_settings(dict(_DEFAULTS), path)
    return cfg_path


def settings_to_proxy_config(settings: Dict[str, Any]) -> ProxyConfig:
    """Convert a settings dict into a ProxyConfig."""
    kw = {k: v for k, v in asdict(ProxyConfig()).items()}
    for key in kw:
        if key in settings:
            kw[key] = settings[key]
    return ProxyConfig(**kw)


def proxy_config_from_settings(path: Optional[str] = None) -> ProxyConfig:
    """Load settings and return a ProxyConfig."""
    settings = load_settings(path)
    return settings_to_proxy_config(settings)
