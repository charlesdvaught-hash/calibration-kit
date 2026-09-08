# -*- coding: utf-8 -*-
"""Offline re-analysis of a proxy log into a new profile.

This is the downtime half of the closed loop: take the JSONL the proxy has
recorded, join it with any feedback/outcome events, and run the kit's
phase3_analyze to see if a signal has emerged. If it has, the resulting
profile can be dropped into the profiles directory and used for gating.
"""
import contextlib
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, List

from calibration_proxy.feature_extract import detect_mode
from calibration_proxy.log_store import LogStore


def _join_records(path: str) -> List[Dict[str, Any]]:
    """Join request records with their outcomes, mirroring ProfileManager."""
    store = LogStore(path)
    requests = {}
    for r in store.iter_records():
        if r.get("event") == "outcome":
            continue
        requests[r.get("request_id")] = dict(r)
    for r in store.iter_records():
        if r.get("event") != "outcome":
            continue
        rid = r.get("request_id")
        req = requests.get(rid)
        if not req:
            continue
        out = r.get("outcome", {})
        ok = out.get("passed")
        if ok is None:
            thumbs = out.get("thumbs")
            if thumbs in ("up", True):
                ok = True
            elif thumbs in ("down", False):
                ok = False
        if ok is None:
            continue
        ent = req.get("entropy") or {}
        if not ent or ent.get("n_semantic", 0) <= 5:
            continue
        req["ok"] = bool(ok)
        req["error_type"] = out.get("error_type") or req.get("error_type")
        req["code"] = req.get("generation", "")
    return [r for r in requests.values() if "ok" in r]


def _record_mode(req: Dict[str, Any]) -> str:
    """'thinking' | 'nonthinking' — prefer the field stamped at log time,
    fall back to post-hoc detection for logs written before it existed."""
    stamped = req.get("generation_mode")
    if stamped in ("thinking", "nonthinking"):
        return stamped
    return detect_mode(req.get("entropy"))


def _analyze_group(records: List[Dict[str, Any]], label: str,
                   mode: str) -> Dict[str, Any]:
    """Run the pipeline's analysis on one mode partition."""
    with contextlib.redirect_stdout(io.StringIO()):
        from _calibrate_pipeline import phase3_analyze
        profile = phase3_analyze(records, [], label)

    # Add runtime metadata if missing.
    profile.setdefault("thinking_markers", [])
    profile.setdefault("structural_tokens", [])
    profile["generation_mode"] = mode
    profile.setdefault("config", {})["thinking"] = (mode == "thinking")
    profile["mode_note"] = (
        f"This profile was learned from {mode}-mode generations only. "
        "Thinking and non-thinking generations have different fingerprints; "
        "a profile built from one mode must not gate the other.")
    return profile


def analyze_log(log_path: str, output_path: str):
    """Run phase3_analyze on a proxy log and write profile(s).

    Thinking and non-thinking generations are never pooled into one
    profile — their fingerprints differ. If the log contains both modes,
    one profile is written per mode (`<stem>_thinking.json` /
    `<stem>_nonthinking.json`). Returns the list of paths written.
    """
    probe_results = _join_records(log_path)
    if not probe_results:
        raise RuntimeError("no labeled records found in log")

    by_mode = {}
    for r in probe_results:
        by_mode.setdefault(_record_mode(r), []).append(r)

    model = (probe_results[0].get("model") or "learned").replace(":", "_")

    # Require at least one labeled failure in a partition — a signal cannot
    # be found without any. A mode partition with no failures is skipped
    # rather than contaminating the other mode's profile.
    out_paths = []
    for mode, recs in sorted(by_mode.items()):
        n_fail = sum(1 for r in recs if not r["ok"])
        if n_fail == 0:
            if len(by_mode) == 1:
                raise RuntimeError(
                    "no failing records — a signal cannot be found without any failures")
            continue
        label = f"{model}_{mode}_from_log"
        profile = _analyze_group(recs, label, mode)
        if len(by_mode) > 1:
            stem, dot, ext = output_path.rpartition(".")
            path = f"{stem}_{mode}.{ext}" if dot else f"{output_path}_{mode}"
        else:
            path = output_path
        with open(path, "w", encoding="utf-8") as f:
            json.dump(profile, f, indent=2, default=str)
        out_paths.append(path)

    if not out_paths:
        raise RuntimeError("no failing records — a signal cannot be found without any failures")
    return out_paths
