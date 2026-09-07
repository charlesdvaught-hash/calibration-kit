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


def analyze_log(log_path: str, output_path: str) -> str:
    """Run phase3_analyze on a proxy log and write a profile."""
    probe_results = _join_records(log_path)
    if not probe_results:
        raise RuntimeError("no labeled records found in log")
    n = len(probe_results)
    n_fail = sum(1 for r in probe_results if not r["ok"])
    if n_fail == 0:
        raise RuntimeError("no failing records — a signal cannot be found without any failures")
    model = (probe_results[0].get("model") or "learned").replace(":", "_")
    label = f"{model}_from_log"

    with contextlib.redirect_stdout(io.StringIO()):
        from _calibrate_pipeline import phase3_analyze
        profile = phase3_analyze(probe_results, [], label)

    # Add runtime metadata if missing.
    profile.setdefault("thinking_markers", [])
    profile.setdefault("structural_tokens", [])

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2, default=str)
    return output_path
