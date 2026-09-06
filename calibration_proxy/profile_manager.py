# -*- coding: utf-8 -*-
"""Load, refresh, and promote live calibration profiles.

The manager keeps one active profile for verdicts, a baseline for rollback, and a
scratch candidate. When enough new outcomes have been logged it rebuilds the
profile using the kit's own `phase3_analyze`, then promotes the candidate only if
it is no worse than the current active profile on held-out data.
"""
import contextlib
import io
import json
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from calibration_proxy.log_store import LogStore
from calibration_proxy.verdict import VerdictEvaluator


class ProfileManager:
    """Closed-loop profile keeper."""

    def __init__(
        self,
        store: LogStore,
        active_path: str,
        baseline_dir: Optional[str] = None,
        min_samples_for_refresh: int = 60,
        min_failures_for_refresh: int = 12,
        refresh_interval_s: int = 3600,
        thinking_markers: Optional[List[str]] = None,
    ):
        self.store = store
        self.active_path = Path(active_path)
        self.baseline_dir = (Path(baseline_dir) if baseline_dir
                             else self.active_path.parent / "profiles.bak")
        self.baseline_dir.mkdir(parents=True, exist_ok=True)
        self.min_samples = min_samples_for_refresh
        self.min_failures = min_failures_for_refresh
        self.refresh_interval_s = refresh_interval_s
        self.extra_thinking_markers = set(thinking_markers or [])
        self._evaluator: Optional[VerdictEvaluator] = None
        self._load_active()
        self._last_count = store.count_requests()
        self._last_refresh = 0.0
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="profile_refresh")
        self._refreshing = False

    def _load_active(self):
        if self.active_path.exists():
            self._evaluator = VerdictEvaluator(str(self.active_path))
        else:
            self._evaluator = None

    def _thinking_markers_for(self, profile: Dict[str, Any]) -> set:
        """Merge profile, constructor, and Qwen defaults."""
        out = set(self.extra_thinking_markers)
        if profile:
            markers = profile.get("thinking_markers") or profile.get("thinking_marker_tokens") or []
            if isinstance(markers, str):
                markers = [markers]
            out.update(markers)
        # Sensible fallback for Qwen thinking models.
        model = (profile or {}).get("model_label", "").lower()
        if "qwen" in model and not out:
            out.update(["\u003c\u002fthink\u003e", ""])
        return out

    def evaluate(self, entropy: Dict[str, Any]) -> Dict[str, Any]:
        if not self._evaluator:
            return {"verdict": "no_signal", "reason": "no active profile"}
        # Ensure think markers from the active profile are available.
        entropy["_thinking_markers"] = list(self._thinking_markers_for(self._evaluator.profile or {}))
        return self._evaluator.evaluate(entropy)

    def active_profile(self) -> Optional[Dict[str, Any]]:
        return self._evaluator.profile if self._evaluator else None

    def thinking_markers(self) -> set:
        return self._thinking_markers_for(self.active_profile() or {})

    def close(self):
        self._executor.shutdown(wait=True)

    async def maybe_refresh(self, loop):
        """Trigger a background re-analysis if enough new outcomes exist."""
        if self._refreshing:
            return
        now = time.time()
        if now - self._last_refresh < self.refresh_interval_s:
            return
        count = self.store.count_requests()
        if count - self._last_count < self.min_samples:
            return
        self._last_count = count
        self._refreshing = True
        try:
            await loop.run_in_executor(self._executor, self._refresh)
        finally:
            self._refreshing = False
            self._last_refresh = time.time()

    def _build_probe_results(self) -> List[Dict[str, Any]]:
        """Join request records with their outcomes for re-analysis."""
        requests = {}
        for r in self.store.iter_records():
            if r.get("event") == "outcome":
                continue
            requests[r.get("request_id")] = dict(r)
        for r in self.store.iter_records():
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
                if thumbs == "up" or thumbs is True:
                    ok = True
                elif thumbs == "down" or thumbs is False:
                    ok = False
            if ok is None:
                continue
            ent = req.get("entropy") or {}
            if not ent or ent.get("n_semantic", 0) <= 5:
                continue
            req["ok"] = bool(ok)
            req["error_type"] = out.get("error_type") or req.get("error_type")
        return [r for r in requests.values() if "ok" in r]

    def _refresh(self):
        """Synchronous worker: rebuild candidate and compare to active."""
        try:
            probe_results = self._build_probe_results()
            n = len(probe_results)
            n_fail = sum(1 for r in probe_results if not r["ok"])
            if n < self.min_samples or n_fail < self.min_failures:
                return

            active = self.active_profile() or {}
            model_label = active.get("model_label") or "live-update"

            with contextlib.redirect_stdout(io.StringIO()):
                from _calibrate_pipeline import phase3_analyze
                candidate = phase3_analyze(probe_results, [], model_label)

            candidate["thinking_markers"] = list(self._thinking_markers_for(candidate))

            if self._should_promote(candidate, active):
                self._promote(candidate)
        except Exception as e:
            # Live refresh must never crash the proxy. Log and keep active.
            self.store.append({
                "event": "profile_refresh_error",
                "error": str(e),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            })

    def _should_promote(self, candidate: Dict[str, Any],
                        active: Dict[str, Any]) -> bool:
        """Promote only if the candidate is usable and no worse than active."""
        c_spike = candidate.get("spike_threshold_calibrated") or {}
        if not c_spike.get("usable") or c_spike.get("threshold") is None:
            return False

        # The candidate must be evaluable from API logprobs.
        signal = c_spike.get("signal")
        if not signal:
            return False

        # Use the rule_recommendation cv score when available.
        c_rule = (candidate.get("rule_recommendation") or {}).get("bail") or {}
        a_rule = (active.get("rule_recommendation") or {}).get("bail") or {}
        c_score = (c_rule.get("cross_validated") or {}).get("balanced_accuracy") or c_spike.get("balanced_accuracy", 0)
        a_score = (a_rule.get("cross_validated") or {}).get("balanced_accuracy") or \
                  (active.get("spike_threshold_calibrated") or {}).get("balanced_accuracy", 0)

        # Candidate must be at least as good as active on a holdout metric.
        if c_score < a_score - 0.02:
            return False

        # Task holdout / transfer guard.
        th = candidate.get("task_holdout_validation") or {}
        if th.get("ran") and "below chance" in (th.get("verdict") or ""):
            return False

        return True

    def _promote(self, candidate: Dict[str, Any]):
        """Atomically replace the active profile with the candidate."""
        if self.active_path.exists():
            ts = time.strftime("%Y%m%dT%H%M%S")
            base = self.active_path.stem
            bak = self.baseline_dir / f"{base}.{ts}.baseline.json"
            try:
                shutil.copy2(self.active_path, bak)
            except OSError:
                pass
        fd, tmp = tempfile.mkstemp(suffix=".json", dir=self.active_path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(candidate, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.active_path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        self._load_active()
