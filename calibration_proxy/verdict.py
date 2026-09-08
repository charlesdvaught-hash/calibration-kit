# -*- coding: utf-8 -*-
"""Evaluate a loaded profile against a computed entropy feature vector."""
import json
import os
import re
from typing import Any, Dict, List, Optional

from calibration_proxy.feature_extract import detect_mode, profile_mode


class VerdictEvaluator:
    """Load a calibration profile and score live generations with it."""

    def __init__(self, profile_path: Optional[str] = None,
                 profile: Optional[Dict[str, Any]] = None):
        self.path = profile_path
        self.profile = profile
        if profile is None and profile_path:
            with open(profile_path, encoding="utf-8") as f:
                self.profile = json.load(f)

    def _rule(self) -> Optional[Dict[str, Any]]:
        """Pick the best usable rule from the profile."""
        p = self.profile
        if not p:
            return None
        rr = p.get("rule_recommendation") or {}
        if rr.get("ran"):
            best = rr.get("best_for_compute")
            if best == "two_sided" and rr.get("two_sided", {}).get("available"):
                r = rr["two_sided"]["rule"]
                r["kind"] = "two_sided"
                return r
            if best == "bail" and rr.get("bail", {}).get("available"):
                r = rr["bail"]["rule"]
                r["kind"] = "bail"
                return r
            # Fall back to any available rule.
            for kind in ("two_sided", "bail"):
                blk = rr.get(kind) or {}
                if blk.get("available") and blk.get("rule"):
                    r = dict(blk["rule"])
                    r["kind"] = kind
                    return r
        st = p.get("spike_threshold_calibrated") or {}
        if st.get("usable") and st.get("threshold") is not None:
            direction = st.get("direction", "high=bad")
            return {
                "kind": "bail",
                "signal": st["signal"],
                "threshold": st["threshold"],
                "flag_when": "above" if direction == "high=bad" else "below",
            }
        return None

    def _signal_value(self, entropy: Dict[str, Any], signal: str) -> Optional[float]:
        v = entropy.get(signal)
        if v is None or not isinstance(v, (int, float)):
            return None
        return float(v)

    def _predicted_failure_and_intervention(
        self, entropy: Dict[str, Any]
    ) -> (Optional[str], Optional[str]):
        """Use signal-failure routing if the feature vector matches a cluster."""
        p = self.profile or {}
        sfr = p.get("signal_failure_routing") or {}
        if not sfr.get("ran"):
            return None, None
        for rule in sfr.get("routing_rules", []):
            when = rule.get("when", "")
            m = re.match(r"\s*([\w_]+)\s*(<=?|>=?|>|<)\s*([-\d.eE]+)\s*", when)
            if not m:
                continue
            sig, op, thr = m.group(1), m.group(2), float(m.group(3))
            v = self._signal_value(entropy, sig)
            if v is None:
                continue
            if op == ">" and v > thr:
                ok = True
            elif op == ">=" and v >= thr:
                ok = True
            elif op == "<" and v < thr:
                ok = True
            elif op == "<=" and v <= thr:
                ok = True
            else:
                ok = False
            if ok:
                etypes = rule.get("predicted_error_types") or []
                return ", ".join(etypes), rule.get("recommended_first")
        return None, None

    def _default_intervention(self) -> Optional[str]:
        p = self.profile or {}
        order = p.get("recommended_intervention_order") or []
        if order:
            return order[0]["intervention"]
        return None

    def _intervention_plan(self) -> List[Dict[str, Any]]:
        """Build the ranked plan of interventions with recovery stats."""
        p = self.profile or {}
        plan = []
        order = p.get("recommended_intervention_order") or []
        cov = p.get("coverage_matrix") or {}
        for rec in order:
            name = rec.get("intervention")
            if not name:
                continue
            c = cov.get(name) or {}
            entry: Dict[str, Any] = {
                "intervention": name,
                "new_coverage": rec.get("new_coverage"),
                "recovered": c.get("recovered"),
                "unique_recovered": c.get("unique_recovered"),
            }
            if c.get("attempted"):
                entry["attempted"] = c["attempted"]
                entry["recovery_rate"] = round(c.get("recovered", 0) / c["attempted"], 3)
            plan.append(entry)
        # If signal-failure routing is present, surface its conditional rules too.
        sfr = p.get("signal_failure_routing") or {}
        if sfr.get("ran"):
            for rule in sfr.get("routing_rules", []):
                entry = {
                    "intervention": rule.get("recommended_first"),
                    "when": rule.get("when"),
                    "predicted_error_types": rule.get("predicted_error_types"),
                    "recovered": rule.get("recovered"),
                    "attempted": rule.get("attempted"),
                }
                if rule.get("recovery_rate") is not None:
                    entry["recovery_rate"] = rule["recovery_rate"]
                plan.append(entry)
        return plan

    def evaluate(self, entropy: Dict[str, Any]) -> Dict[str, Any]:
        """Return a calibration verdict for one generation."""
        if not self.profile:
            return {"verdict": "no_signal",
                    "reason": "no profile loaded",
                    "signal": None}

        # Mode guard: thinking and non-thinking generations have different
        # fingerprints — a profile calibrated on one mode must not gate the
        # other. Profiles predating mode tracking (no stamp) apply to both.
        pm = profile_mode(self.profile)
        gm = detect_mode(entropy)
        if pm and pm != gm:
            return {"verdict": "out_of_scope",
                    "reason": (f"profile calibrated on {pm}-mode generations; "
                               f"this generation is {gm}-mode — the fingerprint "
                               "does not transfer"),
                    "signal": None,
                    "scope_note": self._scope_note()}

        rule = self._rule()
        if not rule:
            return {"verdict": "no_signal",
                    "reason": "profile contains no usable rule",
                    "signal": None,
                    "scope_note": self._scope_note()}

        sig = rule["signal"]
        v = self._signal_value(entropy, sig)
        if v is None:
            return {"verdict": "out_of_scope",
                    "reason": f"rule signal '{sig}' not in feature vector",
                    "signal": {"name": sig, "value": None,
                               "direction": rule.get("flag_when", "n/a")},
                    "scope_note": self._scope_note()}

        kind = rule.get("kind", "bail")
        if kind == "bail":
            fw = rule.get("flag_when", "above")
            if (fw == "above" and v > rule["threshold"]) or \
               (fw == "below" and v <= rule["threshold"]):
                verdict = "likely_wrong"
            else:
                verdict = "probably_fine"
        elif kind == "two_sided":
            good_is_high = rule.get("good_is_high", True)
            t_lo = rule.get("bail_threshold")
            t_hi = rule.get("trust_threshold")
            if good_is_high:
                if v > t_hi:
                    verdict = "probably_fine"
                elif v <= t_lo:
                    verdict = "likely_wrong"
                else:
                    verdict = "uncertain"
            else:
                if v <= t_lo:
                    verdict = "probably_fine"
                elif v > t_hi:
                    verdict = "likely_wrong"
                else:
                    verdict = "uncertain"
        else:
            verdict = "probably_fine"

        pred_error, routed_intervention = self._predicted_failure_and_intervention(entropy)
        if routed_intervention:
            intervention = routed_intervention
        else:
            intervention = self._default_intervention() if verdict == "likely_wrong" else None

        return {
            "profile": self.profile.get("model_label", "unknown"),
            "verdict": verdict,
            "signal": {
                "name": sig,
                "value": round(v, 4),
                "threshold": rule.get("threshold", rule.get("bail_threshold")),
                "direction": "high=bad" if rule.get("flag_when") == "above" or
                             (rule.get("kind") == "two_sided" and rule.get("good_is_high")) else "high=good",
            },
            "predicted_failure_class": pred_error,
            "recommended_intervention": intervention,
            "intervention_plan": self._intervention_plan(),
            "scope_note": self._scope_note(),
        }

    def _scope_note(self) -> str:
        p = self.profile or {}
        model = p.get("model_label", "unknown")
        date = p.get("calibration_date", "unknown")
        n = p.get("n_probe_runs", 0)
        return (f"Profile for {model} calibrated {date} on {n} generations. "
                "Applies to this model and task shape; 'none' is a valid result.")
