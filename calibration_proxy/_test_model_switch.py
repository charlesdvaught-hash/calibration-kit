# -*- coding: utf-8 -*-
"""Verify the proxy switches profiles when the upstream model changes."""
import json
import os
import tempfile
from pathlib import Path

from calibration_proxy.log_store import LogStore
from calibration_proxy.profile_manager import find_profile_for_model


def test_profile_matching():
    with tempfile.TemporaryDirectory() as tmp:
        pdir = Path(tmp)
        # Write two model-specific profiles.
        for name, label in (("qwen4b", "qwen3-4b-instruct"), ("qwen8b", "Qwen3-8B-Q5-K-M")):
            (pdir / f"{name}_profile.json").write_text(
                json.dumps({
                    "model_file": f"{label}.gguf",
                    "model_label": label,
                    "spike_threshold_calibrated": {"usable": False},
                    "rule_recommendation": {"bail": {"rule": {}}},
                })
            )

        # Exact gguf file match.
        p = find_profile_for_model("qwen3-4b-instruct.gguf", str(pdir))
        assert p and "qwen4b" in p.name, f"expected qwen4b, got {p}"

        # Partial normalized match.
        p = find_profile_for_model("qwen3-8b-q5-k-m", str(pdir))
        assert p and "qwen8b" in p.name, f"expected qwen8b, got {p}"

        # No match.
        p = find_profile_for_model("granite-3b", str(pdir))
        assert p is None

    print("profile matching: ok")


def test_manager_model_filter():
    with tempfile.TemporaryDirectory() as tmp:
        pdir = Path(tmp)
        # Minimal profile for model A.
        (pdir / "modelA.json").write_text(json.dumps({
            "model_file": "modelA.gguf",
            "model_label": "modelA",
            "spike_threshold_calibrated": {"usable": False},
            "rule_recommendation": {"bail": {"rule": {}}},
            "thinking_markers": [],
            "structural_tokens": [],
        }))

        from calibration_proxy.profile_manager import ProfileManager
        log = LogStore(str(Path(tmp) / "proxy.jsonl"))
        pm = ProfileManager.load_for("modelA", str(pdir), log)
        assert pm is not None, "ProfileManager should load for modelA"

        # Log an unrelated model; it should be ignored during refresh.
        log.append({
            "event": "chat_completion",
            "request_id": "r1",
            "model": "other-model",
            "entropy": {"n_semantic": 20},
            "generation": "code",
        })
        log.add_outcome("r1", {"passed": False})
        # Log a matching model.
        log.append({
            "event": "chat_completion",
            "request_id": "r2",
            "model": "modelA",
            "entropy": {"n_semantic": 20},
            "generation": "code",
        })
        log.add_outcome("r2", {"passed": True})

        results = pm._build_probe_results()
        assert len(results) == 1, f"expected 1 result, got {len(results)}"
        assert results[0]["ok"] is True

    print("manager model filter: ok")


if __name__ == "__main__":
    test_profile_matching()
    test_manager_model_filter()
