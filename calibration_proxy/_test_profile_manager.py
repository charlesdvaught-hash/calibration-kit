# -*- coding: utf-8 -*-
"""Smoke test for ProfileManager."""
import json
import os
import tempfile

from calibration_proxy.log_store import LogStore
from calibration_proxy.profile_manager import ProfileManager


def main():
    # Use the fresh Qwen3.5 probe profile as the active profile.
    active = "_calibration_Qwen3.5-2B.Q5-K-M_probe.json"
    if not os.path.exists(active):
        print(f"Profile not found: {active}; run a smoke calibration first")
        return 1

    with tempfile.TemporaryDirectory() as td:
        log_path = os.path.join(td, "test.jsonl")
        store = LogStore(log_path)

        # Seed a few fake request + outcome pairs.
        for i in range(5):
            rid = f"req-{i}"
            store.append({
                "event": "chat_completion",
                "request_id": rid,
                "task_id": f"task-{i % 2}",
                "model": "Qwen3.5-2B.Q5-K-M",
                "generation": f"def code{i}():\n    return {i}",
                "entropy": {
                    "n_tokens": 20 + i,
                    "n_semantic": 12 + i,
                    "mean_entropy": 0.5 + i * 0.1,
                    "max_entropy": 1.5,
                    "plateau_start_quartile": i % 4,
                },
                "calibration": {"verdict": "likely_wrong"},
            })
            store.add_outcome(rid, {"passed": i % 2 == 0, "error_type": "logic"})

        pm = ProfileManager(store, active,
                            min_samples_for_refresh=3,
                            min_failures_for_refresh=1,
                            refresh_interval_s=0)
        # Not enough samples (phase3 will bail early), but it should not crash.
        import asyncio
        asyncio.run(pm.maybe_refresh())
        print("Profile thinking_markers:", pm.thinking_markers())
        print("Profile structural_tokens sample:", list(pm.structural_tokens())[:5])
        print("Active profile still:", pm.active_profile().get("model_label"))
    return 0


if __name__ == "__main__":
    main()
