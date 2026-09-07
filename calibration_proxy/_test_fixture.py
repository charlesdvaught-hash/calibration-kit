# -*- coding: utf-8 -*-
"""Test feature extraction against the real llama-server fixture."""
import json
from calibration_proxy.feature_extract import from_logprobs
from calibration_proxy.verdict import VerdictEvaluator


def main():
    with open("research/fixtures/chat_logprobs_test.json", encoding="utf-8-sig") as f:
        fixture = json.load(f)
    content = fixture["choices"][0]["logprobs"]["content"]
    print("tokens:", len(content))
    print("top_logprobs width:", len(content[0].get("top_logprobs") or []))
    stats = from_logprobs(content)
    for k in ["n_tokens", "n_semantic", "mean_entropy", "max_entropy",
              "first_token_entropy", "first10_mean", "first10_max",
              "plateau", "plateau_start_quartile", "spike_quartile",
              "q_argmax", "phi_mean", "surprisal_mean", "rank_mean",
              "think_boundary", "think_frac"]:
        print(f"{k}: {stats.get(k)}")

    print("\n--- qwen60 verdict ---")
    ev = VerdictEvaluator("examples/qwen60_profile.json")
    print(ev.evaluate(stats))
    print("\n--- qwen3-8b verdict ---")
    ev = VerdictEvaluator("examples/qwen3-8b_profile.json")
    print(ev.evaluate(stats))


if __name__ == "__main__":
    main()
