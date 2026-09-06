# -*- coding: utf-8 -*-
"""Quick sanity test for feature_extract and verdict."""
import math
import random
from calibration_proxy.feature_extract import from_logprobs
from calibration_proxy.verdict import VerdictEvaluator


def _make_logprobs(n_tokens=50, base_high=False):
    random.seed(0)
    out = []
    for i in range(n_tokens):
        if i < 10:
            base = -0.01
        elif i < 30:
            base = -0.5
        else:
            base = -2.0
        top = []
        for j in range(20):
            lp = base - j * 0.3 + (random.random() - 0.5) * 0.05
            top.append({"token": chr(65 + j % 26) + ("_" * (j // 26)), "logprob": lp})
        chosen = top[0]
        out.append({"token": chosen["token"], "logprob": chosen["logprob"], "top_logprobs": top})
    return out


def main():
    content = _make_logprobs()
    stats = from_logprobs(content)
    print("n_tokens:", stats["n_tokens"])
    print("n_semantic:", stats["n_semantic"])
    print("mean_entropy:", round(stats["mean_entropy"], 4))
    print("max_entropy:", round(stats["max_entropy"], 4))
    print("plateau:", stats["plateau"])
    print("plateau_start_quartile:", stats["plateau_start_quartile"])
    print("spike_quartile:", stats["spike_quartile"])
    print("first10_max:", round(stats["first10_max"], 4))
    print("q_argmax:", stats["q_argmax"])
    print("phi_mean:", round(stats["phi_mean"], 4))
    print("surprisal_mean:", round(stats["surprisal_mean"], 4))
    print("rank_mean:", round(stats["rank_mean"], 4))

    ev = VerdictEvaluator("examples/qwen60_profile.json")
    verdict = ev.evaluate(stats)
    print("\nverdict:", verdict["verdict"])
    print("signal:", verdict.get("signal"))


if __name__ == "__main__":
    main()
