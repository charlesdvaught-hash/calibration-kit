# -*- coding: utf-8 -*-
"""End-to-end test using llama-cpp-python's own logprobs output."""
import json
import os
import sys

from llama_cpp import Llama

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from calibration_proxy.feature_extract import from_logprobs
from calibration_proxy.verdict import VerdictEvaluator


def main():
    model_path = os.path.join(
        os.environ["USERPROFILE"], "Downloads", "Qwen3.5-2B.Q5_K_M.gguf"
    )
    profile_path = "_calibration_Qwen3.5-2B.Q5-K-M_probe.json"
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return 1

    print("Loading model...", flush=True)
    llm = Llama(
        model_path=model_path,
        n_ctx=4096,
        verbose=False,
        n_threads=4,
        logits_all=True,
    )

    messages = [
        {"role": "system", "content": "You are a helpful coding assistant."},
        {"role": "user", "content": "Write a Python function fib(n) that returns the nth Fibonacci number."},
    ]

    print("Generating with logprobs...", flush=True)
    resp = llm.create_chat_completion(
        messages=messages,
        max_tokens=512,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        logprobs=True,
        top_logprobs=20,
    )

    choice = resp["choices"][0]
    content = (choice.get("message") or {}).get("content") or ""
    logprobs = (choice.get("logprobs") or {}).get("content") or []
    print(f"Generation length: {len(content)} chars, logprobs tokens: {len(logprobs)}")

    if not logprobs:
        print("ERROR: no logprobs returned")
        return 1

    # Load the just-produced profile.
    with open(profile_path, encoding="utf-8") as f:
        profile = json.load(f)
    thinking_markers = set(profile.get("thinking_markers") or [])
    structural_tokens = set(profile.get("structural_tokens") or [])
    print(f"Profile thinking_markers: {thinking_markers}")
    print(f"Profile structural_tokens: {len(structural_tokens)}")

    entropy = from_logprobs(logprobs, thinking_markers=thinking_markers,
                            structural_tokens=structural_tokens)
    print(json.dumps({k: v for k, v in entropy.items() if k not in (
        "trajectory_ds", "quartile_entropies", "cent")}, indent=2, default=str))

    # Evaluate against the new profile (likely no usable rule yet).
    ev = VerdictEvaluator(profile_path)
    verdict = ev.evaluate(entropy)
    print("verdict:", verdict.get("verdict"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
