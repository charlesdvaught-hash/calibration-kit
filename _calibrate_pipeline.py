# -*- coding: utf-8 -*-
"""Calibration pipeline — runs once per model when the user clicks "calibrate".

Produces a per-model profile that captures:
  1. How this model reacts to incorrectness and doubt (entropy direction, spike location)
  2. Which creation/repair/decompose interventions recover this model's failures
  3. A recommended intervention order (greedy set cover for max coverage)

When both architect and coder profiles exist, run --converge to merge them
into a roster config that picks the best combo for each failure type.

Usage:
    # Calibrate one model (the normal case — user clicks calibrate on one model)
    python _calibrate_pipeline.py --model "C:\\Users\\charl\\Downloads\\granite-4.1-3b-Q5_K_M.gguf"

    # Calibrate with a specific architect (for intervention sweep that needs architect calls)
    python _calibrate_pipeline.py --model <coder.gguf> --architect <architect.gguf>

    # Calibrate multiple models back-to-back (for benchmark runs)
    python _calibrate_pipeline.py --model <a.gguf> --model <b.gguf> --architect <arch.gguf>

    # Converge two profiles into a roster config
    python _calibrate_pipeline.py --converge coder_profile.json architect_profile.json

Output:
    benchmarks/_calibration_<model_label>.json  — per-model profile
    benchmarks/_calibration_<model_label>_report.txt — human-readable report
"""
import sys, os, json, tempfile, subprocess, ast, re, gc, time, math, argparse
from collections import defaultdict

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BENCH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BENCH)
# Fallback directory used only when --model/--architect is given as a bare
# filename instead of a path. Override with CALIBRATION_KIT_MODEL_DIR if your
# GGUFs live somewhere else; defaults to the current working directory so this
# works on any machine. (Previously hardcoded to the developer's own
# C:\Users\...\Downloads path — that never resolved on anyone else's machine.)
DOWNLOADS = os.environ.get("CALIBRATION_KIT_MODEL_DIR", os.getcwd())

import _multifile_assembly as m
import _arch_skel_hard as h
import _solve_pipeline as sp

# ─── Model registry: load configs from CORE_MODEL_CONFIGS.md ─────────────────
# We import the CODERS/ARCHITECT dicts from _solve_pipeline as a starting point,
# but this script accepts ANY model file path and tries to find a config.

KNOWN_CONFIGS = {}
for c in sp.CODERS:
    KNOWN_CONFIGS[c["file"].lower()] = c
KNOWN_CONFIGS[sp.ARCHITECT["file"].lower()] = sp.ARCHITECT

def find_config(gguf_path):
    """Find a known config for this GGUF, or build a conservative default."""
    fname = os.path.basename(gguf_path).lower()
    if fname in KNOWN_CONFIGS:
        return dict(KNOWN_CONFIGS[fname])
    # Conservative default — will be overridden by calibration
    return {
        "file": os.path.basename(gguf_path),
        "label": os.path.basename(gguf_path).replace(".gguf", "").replace("_", "-")[:30],
        "fmt": "chatml",
        "preset": {"temp": 0.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                   "repeat_penalty": 1.0, "presence_penalty": 0.0},
        "spike_threshold": 1.5,
        "spike_signal": "max_entropy",
        "retry_temps": [0.0, 0.3, 0.6],
        "thinking": False,
    }


# ─── Extended EntropyTrajectory with spike LOCATION ──────────────────────────
# The existing EntropyTrajectory in _solve_pipeline.py captures mean/max/head/plateau
# but NOT where in the generation the spike occurred. The user specifically wants
# spike location data to answer: "did spike location predict incorrectness?"
# and "did architect spike location affect coder output quality?"

class CalibratedEntropyTrajectory:
    """Extended trajectory that records spike location (quartile of max entropy),
    per-quartile entropy averages, and the token index of the spike.

    This builds on the 3-pass noise isolation from _solve_pipeline.py:
      Pass 1: structural token blacklist (punctuation/whitespace/special excluded)
      Pass 2: top-20 logit crop (isolates true competition)
      Pass 3: rolling 4-token window plateau detection
    Plus NEW:
      Pass 4: spike location — which quartile of semantic tokens had the max entropy?
    """
    def __init__(self, blacklist=None):
        self.bl = blacklist or frozenset()
        self.structural = []
        self.semantic = []
        self.semantic_token_ids = []  # token ID for each semantic token (for location)

    def __call__(self, tokens, logits):
        import numpy as np
        top20 = np.sort(logits)[-20:]
        probs = np.exp(top20 - np.max(top20))
        probs = probs / probs.sum()
        ent = float(-np.sum(probs * np.log(probs + 1e-10)))
        token_id = int(np.argmax(logits))
        if token_id in self.bl:
            self.structural.append(ent)
        else:
            self.semantic.append(ent)
            self.semantic_token_ids.append(token_id)
        return logits

    def stats(self):
        s = self.semantic
        if not s:
            return {
                "mean_entropy": 0, "max_entropy": 0, "head_entropy": 0,
                "tail_entropy": 0, "n_tokens": len(self.structural), "n_semantic": 0,
                "plateau": False, "spike_quartile": -1, "spike_token_idx": -1,
                "quartile_entropies": [0, 0, 0, 0],
            }
        n = len(s)
        q1 = max(1, n // 4)

        # Pass 3: rolling 4-token window plateau
        PLATEAU_THRESHOLD = 0.5
        PLATEAU_MIN_RUN = 3
        plateau = False
        plateau_start = -1
        run = 0
        for i in range(n):
            window = s[max(0, i - 3):i + 1]
            if sum(window) / len(window) > PLATEAU_THRESHOLD:
                run += 1
                if run >= PLATEAU_MIN_RUN and plateau_start < 0:
                    plateau = True
                    plateau_start = i - run + 1
            else:
                run = 0

        # Pass 4: spike location
        max_idx = int(max(range(n), key=lambda i: s[i]))
        spike_quartile = min(3, max_idx * 4 // n)  # 0=head, 1=mid-early, 2=mid-late, 3=tail

        # Per-quartile averages
        qsize = max(1, n // 4)
        quartile_ents = []
        for q in range(4):
            start = q * qsize
            end = (q + 1) * qsize if q < 3 else n
            chunk = s[start:end]
            quartile_ents.append(sum(chunk) / len(chunk) if chunk else 0.0)

        return {
            "mean_entropy": sum(s) / n,
            "max_entropy": max(s),
            "head_entropy": sum(s[:q1]) / q1,
            "tail_entropy": sum(s[-q1:]) / q1 if n > q1 else sum(s) / n,
            "n_tokens": n + len(self.structural),
            "n_semantic": n,
            "plateau": plateau,
            "plateau_start_quartile": min(3, plateau_start * 4 // n) if plateau_start >= 0 else -1,
            "spike_quartile": spike_quartile,           # 0=head, 3=tail
            "spike_token_idx": max_idx,
            "spike_relative_pos": max_idx / n,           # 0.0=head, 1.0=tail
            "quartile_entropies": [round(q, 4) for q in quartile_ents],
        }


# ─── Generation with extended entropy capture ────────────────────────────────

_current_blacklist = None

def gen_calibrated(llm, user, preset, sys_prompt, max_tokens=1200, is_thinking=False):
    """Generate with full entropy trajectory including spike location.
    Handles thinking models by using a larger max_tokens budget."""
    if is_thinking:
        max_tokens = max(max_tokens, 4096)
    p = (f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
         f"<|im_start|>user\n{user}<|im_end|>\n"
         f"<|im_start|>assistant\n")
    stop_local = ["<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|end|>", "</s>"]
    collector = CalibratedEntropyTrajectory(_current_blacklist)
    kwargs = {
        "max_tokens": max_tokens,
        "temperature": preset["temp"],
        "top_p": preset["top_p"],
        "top_k": preset["top_k"],
        "stop": stop_local,
        "echo": False,
        "logits_processor": [collector],
    }
    if preset.get("min_p", 0) > 0:
        kwargs["min_p"] = preset["min_p"]
    if preset.get("repeat_penalty", 1.0) != 1.0:
        kwargs["repeat_penalty"] = preset["repeat_penalty"]
    if preset.get("presence_penalty", 0) > 0:
        kwargs["presence_penalty"] = preset["presence_penalty"]
    t0 = time.time()
    try:
        r = llm.create_completion(p, **kwargs)
    except Exception:
        kwargs.pop("presence_penalty", None)
        r = llm.create_completion(p, **kwargs)
    elapsed = time.time() - t0
    text = r["choices"][0]["text"]
    stats = collector.stats()
    return text, stats, elapsed


def gen_architect_calibrated(llm, user, preset, is_thinking=False):
    """Generate architect output with entropy trajectory."""
    max_tokens = 4096 if is_thinking else 2048
    text, stats, elapsed = gen_calibrated(
        llm, user, preset, m.ARCHITECT_SYS, max_tokens=max_tokens, is_thinking=is_thinking)
    return text, stats, elapsed


# ─── Task unification: assembly tasks + hard function tasks ──────────────────
# We need a broad enough task set to get failures. Assembly tasks are multi-file
# (wiring), hard tasks are single-function (algorithmic). Both types produce
# different failure modes.

def unified_tasks():
    """Return a list of (task_dict, task_type) where task_type is 'assembly' or 'function'."""
    tasks = []
    for t in m.TASKS:
        tasks.append((t, "assembly"))
    for t in h.HARD_TASKS:
        tasks.append((t, "function"))
    return tasks


def run_tests(code, task, task_type, tmpdir):
    """Run tests for either task type. Returns (passed, total, failures, raw_output)."""
    if task_type == "assembly":
        return sp.run_tests_with_failures(code, task, tmpdir)
    else:
        passed, total, failures = h.test_function_code(code, task, tmpdir)
        return passed, total, failures, "\n".join(failures)


def build_initial_prompt(task, task_type):
    """Build the initial coding prompt for either task type."""
    if task_type == "assembly":
        return sp.prompt_initial(task)
    else:
        return (
            f"Task: {task['desc']}\n\n"
            f"Write {task['filename']} with the function {task['func_name']}. "
            f"Output only the code in a ```python block."
        )


def build_test_retry_prompt(task, task_type, code, failures, raw_output):
    """Build the test-retry prompt for either task type."""
    if task_type == "assembly":
        return sp.prompt_test_retry(task, code, failures, raw_output)
    else:
        fail_text = "\n".join(f"  - {f}" for f in failures[:4])
        return (
            f"Task: {task['desc']}\n\n"
            f"Your previous code had these test failures:\n{fail_text}\n\n"
            f"Fix the code. Write the complete {task['filename']}. "
            f"Output only the code in a ```python block."
        )


def build_skeleton_prompt(task, task_type):
    """Build the skeleton prompt for either task type."""
    if task_type == "assembly":
        return sp.prompt_skeleton(task)
    else:
        return h.arch_prompt_plain_skel(task)


def build_skeleton_fill_prompt(task, task_type, skeleton):
    """Build the skeleton-fill prompt for either task type."""
    if task_type == "assembly":
        return sp.prompt_skeleton_fill(task, skeleton)
    else:
        return h.fill_prompt_plain(task, skeleton)


def build_arch_trace_prompt(task, task_type):
    """Build the architect trace prompt for either task type."""
    if task_type == "assembly":
        return sp.arch_prompt_trace(task)
    else:
        return h.arch_prompt_trace(task)


def build_arch_design_prompt(task, task_type):
    """Build the architect prompt-design prompt for either task type."""
    if task_type == "assembly":
        return sp.arch_prompt_design(task)
    else:
        return (
            f"Task: {task['desc']}\n\n"
            f"Write a clear, specific prompt for a novice Python coder that tells them exactly "
            f"how to write {task['filename']} with the function {task['func_name']}. "
            f"Include the algorithm steps, edge cases to handle, and the expected return format. "
            f"Keep it concise — about 250 words. "
            f"Do not write the code yourself — just write the prompt the coder will receive."
        )


def build_arch_decompose_prompt(task, task_type):
    """Build the architect decompose prompt for either task type."""
    if task_type == "assembly":
        return sp.arch_prompt_decompose(task)
    else:
        return (
            f"Task: {task['desc']}\n\n"
            f"Break this into 3-5 numbered steps for a novice coder. "
            f"Each step should be one clear action. Be specific about the algorithm."
        )


def build_coder_from_arch_design(task, task_type, arch_text):
    """Build the coder prompt from architect's design prompt."""
    clean, _ = m._strip_thinking(arch_text)
    if task_type == "assembly":
        return sp.prompt_architect_design(task, clean)
    else:
        return (
            f"A senior engineer wrote this prompt for you:\n{clean[:1500]}\n\n"
            f"Follow it to write {task['filename']} with the function {task['func_name']}. "
            f"Output only the code in a ```python block."
        )


def build_coder_from_arch_trace(task, task_type, arch_trace, tail_tokens=None):
    """Build the coder prompt from architect's reasoning trace.
    If tail_tokens is set, extract only the last N tokens of the trace."""
    clean, _ = m._strip_thinking(arch_trace)
    if tail_tokens is not None:
        # Approximate token count by words * 1.3
        words = clean.split()
        n_words = int(tail_tokens / 1.3)
        if len(words) > n_words:
            clean = " ".join(words[-n_words:])
    if task_type == "assembly":
        return sp.prompt_architect_trace(task, arch_trace if tail_tokens is None else clean)
    else:
        return (
            f"Architect's reasoning on how to solve this:\n{clean[:2000]}\n\n"
            f"Task: {task['desc']}\n\n"
            f"Write {task['filename']} with the function {task['func_name']}. "
            f"Output only the code in a ```python block."
        )


def build_decomposed_prompt(task, task_type, decomp):
    """Build the coder prompt from architect's decomposition."""
    clean, _ = m._strip_thinking(decomp)
    if task_type == "assembly":
        return sp.prompt_decomposed(task, clean)
    else:
        return (
            f"Task: {task['desc']}\n\n"
            f"The architect broke this into steps:\n{clean[:1500]}\n\n"
            f"Follow these steps. Write the complete {task['filename']}. "
            f"Output only the code in a ```python block."
        )


# ─── Error type classification ───────────────────────────────────────────────

def classify_error(failures, code):
    """Classify the error type from test failures and code structure.
    Returns one of: syntax, name_error, type_error, index_error, assertion, 
                     structural, logic, timeout, empty_output, other"""
    if not code or len(code.strip()) < 10:
        return "empty_output"
    try:
        ast.parse(code)
    except SyntaxError:
        return "syntax"
    fail_text = " ".join(failures).lower()
    if "nameerror" in fail_text or "name" in fail_text and "not defined" in fail_text:
        return "name_error"
    if "typeerror" in fail_text:
        return "type_error"
    if "indexerror" in fail_text:
        return "index_error"
    if "timeout" in fail_text:
        return "timeout"
    if "assert" in fail_text or "expected" in fail_text:
        return "assertion"
    # Check for structural issues: missing return, missing import
    if "importerror" in fail_text or "modulenotfound" in fail_text:
        return "structural"
    if "attributeerror" in fail_text:
        return "structural"
    if "valueerror" in fail_text or "keyerror" in fail_text:
        return "logic"
    return "logic"


# ─── Phase 1: Probe ──────────────────────────────────────────────────────────

def phase1_probe(coder_llm, coder_config, n_repeats=2):
    """Run the model on all tasks with full entropy capture.
    Returns list of probe records: one per (task, repeat).
    Failures will be fed to Phase 2."""
    results = []
    tasks = unified_tasks()
    is_thinking = coder_config.get("thinking", False)

    for task, task_type in tasks:
        for rep in range(n_repeats):
            print(f"  Probe: {task['id']} ({task_type}) r{rep}...", end="", flush=True)
            prompt = build_initial_prompt(task, task_type)
            text, ent_stats, elapsed = gen_calibrated(
                coder_llm, prompt, coder_config["preset"], m.CODER_SYS,
                is_thinking=is_thinking)
            code = m.extract_code(text)
            with tempfile.TemporaryDirectory() as td:
                passed, total, failures, raw_output = run_tests(
                    code, task, task_type, td)
            error_type = classify_error(failures, code)
            rec = {
                "phase": "probe",
                "task_id": task["id"],
                "task_type": task_type,
                "repeat": rep,
                "passed": passed,
                "total": total,
                "ok": passed == total,
                "code": code[:4000],
                "code_len": len(code),
                "code_lines": code.count("\n") + 1,
                "failures": failures,
                "raw_output": raw_output[:1000],
                "error_type": error_type,
                "entropy": ent_stats,
                "elapsed": elapsed,
            }
            results.append(rec)
            status = "OK" if rec["ok"] else f"{passed}/{total}"
            spike_q = ent_stats.get("spike_quartile", -1)
            print(f" {status}  max_ent={ent_stats['max_entropy']:.3f}  "
                  f"spike_q={spike_q}  err={error_type}", flush=True)
    return results


# ─── Phase 2: Intervention Sweep ─────────────────────────────────────────────
# For each failure from Phase 1, try ALL interventions in isolation.
# This gives us the coverage matrix: which interventions fix which failures.

INTERVENTIONS = [
    "test_retry",        # feed test failures back
    "temp_retry",        # fresh gen at different temp
    "skeleton_fill",     # two-call split: skeleton then fill
    "arch_design",       # architect writes prompt for coder
    "arch_trace_short",  # architect reasoning, 50-token tail
    "arch_trace_long",   # architect reasoning, 400-token tail
    "decompose",         # architect breaks into steps
]

def phase2_interventions(coder_llm, coder_config, arch_llm, arch_config, failures):
    """Try every intervention on every failure. Returns list of intervention records."""
    results = []
    coder_is_thinking = coder_config.get("thinking", False)
    arch_is_thinking = arch_config.get("thinking", False) if arch_config else False
    arch_preset = arch_config["preset"] if arch_config else None

    for fail in failures:
        if fail["ok"]:
            continue  # skip successes

        task = None
        task_type = fail["task_type"]
        # Find the task object
        for t, tt in unified_tasks():
            if t["id"] == fail["task_id"]:
                task = t
                break
        if task is None:
            continue

        print(f"\n  Interventions for {fail['task_id']} r{fail['repeat']} "
              f"({fail['passed']}/{fail['total']}, {fail['error_type']})", flush=True)

        for intervention in INTERVENTIONS:
            if intervention.startswith("arch_") and arch_llm is None:
                print(f"    {intervention}: SKIP (no architect)", flush=True)
                continue

            print(f"    {intervention}...", end="", flush=True)
            try:
                passed, total, ent_stats, elapsed, calls = run_intervention(
                    intervention, coder_llm, coder_config, arch_llm, arch_preset,
                    task, task_type, fail, coder_is_thinking, arch_is_thinking)
                recovered = (passed == total)
                rec = {
                    "phase": "intervention",
                    "task_id": fail["task_id"],
                    "task_type": task_type,
                    "repeat": fail["repeat"],
                    "intervention": intervention,
                    "baseline_passed": fail["passed"],
                    "baseline_total": fail["total"],
                    "passed": passed,
                    "total": total,
                    "recovered": recovered,
                    "improved": passed > fail["passed"],
                    "entropy": ent_stats,
                    "elapsed": elapsed,
                    "calls": calls,
                    "error_type": fail["error_type"],
                }
                results.append(rec)
                status = "RECOVERED" if recovered else (
                    f"improved {passed}/{total}" if passed > fail["passed"] else f"{passed}/{total}")
                print(f" {status}  calls={calls}  "
                      f"max_ent={ent_stats.get('max_entropy', 0):.3f}  "
                      f"spike_q={ent_stats.get('spike_quartile', -1)}", flush=True)
            except Exception as e:
                print(f" ERROR: {e}", flush=True)
                results.append({
                    "phase": "intervention",
                    "task_id": fail["task_id"],
                    "task_type": task_type,
                    "repeat": fail["repeat"],
                    "intervention": intervention,
                    "recovered": False,
                    "improved": False,
                    "error": str(e),
                    "error_type": fail["error_type"],
                })
    return results


def run_intervention(intervention, coder_llm, coder_config, arch_llm, arch_preset,
                     task, task_type, fail, coder_is_thinking, arch_is_thinking):
    """Run one intervention. Returns (passed, total, entropy_stats, elapsed, n_calls)."""
    preset = coder_config["preset"]
    n_calls = 0
    t0 = time.time()

    if intervention == "test_retry":
        prompt = build_test_retry_prompt(task, task_type, fail["code"],
                                         fail["failures"], fail["raw_output"])
        text, ent, _ = gen_calibrated(coder_llm, prompt, preset, m.CODER_SYS,
                                      is_thinking=coder_is_thinking)
        n_calls = 1

    elif intervention == "temp_retry":
        retry_preset = dict(preset)
        retry_preset["temp"] = coder_config["retry_temps"][1] if len(coder_config["retry_temps"]) > 1 else 0.3
        prompt = build_initial_prompt(task, task_type)
        text, ent, _ = gen_calibrated(coder_llm, prompt, retry_preset, m.CODER_SYS,
                                      is_thinking=coder_is_thinking)
        n_calls = 1

    elif intervention == "skeleton_fill":
        skel_prompt = build_skeleton_prompt(task, task_type)
        retry_preset = dict(preset)
        retry_preset["temp"] = coder_config["retry_temps"][1] if len(coder_config["retry_temps"]) > 1 else 0.3
        skel_text, skel_ent, _ = gen_calibrated(coder_llm, skel_prompt, retry_preset,
                                                m.CODER_SYS, is_thinking=coder_is_thinking)
        skeleton = m.extract_code(skel_text)
        fill_prompt = build_skeleton_fill_prompt(task, task_type, skeleton)
        text, ent, _ = gen_calibrated(coder_llm, fill_prompt, preset, m.CODER_SYS,
                                      is_thinking=coder_is_thinking)
        n_calls = 2

    elif intervention == "arch_design":
        arch_prompt = build_arch_design_prompt(task, task_type)
        arch_text, arch_ent, _ = gen_architect_calibrated(
            arch_llm, arch_prompt, arch_preset, is_thinking=arch_is_thinking)
        coder_prompt = build_coder_from_arch_design(task, task_type, arch_text)
        text, ent, _ = gen_calibrated(coder_llm, coder_prompt, preset, m.CODER_SYS,
                                      is_thinking=coder_is_thinking)
        n_calls = 2

    elif intervention == "arch_trace_short":
        arch_prompt = build_arch_trace_prompt(task, task_type)
        arch_text, arch_ent, _ = gen_architect_calibrated(
            arch_llm, arch_prompt, arch_preset, is_thinking=arch_is_thinking)
        coder_prompt = build_coder_from_arch_trace(task, task_type, arch_text, tail_tokens=50)
        text, ent, _ = gen_calibrated(coder_llm, coder_prompt, preset, m.CODER_SYS,
                                      is_thinking=coder_is_thinking)
        n_calls = 2

    elif intervention == "arch_trace_long":
        arch_prompt = build_arch_trace_prompt(task, task_type)
        arch_text, arch_ent, _ = gen_architect_calibrated(
            arch_llm, arch_prompt, arch_preset, is_thinking=arch_is_thinking)
        coder_prompt = build_coder_from_arch_trace(task, task_type, arch_text, tail_tokens=400)
        text, ent, _ = gen_calibrated(coder_llm, coder_prompt, preset, m.CODER_SYS,
                                      is_thinking=coder_is_thinking)
        n_calls = 2

    elif intervention == "decompose":
        arch_prompt = build_arch_decompose_prompt(task, task_type)
        arch_text, arch_ent, _ = gen_architect_calibrated(
            arch_llm, arch_prompt, arch_preset, is_thinking=arch_is_thinking)
        coder_prompt = build_decomposed_prompt(task, task_type, arch_text)
        text, ent, _ = gen_calibrated(coder_llm, coder_prompt, preset, m.CODER_SYS,
                                      is_thinking=coder_is_thinking)
        n_calls = 2

    else:
        return 0, fail["total"], {}, 0.0, 0

    code = m.extract_code(text)
    with tempfile.TemporaryDirectory() as td:
        passed, total, failures, raw = run_tests(code, task, task_type, td)
    elapsed = time.time() - t0
    return passed, total, ent, elapsed, n_calls


# ─── Phase 3: Analysis ───────────────────────────────────────────────────────

def phase3_analyze(probe_results, intervention_results, model_label):
    """Analyze the data and produce the model profile."""
    profile = {
        "model_label": model_label,
        "calibration_date": time.strftime("%Y-%m-%d %H:%M"),
        "n_probe_runs": len(probe_results),
        "n_failures": sum(1 for r in probe_results if not r["ok"]),
        "n_intervention_runs": len(intervention_results),
    }

    # ── 3a: Entropy direction ────────────────────────────────────────────────
    # Does high entropy correlate with failure or success for this model?
    # From the entropy clustering experiment, we know this is MODEL-SPECIFIC:
    #   qwen3-4b-instruct: high entropy = good (STRONG separation)
    #   vibethinker-3b: low entropy = good (moderate separation)
    #   mini-coder-4b: no separation at all
    oks = [r for r in probe_results if r["ok"]]
    fails = [r for r in probe_results if not r["ok"]]
    ok_ents = [r["entropy"]["max_entropy"] for r in oks if r["entropy"]["n_semantic"] > 5]
    fail_ents = [r["entropy"]["max_entropy"] for r in fails if r["entropy"]["n_semantic"] > 5]

    if ok_ents and fail_ents:
        ok_mean = sum(ok_ents) / len(ok_ents)
        fail_mean = sum(fail_ents) / len(fail_ents)
        direction = "high=bad" if fail_mean > ok_mean else "high=good" if fail_mean < ok_mean else "none"
        # Separation score: how well does the mean separate?
        sep = abs(ok_mean - fail_mean) / max(ok_mean, fail_mean, 0.001)
    else:
        ok_mean = 0
        fail_mean = 0
        direction = "unknown"
        sep = 0

    profile["entropy_direction"] = {
        "direction": direction,
        "separation": round(sep, 3),
        "ok_mean_max_entropy": round(ok_mean, 4),
        "fail_mean_max_entropy": round(fail_mean, 4),
        "n_ok_samples": len(ok_ents),
        "n_fail_samples": len(fail_ents),
        "note": (
            "high=bad means high entropy predicts failure (granite/qwen35 pattern). "
            "high=good means high entropy predicts success (vibethinker pattern). "
            "none means entropy is not a useful signal for this model (phi/mini-coder pattern)."
        ),
    }

    # ── 3b: Spike location vs incorrectness ──────────────────────────────────
    # Where in the generation did the max entropy spike occur?
    # Does spike location predict incorrectness?
    ok_spikes = [r["entropy"]["spike_quartile"] for r in oks if r["entropy"]["n_semantic"] > 5]
    fail_spikes = [r["entropy"]["spike_quartile"] for r in fails if r["entropy"]["n_semantic"] > 5]
    ok_spike_pos = [r["entropy"]["spike_relative_pos"] for r in oks if r["entropy"]["n_semantic"] > 5]
    fail_spike_pos = [r["entropy"]["spike_relative_pos"] for r in fails if r["entropy"]["n_semantic"] > 5]

    profile["spike_location"] = {
        "ok_spike_quartiles": ok_spikes,
        "fail_spike_quartiles": fail_spikes,
        "ok_mean_spike_pos": round(sum(ok_spike_pos) / len(ok_spike_pos), 3) if ok_spike_pos else None,
        "fail_mean_spike_pos": round(sum(fail_spike_pos) / len(fail_spike_pos), 3) if fail_spike_pos else None,
        "ok_quartile_entropies": [r["entropy"]["quartile_entropies"] for r in oks if r["entropy"]["n_semantic"] > 5][:10],
        "fail_quartile_entropies": [r["entropy"]["quartile_entropies"] for r in fails if r["entropy"]["n_semantic"] > 5][:10],
        "note": (
            "spike_quartile: 0=head(early), 3=tail(late). "
            "If fail spikes cluster in a different quartile than ok spikes, "
            "spike location is a useful incorrectness predictor for this model."
        ),
    }

    # ── 3c: Spike threshold calibration ──────────────────────────────────────
    # Find the threshold that best separates ok from fail
    if ok_ents and fail_ents:
        all_ents = sorted([(e, True) for e in ok_ents] + [(e, False) for e in fail_ents])
        best_thresh = 0
        best_score = -1
        for i in range(len(all_ents) - 1):
            thresh = (all_ents[i][0] + all_ents[i + 1][0]) / 2
            above = [x for x in all_ents if x[0] > thresh]
            below = [x for x in all_ents if x[0] <= thresh]
            if not above or not below:
                continue
            if direction == "high=bad":
                above_fail = sum(1 for _, f in above if not f) / len(above)
                below_ok = sum(1 for _, f in below if f) / len(below)
                score = (above_fail + below_ok) / 2
            elif direction == "high=good":
                above_ok = sum(1 for _, f in above if f) / len(above)
                below_fail = sum(1 for _, f in below if not f) / len(below)
                score = (above_ok + below_fail) / 2
            else:
                score = 0
            if score > best_score:
                best_score = score
                best_thresh = thresh
        profile["spike_threshold_calibrated"] = {
            "threshold": round(best_thresh, 4),
            "accuracy": round(best_score, 3),
            "direction": direction,
        }
    else:
        profile["spike_threshold_calibrated"] = {
            "threshold": 1.5,
            "accuracy": 0,
            "direction": direction,
            "note": "Insufficient data for calibration — using conservative default",
        }

    # ── 3d: Coverage matrix ──────────────────────────────────────────────────
    # Which interventions recovered which failures?
    # Build: intervention -> set of (task_id, repeat) it recovered
    coverage = defaultdict(set)
    unique_coverage = defaultdict(set)  # failures ONLY this intervention recovered
    total_failures = set()
    for r in intervention_results:
        key = (r["task_id"], r["repeat"])
        total_failures.add(key)
        if r.get("recovered"):
            coverage[r["intervention"]].add(key)

    # Unique coverage: failures recovered by this intervention but no other
    all_recovered = set()
    for s in coverage.values():
        all_recovered |= s
    for interv, recovered in coverage.items():
        unique_coverage[interv] = recovered.copy()
        for other_interv, other_recovered in coverage.items():
            if other_interv != interv:
                unique_coverage[interv] -= other_recovered

    profile["coverage_matrix"] = {
        intervention: {
            "recovered": len(coverage[intervention]),
            "unique_recovered": len(unique_coverage[intervention]),
            "recovered_keys": sorted(list(coverage[intervention])),
            "unique_keys": sorted(list(unique_coverage[intervention])),
        }
        for intervention in INTERVENTIONS
        if intervention in coverage
    }
    profile["total_failures"] = len(total_failures)
    profile["total_recoverable"] = len(all_recovered)

    # ── 3e: Per-error-type effectiveness ─────────────────────────────────────
    error_type_coverage = defaultdict(lambda: defaultdict(lambda: {"attempted": 0, "recovered": 0}))
    for r in intervention_results:
        etype = r.get("error_type", "unknown")
        interv = r["intervention"]
        error_type_coverage[etype][interv]["attempted"] += 1
        if r.get("recovered"):
            error_type_coverage[etype][interv]["recovered"] += 1

    profile["error_type_effectiveness"] = {
        etype: {
            interv: {
                "recovered": stats["recovered"],
                "attempted": stats["attempted"],
                "rate": round(stats["recovered"] / stats["attempted"], 2) if stats["attempted"] else 0,
            }
            for interv, stats in interventions.items()
        }
        for etype, interventions in error_type_coverage.items()
    }

    # ── 3f: Greedy set cover for optimal intervention order ──────────────────
    # Find the minimum set of interventions that covers the most failures.
    # This is the recommended escalation order.
    remaining = all_recovered.copy()
    order = []
    while remaining:
        best_interv = None
        best_cover = set()
        for interv, recovered in coverage.items():
            if interv in [o[0] for o in order]:
                continue
            cover = recovered & remaining
            if len(cover) > len(best_cover):
                best_interv = interv
                best_cover = cover
        if not best_interv:
            break
        order.append((best_interv, len(best_cover)))
        remaining -= best_cover

    profile["recommended_intervention_order"] = [
        {"intervention": interv, "new_coverage": n} for interv, n in order
    ]

    # ── 3g: Architect spike location vs coder output quality ─────────────────
    # Did the architect's spike location affect the coder's output?
    # This requires matching architect entropy from intervention results
    # with the coder's recovery status.
    arch_spike_vs_coder = []
    for r in intervention_results:
        if r["intervention"].startswith("arch_") and r.get("entropy"):
            arch_spike_vs_coder.append({
                "intervention": r["intervention"],
                "task_id": r["task_id"],
                "recovered": r.get("recovered", False),
                "arch_spike_quartile": r["entropy"].get("spike_quartile", -1),
                "arch_max_entropy": r["entropy"].get("max_entropy", 0),
                "arch_plateau": r["entropy"].get("plateau", False),
            })
    profile["arch_spike_vs_coder_quality"] = arch_spike_vs_coder

    # ── 3h: Temp sweep results ───────────────────────────────────────────────
    # Which retry temps worked best?
    temp_results = defaultdict(lambda: {"attempted": 0, "recovered": 0})
    for r in intervention_results:
        if r["intervention"] == "temp_retry":
            # We don't have the exact temp in the result, but we know it was retry_temps[1]
            temp_results["retry_temp_1"]["attempted"] += 1
            if r.get("recovered"):
                temp_results["retry_temp_1"]["recovered"] += 1
    profile["temp_sweep"] = dict(temp_results)

    return profile


# ─── Phase 4: Recommendation ─────────────────────────────────────────────────

def phase4_recommend(profile, model_label):
    """Generate human-readable recommendation from the profile."""
    lines = []
    lines.append(f"Calibration Report: {model_label}")
    lines.append("=" * 70)
    lines.append(f"Date: {profile['calibration_date']}")
    lines.append(f"Probe runs: {profile['n_probe_runs']}  "
                 f"Failures: {profile['n_failures']}  "
                 f"Intervention runs: {profile['n_intervention_runs']}")
    lines.append("")

    # Entropy direction
    ed = profile["entropy_direction"]
    lines.append("ENTROPY DIRECTION")
    lines.append("-" * 40)
    lines.append(f"  Direction: {ed['direction']}")
    lines.append(f"  Separation: {ed['separation']}")
    lines.append(f"  OK mean max_entropy: {ed['ok_mean_max_entropy']}")
    lines.append(f"  Fail mean max_entropy: {ed['fail_mean_max_entropy']}")
    lines.append(f"  Samples: {ed['n_ok_samples']} ok, {ed['n_fail_samples']} fail")
    lines.append("")

    # Spike location
    sl = profile["spike_location"]
    lines.append("SPIKE LOCATION")
    lines.append("-" * 40)
    lines.append(f"  OK spike quartiles: {sl['ok_spike_quartiles']}")
    lines.append(f"  Fail spike quartiles: {sl['fail_spike_quartiles']}")
    if sl["ok_mean_spike_pos"] is not None and sl["fail_mean_spike_pos"] is not None:
        diff = abs(sl["ok_mean_spike_pos"] - sl["fail_mean_spike_pos"])
        lines.append(f"  OK mean spike pos: {sl['ok_mean_spike_pos']}")
        lines.append(f"  Fail mean spike pos: {sl['fail_mean_spike_pos']}")
        lines.append(f"  Location difference: {diff:.3f}"
                     + (" (SIGNIFICANT)" if diff > 0.15 else " (small)"))
    lines.append("")

    # Spike threshold
    st = profile["spike_threshold_calibrated"]
    lines.append("SPIKE THRESHOLD (CALIBRATED)")
    lines.append("-" * 40)
    lines.append(f"  Threshold: {st['threshold']}")
    lines.append(f"  Accuracy: {st['accuracy']}")
    lines.append(f"  Direction: {st['direction']}")
    lines.append("")

    # Coverage matrix
    lines.append("COVERAGE MATRIX")
    lines.append("-" * 40)
    lines.append(f"  Total failures: {profile['total_failures']}")
    lines.append(f"  Total recoverable: {profile['total_recoverable']}")
    lines.append(f"  {'Intervention':<22} {'Recovered':>10} {'Unique':>8}")
    for interv in INTERVENTIONS:
        if interv in profile["coverage_matrix"]:
            cm = profile["coverage_matrix"][interv]
            lines.append(f"  {interv:<22} {cm['recovered']:>10} {cm['unique_recovered']:>8}")
    lines.append("")

    # Per-error-type
    lines.append("PER-ERROR-TYPE EFFECTIVENESS")
    lines.append("-" * 40)
    for etype, interventions in profile.get("error_type_effectiveness", {}).items():
        lines.append(f"  {etype}:")
        for interv, stats in interventions.items():
            if stats["attempted"] > 0:
                lines.append(f"    {interv:<22} {stats['recovered']}/{stats['attempted']} "
                             f"({stats['rate']:.0%})")
    lines.append("")

    # Recommended order
    lines.append("RECOMMENDED INTERVENTION ORDER (greedy set cover)")
    lines.append("-" * 40)
    for i, rec in enumerate(profile["recommended_intervention_order"]):
        lines.append(f"  {i+1}. {rec['intervention']:<22} +{rec['new_coverage']} new recoveries")
    lines.append("")

    # Architect spike vs coder quality
    arch_data = profile.get("arch_spike_vs_coder_quality", [])
    if arch_data:
        lines.append("ARCHITECT SPIKE vs CODER QUALITY")
        lines.append("-" * 40)
        recovered = [a for a in arch_data if a["recovered"]]
        not_recovered = [a for a in arch_data if not a["recovered"]]
        if recovered:
            rec_spikes = [a["arch_spike_quartile"] for a in recovered if a["arch_spike_quartile"] >= 0]
            if rec_spikes:
                lines.append(f"  Recovered: arch spike quartiles = {rec_spikes}")
        if not_recovered:
            norec_spikes = [a["arch_spike_quartile"] for a in not_recovered if a["arch_spike_quartile"] >= 0]
            if norec_spikes:
                lines.append(f"  Not recovered: arch spike quartiles = {norec_spikes}")
        lines.append("")

    # Creation/coding/deconstruction/repair combo
    lines.append("RECOMMENDED COMBO")
    lines.append("-" * 40)
    ed_dir = ed["direction"]
    st_thresh = st["threshold"]
    lines.append(f"  Creation (initial gen):")
    lines.append(f"    - Use calibrated spike_threshold={st_thresh} ({ed_dir})")
    if ed_dir == "high=bad":
        lines.append(f"    - If max_entropy > {st_thresh}, discard and regen at retry temp")
    elif ed_dir == "high=good":
        lines.append(f"    - If max_entropy < {st_thresh}, discard and regen (low entropy = bad for this model)")
    elif ed_dir == "none":
        lines.append(f"    - Entropy is NOT a useful signal for this model; skip spike detection")
    lines.append(f"  Coding (main approach):")
    lines.append(f"    - Initial gen with interface block (condition B)")
    lines.append(f"    - On failure: test_retry (feed failures back)")
    lines.append(f"  Deconstruction:")
    # Check if decompose has coverage
    decomp_cov = profile["coverage_matrix"].get("decompose", {})
    if decomp_cov.get("recovered", 0) > 0:
        lines.append(f"    - Decompose recovered {decomp_cov['recovered']} failures "
                     f"({decomp_cov.get('unique_recovered', 0)} unique)")
        lines.append(f"    - Use selectively (only on repeated failure)")
    else:
        lines.append(f"    - Decompose did NOT recover any failures for this model")
        lines.append(f"    - Skip decomposition for this model")
    lines.append(f"  Repair (escalation order):")
    for i, rec in enumerate(profile["recommended_intervention_order"]):
        lines.append(f"    {i+1}. {rec['intervention']}")
    lines.append("")

    return "\n".join(lines)


# ─── Converge: merge two profiles into a roster config ───────────────────────

def converge_profiles(coder_profile_path, architect_profile_path):
    """Merge a coder profile and an architect profile into a roster config.
    This is called after both models have been calibrated individually."""
    with open(coder_profile_path, encoding="utf-8") as f:
        coder = json.load(f)
    with open(architect_profile_path, encoding="utf-8") as f:
        architect = json.load(f)

    roster = {
        "converge_date": time.strftime("%Y-%m-%d %H:%M"),
        "coder": coder["model_label"],
        "architect": architect["model_label"],
    }

    # Coder config
    roster["coder_config"] = {
        "spike_threshold": coder["spike_threshold_calibrated"]["threshold"],
        "spike_direction": coder["entropy_direction"]["direction"],
        "spike_signal": "max_entropy",
        "retry_temps": [0.0, 0.3, 0.6],  # default; could be tuned
    }

    # Architect config — which architect interventions worked best
    arch_interventions = ["arch_design", "arch_trace_short", "arch_trace_long", "decompose"]
    best_arch = None
    best_cover = 0
    for interv in arch_interventions:
        cm = coder["coverage_matrix"].get(interv, {})
        if cm.get("recovered", 0) > best_cover:
            best_cover = cm["recovered"]
            best_arch = interv

    roster["architect_config"] = {
        "best_intervention": best_arch,
        "coverage": best_cover,
        "architect_spike_direction": architect["entropy_direction"]["direction"],
        "architect_spike_threshold": architect["spike_threshold_calibrated"]["threshold"],
    }

    # Tail length recommendation
    short_cov = coder["coverage_matrix"].get("arch_trace_short", {}).get("recovered", 0)
    long_cov = coder["coverage_matrix"].get("arch_trace_long", {}).get("recovered", 0)
    if long_cov > short_cov:
        roster["tail_recommendation"] = {
            "preferred": "long (400 tokens)",
            "long_coverage": long_cov,
            "short_coverage": short_cov,
        }
    elif short_cov > long_cov:
        roster["tail_recommendation"] = {
            "preferred": "short (50 tokens)",
            "long_coverage": long_cov,
            "short_coverage": short_cov,
        }
    else:
        roster["tail_recommendation"] = {
            "preferred": "either (equal coverage)",
            "long_coverage": long_cov,
            "short_coverage": short_cov,
        }

    # Full escalation order
    roster["escalation_order"] = coder["recommended_intervention_order"]

    # Architect spike location vs coder quality (cross-model signal)
    arch_spike_data = coder.get("arch_spike_vs_coder_quality", [])
    if arch_spike_data:
        recovered_spikes = [a["arch_spike_quartile"] for a in arch_spike_data
                           if a["recovered"] and a["arch_spike_quartile"] >= 0]
        norec_spikes = [a["arch_spike_quartile"] for a in arch_spike_data
                       if not a["recovered"] and a["arch_spike_quartile"] >= 0]
        roster["arch_spike_vs_coder"] = {
            "recovered_arch_spikes": recovered_spikes,
            "not_recovered_arch_spikes": norec_spikes,
            "note": "If recovered arch spikes cluster differently from not-recovered, "
                    "architect spike location predicts coder recovery success.",
        }

    return roster


# ─── Main ────────────────────────────────────────────────────────────────────

def calibrate_model(gguf_path, architect_path=None, n_repeats=2,
                     preset_overrides=None, thinking_override=None):
    """Run the full 4-phase calibration on one model.

    preset_overrides / thinking_override let the caller override find_config()'s
    result with values verified from the model's actual HF card (SKILL.md
    Step 3) — important for any model that isn't already in this script's own
    KNOWN_CONFIGS registry, which defaults to a generic, unverified preset.
    """
    config = find_config(gguf_path)
    if preset_overrides:
        config["preset"] = dict(config["preset"], **preset_overrides)
    if thinking_override is not None:
        config["thinking"] = thinking_override
    label = config["label"]
    print(f"\n{'='*70}")
    print(f"CALIBRATING: {label}")
    print(f"File: {os.path.basename(gguf_path)}")
    print(f"Thinking: {config.get('thinking', False)}")
    print(f"Preset: {config['preset']}")
    if fname_lower := os.path.basename(gguf_path).lower():
        if fname_lower not in KNOWN_CONFIGS and not preset_overrides and thinking_override is None:
            print("WARNING: this model isn't in the built-in registry — using a generic "
                  "default preset (temp=0.0, top_k=20, thinking=False). Check the model's "
                  "HF card (SKILL.md Step 3) and pass --temp/--top-k/--thinking etc. if "
                  "those defaults are wrong for this model. Wrong presets produce silent "
                  "garbage data, not an error.")
    print(f"{'='*70}\n")

    # Load model
    print(f"  Loading model...", flush=True)
    t0 = time.time()
    coder_llm = m.load_model(gguf_path, config["fmt"])
    print(f"  Loaded in {time.time()-t0:.1f}s", flush=True)

    # Setup entropy: build blacklist + calibrate thresholds
    global _current_blacklist
    struggle_base, spike_threshold, _plateau, _ed, _cd = sp.setup_model_entropy(
        coder_llm, config["preset"], label=label)
    config["spike_threshold"] = spike_threshold
    config["struggle_base"] = struggle_base

    # Load architect if provided
    arch_llm = None
    arch_config = None
    if architect_path:
        arch_config = find_config(architect_path)
        # architect_path is already a resolved, checked path (main() resolved it
        # against DOWNLOADS if needed) — use it directly. Previously this
        # re-joined DOWNLOADS with arch_config["file"], which silently discarded
        # the real path for any architect not already in KNOWN_CONFIGS.
        arch_path_full = architect_path
        if not os.path.exists(arch_path_full):
            arch_path_full = architect_path
        if os.path.exists(arch_path_full):
            print(f"\n  Loading architect: {arch_config['label']}...", flush=True)
            t0 = time.time()
            arch_llm = m.load_model(arch_path_full, arch_config["fmt"])
            print(f"  Loaded in {time.time()-t0:.1f}s", flush=True)
            # Architect also needs entropy setup
            old_bl = _current_blacklist
            sp.setup_model_entropy(arch_llm, arch_config["preset"], label=arch_config["label"])
            _current_blacklist = old_bl  # restore coder's blacklist
        else:
            print(f"  WARNING: Architect model not found at {arch_path_full}", flush=True)

    # Phase 1: Probe
    print(f"\n{'='*70}")
    print(f"PHASE 1: PROBE ({n_repeats} repeats x {len(unified_tasks())} tasks)")
    print(f"{'='*70}")
    probe_results = phase1_probe(coder_llm, config, n_repeats=n_repeats)
    failures = [r for r in probe_results if not r["ok"]]
    n_ok = sum(1 for r in probe_results if r["ok"])
    print(f"\n  Probe complete: {n_ok}/{len(probe_results)} passed, "
          f"{len(failures)} failures to sweep", flush=True)

    # Phase 2: Intervention Sweep
    print(f"\n{'='*70}")
    print(f"PHASE 2: INTERVENTION SWEEP ({len(failures)} failures x {len(INTERVENTIONS)} interventions)")
    print(f"{'='*70}")
    intervention_results = phase2_interventions(
        coder_llm, config, arch_llm, arch_config, probe_results)

    # Phase 3: Analysis
    print(f"\n{'='*70}")
    print(f"PHASE 3: ANALYSIS")
    print(f"{'='*70}")
    profile = phase3_analyze(probe_results, intervention_results, label)
    profile["model_file"] = os.path.basename(gguf_path)
    profile["config"] = config

    # Phase 4: Recommendation
    print(f"\n{'='*70}")
    print(f"PHASE 4: RECOMMENDATION")
    print(f"{'='*70}")
    report = phase4_recommend(profile, label)
    print(report)

    # Save profile
    profile_path = os.path.join(BENCH, f"_calibration_{label}.json")
    with open(profile_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2, default=str)
    print(f"\n  Profile saved: {profile_path}")

    # Save report
    report_path = os.path.join(BENCH, f"_calibration_{label}_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  Report saved: {report_path}")

    # Save raw results
    raw_path = os.path.join(BENCH, f"_calibration_{label}_raw.jsonl")
    with open(raw_path, "w", encoding="utf-8") as f:
        for r in probe_results:
            f.write(json.dumps(r, default=str) + "\n")
        for r in intervention_results:
            f.write(json.dumps(r, default=str) + "\n")
    print(f"  Raw data saved: {raw_path}")

    # Cleanup
    del coder_llm
    if arch_llm:
        del arch_llm
    gc.collect()
    time.sleep(2)

    return profile_path


def main():
    parser = argparse.ArgumentParser(
        description="Calibrate a model's creation/repair/decompose profile")
    parser.add_argument("--model", action="append", required=False,
                        help="Path or filename of model to calibrate (can repeat)")
    parser.add_argument("--architect", action="append", required=False,
                        help="Path or filename of architect model (for intervention sweep)")
    parser.add_argument("--converge", nargs=2, metavar=("CODER_PROFILE", "ARCH_PROFILE"),
                        help="Merge two calibrated profiles into a roster config")
    parser.add_argument("--repeats", type=int, default=2,
                        help="Number of repeats per task in probe phase (default 2)")
    parser.add_argument("--temp", type=float, default=None,
                        help="Override sampling temperature (check the model's HF card first)")
    parser.add_argument("--top-p", type=float, default=None, help="Override top_p")
    parser.add_argument("--top-k", type=int, default=None, help="Override top_k")
    parser.add_argument("--min-p", type=float, default=None, help="Override min_p")
    parser.add_argument("--repeat-penalty", type=float, default=None,
                        help="Override repeat_penalty")
    parser.add_argument("--presence-penalty", type=float, default=None,
                        help="Override presence_penalty")
    thinking_group = parser.add_mutually_exclusive_group()
    thinking_group.add_argument("--thinking", dest="thinking", action="store_true",
                        default=None,
                        help="Force thinking-mode handling (bumps max_tokens, "
                             "expects <think> blocks). Set this if the model's "
                             "card says it always/optionally reasons before answering.")
    thinking_group.add_argument("--no-thinking", dest="thinking", action="store_false",
                        help="Force non-thinking-mode handling")
    args = parser.parse_args()

    # Any model not already in this script's own registry (i.e. every model a
    # buyer actually points this at) falls back to a generic default preset
    # instead of the card-verified one — see find_config() below. These flags
    # let you pass in what you verified from the model's card/README per
    # SKILL.md Step 3, rather than silently running on the generic default.
    cli_overrides = {}
    for flag, key in (("temp", "temp"), ("top_p", "top_p"), ("top_k", "top_k"),
                       ("min_p", "min_p"), ("repeat_penalty", "repeat_penalty"),
                       ("presence_penalty", "presence_penalty")):
        val = getattr(args, flag)
        if val is not None:
            cli_overrides[key] = val

    if args.converge:
        print("CONVERGING PROFILES")
        roster = converge_profiles(args.converge[0], args.converge[1])
        roster_path = os.path.join(BENCH, "_calibration_roster.json")
        with open(roster_path, "w", encoding="utf-8") as f:
            json.dump(roster, f, indent=2, default=str)
        print(f"\nRoster config saved: {roster_path}")
        print(json.dumps(roster, indent=2, default=str))
        return

    if not args.model:
        parser.error("--model is required (unless using --converge)")

    # Resolve model paths
    model_paths = []
    for mp in args.model:
        if os.path.isabs(mp) and os.path.exists(mp):
            model_paths.append(mp)
        else:
            full = os.path.join(DOWNLOADS, mp)
            if os.path.exists(full):
                model_paths.append(full)
            else:
                print(f"ERROR: Model not found: {mp}")
                sys.exit(1)

    # Resolve architect path (use first one for all models)
    arch_path = None
    if args.architect:
        ap = args.architect[0]
        if os.path.isabs(ap) and os.path.exists(ap):
            arch_path = ap
        else:
            full = os.path.join(DOWNLOADS, ap)
            if os.path.exists(full):
                arch_path = full
            else:
                print(f"WARNING: Architect not found: {ap}")

    # Calibrate each model
    profile_paths = []
    for mp in model_paths:
        profile_path = calibrate_model(mp, architect_path=arch_path, n_repeats=args.repeats,
                                        preset_overrides=cli_overrides,
                                        thinking_override=args.thinking)
        profile_paths.append(profile_path)

    # If we calibrated exactly 2 models, offer to converge
    if len(profile_paths) == 2:
        print(f"\n{'='*70}")
        print(f"Both models calibrated. Run --converge to merge into a roster config:")
        print(f"  python _calibrate_pipeline.py --converge \"{profile_paths[0]}\" \"{profile_paths[1]}\"")
        print(f"{'='*70}")


if __name__ == "__main__":
    main()
