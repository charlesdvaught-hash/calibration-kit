# -*- coding: utf-8 -*-
"""Solving pipeline — combines every mechanism that showed accuracy gains
across the full benchmark history. Goal: actually SOLVE the 5 multi-file
tasks, not just measure.

Mechanisms combined (each grounded in prior evidence):
  1. Deterministic interface harvest (condition B from assembly bench)
     — coders default to reinventing siblings; explicit interfaces fix this
  2. Spike detection → discard & regen (entropy v2 experiment)
     — per-model max_entropy threshold; bad=high is the one universal signal
  3. Test-code-retry (streamlined benchmark)
     — run tests, feed failures back; this is the streamlined approach that
       got Granite to 88% and was the cheapest effective mechanism
  4. Skeleton-then-fill (condition E from assembly bench)
     — strongest no-architect strategy (36/51 for granite). Two-call split:
       skeleton first, then fill. Cheap, no architect needed.
  5. Architect prompt_design (exp 4 + exp 6 — STRONGEST recovery evidence)
     — architect writes a *prompt for the coder*, not just reasoning.
       Recovered phi/rle_decode 0→5, qwen/math_eval 2→5, loco/math_eval 1→4.
       Targeted length 100-400 tokens worked best.
  6. Architect trace injection (assembly bench condition C)
     — architect's reasoning about wiring injected into coder prompt.
       Different from prompt_design: reasoning, not instructions.
  7. Temp-sweep on retry (MMV findings)
     — temperature diversity barely helps (+1pp) BUT trying a different temp
       on retry is cheap and occasionally breaks a stuck bug. Not banked on.
  8. Selective decomposition on final retry (EXPERIMENTS.md)
     — decompose helps hard logic, hurts easy tasks. Only fire on repeated
       failure, never upfront. Last resort before giving up.
  7. Full regen with architect draft as last resort (adaptive routing)
     — same-test-failed-twice → full regen. Last step before giving up.

What is NOT included (evidence says no or not yet):
  - Full pipeline (plan→review→vote): strictly worse, 3.2x cost
  - MMV with k=5 upfront: barely helps, failures correlated
  - Repair MMV: worst approach (53%), error context anchors model
  - Evidence-grounded critic: added nothing
  - C_anchored: zero unique coverage
  - self_review SEARCH/REPLACE: universally dead at 3-4B

Per-model design (no universal rules):
  - Each coder has its own spike threshold (from entropy v2 data or default)
  - Each coder has its own retry temp sequence
  - Each architect has correct HF-documented configs
  - Decomposition is selective (only on retry, never upfront)

Usage:
    python _solve_pipeline.py
"""
import sys, os, json, tempfile, subprocess, ast, re, gc, time, math

for _stream in (sys.stdout, sys.stderr):
    # Guarded: when a process is launched with no attached console (pythonw,
    # some Windows background-launch styles), these are None and an
    # unguarded .reconfigure() kills the run on line 1 with a bare
    # AttributeError in a log the user may never look at.
    try:
        _stream.reconfigure(encoding='utf-8', errors='replace')
    except (AttributeError, ValueError, OSError):
        pass

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
DOWNLOADS = os.environ.get("CALIBRATION_KIT_MODEL_DIR", os.getcwd())
OUT = os.path.join(BENCH_DIR, "_solve_pipeline_results.jsonl")

sys.path.insert(0, BENCH_DIR)
import _multifile_assembly as m
import _test_harness as th

# ─── Correct configs (verified from HF model cards) ──────────────────────────
# Sources:
#   Qwen3.5: HuggingFace model card recommended sampling params
#   VibeThinker: HuggingFace model card
#   Granite: IBM docs (temp=0 for most inferencing)
#   Phi-4-mini: Microsoft docs (do_sample=False, greedy)
#   Qwen3-4B-Instruct-2507: HF card (temp=0.7, top_p=0.8, top_k=20)
# Empirical per-model findings (e.g. Dave's temp=0.02-0.04 range for qwen
# coding) are NOT baked in here -- surface them via calibration sweep output
# or one-off --temp/--top-p/--top-k CLI overrides, never as silent default
# edits. See CORE_MODEL_CONFIGS.md for full source citations.

CODERS = [
    {
        "file": "granite-4.1-3b-Q5_K_M.gguf", "label": "granite",
        "fmt": "chatml",
        # Granite: greedy is correct per 33-model sweep (88% at temp=0)
        "preset": {"temp": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
                   "repeat_penalty": 1.0, "presence_penalty": 0.0},
        # Per-model spike threshold from entropy v2:
        # granite max_entropy threshold=1.2513, precision=62%, recall=89%
        "spike_threshold": 1.25,  # max_entropy above this → discard & regen
        "spike_signal": "max_entropy",
        # Retry temp sequence: try slightly higher temps on retry
        # (MMV showed temp diversity occasionally breaks stuck bugs)
        "retry_temps": [0.0, 0.3, 0.5],
    },
    {
        "file": "Qwen_Qwen3-4B-Instruct-2507-Q5_K_L.gguf", "label": "qwen3-4b-instruct",
        "fmt": "chatml",
        # Card-verified (HF Qwen/Qwen3-4B-Instruct-2507): temp=0.7, top_p=0.8,
        # top_k=20, presence_penalty=0 default (optional 0-2; card warns higher
        # values may cause language mixing). Do NOT use Qwen3.5 configs.
        "preset": {"temp": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                   "repeat_penalty": 1.0, "presence_penalty": 0.0},
        # No entropy v2 data for this model; use conservative default
        "spike_threshold": 1.5,
        "spike_signal": "max_entropy",
        "retry_temps": [0.0, 0.6, 0.7],
    },
    {
        "file": "microsoft_Phi-4-mini-instruct-Q5_K_L.gguf", "label": "phi-4-mini",
        "fmt": "chatml",
        # Card-verified (HF microsoft/Phi-4-mini-instruct): do_sample=False,
        # temp=0.0 (greedy). No top_p/top_k/presence_penalty specified by
        # Microsoft -- left at neutral/inert values, not invented ones.
        "preset": {"temp": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
                   "repeat_penalty": 1.0, "presence_penalty": 0.0},
        # No entropy v2 data; use conservative default
        "spike_threshold": 1.5,
        "spike_signal": "max_entropy",
        "retry_temps": [0.0, 0.3, 0.7],
    },
]

ARCHITECT = {
    "file": "Qwen3.5-text-4B-Q5_K_M.gguf", "label": "qwen3.5-text-4b",
    "fmt": "chatml",
    # Card-verified against Qwen/Qwen3.5-4B README "Best Practices" (2026-09-04).
    # That card offers four sampling sets; this is **Thinking mode for precise
    # coding tasks**, chosen because the architect's job here is writing
    # skeletons, design traces and decompositions for a coder:
    #   temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
    #   presence_penalty=0.0, repetition_penalty=1.0
    #
    # Two corrections from what shipped before:
    #  1. The old comment claimed "instruct reasoning" while the values were
    #     actually the card's *thinking-mode general* set. The card's real
    #     instruct-reasoning set is temp=1.0/top_p=1.0/top_k=40/pp=2.0 --
    #     nothing shipped ever used it. The comment was wrong, not the values.
    #  2. "thinking" was never declared, so it defaulted to False. Qwen3.5
    #     thinks by default, and the preset in use was a thinking-mode preset,
    #     so the pipeline was running a thinking model under non-thinking
    #     handling. Now declared explicitly.
    "preset": {"temp": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
               "repeat_penalty": 1.0, "presence_penalty": 0.0},
    "thinking": True,
}

MAX_RETRIES = 6  # total attempts per task (1 initial + 5 retries)
N_REPEATS = 3

# ─── Structural token blacklist (Pass 1: token-type whitelist) ──────────────
# Built once per model load by scanning the GGUF's own vocab via token_to_piece.
# No external tokenizer download — uses the exact tokenizer the GGUF was built with.

_PUNCT_CHARS = frozenset('.,;:!?()[]{}=+-*/<>|&"\'@#`~^%\\')

def build_structural_blacklist(llm):
    """Scan the model's vocab once. Returns frozenset of structural token IDs
    (whitespace, punctuation, control/special tokens).

    Cost: ~1-2s for 200k vocab. Amortized across every generation that session.

    Note: token_to_piece returns fixed-width buffers padded with null bytes,
    so we strip null padding before classifying the token's surface form.
    """
    n_vocab = llm.n_vocab()
    structural = set()
    model = llm._model  # LlamaModel — exposes token_to_piece
    for tid in range(n_vocab):
        try:
            b = model.token_to_piece(tid)
        except Exception:
            continue
        if not b:
            continue
        # Strip null padding — token_to_piece returns fixed-width buffers
        # padded with \x00. The actual token text is everything before the
        # first null byte (or the full buffer if no nulls).
        null_idx = b.find(b'\x00')
        if null_idx >= 0:
            b = b[:null_idx]
        if not b:
            continue
        s = b.decode('utf-8', errors='replace')
        if not s.strip():
            # Pure whitespace/newline
            structural.add(tid)
        elif s.startswith('<|') and s.endswith('|>'):
            # Special tokens: <|im_end|>, <|end|>, <|tool_call|>, etc.
            structural.add(tid)
        elif s in ('</s>', '<|end|>', '<|eot_id|>', '<end_of_turn>'):
            structural.add(tid)
        else:
            stripped = s.lstrip()
            if stripped and all(c in _PUNCT_CHARS for c in stripped):
                structural.add(tid)
    return frozenset(structural)


# ─── Entropy collection with trajectory stats ────────────────────────────────
# Pass 1: structural tokens are filtered out of semantic entropy via the blacklist.
# Pass 2: top-20 logit crop (already in place — isolates true competition).
# Pass 3: rolling 4-token window plateau detection, computed in-memory.

class GenTimeout(Exception):
    """Raised from inside the logits processor when a single generation
    exceeds its wall-clock budget. Aborts that generation only."""
    pass


# Per-generation wall-clock budget in seconds. None = no limit.
# Set via set_gen_timeout() or the CALKIT_GEN_TIMEOUT environment variable.
_GEN_TIMEOUT_S = None
_e = os.environ.get("CALKIT_GEN_TIMEOUT", "").strip()
if _e:
    try:
        _GEN_TIMEOUT_S = float(_e) or None
    except ValueError:
        _GEN_TIMEOUT_S = None


def set_gen_timeout(seconds):
    """Set the per-generation wall-clock budget (seconds); None disables it."""
    global _GEN_TIMEOUT_S
    _GEN_TIMEOUT_S = float(seconds) if seconds else None


class EntropyTrajectory:
    """Collects per-token entropy, splits structural vs semantic, and tracks
    max/head for spike detection. The rolling-window plateau flag (Pass 3)
    is computed in-memory so no per-token trajectory needs to be saved.

    plateau_threshold: auto-calibrated per model from passing runs.
    Falls back to 0.5 (original hardcoded value) if not set.
    """
    def __init__(self, blacklist=None, plateau_threshold=0.5, timeout=None):
        self.bl = blacklist or frozenset()
        self.plateau_threshold = plateau_threshold
        self.deadline = (time.time() + timeout) if timeout else None
        self.structural = []   # entropy of punctuation/whitespace/control
        self.semantic = []     # entropy of actual text tokens

    def __call__(self, tokens, logits):
        if self.deadline is not None and time.time() > self.deadline:
            raise GenTimeout("generation exceeded wall-clock budget")
        import numpy as np
        top20 = np.sort(logits)[-20:]
        probs = np.exp(top20 - np.max(top20))
        probs = probs / probs.sum()
        ent = float(-np.sum(probs * np.log(probs + 1e-10)))
        # argmax = the token that will be sampled (exact for temp=0, good proxy otherwise)
        token_id = int(np.argmax(logits))
        if token_id in self.bl:
            self.structural.append(ent)
        else:
            self.semantic.append(ent)
        return logits

    def stats(self):
        s = self.semantic
        if not s:
            return {"mean_entropy": 0, "max_entropy": 0, "head_entropy": 0,
                    "n_tokens": len(self.structural), "n_semantic": 0,
                    "plateau": False, "plateau_threshold": self.plateau_threshold,
                    "spike_position": -1, "spike_intensity": 0,
                    "spike_position_pct": -1, "top3_spikes": []}
        n = len(s)
        q1 = max(1, n // 4)
        mean_ent = sum(s) / n
        max_ent = max(s)
        # Spike location: position of max entropy in the semantic trajectory
        spike_pos = s.index(max_ent)
        spike_position_pct = spike_pos / n if n > 0 else 0
        # Spike intensity: how far above the mean (in nats)
        spike_intensity = max_ent - mean_ent
        # Top-3 spikes (value, position, position_pct) for richer analysis
        indexed = sorted(enumerate(s), key=lambda x: -x[1])[:3]
        top3_spikes = [{"value": round(v, 4), "position": p, "position_pct": round(p / n, 4)}
                       for p, v in indexed]
        # Pass 3: rolling 4-token window — flag if avg stays above threshold
        # for 3+ consecutive windows. A sustained plateau = genuine logic
        # struggle; a single-token spike = structural noise.
        PLATEAU_THRESHOLD = self.plateau_threshold
        PLATEAU_MIN_RUN = 3
        plateau = False
        plateau_start = -1
        run = 0
        for i in range(n):
            window = s[max(0, i - 3):i + 1]
            if sum(window) / len(window) > PLATEAU_THRESHOLD:
                run += 1
                if run >= PLATEAU_MIN_RUN and not plateau:
                    plateau = True
                    plateau_start = i - PLATEAU_MIN_RUN + 1
                    break
            else:
                run = 0
        return {
            "mean_entropy": mean_ent,           # semantic-only (Pass 1)
            "max_entropy": max_ent,
            "head_entropy": sum(s[:q1]) / q1,
            "n_tokens": n + len(self.structural),
            "n_semantic": n,
            "plateau": plateau,                 # Pass 3, computed in-memory
            "plateau_threshold": PLATEAU_THRESHOLD,  # report what was used
            "plateau_start": plateau_start,     # position where plateau begins (-1 if none)
            "plateau_start_pct": plateau_start / n if plateau_start >= 0 and n > 0 else -1,
            "spike_position": spike_pos,        # token index of max entropy
            "spike_position_pct": round(spike_position_pct, 4),  # 0.0=start, 1.0=end
            "spike_intensity": round(spike_intensity, 4),  # max - mean (nats)
            "top3_spikes": top3_spikes,         # top 3 (value, pos, pos_pct)
        }


# ─── Auto-calibration: derive thresholds from passing runs ──────────────────
# Run trivial AND medium tasks at load time. Trivial tasks alone produce
# near-zero entropy for greedy models (Granite temp=0.0), causing calibration
# to degenerate. Medium tasks require actual logic (branching, loops) and
# produce meaningful entropy even at temp=0.0.

CALIBRATION_TASKS_TRIVIAL = [
    "Write a Python function called `add(a, b)` that returns a + b. Output only the code.",
    "Write a Python function called `is_even(n)` that returns True if n is even. Output only the code.",
    "Write a Python function called `square(x)` that returns x * x. Output only the code.",
]

CALIBRATION_TASKS_MEDIUM = [
    "Write a Python function called `count_by_key(items, key)` that takes a list of dicts and a key, and returns a dict mapping each value of that key to its count. Output only the code.",
    "Write a Python function called `merge_sorted(a, b)` that merges two sorted lists into one sorted list. Output only the code.",
]

def _check_calibration_output(text, task_desc):
    """Quick check if a calibration output is syntactically valid Python
    and contains a function definition. Returns (ok, func_name)."""
    code = text
    import re as _re
    m = _re.search(r'```(?:python)?\s*\n(.*?)```', text, _re.DOTALL)
    if m:
        code = m.group(1)
    try:
        compile(code, '<cal>', 'exec')
    except SyntaxError:
        return False, ""
    # Check it has a def
    m = _re.search(r'def\s+(\w+)', code)
    return m is not None, m.group(1) if m else ""


def calibrate_model(llm, preset, blacklist, n_trivial=3, n_medium=2):
    """Run trivial + medium tasks to derive thresholds AND discover the
    entropy→correctness direction for this model.

    Returns (struggle_base, spike_threshold, plateau_threshold, entropy_direction,
              calibration_data):
      - struggle_base: for check_for_struggle
      - spike_threshold: for spike detection — discard & regen if max_entropy exceeds this
      - plateau_threshold: for rolling-window plateau detection
      - entropy_direction: "high_bad" (high entropy → wrong, discard high),
                           "high_good" (high entropy → right, discard low),
                           "none" (no correlation, spike detection useless)
      - calibration_data: list of per-task {entropy, correct, task_desc} for analysis

    The entropy_direction is discovered by correlating entropy with correctness
    across the calibration runs. This is model-specific — we cannot assume
    high entropy always means wrong.
    """
    global _current_blacklist, _current_plateau_threshold
    _current_blacklist = blacklist
    ratios = []
    max_ents = []
    mean_ents = []
    calibration_data = []

    all_tasks = (
        [("trivial", t) for t in CALIBRATION_TASKS_TRIVIAL[:n_trivial]] +
        [("medium", t) for t in CALIBRATION_TASKS_MEDIUM[:n_medium]]
    )

    for difficulty, task in all_tasks:
        text, stats, elapsed = gen_with_trajectory(llm, task, preset, CODER_SYS, max_tokens=300)
        if stats.get("n_semantic", 0) < 5:
            calibration_data.append({"difficulty": difficulty, "task": task[:60],
                                     "n_semantic": 0, "max_entropy": 0, "mean_entropy": 0,
                                     "correct": False, "skipped": True})
            continue
        sem = stats["n_semantic"]
        max_ent = stats["max_entropy"]
        mean_ent = stats["mean_entropy"]
        max_ents.append(max_ent)
        mean_ents.append(mean_ent)
        # Check if the output is correct (syntax + has function def)
        ok, func_name = _check_calibration_output(text, task)
        # struggle_value / (n_semantic/100)^0.5 = the ratio we need base to exceed
        sv = max_ent * (sem / 100.0)
        ratio = sv / ((sem / 100.0) ** 0.5)
        ratios.append(ratio)
        calibration_data.append({"difficulty": difficulty, "task": task[:60],
                                 "n_semantic": sem, "max_entropy": round(max_ent, 4),
                                 "mean_entropy": round(mean_ent, 4),
                                 "correct": ok, "func": func_name})

    if not ratios:
        return 1.5, 1.5, 0.5, "none", calibration_data

    base = max(ratios) * 1.3
    spike = max(max_ents) * 1.5  # raised from 1.3: v2 data showed 1.3 fired on 100% of cases
    # Plateau threshold: 2x the worst mean entropy from passing runs.
    plateau = max(max(mean_ents) * 2.0, 0.1)
    plateau = min(plateau, 0.5)

    # Discover entropy direction: correlate max_entropy with correctness
    valid_runs = [c for c in calibration_data if not c.get("skipped")]
    if len(valid_runs) >= 3:
        correct_ents = [c["max_entropy"] for c in valid_runs if c["correct"]]
        wrong_ents = [c["max_entropy"] for c in valid_runs if not c["correct"]]
        if correct_ents and wrong_ents:
            mean_correct = sum(correct_ents) / len(correct_ents)
            mean_wrong = sum(wrong_ents) / len(wrong_ents)
            if mean_wrong > mean_correct * 1.3:
                entropy_direction = "high_bad"   # high entropy → wrong
            elif mean_correct > mean_wrong * 1.3:
                entropy_direction = "high_good"  # high entropy → right
            else:
                entropy_direction = "none"       # no clear signal
        elif correct_ents and not wrong_ents:
            # All correct — can't determine direction from calibration alone.
            # Defaulting to high_bad is WRONG: the v2 data showed Qwen solves
            # all calibration tasks but has high_good direction (high entropy =
            # correct). Defaulting to high_bad caused 20/22 false alarm spike
            # triggers on Qwen. Use "none" instead — spike detection stays off
            # until we have real failure data to correlate against.
            entropy_direction = "none"
        else:
            # All wrong — can't determine direction
            entropy_direction = "none"
    else:
        entropy_direction = "none"

    return round(base, 4), round(spike, 4), round(plateau, 4), entropy_direction, calibration_data


# ─── Struggle detection (auto-calibrated, model-agnostic) ───────────────────

def check_for_struggle(mean_entropy, max_entropy, head_entropy, n_tokens,
                       n_semantic=None, struggle_base=1.5):
    """Evaluates entropy summary statistics to detect if a small model struggled
    during generation. Uses n_semantic (Pass 1) to auto-correct for models that
    emit more structural noise, and a calibrated base constant instead of a
    hardcoded absolute threshold.

    Args:
        struggle_base: derived from calibrate_model() — the model's own passing
                       behavior defines its normal range. Falls back to 1.5.
    """
    sem = max(n_semantic if n_semantic is not None else n_tokens, 1)

    # Struggle value scales peak uncertainty by SEMANTIC content length
    struggle_value = max_entropy * (sem / 100.0)

    # Spike ratio catches sudden catastrophic logic breaks (ratio, model-agnostic)
    spike_ratio = max_entropy / (mean_entropy + 1e-9)

    # Initialization panic: model stumbled while planning its skeleton
    initialization_panic = head_entropy > (2.0 * mean_entropy)

    # Threshold scales with sqrt(n_semantic) — longer responses naturally have
    # higher max_entropy (more chances to spike), so the bar rises with length
    struggle_threshold = struggle_base * (sem / 100.0) ** 0.5

    is_flagged = (
        struggle_value > struggle_threshold or
        spike_ratio > 50.0 or
        initialization_panic
    )

    return {
        "struggle_value": round(struggle_value, 4),
        "struggle_threshold": round(struggle_threshold, 4),
        "spike_ratio": round(spike_ratio, 4),
        "initialization_panic": initialization_panic,
        "flag_for_review": is_flagged,
    }


# Module-level blacklist — set by main() at model load time.
# This avoids changing every gen_with_trajectory call site.
_current_blacklist = None
_current_plateau_threshold = 0.5  # default; overridden by calibrate_model


def setup_model_entropy(llm, preset, label=""):
    """One-call setup: build structural blacklist + calibrate thresholds +
    discover entropy direction.

    Returns (struggle_base, spike_threshold, plateau_threshold, entropy_direction,
             calibration_data) so callers can store them on their coder config
    dicts. Also sets the module-level _current_blacklist and
    _current_plateau_threshold so all subsequent gen_with_trajectory /
    gen_architect calls use them.
    """
    global _current_blacklist, _current_plateau_threshold
    t0 = time.time()
    _current_blacklist = build_structural_blacklist(llm)
    n_struct = len(_current_blacklist)
    if label:
        print(f"  [{label}] Blacklist: {n_struct} structural tokens "
              f"({100*n_struct/llm.n_vocab():.1f}% of vocab) "
              f"in {time.time()-t0:.1f}s", flush=True)
    t0 = time.time()
    struggle_base, spike_threshold, plateau_threshold, entropy_direction, cal_data = (
        calibrate_model(llm, preset, _current_blacklist))
    _current_plateau_threshold = plateau_threshold
    if label:
        print(f"  [{label}] Struggle base: {struggle_base}  "
              f"Spike threshold: {spike_threshold}  "
              f"Plateau threshold: {plateau_threshold}  "
              f"Entropy direction: {entropy_direction} "
              f"(calibrated in {time.time()-t0:.1f}s)", flush=True)
        # Print per-task calibration results
        for c in cal_data:
            if c.get("skipped"):
                print(f"    {c['difficulty']:7s} SKIP (degenerate): {c['task']}", flush=True)
            else:
                print(f"    {c['difficulty']:7s} max_ent={c['max_entropy']:.4f} "
                      f"correct={c['correct']} func={c.get('func','')}: {c['task'][:50]}",
                      flush=True)
    return struggle_base, spike_threshold, plateau_threshold, entropy_direction, cal_data

def gen_with_trajectory(llm, user, preset, sys_prompt, max_tokens=1200):
    """Generate code with full entropy trajectory capture.
    Uses the module-level blacklist if set (Pass 1: structural token filtering)."""
    p = f"<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    stop_local = ["<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|end|>", "</s>"]
    collector = EntropyTrajectory(_current_blacklist, _current_plateau_threshold,
                                  timeout=_GEN_TIMEOUT_S)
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
        try:
            r = llm.create_completion(p, **kwargs)
        except GenTimeout:
            raise
        except Exception:
            # presence_penalty might not be supported in all llama_cpp versions
            kwargs.pop("presence_penalty", None)
            r = llm.create_completion(p, **kwargs)
    except GenTimeout:
        elapsed = time.time() - t0
        print(f"    [timeout] generation aborted after {elapsed:.0f}s "
              f"(budget {_GEN_TIMEOUT_S:.0f}s)", flush=True)
        stats = collector.stats()
        stats["timed_out"] = True
        return "", stats, elapsed
    elapsed = time.time() - t0
    text = r["choices"][0]["text"]
    stats = collector.stats()
    return text, stats, elapsed


def gen_architect(llm, user, preset):
    """Generate architect output with correct configs."""
    sys_prompt = m.ARCHITECT_SYS
    p = f"<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    stop_local = ["<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|end|>", "</s>"]
    collector = EntropyTrajectory(_current_blacklist, _current_plateau_threshold,
                                  timeout=_GEN_TIMEOUT_S)
    kwargs = {
        "max_tokens": 2048,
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
        try:
            r = llm.create_completion(p, **kwargs)
        except GenTimeout:
            raise
        except Exception:
            kwargs.pop("presence_penalty", None)
            r = llm.create_completion(p, **kwargs)
    except GenTimeout:
        elapsed = time.time() - t0
        print(f"    [timeout] architect generation aborted after {elapsed:.0f}s "
              f"(budget {_GEN_TIMEOUT_S:.0f}s)", flush=True)
        stats = collector.stats()
        stats["timed_out"] = True
        return "", stats, elapsed
    elapsed = time.time() - t0
    text = r["choices"][0]["text"]
    stats = collector.stats()  # Capture architect entropy (Signal 2 — was discarded before)
    return text, stats, elapsed


# ─── Prompt builders for each retry stage ────────────────────────────────────

CODER_SYS = m.CODER_SYS

def prompt_initial(task):
    """Stage 0: bundled interfaces + task (condition B style)."""
    iface = m.build_interface_block(task)
    return (
        f"{iface}\n\n"
        f"Task: {task['task_desc']}\n\n"
        f"Write {task['wiring_file']}. Import from the modules above. "
        f"Use their functions — do NOT reinvent them. Output only the code."
    )

def prompt_test_retry(task, code, failures, test_output):
    """Stage 1: test-code-retry (streamlined approach).
    Feed the test failures back to the coder."""
    iface = m.build_interface_block(task)
    fail_text = "\n".join(f"  - {f}" for f in failures[:4])
    return (
        f"{iface}\n\n"
        f"Task: {task['task_desc']}\n\n"
        f"Your previous code had these test failures:\n{fail_text}\n\n"
        f"Test output:\n{test_output[:500]}\n\n"
        f"Fix the code. Write the complete {task['wiring_file']}. "
        f"Import from the modules above. Output only the code."
    )

def prompt_temp_retry(task, code, failures, temp):
    """Stage 2: same as test retry but at a different temperature."""
    iface = m.build_interface_block(task)
    fail_text = "\n".join(f"  - {f}" for f in failures[:4])
    return (
        f"{iface}\n\n"
        f"Task: {task['task_desc']}\n\n"
        f"Previous attempt failed:\n{fail_text}\n\n"
        f"Write {task['wiring_file']} from scratch. "
        f"Import from the modules above. Use their functions. "
        f"Output only the code."
    )

def prompt_skeleton_fill(task, skeleton):
    """Stage 2: skeleton-then-fill (condition E — strongest no-architect strategy).
    Two-call split: skeleton first, then fill. This is the fill call."""
    iface = m.build_interface_block(task)
    return (
        f"{iface}\n\n"
        f"Task: {task['task_desc']}\n\n"
        f"Here is your skeleton for {task['wiring_file']}:\n"
        f"```python\n{skeleton}\n```\n\n"
        f"Now fill in the main() function with the actual logic. "
        f"Import from the modules above. Use their functions — do NOT reinvent them. "
        f"Output the COMPLETE file with the filled-in main(). Output only the code."
    )

def prompt_skeleton(task):
    """Stage 2 call 1: write the skeleton (imports + argparse + empty main)."""
    iface = m.build_interface_block(task)
    return (
        f"{iface}\n\n"
        f"Task: {task['task_desc']}\n\n"
        f"Write ONLY the skeleton of {task['wiring_file']}: the imports from the modules above, "
        f"the argparse setup with the correct arguments, an empty main() function with 'pass', "
        f"and the if __name__ == '__main__' guard. Do not implement the logic yet. "
        f"Output only the code."
    )

def prompt_architect_design(task, arch_prompt_text):
    """Stage 3: architect prompt_design (exp 6 — STRONGEST recovery evidence).
    The architect wrote a *prompt for the coder*. We use it as the coder's user prompt."""
    iface = m.build_interface_block(task)
    return (
        f"{iface}\n\n"
        f"A senior engineer wrote this prompt for you:\n{arch_prompt_text[:1500]}\n\n"
        f"Follow it to write {task['wiring_file']}. "
        f"Import from the modules above. Use their functions. Output only the code."
    )

def prompt_architect_trace(task, arch_trace):
    """Stage 3: architect trace injection (condition C + prompt_design recovery).
    The architect's reasoning about how to wire the modules."""
    iface = m.build_interface_block(task)
    # Strip thinking tokens if present
    clean, _ = m._strip_thinking(arch_trace)
    return (
        f"{iface}\n\n"
        f"Architect's reasoning on how to wire these modules:\n{clean[:2000]}\n\n"
        f"Task: {task['task_desc']}\n\n"
        f"Write {task['wiring_file']} following the architect's reasoning. "
        f"Import from the modules above. Output only the code."
    )

def prompt_decomposed(task, decomp):
    """Stage 4: selective decomposition (only on repeated failure).
    Architect broke the task into steps; coder implements with guidance."""
    iface = m.build_interface_block(task)
    return (
        f"{iface}\n\n"
        f"Task: {task['task_desc']}\n\n"
        f"The architect broke this into steps:\n{decomp}\n\n"
        f"Follow these steps. Write the complete {task['wiring_file']}. "
        f"Import from the modules above. Output only the code."
    )


# ─── Architect prompts for retry stages ──────────────────────────────────────

def arch_prompt_trace(task):
    """Architect: think through the wiring (for trace injection)."""
    iface = m.build_interface_block(task)
    return (
        f"{iface}\n\n"
        f"Task: {task['task_desc']}\n\n"
        f"Think through how to wire these modules together to build {task['wiring_file']}. "
        f"Which function to call first, what arguments, what to do with the result, "
        f"how to handle errors. Be specific about import statements and call order. "
        f"Do not write the implementation code — just your reasoning."
    )

def arch_prompt_design(task):
    """Architect: write a prompt for the coder (exp 6 — STRONGEST recovery).
    Targeted length ~250 tokens (exp 6 showed 100-400 worked best)."""
    iface = m.build_interface_block(task)
    return (
        f"{iface}\n\n"
        f"Task to implement: {task['task_desc']}\n\n"
        f"Write a clear, specific prompt for a novice Python coder that tells them exactly "
        f"how to write {task['wiring_file']}. Include which functions to import from which "
        f"modules, what order to call them in, and how to handle errors. "
        f"Keep it concise — about 250 words. "
        f"Do not write the code yourself — just write the prompt the coder will receive."
    )

def arch_prompt_decompose(task):
    """Architect: decompose into steps (for selective decomposition)."""
    iface = m.build_interface_block(task)
    return (
        f"{iface}\n\n"
        f"Task: {task['task_desc']}\n\n"
        f"Break this into 3-5 numbered steps for a novice coder. "
        f"Each step should be one clear action (import X, call Y, handle Z). "
        f"Be specific about which functions from which modules to use."
    )


# ─── Test execution with failure extraction ──────────────────────────────────

def run_tests_with_failures(code, task, tmpdir):
    """Run tests using the hardened test harness.
    Returns (passed, total, failures_list, raw_output).
    
    Uses _test_harness which includes:
      - Syntax gate (syntax error → 0/N immediately)
      - Per-test tracking (which specific tests pass/fail)
      - Traceback detection (crash = fail, not just nonzero exit)
      - Bundle-aware (caller can run subsets via run_bundle)
    """
    passed, total, failures, per_test = th.run_all(code, task, tmpdir)
    raw = "\n".join(f"{name}: {'PASS' if ok else 'FAIL'} {detail[:200]}" 
                    for name, ok, detail in per_test)
    return passed, total, failures, raw


def run_test_bundle(code, task, bundle_name, tmpdir=None):
    """Run a specific bundle of tests (syntax/happy/errors/edge).
    Returns (passed, total, failures, per_test)."""
    return th.run_bundle(code, task, bundle_name, tmpdir)


def classify_failure_mode(code, per_test, task=None):
    """Classify what kind of failure this is, for routing interventions.
    Returns one of: 'syntax_error', 'happy_path_fail', 'error_handling_fail', 
    'edge_case_fail', 'mixed_fail', 'unknown'."""
    ok, err = th.syntax_check(code)
    if not ok:
        return "syntax_error"
    
    failing = [name for name, ok, detail in per_test if not ok]
    if not failing:
        return "unknown"  # shouldn't happen if we're calling this on a failure
    
    failing_bundles = th.classify_failures(per_test, task.get("id") if task else None)
    
    has_happy = "happy" in failing_bundles
    has_errors = "errors" in failing_bundles
    has_edge = "edge" in failing_bundles
    
    if has_happy and not has_errors and not has_edge:
        return "happy_path_fail"
    if has_errors and not has_happy and not has_edge:
        return "error_handling_fail"
    if has_edge and not has_happy and not has_errors:
        return "edge_case_fail"
    if has_happy and has_errors:
        return "mixed_fail"
    return "mixed_fail"


def get_targeted_hints(task, failure_mode, per_test):
    """Get task-specific hints for the specific failure mode.
    Lets the pipeline tell the model exactly what to fix."""
    task_id = task["id"]
    hints = th.get_test_hints(task_id)
    
    parts = []
    if failure_mode == "error_handling_fail":
        if hints.get("errors"):
            parts.append(f"Error handling required: {hints['errors']}")
        parts.append("Do NOT let tracebacks reach the user. Catch exceptions, print a message, exit 1.")
    elif failure_mode == "happy_path_fail":
        if hints.get("happy"):
            parts.append(f"Core functionality must work: {hints['happy']}")
    elif failure_mode == "edge_case_fail":
        if hints.get("edge"):
            parts.append(f"Edge case handling: {hints['edge']}")
    elif failure_mode == "mixed_fail":
        for bundle in ["happy", "errors", "edge"]:
            if hints.get(bundle):
                parts.append(f"{bundle}: {hints[bundle]}")
    
    # Add specific failing test details
    failing = [(name, detail) for name, ok, detail in per_test if not ok]
    if failing:
        parts.append("Specific failures:")
        for name, detail in failing[:3]:
            parts.append(f"  - {name}: {detail[:100]}")
    
    return "\n".join(parts)


# ─── The solving pipeline ────────────────────────────────────────────────────

def solve_task(coder_llm, coder_config, arch_llm, arch_config, task, repeat):
    """Run the full solving pipeline for one task.
    Returns a result record."""
    arch_preset = arch_config["preset"]

    stages = []
    total_calls = 0
    total_elapsed = 0.0
    best_code = ""
    best_passed = 0
    total_tests = len(task["tests"])

    # ── Stage 0: Initial generation with spike detection ────────────────────
    prompt = prompt_initial(task)
    text, ent_stats, elapsed = gen_with_trajectory(
        coder_llm, prompt, coder_config["preset"], CODER_SYS)
    total_calls += 1
    total_elapsed += elapsed
    code = m.extract_code(text)

    # Spike detection: if max_entropy exceeds threshold OR plateau detected, discard and regen
    spike = ent_stats.get(coder_config["spike_signal"], 0)
    plateau = ent_stats.get("plateau", False)
    spike_triggered = spike > coder_config["spike_threshold"] or plateau

    if spike_triggered:
        stages.append({"stage": "spike_regen", "spike": spike,
                       "plateau": plateau,
                       "threshold": coder_config["spike_threshold"]})
        # Regen at a slightly different temp to escape the spike
        retry_preset = dict(coder_config["preset"])
        retry_preset["temp"] = coder_config["retry_temps"][1] if len(coder_config["retry_temps"]) > 1 else 0.3
        text, ent_stats, elapsed = gen_with_trajectory(
            coder_llm, prompt, retry_preset, CODER_SYS)
        total_calls += 1
        total_elapsed += elapsed
        code = m.extract_code(text)

    # Test the initial generation
    with tempfile.TemporaryDirectory() as td:
        passed, total, failures, raw_output = run_tests_with_failures(code, task, td)
    best_code = code
    best_passed = passed

    stages.append({"stage": "initial", "passed": passed, "total": total,
                   "spike": spike, "spike_triggered": spike_triggered,
                   "entropy": ent_stats})

    if passed == total:
        return {
            "coder": coder_config["label"], "task": task["id"], "repeat": repeat,
            "passed": passed, "total": total, "ok": True,
            "calls": total_calls, "elapsed": total_elapsed,
            "stages": stages, "code": code[:3000],
        }

    # ── Retry loop ──────────────────────────────────────────────────────────
    # Stage ordering (cheapest/most-effective first):
    #   1. test_retry      — feed failures back (streamlined: 88% for granite)
    #   2. skeleton_fill   — two-call split (condition E: 36/51, strongest no-arch)
    #   3. arch_design     — architect writes prompt for coder (exp 6: 0→5 recovery)
    #   4. arch_trace      — architect reasoning injected (condition C)
    #   5. temp_retry      — fresh gen at different temp (MMV: barely helps, cheap)
    #   6. decompose       — selective decomposition (helps hard logic, hurts easy)
    for retry_idx in range(MAX_RETRIES - 1):
        retry_temp = coder_config["retry_temps"][min(retry_idx + 1, len(coder_config["retry_temps"]) - 1)]
        retry_preset = dict(coder_config["preset"])
        retry_preset["temp"] = retry_temp

        if retry_idx == 0:
            # Stage 1: test-code-retry (feed failures back)
            prompt = prompt_test_retry(task, code, failures, raw_output)
            stage_name = "test_retry"

        elif retry_idx == 1:
            # Stage 2: skeleton-then-fill (condition E)
            skel_prompt = prompt_skeleton(task)
            skel_text, skel_ent, skel_elapsed = gen_with_trajectory(
                coder_llm, skel_prompt, retry_preset, CODER_SYS)
            total_calls += 1
            total_elapsed += skel_elapsed
            skeleton = m.extract_code(skel_text)
            prompt = prompt_skeleton_fill(task, skeleton)
            stage_name = "skeleton_fill"
            stages.append({"stage": "skeleton_gen", "skel_length": len(skeleton),
                           "skel_elapsed": skel_elapsed})

        elif retry_idx == 2:
            # Stage 3: architect prompt_design (exp 6 — STRONGEST recovery)
            arch_prompt = arch_prompt_design(task)
            arch_text, arch_stats, arch_elapsed = gen_architect(arch_llm, arch_prompt, arch_preset)
            total_calls += 1
            total_elapsed += arch_elapsed
            clean_arch, _ = m._strip_thinking(arch_text)
            prompt = prompt_architect_design(task, clean_arch)
            stage_name = "arch_design"
            stages.append({"stage": "arch_gen_design", "arch_length": len(clean_arch),
                           "arch_elapsed": arch_elapsed})

        elif retry_idx == 3:
            # Stage 4: architect trace injection (condition C)
            arch_prompt = arch_prompt_trace(task)
            arch_text, arch_stats, arch_elapsed = gen_architect(arch_llm, arch_prompt, arch_preset)
            total_calls += 1
            total_elapsed += arch_elapsed
            prompt = prompt_architect_trace(task, arch_text)
            stage_name = "arch_trace"
            stages.append({"stage": "arch_gen_trace", "arch_length": len(arch_text),
                           "arch_elapsed": arch_elapsed})

        elif retry_idx == 4:
            # Stage 5: temp-sweep retry (fresh generation at different temp)
            prompt = prompt_temp_retry(task, code, failures, retry_temp)
            stage_name = "temp_retry"

        else:
            # Stage 6: selective decomposition (last resort)
            arch_prompt = arch_prompt_decompose(task)
            arch_text, arch_stats, arch_elapsed = gen_architect(arch_llm, arch_prompt, arch_preset)
            total_calls += 1
            total_elapsed += arch_elapsed
            # Strip thinking, extract the decomposition steps
            clean, _ = m._strip_thinking(arch_text)
            prompt = prompt_decomposed(task, clean[:1500])
            stage_name = "decompose"
            stages.append({"stage": "arch_decompose", "arch_length": len(arch_text),
                           "arch_elapsed": arch_elapsed})

        # Generate
        text, ent_stats, elapsed = gen_with_trajectory(
            coder_llm, prompt, retry_preset, CODER_SYS)
        total_calls += 1
        total_elapsed += elapsed
        code = m.extract_code(text)

        # Test
        with tempfile.TemporaryDirectory() as td:
            passed, total, failures, raw_output = run_tests_with_failures(code, task, td)

        if passed > best_passed:
            best_code = code
            best_passed = passed

        stages.append({"stage": stage_name, "passed": passed, "total": total,
                       "temp": retry_temp, "entropy": ent_stats,
                       "failures": failures[:3]})

        if passed == total:
            break

    return {
        "coder": coder_config["label"], "task": task["id"], "repeat": repeat,
        "passed": best_passed, "total": total_tests, "ok": best_passed == total_tests,
        "calls": total_calls, "elapsed": total_elapsed,
        "stages": stages, "code": best_code[:3000],
    }


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70, flush=True)
    print("SOLVING PIPELINE", flush=True)
    print(f"  3 coders x {len(m.TASKS)} tasks x {N_REPEATS} repeats", flush=True)
    print(f"  Max {MAX_RETRIES} attempts per task", flush=True)
    print(f"  Architect: {ARCHITECT['label']} (correct HF configs)", flush=True)
    print(f"  Mechanisms: spike-detect → test-retry → skeleton-fill → arch-design → arch-trace → temp-retry → decompose", flush=True)
    print("=" * 70, flush=True)

    # Load existing for resume
    existing = []
    if os.path.exists(OUT):
        with open(OUT, encoding='utf-8') as f:
            for line in f:
                try:
                    existing.append(json.loads(line))
                except:
                    pass
    done_keys = {(r['coder'], r['task'], r['repeat']) for r in existing}
    all_results = list(existing)

    # Load architect
    arch_path = os.path.join(DOWNLOADS, ARCHITECT["file"])
    arch_llm = None
    if os.path.exists(arch_path):
        print(f"\n  Loading architect: {ARCHITECT['label']}...", flush=True)
        t0 = time.time()
        arch_llm = m.load_model(arch_path, ARCHITECT["fmt"])
        print(f"  Loaded in {time.time()-t0:.1f}s", flush=True)
    else:
        print(f"  WARNING: Architect model not found, arch-trace/decompose stages will be skipped", flush=True)

    for coder_config in CODERS:
        coder_path = os.path.join(DOWNLOADS, coder_config["file"])
        if not os.path.exists(coder_path):
            print(f"\n  SKIP coder {coder_config['label']}: not found", flush=True)
            continue

        print(f"\n{'='*60}", flush=True)
        print(f"  Coder: {coder_config['label']}", flush=True)
        print(f"  Spike threshold: {coder_config['spike_threshold']} ({coder_config['spike_signal']})", flush=True)
        print(f"  Retry temps: {coder_config['retry_temps']}", flush=True)
        print(f"{'='*60}", flush=True)

        print(f"\n  Loading coder: {coder_config['label']}...", flush=True)
        t0 = time.time()
        coder_llm = m.load_model(coder_path, coder_config["fmt"])
        print(f"  Loaded in {time.time()-t0:.1f}s", flush=True)

        # Build structural blacklist (Pass 1) + auto-calibrate thresholds
        struggle_base, spike_threshold, plateau_threshold, _ed, _cd = setup_model_entropy(
            coder_llm, coder_config["preset"], label=coder_config["label"])
        coder_config["struggle_base"] = struggle_base
        coder_config["spike_threshold"] = spike_threshold  # override hardcoded

        for task in m.TASKS:
            for rep in range(N_REPEATS):
                key = (coder_config["label"], task["id"], rep)
                if key in done_keys:
                    print(f"    {task['id']} r{rep}: SKIP (done)", flush=True)
                    continue

                print(f"\n  --- {task['id']} r{rep} ---", flush=True)
                t0 = time.time()
                result = solve_task(
                    coder_llm, coder_config, arch_llm, ARCHITECT, task, rep)
                wall_time = time.time() - t0

                status = "SOLVED" if result["ok"] else f"{result['passed']}/{result['total']}"
                stage_names = [s["stage"] for s in result["stages"]]
                print(f"  Result: {status}  calls={result['calls']}  "
                      f"time={result['elapsed']:.1f}s  stages={stage_names}", flush=True)

                # Print per-stage results
                for s in result["stages"]:
                    if "passed" in s:
                        ent = s.get("entropy", {}).get("max_entropy", 0)
                        print(f"    {s['stage']}: {s['passed']}/{s['total']}  "
                              f"max_ent={ent:.3f}  temp={s.get('temp', '—')}", flush=True)

                all_results.append(result)
                with open(OUT, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(result) + '\n')

        del coder_llm
        gc.collect()
        time.sleep(2)

    if arch_llm:
        del arch_llm
        gc.collect()

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n{'='*70}", flush=True)
    print("SUMMARY", flush=True)
    print(f"{'='*70}", flush=True)

    task_ids = [t["id"] for t in m.TASKS]
    coder_labels = [c["label"] for c in CODERS]

    # Per-coder x task
    header = f"  {'Coder':<22} " + " ".join(f"{t:>10}" for t in task_ids) + f" {'Total':>10} {'Calls':>8} {'Time':>8}"
    print(header, flush=True)
    print(f"  {'-'*22} " + " ".join(f"{'-'*10}" for _ in task_ids) + f" {'-'*10} {'-'*8} {'-'*8}", flush=True)

    for coder_label in coder_labels:
        cells = []
        total_pass = 0
        total_total = 0
        total_calls = 0
        total_time = 0
        for tid in task_ids:
            recs = [r for r in all_results if r["coder"] == coder_label and r["task"] == tid]
            p = sum(r["passed"] for r in recs)
            t = sum(r["total"] for r in recs)
            c = sum(r["calls"] for r in recs)
            tm = sum(r["elapsed"] for r in recs)
            total_pass += p
            total_total += t
            total_calls += c
            total_time += tm
            cells.append(f"{p}/{t}" if t > 0 else "—")
        total_str = f"{total_pass}/{total_total}"
        print(f"  {coder_label:<22} " + " ".join(f"{c:>10}" for c in cells) +
              f" {total_str:>10} {total_calls:>8} {total_time:>7.0f}s", flush=True)

    # Stage effectiveness
    print(f"\n  Stage effectiveness (how often each stage solved the task):", flush=True)
    stage_names = ["initial", "spike_regen", "test_retry", "skeleton_fill", "arch_design", "arch_trace", "temp_retry", "decompose"]
    for stage in stage_names:
        stage_solves = 0
        stage_attempts = 0
        for r in all_results:
            for s in r.get("stages", []):
                if s["stage"] == stage and "passed" in s:
                    stage_attempts += 1
                    if s["passed"] == s["total"]:
                        stage_solves += 1
        if stage_attempts > 0:
            print(f"    {stage:<15}: {stage_solves}/{stage_attempts} solves "
                  f"({100*stage_solves/stage_attempts:.0f}%)", flush=True)

    # Spike detection stats
    print(f"\n  Spike detection:", flush=True)
    for coder_label in coder_labels:
        coder_recs = [r for r in all_results if r["coder"] == coder_label]
        spikes = 0
        spike_solves = 0
        for r in coder_recs:
            for s in r.get("stages", []):
                if s.get("spike_triggered"):
                    spikes += 1
                    if any(ss["stage"] in ("spike_regen", "initial") and ss.get("passed", 0) == ss.get("total", 0)
                           for ss in r.get("stages", [])):
                        spike_solves += 1
                    break
        if spikes > 0:
            print(f"    {coder_label:<22}: {spikes} spikes triggered, {spike_solves} solved after regen", flush=True)

    # Overall
    total_solved = sum(1 for r in all_results if r["ok"])
    total_runs = len(all_results)
    print(f"\n  Overall: {total_solved}/{total_runs} tasks fully solved "
          f"({100*total_solved/max(total_runs,1):.0f}%)", flush=True)

    print(f"\n  Results saved to {OUT}", flush=True)


if __name__ == "__main__":
    main()
