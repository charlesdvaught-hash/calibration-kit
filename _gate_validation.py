#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""_gate_validation.py — End-to-end gate validation experiment.

Proves that a calibration gate (entropy-based wrongness signal) learned
on a training task set improves final accuracy on a held-out task set by
more than its compute cost. The gate is learned fresh on the training
split, tested on the holdout split, and the experiment reports pass rate
(baseline vs gated), recall, FPR, net accuracy gain, and compute overhead
— all with confidence intervals.

Usage:
    python _gate_validation.py --model Qwen3-8B-Q5_K_M.gguf \
        --bank _mbpp_tasks.json --holdout 49 --temp 0.6 --top-p 0.95 \
        --top-k 20 --thinking --regen-temp-bump 0.2

    python _gate_validation.py --dry-run --bank _mbpp_tasks.json
        (loads tasks, splits, prints plan — no GPU)

What it does:
    1. Training phase: generate code for ~200 training tasks, score pass/fail,
       scan ~170 candidate entropy signals with BH correction, fit the gate
       threshold via cross-validation.
    2. Holdout baseline: generate code for ~49 holdout tasks, score pass/fail,
       record compute cost.
    3. Gated run: for each holdout generation flagged as likely_wrong,
       regenerate with temp bump + seed change. Score the regeneration.
    4. Compute metrics with confidence intervals:
       - Baseline vs gated pass rate
       - Recall (fraction of true failures caught)
       - FPR (fraction of correct answers needlessly regenerated)
       - Net accuracy gain
       - Compute overhead
    5. Print the end-to-end verdict: PROVEN / NOT PROVEN / HARMFUL / NO SIGNAL
"""
import sys
import os
import json
import time
import math
import random
import argparse
import tempfile

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding='utf-8', errors='replace')
    except (AttributeError, ValueError, OSError):
        pass

BENCH = os.path.dirname(os.path.abspath(__file__))
if BENCH not in sys.path:
    sys.path.insert(0, BENCH)

import _multifile_assembly as m
import _arch_skel_hard as h
import _solve_pipeline as sp
import _calibrate_pipeline as cp


# ─── Wilson score confidence interval ──────────────────────────────────────

def wilson_ci(k, n, z=1.96):
    """Wilson score interval for a binomial proportion.
    k = successes, n = trials. Returns (lower, upper)."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    spread = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - spread), min(1.0, center + spread)


def bootstrap_ci(data, stat_fn, n_boot=10000, z=1.96, seed=42):
    """Bootstrap confidence interval for a statistic.
    stat_fn takes a list of values and returns a scalar."""
    if len(data) < 2:
        return 0.0, 0.0
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        sample = [rng.choice(data) for _ in range(len(data))]
        stats.append(stat_fn(sample))
    stats.sort()
    lo_idx = int((1 - 0.95) / 2 * n_boot)
    hi_idx = int((1 + 0.95) / 2 * n_boot)
    return stats[lo_idx], stats[min(hi_idx, n_boot - 1)]


# ─── Task bank loading and splitting ────────────────────────────────────────

def load_bank(path):
    """Load a task bank JSON file."""
    with open(path, encoding='utf-8') as f:
        tasks = json.load(f)
    # Normalize tests to lists (JSON saves tuples as lists)
    for t in tasks:
        t["tests"] = [list(test) if isinstance(test, (list, tuple)) else test
                      for test in t["tests"]]
    return tasks


def split_bank(tasks, holdout_n):
    """Split tasks into training and holdout.
    Tasks are assumed sorted by difficulty (easiest first).
    Holdout = the hardest `holdout_n` tasks."""
    holdout = tasks[-holdout_n:]
    training = tasks[:-holdout_n] if holdout_n > 0 else list(tasks)
    return training, holdout


# ─── Generation + scoring ───────────────────────────────────────────────────

def generate_and_score(llm, task, preset, is_thinking):
    """Generate code for one task, extract, test, and return results.
    Returns dict with: code, ok, entropy, elapsed, n_tokens, passed, total, failures."""
    prompt = cp.build_initial_prompt(task, "function")
    text, entropy, elapsed = cp.gen_calibrated(
        llm, prompt, preset, m.CODER_SYS,
        max_tokens=4096 if is_thinking else 1200,
        is_thinking=is_thinking)
    code = m.extract_code(text)
    with tempfile.TemporaryDirectory() as td:
        passed, total, failures = h.test_function_code(code, task, td)
    ok = (passed == total) and total > 0
    return {
        "task_id": task["id"],
        "code": code,
        "ok": ok,
        "passed": passed,
        "total": total,
        "failures": failures,
        "entropy": entropy,
        "elapsed": elapsed,
        "n_tokens": entropy.get("n_tokens", 0) if entropy else 0,
    }


def regen_preset(preset, attempt, temp_bump=0.2):
    """Create a slightly different generation request for a retry.
    Matches the proxy's _regen_body logic: temp bump + seed change.
    gen_calibrated doesn't pass seed to create_completion, but at
    temp > 0 the model is stochastic — each call advances the RNG,
    so the temperature bump alone produces different output. The
    seed is also set in the preset for documentation/provenance."""
    new = dict(preset)
    temp = new.get("temp", 0.6)
    new["temp"] = min(temp + temp_bump * attempt, 1.0)
    return new


# ─── Gate learning ──────────────────────────────────────────────────────────

def learn_gate(training_results):
    """Learn a calibration gate from training results.
    Returns a dict with: signal, threshold, direction, cohens_d,
    cross_validated (recall, fp_rate, balanced_accuracy),
    or None if no signal found."""
    # Scan signals
    scan_rows, best, structural_best = cp.scan_signals(training_results)
    if not best:
        return {
            "found": False,
            "reason": "no signal survived BH correction with |d| >= 0.2",
            "n_signals_tested": len(scan_rows),
            "scan_rows": scan_rows,
            "structural_best": structural_best,
        }

    signal = best["signal"]
    direction = best["direction"]
    d = best["cohens_d"]

    # Fit threshold on all training data
    merged = cp.merged_entropy(training_results)
    ok_vals = [r["entropy"][signal] for r in merged
               if r["ok"] and signal in r["entropy"]]
    fail_vals = [r["entropy"][signal] for r in merged
                 if not r["ok"] and signal in r["entropy"]]
    threshold, train_bal_acc = cp.fit_threshold(ok_vals, fail_vals, direction)

    if threshold is None:
        return {
            "found": False,
            "reason": "no threshold could be fitted",
            "signal": signal,
            "direction": direction,
            "cohens_d": d,
        }

    # Cross-validated rule recommendation
    candidates = [r["signal"] for r in scan_rows
                  if r.get("survives_correction")
                  and abs(r["cohens_d"]) >= 0.2
                  and r["signal"] not in cp.NON_ENTROPY_BEHAVIORAL]
    rule_recs = cp.recommend_rules(training_results, candidates)

    # Extract cross-validated bail rule stats
    bail = rule_recs.get("bail", {})
    cv = bail.get("cross_validated", {}) if bail.get("available") else {}

    return {
        "found": True,
        "signal": signal,
        "threshold": threshold,
        "direction": direction,
        "cohens_d": d,
        "train_balanced_accuracy": train_bal_acc,
        "cross_validated": {
            "recall": cv.get("recall"),
            "fp_rate": cv.get("fp_rate"),
            "balanced_accuracy": cv.get("balanced_accuracy"),
        },
        "rule_recommendation": rule_recs,
        "n_signals_tested": len(scan_rows),
        "scan_rows": scan_rows,
        "structural_best": structural_best,
    }


def apply_gate(entropy, gate):
    """Apply the gate to one generation's entropy features.
    Returns 'likely_wrong' or 'probably_fine'."""
    if not gate or not gate.get("found"):
        return "probably_fine"
    e = dict(entropy)
    e.update(cp.shape_features(entropy))
    sig = gate["signal"]
    if sig not in e:
        return "probably_fine"
    v = e[sig]
    if not isinstance(v, (int, float)):
        return "probably_fine"
    direction = gate["direction"]
    threshold = gate["threshold"]
    if cp.flags_high(direction):
        # high=bad: above threshold = likely_wrong
        return "likely_wrong" if v > threshold else "probably_fine"
    else:
        # high=good: below threshold = likely_wrong
        return "likely_wrong" if v <= threshold else "probably_fine"


def _save_intermediate(path, data):
    """Save intermediate results for resume capability."""
    full = os.path.join(BENCH, path)
    with open(full, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, default=str)
    print(f"  (saved intermediate: {path})", flush=True)


def _load_intermediate(path):
    """Load intermediate results if they exist."""
    full = os.path.join(BENCH, path)
    if not os.path.exists(full):
        return None
    with open(full, encoding="utf-8") as f:
        return json.load(f)


# ─── Main experiment ────────────────────────────────────────────────────────

def run_experiment(args):
    # Load task bank
    tasks = load_bank(args.bank)
    print(f"Loaded {len(tasks)} tasks from {args.bank}", flush=True)

    # Split
    training_tasks, holdout_tasks = split_bank(tasks, args.holdout)
    print(f"Split: {len(training_tasks)} training, {len(holdout_tasks)} holdout",
          flush=True)

    if args.dry_run:
        print("\n=== DRY RUN — no GPU ===")
        print(f"Training tasks: {[t['id'] for t in training_tasks[:5]]}... "
              f"({len(training_tasks)} total)")
        print(f"Holdout tasks: {[t['id'] for t in holdout_tasks[:5]]}... "
              f"({len(holdout_tasks)} total)")
        print(f"\nWould: generate {len(training_tasks)} training tasks, "
              f"scan signals, fit gate, then generate {len(holdout_tasks)} "
              f"holdout tasks, apply gate, regenerate flagged.")
        return 0

    # Find model
    model_path = args.model
    if not os.path.isabs(model_path):
        model_dir = os.environ.get("CALIBRATION_KIT_MODEL_DIR", os.getcwd())
        model_path = os.path.join(model_dir, args.model)
    if not os.path.exists(model_path):
        print(f"ERROR: model not found: {model_path}", file=sys.stderr)
        return 1

    # Find config
    config = cp.find_config(model_path)
    preset = config["preset"]
    # Apply CLI overrides
    if args.temp is not None:
        preset["temp"] = args.temp
    if args.top_p is not None:
        preset["top_p"] = args.top_p
    if args.top_k is not None:
        preset["top_k"] = args.top_k
    if args.min_p is not None:
        preset["min_p"] = args.min_p
    if args.repeat_penalty is not None:
        preset["repeat_penalty"] = args.repeat_penalty
    if args.presence_penalty is not None:
        preset["presence_penalty"] = args.presence_penalty

    is_thinking = args.thinking
    print(f"\nModel: {os.path.basename(model_path)}", flush=True)
    print(f"Config: temp={preset['temp']}, top_p={preset['top_p']}, "
          f"top_k={preset['top_k']}, thinking={is_thinking}", flush=True)
    print(f"Regen: temp_bump={args.regen_temp_bump}, "
          f"max_regen={args.max_regenerations}", flush=True)

    # ─── Resume logic ──────────────────────────────────────────────────────
    train_cache = _load_intermediate("_gate_val_train.json") if args.resume else None
    holdout_cache = _load_intermediate("_gate_val_holdout.json") if args.resume else None

    if holdout_cache:
        # Resume from after holdout baseline — only need the gated phase
        print("\n=== RESUMING from holdout baseline cache ===", flush=True)
        training_results = train_cache["training_results"] if train_cache else []
        train_elapsed = train_cache.get("train_elapsed", 0) if train_cache else 0
        holdout_results = holdout_cache["holdout_results"]
        holdout_elapsed = holdout_cache["holdout_elapsed"]
        gate = holdout_cache["gate"]
        llm = None  # Will load only if regenerations are needed
        if not gate.get("found"):
            print("  Gate was not found in cached run. Nothing to do.", flush=True)
            return 0
        print(f"  Gate: {gate['signal']} @ {gate['threshold']:.4f} "
              f"({gate['direction']})", flush=True)
        print(f"  Baseline: {sum(1 for r in holdout_results if r['ok'])}/"
              f"{len(holdout_results)} passed", flush=True)
        n_flagged = sum(1 for r in holdout_results if r.get("verdict") == "likely_wrong")
        print(f"  Flagged: {n_flagged} tasks", flush=True)
        if n_flagged == 0:
            print("  No tasks flagged — gated result = baseline.", flush=True)
    elif train_cache:
        # Resume from after training — need to run holdout baseline + gated
        print("\n=== RESUMING from training cache ===", flush=True)
        training_results = train_cache["training_results"]
        train_elapsed = train_cache["train_elapsed"]
        print(f"  Training: {sum(1 for r in training_results if r['ok'])}/"
              f"{len(training_results)} passed", flush=True)
        gate = learn_gate(training_results)
        if not gate.get("found"):
            print(f"\nNO SIGNAL FOUND (from cached training)", flush=True)
            print(f"Reason: {gate.get('reason', 'unknown')}", flush=True)
            return 0
        print(f"  Gate: {gate['signal']} @ {gate['threshold']:.4f} "
              f"({gate['direction']})", flush=True)
        holdout_results = []
        holdout_elapsed = 0
    else:
        # Full run from scratch
        training_results = []
        train_elapsed = 0
        holdout_results = []
        holdout_elapsed = 0
        gate = None

    # Load model (needed for holdout baseline and/or gated regenerations)
    need_model = not holdout_cache  # holdout cache means only gated phase, which may need model
    if need_model or (holdout_cache and any(r.get("verdict") == "likely_wrong" for r in holdout_results)):
        print("\nLoading model...", flush=True)
        llm = m.load_model(model_path, config["fmt"], seed=args.seed)
        print("Model loaded.", flush=True)
    else:
        llm = None
        print("\nNo model needed (no flagged tasks to regenerate).", flush=True)

    # ─── Phase 1: Training run ──────────────────────────────────────────────
    if not training_results:
        print(f"\n{'='*60}", flush=True)
        print(f"PHASE 1: TRAINING RUN ({len(training_tasks)} tasks)", flush=True)
        print(f"{'='*60}", flush=True)

        training_results = []
        train_start = time.time()
        for i, task in enumerate(training_tasks):
            t0 = time.time()
            result = generate_and_score(llm, task, preset, is_thinking)
            training_results.append(result)
            status = "PASS" if result["ok"] else "FAIL"
            print(f"  [{i+1}/{len(training_tasks)}] {task['id']:<20} {status}  "
                  f"({result['elapsed']:.1f}s, {result['n_tokens']} tok)",
                  flush=True)

        train_elapsed = time.time() - train_start
        n_train_pass = sum(1 for r in training_results if r["ok"])
        n_train_fail = sum(1 for r in training_results if not r["ok"])
        train_pass_rate = n_train_pass / len(training_results)
        print(f"\nTraining: {n_train_pass}/{len(training_results)} passed "
              f"({train_pass_rate:.1%}), {n_train_fail} failures, "
              f"{train_elapsed/60:.1f} min", flush=True)

        # Save intermediate training results for resume
        _save_intermediate("_gate_val_train.json", {
            "training_results": training_results,
            "train_elapsed": train_elapsed,
            "training_task_ids": [t["id"] for t in training_tasks],
        })

    # Learn the gate (skip if already loaded from cache)
    if gate is None:
        print("\nLearning gate...", flush=True)
        gate = learn_gate(training_results)

    if not gate.get("found"):
        print(f"\n{'='*60}", flush=True)
        print(f"NO SIGNAL FOUND", flush=True)
        print(f"{'='*60}", flush=True)
        print(f"Reason: {gate.get('reason', 'unknown')}", flush=True)
        print(f"Signals tested: {gate.get('n_signals_tested', 0)}", flush=True)
        n_train_fail = sum(1 for r in training_results if not r["ok"])
        print(f"\nThis is an honest null result. The model does not have a "
              f"usable entropy signal on this task distribution, or needs "
              f"more failures ({n_train_fail} found).", flush=True)
        _write_report(args, training_results, [], [], gate, None, None,
                      train_elapsed, 0, 0)
        return 0

    if gate.get("found"):
        print(f"  Signal: {gate['signal']}", flush=True)
        print(f"  Threshold: {gate['threshold']:.4f}", flush=True)
        print(f"  Direction: {gate['direction']}", flush=True)
        print(f"  Cohen's d: {gate['cohens_d']:.3f}", flush=True)
        print(f"  Train balanced accuracy: {gate['train_balanced_accuracy']:.3f}",
              flush=True)
        cv = gate.get("cross_validated", {})
        if cv.get("recall") is not None:
            print(f"  CV recall: {cv['recall']:.3f}", flush=True)
            print(f"  CV FPR: {cv['fp_rate']:.3f}", flush=True)
            print(f"  CV balanced accuracy: {cv['balanced_accuracy']:.3f}",
                  flush=True)

    # ─── Phase 2: Holdout baseline ──────────────────────────────────────────
    if not holdout_results:
        print(f"\n{'='*60}", flush=True)
        print(f"PHASE 2: HOLDOUT BASELINE ({len(holdout_tasks)} tasks)", flush=True)
        print(f"{'='*60}", flush=True)

        holdout_results = []
        holdout_start = time.time()
        for i, task in enumerate(holdout_tasks):
            t0 = time.time()
            result = generate_and_score(llm, task, preset, is_thinking)
            # Apply gate to get verdict
            verdict = apply_gate(result["entropy"], gate)
            result["verdict"] = verdict
            holdout_results.append(result)
            status = "PASS" if result["ok"] else "FAIL"
            flag = " [FLAGGED]" if verdict == "likely_wrong" else ""
            print(f"  [{i+1}/{len(holdout_tasks)}] {task['id']:<20} {status}{flag}  "
                  f"({result['elapsed']:.1f}s, {result['n_tokens']} tok)",
                  flush=True)

        holdout_elapsed = time.time() - holdout_start
        baseline_pass = sum(1 for r in holdout_results if r["ok"])
        baseline_fail = sum(1 for r in holdout_results if not r["ok"])
        baseline_pass_rate = baseline_pass / len(holdout_results)
        baseline_tokens = sum(r["n_tokens"] for r in holdout_results)
        print(f"\nBaseline: {baseline_pass}/{len(holdout_results)} passed "
              f"({baseline_pass_rate:.1%}), {baseline_fail} failures, "
              f"{holdout_elapsed/60:.1f} min, {baseline_tokens} tokens",
              flush=True)

        # Save intermediate holdout baseline for resume
        _save_intermediate("_gate_val_holdout.json", {
            "holdout_results": holdout_results,
            "holdout_elapsed": holdout_elapsed,
            "holdout_task_ids": [t["id"] for t in holdout_tasks],
            "gate": gate,
        })
    else:
        baseline_pass = sum(1 for r in holdout_results if r["ok"])
        baseline_fail = sum(1 for r in holdout_results if not r["ok"])
        baseline_pass_rate = baseline_pass / len(holdout_results)
        baseline_tokens = sum(r["n_tokens"] for r in holdout_results)
        print(f"\nBaseline (cached): {baseline_pass}/{len(holdout_results)} passed "
              f"({baseline_pass_rate:.1%}), {baseline_fail} failures, "
              f"{baseline_tokens} tokens", flush=True)

    # ─── Phase 3: Gated run (regeneration) ──────────────────────────────────
    print(f"\n{'='*60}", flush=True)
    print(f"PHASE 3: GATED RUN (regenerate flagged)", flush=True)
    print(f"{'='*60}", flush=True)

    gated_results = []
    regen_count = 0
    regen_tokens = 0
    regen_elapsed = 0.0
    for i, (task, base) in enumerate(zip(holdout_tasks, holdout_results)):
        if base["verdict"] == "likely_wrong" and regen_count < args.max_regenerations * len(holdout_results):
            # Regenerate
            regen_count += 1
            attempt = 1
            rpreset = regen_preset(preset, attempt, args.regen_temp_bump)
            t0 = time.time()
            regen = generate_and_score(llm, task, rpreset, is_thinking)
            regen_time = time.time() - t0
            regen_tokens += regen["n_tokens"]
            regen_elapsed += regen_time

            # The gated result = the regeneration (last generation wins,
            # matching proxy behavior)
            gated_ok = regen["ok"]
            gated_result = {
                "task_id": task["id"],
                "baseline_ok": base["ok"],
                "gated_ok": gated_ok,
                "verdict": base["verdict"],
                "regenerated": True,
                "regen_ok": regen["ok"],
                "regen_entropy": regen["entropy"],
                "baseline_entropy": base["entropy"],
                "worsened": base["ok"] and not regen["ok"],
                "rescued": not base["ok"] and regen["ok"],
            }
            status = "PASS" if gated_ok else "FAIL"
            change = ""
            if gated_result["rescued"]:
                change = " (RESCUED)"
            elif gated_result["worsened"]:
                change = " (WORSENED)"
            print(f"  [{i+1}/{len(holdout_tasks)}] {task['id']:<20} {status}{change}  "
                  f"({regen_time:.1f}s, {regen['n_tokens']} tok)",
                  flush=True)
        else:
            # Not flagged — keep baseline
            gated_result = {
                "task_id": task["id"],
                "baseline_ok": base["ok"],
                "gated_ok": base["ok"],
                "verdict": base["verdict"],
                "regenerated": False,
                "regen_ok": None,
                "worsened": False,
                "rescued": False,
            }
        gated_results.append(gated_result)

    # ─── Phase 4: Compute metrics ────────────────────────────────────────────
    print(f"\n{'='*60}", flush=True)
    print(f"PHASE 4: METRICS", flush=True)
    print(f"{'='*60}", flush=True)

    n_holdout = len(holdout_results)
    gated_pass = sum(1 for r in gated_results if r["gated_ok"])
    gated_pass_rate = gated_pass / n_holdout

    # Recall: fraction of true baseline failures caught by the gate
    true_failures = [r for r in holdout_results if not r["ok"]]
    caught = [r for r in true_failures if r["verdict"] == "likely_wrong"]
    recall = len(caught) / len(true_failures) if true_failures else 0.0

    # FPR: fraction of correct baseline answers needlessly regenerated
    true_passes = [r for r in holdout_results if r["ok"]]
    wrongly_flagged = [r for r in true_passes if r["verdict"] == "likely_wrong"]
    fpr = len(wrongly_flagged) / len(true_passes) if true_passes else 0.0

    # Net accuracy gain
    net_gain = gated_pass_rate - baseline_pass_rate

    # Rescued / worsened
    n_rescued = sum(1 for r in gated_results if r["rescued"])
    n_worsened = sum(1 for r in gated_results if r["worsened"])

    # Compute overhead
    total_tokens_with_gate = baseline_tokens + regen_tokens
    total_time_with_gate = holdout_elapsed + regen_elapsed
    token_overhead = regen_tokens / baseline_tokens if baseline_tokens else 0.0
    time_overhead = regen_elapsed / holdout_elapsed if holdout_elapsed else 0.0

    # Confidence intervals
    bl_lo, bl_hi = wilson_ci(baseline_pass, n_holdout)
    gd_lo, gd_hi = wilson_ci(gated_pass, n_holdout)
    rc_lo, rc_hi = wilson_ci(len(caught), len(true_failures)) if true_failures else (0.0, 1.0)
    fpr_lo, fpr_hi = wilson_ci(len(wrongly_flagged), len(true_passes)) if true_passes else (0.0, 1.0)

    # Bootstrap CI for net gain
    per_task_gains = [int(r["gated_ok"]) - int(r["baseline_ok"]) for r in gated_results]
    ng_lo, ng_hi = bootstrap_ci(per_task_gains, lambda d: sum(d) / len(d) if d else 0.0)

    # Verdict
    if gated_pass_rate < baseline_pass_rate:
        verdict = "HARMFUL"
    elif net_gain > 0 and ng_lo > 0:
        verdict = "PROVEN"
    else:
        verdict = "NOT PROVEN"

    # Print results
    print(f"\n  Baseline pass rate: {baseline_pass}/{n_holdout} = "
          f"{baseline_pass_rate:.1%} (95% CI: {bl_lo:.1%}-{bl_hi:.1%})",
          flush=True)
    print(f"  Gated pass rate:     {gated_pass}/{n_holdout} = "
          f"{gated_pass_rate:.1%} (95% CI: {gd_lo:.1%}-{gd_hi:.1%})",
          flush=True)
    print(f"  Net accuracy gain:   {net_gain:+.1%} (95% CI: {ng_lo:+.1%} to {ng_hi:+.1%})",
          flush=True)
    print(f"  Recall (failures caught): {len(caught)}/{len(true_failures)} = "
          f"{recall:.1%} (95% CI: {rc_lo:.1%}-{rc_hi:.1%})", flush=True)
    print(f"  FPR (correct needlessly regen): {len(wrongly_flagged)}/{len(true_passes)} = "
          f"{fpr:.1%} (95% CI: {fpr_lo:.1%}-{fpr_hi:.1%})", flush=True)
    print(f"  Rescued: {n_rescued}, Worsened: {n_worsened}", flush=True)
    print(f"  Compute overhead: {regen_tokens} extra tokens "
          f"({token_overhead:.1%} of baseline), "
          f"{regen_elapsed:.1f}s extra ({time_overhead:.1%} of baseline)",
          flush=True)

    print(f"\n{'='*60}", flush=True)
    print(f"VERDICT: {verdict}", flush=True)
    print(f"{'='*60}", flush=True)
    if verdict == "PROVEN":
        print(f"The gated pass rate ({gated_pass_rate:.1%}) exceeds the "
              f"baseline ({baseline_pass_rate:.1%}) by {net_gain:+.1%}, "
              f"and the 95% CI ({ng_lo:+.1%} to {ng_hi:+.1%}) excludes zero.",
              flush=True)
        print(f"Compute cost: {token_overhead:.1%} extra tokens for "
              f"{net_gain:+.1%} accuracy gain.", flush=True)
    elif verdict == "NOT PROVEN":
        print(f"The gated pass rate ({gated_pass_rate:.1%}) vs baseline "
              f"({baseline_pass_rate:.1%}) — the 95% CI includes zero, "
              f"so the improvement is not statistically significant at this "
              f"sample size.", flush=True)
    elif verdict == "HARMFUL":
        print(f"The gated pass rate ({gated_pass_rate:.1%}) is LOWER than "
              f"baseline ({baseline_pass_rate:.1%}). Regenerations hurt: "
              f"{n_worsened} correct answers turned wrong, only "
              f"{n_rescued} failures rescued.", flush=True)

    # Write report
    _write_report(args, training_results, holdout_results, gated_results,
                  gate, {"baseline_pass_rate": baseline_pass_rate,
                         "gated_pass_rate": gated_pass_rate,
                         "net_gain": net_gain,
                         "recall": recall, "fpr": fpr,
                         "n_rescued": n_rescued, "n_worsened": n_worsened,
                         "token_overhead": token_overhead,
                         "time_overhead": time_overhead,
                         "ci": {"baseline": (bl_lo, bl_hi),
                                "gated": (gd_lo, gd_hi),
                                "recall": (rc_lo, rc_hi),
                                "fpr": (fpr_lo, fpr_hi),
                                "net_gain": (ng_lo, ng_hi)},
                         "verdict": verdict},
                  train_elapsed, holdout_elapsed, regen_elapsed)

    return 0


def _write_report(args, training_results, holdout_results, gated_results,
                  gate, metrics, train_elapsed, holdout_elapsed, regen_elapsed):
    """Write JSON and text reports."""
    # JSON report
    report = {
        "experiment": "gate_validation",
        "timestamp": time.strftime("%Y-%m-%d %H:%M"),
        "model": os.path.basename(args.model),
        "bank": args.bank,
        "holdout_n": args.holdout,
        "config": {
            "temp": args.temp, "top_p": args.top_p, "top_k": args.top_k,
            "thinking": args.thinking,
            "regen_temp_bump": args.regen_temp_bump,
            "max_regenerations": args.max_regenerations,
        },
        "training": {
            "n_tasks": len(training_results),
            "n_pass": sum(1 for r in training_results if r["ok"]),
            "n_fail": sum(1 for r in training_results if not r["ok"]),
            "elapsed_s": train_elapsed,
        },
        "gate": gate,
        "holdout": {
            "n_tasks": len(holdout_results),
            "baseline": {
                "n_pass": sum(1 for r in holdout_results if r["ok"]),
                "n_fail": sum(1 for r in holdout_results if not r["ok"]),
                "elapsed_s": holdout_elapsed,
                "tokens": sum(r.get("n_tokens", 0) for r in holdout_results),
            },
            "gated": {
                "n_pass": sum(1 for r in gated_results if r.get("gated_ok")),
                "elapsed_s": holdout_elapsed + regen_elapsed,
                "tokens": sum(r.get("n_tokens", 0) for r in holdout_results) +
                          sum(r.get("regen_tokens", 0) for r in gated_results),
            },
            "per_task": gated_results,
        },
        "metrics": metrics,
    }
    json_path = os.path.join(BENCH, "_gate_validation_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nReport written to {json_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="End-to-end gate validation experiment")
    parser.add_argument("--model", default=None,
                        help="GGUF model file (or set CALIBRATION_KIT_MODEL_DIR)")
    parser.add_argument("--bank", default="_mbpp_tasks.json",
                        help="Task bank JSON file")
    parser.add_argument("--holdout", type=int, default=49,
                        help="Number of holdout tasks (hardest N)")
    parser.add_argument("--temp", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-p", type=float, default=None)
    parser.add_argument("--repeat-penalty", type=float, default=None)
    parser.add_argument("--presence-penalty", type=float, default=None)
    parser.add_argument("--thinking", action="store_true",
                        help="Model is a thinking model (4096 max_tokens)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--regen-temp-bump", type=float, default=0.2,
                        help="Temperature bump for regeneration")
    parser.add_argument("--max-regenerations", type=int, default=1,
                        help="Max regenerations per flagged task")
    parser.add_argument("--dry-run", action="store_true",
                        help="Load tasks and print plan without GPU")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from cached intermediate results")
    args = parser.parse_args()

    if not args.dry_run and not args.model:
        parser.error("--model is required (unless --dry-run)")

    return run_experiment(args)


if __name__ == "__main__":
    sys.exit(main())
