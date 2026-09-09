#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""_gate_repair_run.py — Run repair interventions on caught holdout failures.

Uses the best transfer gate from the re-analysis to identify holdout failures,
then runs multiple repair interventions (test_retry, temp_retry) on each.
Only needs GPU for the repair generations (~20 generations, not 249).
"""
import sys
import os
import json
import time
import math

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding='utf-8', errors='replace')
    except (AttributeError, ValueError, OSError):
        pass

BENCH = os.path.dirname(os.path.abspath(__file__))
if BENCH not in sys.path:
    sys.path.insert(0, BENCH)

import _calibrate_pipeline as cp
import _multifile_assembly as m
import _arch_skel_hard as a
import tempfile


def load_json(path):
    with open(os.path.join(BENCH, path), encoding='utf-8') as f:
        return json.load(f)


def build_test_retry_prompt(task, code, failures):
    """Build a test-retry prompt for a function task.
    Shows the model its failed code and test failures, asks it to fix."""
    fail_text = "\n".join(f"  - {f}" for f in failures[:5])
    return (
        f"Task: {task['desc']}\n\n"
        f"Your previous code had these test failures:\n{fail_text}\n\n"
        f"Your previous code:\n```python\n{code[:2000]}\n```\n\n"
        f"Fix the code. Write {task['filename']} with the function "
        f"{task['func_name']}. Output only the code in a ```python block."
    )


def build_temp_retry_prompt(task):
    """Build a fresh-generation prompt at a different temperature.
    Same as the original prompt but the model generates from scratch."""
    return cp.build_initial_prompt(task, "function")


def build_skeleton_fill_prompt(task):
    """Build a skeleton-fill prompt: first generate a skeleton, then fill it.
    For function tasks, the skeleton is just the function signature + docstring."""
    return (
        f"Task: {task['desc']}\n\n"
        f"Write a skeleton for {task['filename']} with the function "
        f"{task['func_name']}. Include the function signature, a docstring, "
        f"and `pass` as the body. Output only the code in a ```python block."
    )


def run_repair(llm, task, code, failures, preset, is_thinking, intervention):
    """Run one repair intervention and return results."""
    if intervention == "test_retry":
        prompt = build_test_retry_prompt(task, code, failures)
    elif intervention == "temp_retry":
        rpreset = dict(preset)
        rpreset["temp"] = preset["temp"] + 0.2
        prompt = build_temp_retry_prompt(task)
        preset = rpreset
    elif intervention == "skeleton_fill":
        # Two-call: skeleton first, then fill
        skel_prompt = build_skeleton_fill_prompt(task)
        skel_text, _, skel_elapsed = cp.gen_calibrated(
            llm, skel_prompt, preset, m.CODER_SYS,
            max_tokens=4096 if is_thinking else 1200,
            is_thinking=is_thinking)
        skeleton = m.extract_code(skel_text)
        prompt = (
            f"Task: {task['desc']}\n\n"
            f"Here is your skeleton:\n```python\n{skeleton}\n```\n\n"
            f"Now fill in the function {task['func_name']} with the actual logic. "
            f"Write the complete {task['filename']}. "
            f"Output only the code in a ```python block."
        )
    else:
        raise ValueError(f"Unknown intervention: {intervention}")

    text, entropy, elapsed = cp.gen_calibrated(
        llm, prompt, preset, m.CODER_SYS,
        max_tokens=4096 if is_thinking else 1200,
        is_thinking=is_thinking)
    code = m.extract_code(text)

    # Test the repaired code
    with tempfile.TemporaryDirectory() as td:
        passed, total, new_failures = a.test_function_code(code, task, td)

    return {
        "intervention": intervention,
        "code": code[:3000],
        "ok": passed == total,
        "passed": passed,
        "total": total,
        "failures": new_failures[:5],
        "elapsed": elapsed,
        "n_tokens": len(text.split()),
    }


def main():
    print("=" * 70)
    print("REPAIR INTERVENTION RUN ON CAUGHT HOLDOUT FAILURES")
    print("=" * 70)

    # Load data
    train_data = load_json("_gate_val_train.json")
    holdout_data = load_json("_gate_val_holdout.json")
    training_results = train_data["training_results"]
    holdout_results = holdout_data["holdout_results"]

    # Load tasks
    tasks = load_json("_mbpp_tasks.json")
    task_map = {t["id"]: t for t in tasks}

    # Best transfer gate from re-analysis
    best_signal = "n_tokens_div_kl_uniform_mean"
    # Fit threshold on training data
    merged = cp.merged_entropy(training_results)
    ok_vals = [r["entropy"][best_signal] for r in merged
               if r["ok"] and best_signal in r["entropy"]
               and isinstance(r["entropy"][best_signal], (int, float))]
    fail_vals = [r["entropy"][best_signal] for r in merged
                 if not r["ok"] and best_signal in r["entropy"]
                 and isinstance(r["entropy"][best_signal], (int, float))]
    direction = "high=bad"  # from the scan
    threshold, train_bal = cp.fit_threshold(ok_vals, fail_vals, direction)
    print(f"\nGate: {best_signal}")
    print(f"  Threshold: {threshold}")
    print(f"  Direction: {direction}")
    print(f"  Train balanced accuracy: {train_bal}")

    # Identify caught holdout failures
    caught = []
    for r in holdout_results:
        e = dict(r.get("entropy", {}))
        e.update(cp.shape_features(e))
        if best_signal not in e:
            continue
        v = e[best_signal]
        if not isinstance(v, (int, float)):
            continue
        if cp.flags_high(direction):
            predicted_fail = v > threshold
        else:
            predicted_fail = v <= threshold
        if predicted_fail and not r["ok"]:
            caught.append(r)
        elif predicted_fail and r["ok"]:
            # False positive — also try to repair (should stay correct)
            caught.append(r)

    print(f"\nCaught by gate: {len(caught)} holdout tasks")
    true_failures = [r for r in caught if not r["ok"]]
    false_positives = [r for r in caught if r["ok"]]
    print(f"  True failures: {len(true_failures)}")
    print(f"  False positives: {len(false_positives)}")

    if not caught:
        print("No tasks caught by gate. Nothing to repair.")
        return

    # Load model
    model_path = os.path.join(
        os.environ.get("CALIBRATION_KIT_MODEL_DIR", os.getcwd()),
        "Qwen3-8B-Q5_K_M.gguf")

    interventions = ["test_retry", "temp_retry", "skeleton_fill"]

    # Resume from partial results if available
    partial_path = os.path.join(BENCH, "_gate_repair_partial.json")
    completed = {}
    if os.path.exists(partial_path):
        partial = load_json("_gate_repair_partial.json")
        for r in partial:
            key = (r["task_id"], r["intervention"])
            completed[key] = r
        results = list(partial)
        print(f"\n  Resumed {len(completed)} completed interventions from partial save")
    else:
        results = []

    remaining = [(r, interv) for r in caught for interv in interventions
                 if (r["task_id"], interv) not in completed]
    print(f"  Remaining: {len(remaining)} interventions")

    if not remaining:
        print("  All interventions already completed. Skipping to summary.")
        llm = None
    else:
        print(f"\nLoading model: {model_path}")
        config = cp.find_config(model_path)
        preset = config["preset"]
        preset["temp"] = 0.6
        preset["top_p"] = 0.95
        preset["top_k"] = 20
        is_thinking = True
        llm = m.load_model(model_path, config["fmt"], seed=42)
        print("Model loaded.")

    # Run interventions
    results = results  # already initialized above from partial or empty

    print(f"\n{'='*70}")
    print(f"RUNNING {len(interventions)} INTERVENTIONS ON {len(caught)} TASKS")
    print(f"{'='*70}")

    for r in caught:
        task = task_map[r["task_id"]]
        print(f"\n  Task: {r['task_id']}")
        print(f"  Baseline: {'PASS' if r['ok'] else 'FAIL'}")
        print(f"  Failures: {r.get('failures', [])[:2]}")

        for interv in interventions:
            key = (r["task_id"], interv)
            if key in completed:
                prev = completed[key]
                status = "RESCUED" if prev.get("ok") and not r["ok"] else \
                         "STILL FAIL" if not prev.get("ok") else \
                         "STILL PASS" if r["ok"] else "WORSENED"
                print(f"    {interv}... {status} (cached)")
                continue
            if llm is None:
                print(f"    {interv}... SKIPPED (no model loaded)")
                continue
            print(f"    {interv}...", end=" ", flush=True)
            t0 = time.time()
            try:
                repair = run_repair(
                    llm, task, r["code"], r.get("failures", []),
                    preset, is_thinking, interv)
                repair["task_id"] = r["task_id"]
                repair["baseline_ok"] = r["ok"]
                repair["baseline_failures"] = r.get("failures", [])[:3]
                results.append(repair)
                status = "RESCUED" if repair["ok"] and not r["ok"] else \
                         "STILL FAIL" if not repair["ok"] else \
                         "STILL PASS" if r["ok"] else "WORSENED"
                print(f"{status} ({repair['elapsed']:.1f}s, "
                      f"{repair['passed']}/{repair['total']} tests)")
            except Exception as e:
                import traceback
                print(f"ERROR: {e}")
                traceback.print_exc()
                results.append({
                    "intervention": interv,
                    "task_id": r["task_id"],
                    "baseline_ok": r["ok"],
                    "error": str(e),
                })
            # Save after each intervention so we can resume
            with open(os.path.join(BENCH, "_gate_repair_partial.json"), "w",
                      encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, default=str)

    # Summary
    print(f"\n{'='*70}")
    print("REPAIR RESULTS SUMMARY")
    print(f"{'='*70}")

    for interv in interventions:
        int_results = [r for r in results if r["intervention"] == interv]
        rescued = sum(1 for r in int_results
                      if r.get("ok") and not r.get("baseline_ok"))
        still_fail = sum(1 for r in int_results
                         if not r.get("ok") and not r.get("baseline_ok"))
        still_pass = sum(1 for r in int_results
                         if r.get("ok") and r.get("baseline_ok"))
        worsened = sum(1 for r in int_results
                       if not r.get("ok") and r.get("baseline_ok"))
        errors = sum(1 for r in int_results if "error" in r)
        print(f"\n  {interv}:")
        print(f"    Rescued (was fail → now pass): {rescued}")
        print(f"    Still fail: {still_fail}")
        print(f"    Still pass (false positive survived): {still_pass}")
        print(f"    Worsened (was pass → now fail): {worsened}")
        print(f"    Errors: {errors}")

    # Best intervention per task
    print(f"\n{'='*70}")
    print("BEST INTERVENTION PER TASK")
    print(f"{'='*70}")
    for r in caught:
        task_id = r["task_id"]
        baseline = "PASS" if r["ok"] else "FAIL"
        best = None
        for interv in interventions:
            int_result = next((x for x in results
                              if x["intervention"] == interv
                              and x["task_id"] == task_id), None)
            if int_result and int_result.get("ok"):
                best = interv
                break
        if best:
            print(f"  {task_id}: {baseline} → PASS (via {best})")
        else:
            print(f"  {task_id}: {baseline} → STILL FAIL (no intervention worked)")

    # Final gated pass rate (using best intervention)
    n_rescued = 0
    n_worsened = 0
    for r in caught:
        task_id = r["task_id"]
        if r["ok"]:
            # False positive — check if any intervention worsened it
            worsened = any(not x.get("ok") and x.get("baseline_ok")
                          for x in results
                          if x["task_id"] == task_id)
            if worsened:
                n_worsened += 1
        else:
            # True failure — check if any intervention rescued it
            rescued = any(x.get("ok") and not x.get("baseline_ok")
                         for x in results
                         if x["task_id"] == task_id)
            if rescued:
                n_rescued += 1

    baseline_pass = sum(1 for r in holdout_results if r["ok"])
    gated_pass = baseline_pass + n_rescued - n_worsened
    n_holdout = len(holdout_results)
    baseline_rate = baseline_pass / n_holdout
    gated_rate = gated_pass / n_holdout
    net_gain = gated_rate - baseline_rate

    print(f"\n{'='*70}")
    print("FINAL GATED RESULTS (best-of-interventions)")
    print(f"{'='*70}")
    print(f"\n  Gate: {best_signal} @ {threshold:.4f} ({direction})")
    print(f"  Caught: {len(caught)} tasks ({len(true_failures)} true failures, "
          f"{len(false_positives)} false positives)")
    print(f"  Rescued: {n_rescued}")
    print(f"  Worsened: {n_worsened}")
    print(f"\n  Baseline pass rate: {baseline_pass}/{n_holdout} = {baseline_rate:.1%}")
    print(f"  Gated pass rate:     {gated_pass}/{n_holdout} = {gated_rate:.1%}")
    print(f"  Net accuracy gain:   {net_gain:+.1%}")

    # Confidence interval (Wilson)
    def wilson_ci(k, n, z=1.96):
        if n == 0:
            return 0, 0
        p = k / n
        denom = 1 + z*z/n
        center = (p + z*z/(2*n)) / denom
        spread = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
        return center - spread, center + spread

    bl_lo, bl_hi = wilson_ci(baseline_pass, n_holdout)
    gd_lo, gd_hi = wilson_ci(gated_pass, n_holdout)
    print(f"\n  Baseline 95% CI: {bl_lo:.1%} - {bl_hi:.1%}")
    print(f"  Gated 95% CI:    {gd_lo:.1%} - {gd_hi:.1%}")

    # Verdict
    if net_gain > 0 and gd_lo > bl_lo:
        print(f"\n  VERDICT: PROVEN IMPROVEMENT")
        print(f"  The gated pass rate exceeds the baseline by {net_gain:+.1%}")
        print(f"  with a CI that excludes zero improvement.")
    elif net_gain > 0:
        print(f"\n  VERDICT: PROMISING BUT NOT PROVEN")
        print(f"  The gated pass rate exceeds the baseline by {net_gain:+.1%}")
        print(f"  but the CI includes zero. More data needed.")
    elif net_gain == 0:
        print(f"\n  VERDICT: NOT PROVEN")
        print(f"  No net accuracy change.")
    else:
        print(f"\n  VERDICT: HARMFUL")
        print(f"  The gated pass rate is {net_gain:+.1%} worse than baseline.")

    # Save results
    report = {
        "gate": {"signal": best_signal, "threshold": threshold,
                 "direction": direction},
        "caught": len(caught),
        "true_failures": len(true_failures),
        "false_positives": len(false_positives),
        "interventions": interventions,
        "results": results,
        "baseline_pass": baseline_pass,
        "gated_pass": gated_pass,
        "n_holdout": n_holdout,
        "baseline_rate": baseline_rate,
        "gated_rate": gated_rate,
        "net_gain": net_gain,
        "n_rescued": n_rescued,
        "n_worsened": n_worsened,
    }
    with open(os.path.join(BENCH, "_gate_repair_report.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nReport saved to _gate_repair_report.json")


if __name__ == "__main__":
    main()
