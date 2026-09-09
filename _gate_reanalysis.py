#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""_gate_reanalysis.py — Offline re-analysis of the gate validation data.

Uses the full toolkit on the already-captured probe data (no GPU needed):
1. Classify failure types from failure text
2. Run signal_failure_routing to find which signals separate failure types
3. Test early-trajectory signals (available at token 10) vs completion signals
4. Fit two-sided rules (trust/bail/band)
5. Find the best detection pattern that extends to held-out tasks
6. Report which repair method the routing recommends per failure type

Then (with GPU) run ONLY the routed repair interventions on holdout failures.
"""
import sys
import os
import json
import math
import random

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


def load_json(path):
    with open(os.path.join(BENCH, path), encoding='utf-8') as f:
        return json.load(f)


def classify_failures(training_results):
    """Classify each failure's error type from the failure text."""
    for r in training_results:
        if r["ok"]:
            r["error_type"] = None
            continue
        failures = r.get("failures", [])
        if not failures:
            r["error_type"] = "unknown"
            continue
        # Majority vote on error type (matching classify_error in the pipeline)
        types = []
        for f in failures:
            fl = f.lower()
            if "syntaxerror" in fl:
                types.append("syntax")
            elif "typeerror" in fl:
                types.append("type_error")
            elif "valueerror" in fl:
                types.append("value_error")
            elif "keyerror" in fl:
                types.append("key_error")
            elif "indexerror" in fl:
                types.append("index_error")
            elif "attributeerror" in fl:
                types.append("attribute_error")
            elif "nameerror" in fl:
                types.append("name_error")
            elif "importerror" in fl or "modulenotfounderror" in fl:
                types.append("import_error")
            elif "timeout" in fl:
                types.append("timeout")
            elif "assertionerror" in fl or "assert" in fl:
                types.append("assertion")
            elif "empty" in fl or not r.get("code", "").strip():
                types.append("empty_output")
            else:
                types.append("other")
        from collections import Counter
        r["error_type"] = Counter(types).most_common(1)[0][0] if types else "unknown"
    return training_results


def run_full_scan(training_results):
    """Run the full signal scan with BH correction."""
    rows, best, structural_best = cp.scan_signals(training_results)
    return rows, best, structural_best


def run_signal_failure_routing(training_results):
    """Run signal_failure_routing to find which signals separate failure types
    and which interventions to try per failure cluster."""
    # The pipeline's signal_failure_routing function
    routing = cp.signal_failure_routing(training_results)
    return routing


def run_rule_recommendations(training_results):
    """Fit bail, trust, and two-sided rules with cross-validation."""
    # Get all surviving candidates
    rows, best, _ = cp.scan_signals(training_results)
    candidates = [r["signal"] for r in rows
                  if r.get("survives_correction")
                  and abs(r["cohens_d"]) >= 0.2
                  and r["signal"] not in cp.NON_ENTROPY_BEHAVIORAL]
    if not candidates:
        return None, rows
    rules = cp.recommend_rules(training_results, candidates)
    return rules, rows


def test_early_trajectory_signals(training_results):
    """Test whether early-trajectory signals (available at token 10)
    predict failure as well as completion signals.

    Early signals enable early abort (save compute) instead of waiting
    for generation to complete."""
    merged = cp.merged_entropy(training_results)
    early_signals = [
        "first_token_entropy", "first3_mean", "first5_mean",
        "first10_mean", "first10_max", "first10_std",
        "early_slope", "early_vs_rest", "first_to_max_ratio",
        # Full-vocab early signals
        "full_ent_first", "full_ent_f5_mean", "full_ent_f10_mean",
        "full_ent_f10_max", "full_ent_early_vs_rest",
        # KL early signals
        "kl_step_first", "kl_step_f5_mean", "kl_step_f10_mean",
        "kl_uniform_first", "kl_uniform_f5_mean", "kl_uniform_f10_mean",
        # Mass/commitment early signals
        "mass1_first", "mass1_f5_mean", "mass1_f10_mean",
        "mass20_first", "mass20_f5_mean", "mass20_f10_mean",
        "margin_first", "margin_f5_mean", "margin_f10_mean",
        "phi_first", "phi_first10_mean",
        # Think-phase early (if thinking model)
        "think_frac", "think_boundary",
    ]

    results = []
    for sig in early_signals:
        ok_vals = [r["entropy"][sig] for r in merged
                   if r["ok"] and sig in r["entropy"]
                   and isinstance(r["entropy"][sig], (int, float))]
        fail_vals = [r["entropy"][sig] for r in merged
                     if not r["ok"] and sig in r["entropy"]
                     and isinstance(r["entropy"][sig], (int, float))]
        if len(ok_vals) < 3 or len(fail_vals) < 3:
            continue
        d = cp.cohens_d(ok_vals, fail_vals)
        if d == 0.0:
            continue
        p = cp.permutation_p(ok_vals, fail_vals)
        direction = "high=good" if d > 0 else "high=bad"
        # Fit threshold
        thr, bal_acc = cp.fit_threshold(ok_vals, fail_vals, direction)
        results.append({
            "signal": sig,
            "cohens_d": round(d, 3),
            "direction": direction,
            "p_raw": round(p, 4),
            "threshold": thr,
            "balanced_accuracy": round(bal_acc, 3) if bal_acc else None,
            "n_ok": len(ok_vals),
            "n_fail": len(fail_vals),
        })
    results.sort(key=lambda r: abs(r["cohens_d"]), reverse=True)
    return results


def test_composite_signals(training_results):
    """Test composite signals (product/ratio of structural × entropy)."""
    merged = cp.merged_entropy(training_results)
    # The shape_features function already creates composites
    # Check which composites survived
    rows, best, structural_best = cp.scan_signals(training_results)
    composites = [r for r in rows if "_x_" in r["signal"] or "_div_" in r["signal"]]
    composites.sort(key=lambda r: abs(r["cohens_d"]), reverse=True)
    return composites


def evaluate_on_holdout(holdout_results, signal, threshold, direction):
    """Evaluate a gate signal on the holdout set.
    Returns (recall, fpr, balanced_accuracy, tp, fn, fp, tn)."""
    tp = fn = fp = tn = 0
    for r in holdout_results:
        e = dict(r.get("entropy", {}))
        e.update(cp.shape_features(e))
        if signal not in e:
            continue
        v = e[signal]
        if not isinstance(v, (int, float)):
            continue
        actual_fail = not r["ok"]
        if cp.flags_high(direction):
            predicted_fail = v > threshold
        else:
            predicted_fail = v <= threshold
        if actual_fail and predicted_fail:
            tp += 1
        elif actual_fail and not predicted_fail:
            fn += 1
        elif not actual_fail and predicted_fail:
            fp += 1
        else:
            tn += 1
    n_fail = tp + fn
    n_pass = tn + fp
    recall = tp / n_fail if n_fail > 0 else 0.0
    fpr = fp / n_pass if n_pass > 0 else 0.0
    bal_acc = (recall + (1 - fpr)) / 2 if n_fail > 0 and n_pass > 0 else 0.0
    return {
        "signal": signal, "threshold": threshold, "direction": direction,
        "recall": recall, "fpr": fpr, "balanced_accuracy": bal_acc,
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
    }


def find_best_transfer_gate(training_results, holdout_results, top_n=10):
    """Find the gate that transfers best from training to holdout.
    Tests all surviving signals, not just the one with the largest |d|."""
    rows, best, _ = cp.scan_signals(training_results)
    # Test all signals that survived BH correction
    survivors = [r for r in rows if r.get("survives_correction")
                 and abs(r["cohens_d"]) >= 0.2]
    # Also test structural signals separately (they can't be the sole gate
    # but can be composites)
    all_candidates = [r for r in rows if abs(r["cohens_d"]) >= 0.2]

    results = []
    for r in all_candidates:
        sig = r["signal"]
        direction = r["direction"]
        # Fit threshold on training data
        merged = cp.merged_entropy(training_results)
        ok_vals = [x["entropy"][sig] for x in merged
                   if x["ok"] and sig in x["entropy"]
                   and isinstance(x["entropy"][sig], (int, float))]
        fail_vals = [x["entropy"][sig] for x in merged
                     if not x["ok"] and sig in x["entropy"]
                     and isinstance(x["entropy"][sig], (int, float))]
        if len(ok_vals) < 3 or len(fail_vals) < 3:
            continue
        thr, train_bal = cp.fit_threshold(ok_vals, fail_vals, direction)
        if thr is None:
            continue
        # Evaluate on holdout
        holdout_eval = evaluate_on_holdout(holdout_results, sig, thr, direction)
        holdout_eval["train_cohens_d"] = r["cohens_d"]
        holdout_eval["train_balanced_accuracy"] = round(train_bal, 3) if train_bal else None
        holdout_eval["survives_correction"] = r.get("survives_correction", False)
        results.append(holdout_eval)

    # Sort by holdout balanced accuracy
    results.sort(key=lambda r: r["balanced_accuracy"], reverse=True)
    return results[:top_n]


def main():
    print("=" * 70)
    print("FULL OFFLINE RE-ANALYSIS OF GATE VALIDATION DATA")
    print("=" * 70)

    # Load data
    train_data = load_json("_gate_val_train.json")
    holdout_data = load_json("_gate_val_holdout.json")
    training_results = train_data["training_results"]
    holdout_results = holdout_data["holdout_results"]

    print(f"\nTraining: {len(training_results)} tasks, "
          f"{sum(1 for r in training_results if r['ok'])} pass, "
          f"{sum(1 for r in training_results if not r['ok'])} fail")
    print(f"Holdout: {len(holdout_results)} tasks, "
          f"{sum(1 for r in holdout_results if r['ok'])} pass, "
          f"{sum(1 for r in holdout_results if not r['ok'])} fail")

    # 1. Classify failure types
    print(f"\n{'='*70}")
    print("1. FAILURE TYPE CLASSIFICATION")
    print(f"{'='*70}")
    training_results = classify_failures(training_results)
    from collections import Counter
    fail_types = Counter(r["error_type"] for r in training_results if not r["ok"])
    print(f"\nFailure type distribution:")
    for t, c in fail_types.most_common():
        print(f"  {t}: {c}")

    # 2. Full signal scan
    print(f"\n{'='*70}")
    print("2. FULL SIGNAL SCAN (~170 candidates, BH-corrected)")
    print(f"{'='*70}")
    rows, best, structural_best = run_full_scan(training_results)
    survivors = [r for r in rows if r.get("survives_correction")]
    print(f"\nTotal candidates tested: {len(rows)}")
    print(f"Survived BH correction: {len(survivors)}")
    print(f"\nTop 15 by |Cohen's d|:")
    for r in rows[:15]:
        surv = "✓" if r.get("survives_correction") else "✗"
        print(f"  {surv} {r['signal']:<45} d={r['cohens_d']:+.3f}  "
              f"p_adj={r.get('p_adjusted','?')}  dir={r['direction']}")
    if structural_best:
        print(f"\nBest structural (non-gate): {structural_best['signal']} "
              f"d={structural_best['cohens_d']:+.3f}")
    if best:
        print(f"\nSelected gate: {best['signal']} d={best['cohens_d']:+.3f} "
              f"dir={best['direction']}")

    # 3. Signal-based failure routing
    print(f"\n{'='*70}")
    print("3. SIGNAL-BASED FAILURE ROUTING")
    print(f"{'='*70}")
    try:
        routing = run_signal_failure_routing(training_results)
        if routing:
            print(f"\nRouting signal: {routing.get('signal', 'unknown')}")
            clusters = routing.get("clusters", [])
            for i, cluster in enumerate(clusters):
                print(f"\n  Cluster {i+1}:")
                print(f"    Signal range: {cluster.get('range', 'unknown')}")
                print(f"    Dominant error types: {cluster.get('error_types', {})}")
                print(f"    Recovery rates by intervention:")
                for interv, rate in cluster.get("recovery_rates", {}).items():
                    print(f"      {interv}: {rate}")
        else:
            print("  No routing found (insufficient failure type separation)")
    except Exception as e:
        print(f"  Routing error: {e}")

    # 4. Early-trajectory signals
    print(f"\n{'='*70}")
    print("4. EARLY-TRAJECTORY SIGNALS (available at token 10)")
    print(f"{'='*70}")
    early_results = test_early_trajectory_signals(training_results)
    print(f"\nTop 10 early signals by |Cohen's d|:")
    for r in early_results[:10]:
        print(f"  {r['signal']:<35} d={r['cohens_d']:+.3f}  "
              f"p={r['p_raw']}  bal_acc={r['balanced_accuracy']}  "
              f"thr={r['threshold']}")
    if early_results:
        best_early = early_results[0]
        print(f"\n  Best early signal: {best_early['signal']} "
              f"(d={best_early['cohens_d']}, bal_acc={best_early['balanced_accuracy']})")
        print(f"  → Available at token 10, enables early abort + retry")

    # 5. Composite signals
    print(f"\n{'='*70}")
    print("5. COMPOSITE SIGNALS (structural × entropy)")
    print(f"{'='*70}")
    composites = test_composite_signals(training_results)
    print(f"\nTop 10 composites by |Cohen's d|:")
    for r in composites[:10]:
        surv = "✓" if r.get("survives_correction") else "✗"
        print(f"  {surv} {r['signal']:<45} d={r['cohens_d']:+.3f}  "
              f"p_adj={r.get('p_adjusted','?')}")

    # 6. Rule recommendations (bail, trust, two-sided)
    print(f"\n{'='*70}")
    print("6. RULE RECOMMENDATIONS (bail, trust, two-sided)")
    print(f"{'='*70}")
    rules, _ = run_rule_recommendations(training_results)
    if rules:
        for kind in ("bail", "trust", "two_sided"):
            r = rules.get(kind, {})
            if r.get("available"):
                print(f"\n  {kind.upper()}:")
                print(f"    Signal: {r.get('signal')}")
                cv = r.get("cross_validated", {})
                print(f"    CV: {cv}")
                rule = r.get("rule", {})
                print(f"    Rule: {rule}")
                econ = r.get("economics", {})
                if econ:
                    print(f"    Economics: {json.dumps(econ.get(kind, econ), default=str)[:200]}")
            else:
                print(f"\n  {kind.upper()}: not available ({r.get('reason', '')})")

    # 7. Find best transfer gate (test ALL signals on holdout)
    print(f"\n{'='*70}")
    print("7. BEST TRANSFER GATE (all signals tested on holdout)")
    print(f"{'='*70}")
    transfer_results = find_best_transfer_gate(training_results, holdout_results, top_n=20)
    print(f"\nTop 20 gates by holdout balanced accuracy:")
    for r in transfer_results:
        surv = "✓" if r.get("survives_correction") else "✗"
        print(f"  {surv} {r['signal']:<45} "
              f"hold_bal={r['balanced_accuracy']:.3f}  "
              f"recall={r['recall']:.2f}  fpr={r['fpr']:.2f}  "
              f"tp={r['tp']} fn={r['fn']} fp={r['fp']} tn={r['tn']}  "
              f"train_d={r.get('train_cohens_d','?')}")

    # 8. Summary
    print(f"\n{'='*70}")
    print("8. SUMMARY")
    print(f"{'='*70}")
    if best:
        print(f"\n  Original gate: {best['signal']} (d={best['cohens_d']})")
    if transfer_results:
        best_transfer = transfer_results[0]
        print(f"  Best transfer gate: {best_transfer['signal']} "
              f"(hold_bal={best_transfer['balanced_accuracy']:.3f}, "
              f"recall={best_transfer['recall']:.2f}, fpr={best_transfer['fpr']:.2f})")
        print(f"  → Caught {best_transfer['tp']}/{best_transfer['tp']+best_transfer['fn']} "
              f"holdout failures, flagged {best_transfer['fp']} correct answers")

    # Save full analysis
    report = {
        "failure_types": dict(fail_types),
        "best_gate": best,
        "structural_best": structural_best,
        "early_signals": early_results[:10],
        "composites": composites[:10],
        "rules": rules,
        "transfer_results": transfer_results,
        "n_survivors": len(survivors),
        "n_candidates": len(rows),
    }
    with open(os.path.join(BENCH, "_gate_reanalysis.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nFull analysis saved to _gate_reanalysis.json")


if __name__ == "__main__":
    main()
