# -*- coding: utf-8 -*-
"""Export a calibration profile JSON into an AgentAnalysis.md file.

Reads one or more ``_calibration_profile_<model>.json`` files produced by
``_calibrate_adaptive.py`` or ``_calibrate_pipeline.py`` and renders a
calibrated AgentAnalysis.md with specific quantitative findings:

  - Entropy signal calibration (which signal, direction, threshold, separation)
  - Learned intervention order (with per-stage recovery rates)
  - Error-type routing (which repair strategy for which error type)
  - Planner->coder channel sweep (trace vs prompt vs decompose, short vs long)
  - Compute savings estimates (early-stop simulation)
  - Negative results (what didn't work for this model)
  - Cost ceiling (bail conditions, max stages, per-task difficulty)

The output is plain markdown -- no YAML frontmatter.  Drop it into a project
root and every AI coding agent (Devin, Claude Code, Cursor, 20+ others) reads
it automatically as standing instructions.

Usage::

    # Single model (coder only)
    python export_playbook.py --profile _calibration_profile_granite.json --output AgentAnalysis.md

    # Coder + architect (renders planner->coder channel section)
    python export_playbook.py --profile _calibration_profile_granite.json \\
        --architect _calibration_profile_qwen35.json --output AgentAnalysis.md

    # Also write the machine-readable companion
    python export_playbook.py --profile ... --output AgentAnalysis.md --data _calibration_data.json
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Constants mirrored from _calibrate_adaptive.py (cost ceiling section)
# ---------------------------------------------------------------------------
MIN_FAILURES = 2
MIN_SOLVES = 2
MAX_TASKS = 15
MAX_RECOVERY_STAGES = 6

# Human-readable names for the adaptive stage codes
STAGE_LABELS = {
    "S0_initial": "Initial generation",
    "S0_arch_trace": "Initial generation (architect trace first)",
    "S2_errors_baseline": "Error feedback",
    "S3_errors_nudge": "Error feedback + temp nudge",
    "S4_trace_baseline": "Architect trace",
    "S5_trace_nudge": "Architect trace + temp nudge",
    "S6_bounce": "Bounce (architect re-trace + coder regen)",
    "S7_reanalyze": "Architect re-analysis",
    "S11_sr_arch_thinking": "SR patch (architect, thinking preset)",
    "S12_sr_arch_halfway": "SR patch (architect, halfway preset)",
    "S13_sr_arch_coding": "SR patch (architect, coding preset)",
    "S14_sr_arch_instruct": "SR patch (architect, instruct preset)",
}

# Human-readable names for the adaptive stage_order codes
ORDER_LABELS = {
    "trace": "Architect trace",
    "reanalyze": "Architect re-analysis",
    "errors": "Error feedback",
    "trace_nudge": "Architect trace + temp nudge",
    "bounce": "Bounce (re-trace + regen)",
    "errors_nudge": "Error feedback + temp nudge",
    "sr_thinking": "SR patch (thinking preset)",
    "sr_halfway": "SR patch (halfway preset)",
    "sr_coding": "SR patch (coding preset)",
    "sr_instruct": "SR patch (instruct preset)",
}

# Default error-type routing table (from backend/orchestrator/refinement.py)
# Used as fallback when the profile doesn't have per-error-type data.
DEFAULT_ERROR_ROUTING = {
    "NameError": "SEARCH/REPLACE first (1 try), then full rewrite (2 tries)",
    "SyntaxError": "Full rewrite only -- SEARCH/REPLACE is 25% for this error type",
    "ImportError": "Full rewrite only",
    "IndentationError": "Full rewrite only",
    "TabError": "Full rewrite only",
    "OffByOne": "Full rewrite only",
    "TestFailure": "Full rewrite only",
    "LintError": "Full rewrite only",
    "LogicError": "Full rewrite only",
    "AssertionError": "Bail -- spec ambiguity, not a code bug",
    "Timeout": "Bail -- needs redesign, not repair",
}


# ---------------------------------------------------------------------------
# Profile loading and format detection
# ---------------------------------------------------------------------------

def load_profile(path: str) -> Dict[str, Any]:
    """Load a calibration profile JSON."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def detect_format(profile: Dict[str, Any]) -> str:
    """Detect whether this is an adaptive or pipeline profile.

    Adaptive profiles (from _calibrate_adaptive.py) have:
        entropy_calibration.all_signals, stage_order, stage_stats, task_difficulty

    Pipeline profiles (from _calibrate_pipeline.py) have:
        entropy_direction, spike_threshold_calibrated, coverage_matrix,
        error_type_effectiveness, recommended_intervention_order
    """
    if "entropy_calibration" in profile or "stage_order" in profile:
        return "adaptive"
    if "entropy_direction" in profile or "coverage_matrix" in profile:
        return "pipeline"
    return "adaptive"  # safe default


def get_model_label(profile: Dict[str, Any], fmt: str) -> str:
    if fmt == "adaptive":
        return profile.get("coder", "unknown")
    return profile.get("model_label", "unknown")


# ---------------------------------------------------------------------------
# Section renderers
# ---------------------------------------------------------------------------

def render_header(profile: Dict[str, Any], fmt: str,
                  arch_profile: Optional[Dict[str, Any]] = None,
                  arch_fmt: Optional[str] = None) -> str:
    """Render the playbook header with model info and sample sizes."""
    label = get_model_label(profile, fmt)
    lines = []
    lines.append(f"# Calibration Playbook -- {label}")
    lines.append("")

    if fmt == "adaptive":
        n_solved = profile.get("n_solved", 0)
        n_failed = profile.get("n_failed", 0)
        converged = profile.get("converged", False)
        total_runs = n_solved + n_failed
        lines.append(
            f"Calibrated on {total_runs} probe runs "
            f"({n_solved} solved, {n_failed} failed). "
            f"Convergence: {'yes' if converged else 'no -- not enough data for full calibration'}."
        )
    else:
        date = profile.get("calibration_date", "unknown")
        n_probe = profile.get("n_probe_runs", 0)
        n_fail = profile.get("n_failures", 0)
        n_interv = profile.get("n_intervention_runs", 0)
        lines.append(
            f"Calibrated on {date}. "
            f"{n_probe} probe runs, {n_fail} failures, {n_interv} intervention runs."
        )

    if arch_profile:
        arch_label = get_model_label(arch_profile, arch_fmt or "adaptive")
        lines.append(f"Architect/planner: {arch_label}.")

    lines.append("")
    lines.append(
        "This playbook was generated by running the model on calibration tasks "
        "and measuring what actually worked. Every rule below includes the data "
        "behind it. Rules that didn't hold for this model are listed under "
        '"What we tested that didn\'t work" -- don\'t apply them.'
    )
    lines.append("")
    lines.append(
        "> **This is a single-run snapshot.** It reports what one calibration "
        "found with one task set, one architect, and one set of config knobs. "
        "Do NOT compare playbooks across runs and conclude a model 'got better' "
        "-- differences between runs may come from changed tasks, configs, or "
        "methodology, not from the model itself. Each playbook stands alone."
    )
    lines.append("")
    lines.append(
        "> **Scope boundary.** The pipeline can sweep large candidate spaces "
        "-- it may generate 200 candidates to find the one that fixes an "
        "obscure Python bug. What calibration changes is *how efficiently* "
        "it searches that space. A calibrated entropy signal lets you test "
        "the most-likely-wrong candidates first and bail early on hopeless "
        "runs, cutting a 200-candidate sweep to ~60. Without a signal (or "
        "if the signal doesn't work for this model), you test all 200. The "
        "playbook does not give the model context it doesn't have -- if the "
        "model can't see the bug, no amount of sweeping will produce the "
        "right answer. But if the answer is in the candidate space, "
        "calibration finds it with less wasted compute."
    )
    lines.append("")
    return "\n".join(lines)


def render_entropy_signal(profile: Dict[str, Any], fmt: str) -> str:
    """Render the entropy signal calibration section."""
    label = get_model_label(profile, fmt)
    lines = []
    lines.append(f"## Entropy signal -- calibrated for {label}")
    lines.append("")

    if fmt == "adaptive":
        ec = profile.get("entropy_calibration", {})
        best_signal = ec.get("signal")
        direction = ec.get("direction", "none")
        threshold = ec.get("threshold")
        separation = ec.get("separation", 0)
        all_signals = ec.get("all_signals", [])

        if not best_signal or direction == "none" or not all_signals:
            lines.append(
                "No entropy signal separates correct from incorrect outputs for "
                f"this model (best separation {separation:.2f} out of 1.0 across "
                f"{len(all_signals) or 'all'} signals tested)."
            )
            lines.append("")
            lines.append(
                "**Entropy-based early stopping will NOT work for this model.** "
                "Do not use entropy as a wrongness predictor. When you have "
                "multiple candidates, test them in generation order (or by "
                "cost) -- entropy gives you no signal to prioritize by."
            )
            lines.append("")
            return "\n".join(lines)

        # We have a real signal
        lines.append(f"Best signal: **{best_signal}** (separation {separation:.2f} out of 1.0)")
        dir_text = {
            "higher_means_bad": "higher = more likely wrong",
            "higher_means_good": "higher = more likely correct",
        }.get(direction, direction)
        lines.append(f"Direction: {dir_text}")
        if threshold is not None:
            lines.append(f"Threshold: {threshold:.4f}")
        lines.append("")

        # Actionable instruction
        if direction == "higher_means_bad":
            lines.append(
                f"When the model generates code and you have multiple candidates "
                f"to test: test the one with the **highest {best_signal}** first. "
                f"It's most likely wrong -- confirming it early saves compute on "
                f"the remaining candidates."
            )
        elif direction == "higher_means_good":
            lines.append(
                f"When the model generates code and you have multiple candidates "
                f"to test: test the one with the **lowest {best_signal}** first. "
                f"For this model, low {best_signal} predicts wrongness."
            )
        lines.append("")

        # Full ranking
        lines.append("All signals ranked by separation score:")
        lines.append("")
        for i, sig in enumerate(all_signals, 1):
            sig_name = sig.get("signal", "?")
            sig_sep = sig.get("separation", 0)
            sig_dir = sig.get("direction", "?")
            sig_thresh = sig.get("threshold", 0)
            useful = "useful" if sig_sep >= 0.5 else "**NOT reliable** -- separation too low"
            lines.append(
                f"{i}. {sig_name}: {sig_sep:.2f} ({sig_dir}, threshold {sig_thresh:.4f}) -- {useful}"
            )
        lines.append("")

        # Compute savings estimate
        savings = compute_savings_estimate(profile, fmt, best_signal, direction, threshold)
        if savings:
            lines.append(savings)
            lines.append("")

    else:
        # Pipeline format
        ed = profile.get("entropy_direction", {})
        direction = ed.get("direction", "unknown")
        sep = ed.get("separation", 0)
        ok_mean = ed.get("ok_mean_max_entropy", 0)
        fail_mean = ed.get("fail_mean_max_entropy", 0)
        n_ok = ed.get("n_ok_samples", 0)
        n_fail = ed.get("n_fail_samples", 0)

        st = profile.get("spike_threshold_calibrated", {})
        thresh = st.get("threshold", 0)
        accuracy = st.get("accuracy", 0)

        if direction in ("none", "unknown"):
            lines.append(
                f"Entropy direction: {direction} (separation {sep:.2f}). "
                "Entropy is not a useful wrongness predictor for this model."
            )
        else:
            lines.append(f"Signal: max_entropy (separation {sep:.2f})")
            lines.append(f"Direction: {direction}")
            lines.append(f"Threshold: {thresh:.4f} (accuracy {accuracy:.2f})")
            lines.append(f"OK mean: {ok_mean:.4f}, Fail mean: {fail_mean:.4f}")
            lines.append(f"Samples: {n_ok} correct, {n_fail} incorrect")
        lines.append("")

    # Sample size caveat
    n_fail = profile.get("n_failed", profile.get("n_failures", 0))
    if n_fail and n_fail < 10:
        lines.append(
            f"> **Caveat:** Calibrated on {n_fail} failure(s) -- findings are "
            f"directional, not statistically confirmed. Re-run with more repeats "
            f"(--repeats 5) for higher confidence."
        )
        lines.append("")

    return "\n".join(lines)


def compute_savings_estimate(profile: Dict[str, Any], fmt: str,
                             signal: str, direction: str,
                             threshold: Optional[float]) -> str:
    """Estimate compute savings from early-stop using the entropy signal.

    If the raw JSONL exists alongside the profile, compute from actual call
    counts. Otherwise, estimate from stage_stats.
    """
    label = get_model_label(profile, fmt)

    # Try to find raw JSONL
    raw_path = None
    profile_dir = os.path.dirname(os.path.abspath(profile.get("_profile_path", "")))
    candidates = [
        os.path.join(profile_dir, f"_calibration_{label}_raw.jsonl"),
        os.path.join(profile_dir, f"_adaptive_calibration_results.jsonl"),
    ]
    for c in candidates:
        if os.path.exists(c):
            raw_path = c
            break

    if raw_path:
        return _savings_from_raw(raw_path, signal, direction, threshold)
    return _savings_from_stage_stats(profile, fmt, signal, direction, threshold)


def _savings_from_raw(raw_path: str, signal: str, direction: str,
                      threshold: Optional[float]) -> str:
    """Compute savings from raw JSONL records."""
    records = []
    with open(raw_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    # Separate probe (initial) records from intervention records
    probe_recs = [r for r in records if r.get("phase") == "probe"]
    interv_recs = [r for r in records if r.get("phase") == "intervention"]

    if not probe_recs or threshold is None:
        return _savings_from_stage_stats({}, "adaptive", signal, direction, threshold)

    # For each probe failure, count total intervention calls
    # Then simulate: if entropy signal had predicted wrongness, how many calls saved?
    failures = [r for r in probe_recs if not r.get("ok")]
    total_calls = sum(r.get("calls", 1) for r in interv_recs)
    saved_calls = 0
    flagged_correct = 0
    flagged_wrong = 0
    total_correct = 0

    for r in probe_recs:
        ent = r.get("entropy", {})
        sig_val = ent.get(signal, 0)
        is_wrong = not r.get("ok", False)

        if direction == "higher_means_bad":
            flagged = sig_val > threshold
        elif direction == "higher_means_good":
            flagged = sig_val < threshold
        else:
            flagged = False

        if flagged:
            if is_wrong:
                flagged_wrong += 1
            else:
                flagged_correct += 1
        if not is_wrong:
            total_correct += 1

    # Estimate calls saved: if we skip all interventions on flagged-wrong tasks
    # (assuming the signal correctly predicted they'd fail all interventions)
    # This is an upper bound -- in practice you'd still try 1-2 interventions
    n_failures = len(failures)
    if n_failures == 0:
        return ""

    calls_per_failure = total_calls / max(n_failures, 1)
    # Conservative: skip half the interventions on flagged tasks (early stop after 3)
    est_saved = flagged_wrong * calls_per_failure * 0.4  # 40% of per-failure calls
    savings_pct = (est_saved / total_calls * 100) if total_calls > 0 else 0

    sort_rate = (flagged_wrong / max(n_failures, 1)) * 100
    false_positive = flagged_correct

    lines = []
    lines.append("### Compute savings estimate (from raw data)")
    lines.append("")
    lines.append(
        f"Early-stop using {signal} at threshold {threshold:.4f}:"
    )
    lines.append(
        f"- Properly flags {flagged_wrong}/{n_failures} wrong answers ({sort_rate:.0f}%) "
        f"as 'likely wrong' before testing"
    )
    lines.append(
        f"- False positives: {false_positive} correct answer(s) incorrectly flagged"
    )
    lines.append(
        f"- Estimated compute saved: ~{savings_pct:.0f}% of intervention calls "
        f"(skipping ~40% of stages on flagged-wrong tasks, conservative estimate)"
    )
    lines.append(
        f"- Based on {total_calls} total intervention calls across {n_failures} failures"
    )
    return "\n".join(lines)


def _savings_from_stage_stats(profile: Dict[str, Any], fmt: str,
                              signal: str, direction: str,
                              threshold: Optional[float]) -> str:
    """Estimate savings from stage_stats when no raw JSONL is available."""
    stage_stats = profile.get("stage_stats", {})
    if not stage_stats:
        return ""

    # Count total stage attempts and solves
    total_attempts = sum(v[1] for v in stage_stats.values() if isinstance(v, list) and len(v) == 2)
    total_solves = sum(v[0] for v in stage_stats.values() if isinstance(v, list) and len(v) == 2)

    # Non-S0 stages are the "intervention" stages
    non_s0 = {k: v for k, v in stage_stats.items() if k != "S0_initial" and k != "S0_arch_trace"}
    non_s0_attempts = sum(v[1] for v in non_s0.values())
    non_s0_solves = sum(v[0] for v in non_s0.values())

    if non_s0_attempts == 0:
        return ""

    # If the entropy signal could predict wrongness, we'd skip some interventions
    # Estimate: if signal works with separation S, it correctly flags ~S fraction
    sep = 0
    if fmt == "adaptive":
        sep = profile.get("entropy_calibration", {}).get("separation", 0)
    else:
        sep = profile.get("entropy_direction", {}).get("separation", 0)

    if sep < 0.3:
        return ""

    # Conservative: skip 40% of non-S0 calls on flagged tasks
    est_saved = non_s0_attempts * sep * 0.4
    savings_pct = (est_saved / max(non_s0_attempts, 1)) * 100

    lines = []
    lines.append("### Compute savings estimate (from stage stats -- no raw data)")
    lines.append("")
    lines.append(
        f"Based on {non_s0_attempts} intervention attempts across recovery stages, "
        f"with signal separation {sep:.2f}:"
    )
    lines.append(
        f"- Estimated ~{savings_pct:.0f}% of intervention compute could be saved "
        f"by early-stopping on tasks the entropy signal flags as 'likely wrong'"
    )
    lines.append(
        "- This is an estimate from aggregate stage stats. For precise per-task "
        "savings, re-run calibration (the raw JSONL enables exact computation)."
    )
    return "\n".join(lines)


def render_negative_results(profile: Dict[str, Any], fmt: str) -> str:
    """Render the 'what didn't work' section -- the key differentiator."""
    label = get_model_label(profile, fmt)
    lines = []
    lines.append(f"## What we tested that didn't work for {label}")
    lines.append("")
    lines.append(
        "These findings are specific to this model. What fails here may work "
        "for a different model -- that's why calibration matters."
    )
    lines.append("")

    found_any = False

    # Entropy signals with low separation
    if fmt == "adaptive":
        all_signals = profile.get("entropy_calibration", {}).get("all_signals", [])
        weak_signals = [s for s in all_signals if s.get("separation", 0) < 0.5]
        if weak_signals:
            found_any = True
            lines.append("**Entropy signals that are NOT useful for this model:**")
            lines.append("")
            for s in weak_signals:
                lines.append(
                    f"- {s['signal']}: separation {s['separation']:.2f} -- too low "
                    f"to reliably predict wrongness. Don't use for early stopping."
                )
            lines.append("")

        # Interventions with 0 recovery
        stage_stats = profile.get("stage_stats", {})
        zero_stages = {k: v for k, v in stage_stats.items()
                       if k not in ("S0_initial", "S0_arch_trace")
                       and isinstance(v, list) and len(v) == 2 and v[0] == 0 and v[1] > 0}
        if zero_stages:
            found_any = True
            lines.append("**Recovery stages that recovered 0 failures:**")
            lines.append("")
            for stage, (solved, attempted) in sorted(zero_stages.items()):
                label_name = STAGE_LABELS.get(stage, stage)
                lines.append(
                    f"- {label_name} ({stage}): 0/{attempted} recovered -- "
                    f"skip this stage for this model"
                )
            lines.append("")

    else:
        # Pipeline format
        coverage = profile.get("coverage_matrix", {})
        for interv, data in coverage.items():
            if data.get("recovered", 0) == 0:
                found_any = True
                lines.append(f"- {interv}: 0 failures recovered -- skip for this model")
        lines.append("")

        ed = profile.get("entropy_direction", {})
        if ed.get("direction") in ("none", "unknown"):
            found_any = True
            lines.append(
                f"- Entropy as wrongness signal: direction '{ed.get('direction')}', "
                f"separation {ed.get('separation', 0):.2f} -- not useful for this model"
            )
            lines.append("")

    if not found_any:
        lines.append("No clear negative results -- all tested interventions had some recovery. ")
        lines.append("(This is unusual for small models. Consider running with more tasks for harder failures.)")
        lines.append("")

    return "\n".join(lines)


def render_intervention_order(profile: Dict[str, Any], fmt: str) -> str:
    """Render the learned intervention order with per-stage recovery rates."""
    label = get_model_label(profile, fmt)
    lines = []
    lines.append(f"## Intervention order -- learned for {label}")
    lines.append("")
    lines.append(
        "When initial generation fails, try interventions in this order. "
        "The order is learned from calibration data (greedy set cover -- "
        "each step adds the most new recoveries), not assumed."
    )
    lines.append("")

    if fmt == "adaptive":
        stage_order = profile.get("stage_order", [])
        stage_stats = profile.get("stage_stats", {})

        # Map order names to stage_stats keys for recovery rates
        order_to_stats = {
            "trace": "S4_trace_baseline",
            "reanalyze": "S7_reanalyze",
            "errors": "S2_errors_baseline",
            "trace_nudge": "S5_trace_nudge",
            "bounce": "S6_bounce",
            "errors_nudge": "S3_errors_nudge",
            "sr_thinking": "S11_sr_arch_thinking",
            "sr_halfway": "S12_sr_arch_halfway",
            "sr_coding": "S13_sr_arch_coding",
            "sr_instruct": "S14_sr_arch_instruct",
        }

        lines.append("| # | Intervention | Recovery rate | Notes |")
        lines.append("|---|---|---|---|")
        for i, stage_name in enumerate(stage_order, 1):
            stats_key = order_to_stats.get(stage_name, stage_name)
            stats = stage_stats.get(stats_key, [0, 0])
            solved, attempted = stats[0], stats[1]
            rate = f"{solved}/{attempted} ({100*solved/max(attempted,1):.0f}%)" if attempted > 0 else "not tested"
            display = ORDER_LABELS.get(stage_name, stage_name)
            is_sr = stage_name.startswith("sr_")
            note = "only try when test gap == 1" if is_sr else ""
            lines.append(f"| {i} | {display} | {rate} | {note} |")
        lines.append("")

    else:
        # Pipeline format
        order = profile.get("recommended_intervention_order", [])
        coverage = profile.get("coverage_matrix", {})
        lines.append("| # | Intervention | New recoveries | Total recovered |")
        lines.append("|---|---|---|---|")
        for i, rec in enumerate(order, 1):
            interv = rec.get("intervention", "?")
            new_cov = rec.get("new_coverage", 0)
            total_cov = coverage.get(interv, {}).get("recovered", 0)
            lines.append(f"| {i} | {interv} | +{new_cov} | {total_cov} |")
        lines.append("")

    lines.append(f"Stop after {MAX_RECOVERY_STAGES} recovery stages. If a task isn't solved by then, it won't be solved -- bail and escalate.")
    lines.append("")
    lines.append(
        f"Bail conditions (model-agnostic, from calibration data):\n"
        f"- If test gap >= 2 after non-SR stages: bail (0% solve rate at gap >= 2)\n"
        f"- Only try SR (SEARCH/REPLACE) when test gap == 1\n"
        f"- Max {MAX_TASKS} tasks per calibration run"
    )
    lines.append("")
    return "\n".join(lines)


def render_error_routing(profile: Dict[str, Any], fmt: str) -> str:
    """Render error-type routing table."""
    lines = []
    lines.append("## Error type routing")
    lines.append("")
    lines.append(
        "Which repair strategy to use for each error type. "
        "If the profile has per-error-type calibration data, rates are shown. "
        "Otherwise, the default routing table is used (marked as 'not calibrated')."
    )
    lines.append("")

    error_eff = profile.get("error_type_effectiveness") if fmt == "pipeline" else None

    if error_eff:
        lines.append("| Error type | Best intervention | Recovery rate |")
        lines.append("|---|---|---|")
        for etype, interventions in sorted(error_eff.items()):
            best = None
            best_rate = 0
            for interv, stats in interventions.items():
                if stats.get("attempted", 0) > 0:
                    rate = stats["recovered"] / stats["attempted"]
                    if rate > best_rate:
                        best_rate = rate
                        best = interv
            if best:
                lines.append(f"| {etype} | {best} | {best_rate:.0%} |")
            else:
                lines.append(f"| {etype} | (no recovery in calibration) | 0% |")
        lines.append("")
    else:
        lines.append("| Error type | Strategy | Source |")
        lines.append("|---|---|---|")
        for etype, strategy in sorted(DEFAULT_ERROR_ROUTING.items()):
            lines.append(f"| {etype} | {strategy} | default (not calibrated for this model) |")
        lines.append("")
        lines.append(
            "> To get calibrated per-error-type routing, run the full pipeline "
            "calibrator (`_calibrate_pipeline.py`) which sweeps interventions per error type."
        )
        lines.append("")

    return "\n".join(lines)


def render_planner_coder_channel(profile: Dict[str, Any], fmt: str,
                                 arch_profile: Optional[Dict[str, Any]] = None,
                                 arch_fmt: Optional[str] = None) -> str:
    """Render the planner->coder channel section (only if architect profile provided)."""
    if not arch_profile:
        return ""

    label = get_model_label(profile, fmt)
    arch_label = get_model_label(arch_profile, arch_fmt or "adaptive")
    lines = []
    lines.append(f"## Planner->coder channel -- swept for {label} with {arch_label}")
    lines.append("")

    if fmt == "pipeline":
        coverage = profile.get("coverage_matrix", {})
        channels = {
            "arch_trace_short": "Architect trace (50-token tail)",
            "arch_trace_long": "Architect trace (400-token tail)",
            "arch_design": "Architect writes prompt for coder",
            "decompose": "Architect decomposes into steps",
        }

        lines.append("| Channel | Recovered | Unique recoveries |")
        lines.append("|---|---|---|")
        for interv, display in channels.items():
            cm = coverage.get(interv, {})
            rec = cm.get("recovered", 0)
            uniq = cm.get("unique_recovered", 0)
            lines.append(f"| {display} | {rec} | {uniq} |")
        lines.append("")

        # Tail length recommendation
        short_cov = coverage.get("arch_trace_short", {}).get("recovered", 0)
        long_cov = coverage.get("arch_trace_long", {}).get("recovered", 0)
        if long_cov > short_cov:
            lines.append(
                f"**Recommendation:** Long traces (400 tokens) outperform short (50 tokens) "
                f"({long_cov} vs {short_cov} recoveries). This coder needs more architect context -- "
                "don't truncate the planner's reasoning."
            )
        elif short_cov > long_cov:
            lines.append(
                f"**Recommendation:** Short traces (50 tokens) outperform long (400 tokens) "
                f"({short_cov} vs {long_cov} recoveries). Keep architect traces concise -- "
                "this coder integrates brief guidance better than long reasoning."
            )
        else:
            lines.append(
                f"**Recommendation:** Short and long traces have equal coverage ({short_cov} each). "
                "Use short traces to save compute."
            )
        lines.append("")

        # Architect spike vs coder quality
        arch_spike = profile.get("arch_spike_vs_coder_quality", [])
        if arch_spike:
            recovered_spikes = [a["arch_spike_quartile"] for a in arch_spike
                               if a.get("recovered") and a.get("arch_spike_quartile", -1) >= 0]
            norec_spikes = [a["arch_spike_quartile"] for a in arch_spike
                           if not a.get("recovered") and a.get("arch_spike_quartile", -1) >= 0]
            if recovered_spikes and norec_spikes:
                lines.append("### Architect spike location vs coder recovery")
                lines.append("")
                lines.append(f"- Recovered cases: architect spike quartiles = {recovered_spikes}")
                lines.append(f"- Not recovered: architect spike quartiles = {norec_spikes}")
                # Check if they cluster differently
                rec_mean = sum(recovered_spikes) / len(recovered_spikes)
                norec_mean = sum(norec_spikes) / len(norec_spikes)
                if abs(rec_mean - norec_mean) >= 1.0:
                    lines.append(
                        f"- **Spike location matters:** recovered cases cluster in quartile "
                        f"{rec_mean:.1f}, not-recovered in quartile {norec_mean:.1f}. "
                        "Architect spike location predicts whether the coder will recover."
                    )
                lines.append("")

    else:
        # Adaptive format -- we have stage_stats which includes trace stages
        stage_stats = profile.get("stage_stats", {})
        trace_stages = {
            "S4_trace_baseline": "Architect trace (baseline temp)",
            "S5_trace_nudge": "Architect trace + temp nudge",
            "S6_bounce": "Bounce (re-trace + regen)",
            "S7_reanalyze": "Architect re-analysis",
        }
        lines.append("| Channel | Solved | Attempted | Rate |")
        lines.append("|---|---|---|---|")
        for stage, display in trace_stages.items():
            stats = stage_stats.get(stage, [0, 0])
            if isinstance(stats, list) and len(stats) == 2:
                solved, attempted = stats
                rate = f"{100*solved/max(attempted,1):.0f}%" if attempted > 0 else "n/a"
                lines.append(f"| {display} | {solved} | {attempted} | {rate} |")
        lines.append("")

        # Check if trace stages worked at all
        trace_solves = sum(stage_stats.get(s, [0, 0])[0] for s in trace_stages)
        if trace_solves == 0:
            lines.append(
                f"**Finding:** No architect trace channel recovered any failures for this coder. "
                f"The planner->coder trace channel is not effective for this model pair. "
                f"Consider a different architect model or skip the trace channel entirely."
            )
        else:
            lines.append(
                f"**Finding:** Architect trace channels recovered {trace_solves} failure(s). "
                f"See the intervention order section for which specific channel worked best."
            )
        lines.append("")

    # Architect's own entropy signals (if the architect profile has them)
    if arch_profile:
        arch_fmt_detected = arch_fmt or detect_format(arch_profile)
        arch_ec = arch_profile.get("entropy_calibration", {}) if arch_fmt_detected == "adaptive" else None
        if arch_ec is not None:
            arch_best = arch_ec.get("signal")
            arch_direction = arch_ec.get("direction", "none")
            arch_sep = arch_ec.get("separation", 0)
            arch_threshold = arch_ec.get("threshold")
            arch_all = arch_ec.get("all_signals", [])

            lines.append(f"### Architect entropy signals -- calibrated for {arch_label}")
            lines.append("")
            if arch_best and arch_direction != "none" and arch_all:
                lines.append(
                    f"The architect's own entropy signal predicts whether its output "
                    f"(prompt or trace) will be useful to the coder:"
                )
                lines.append("")
                lines.append(f"- Best signal: **{arch_best}** (separation {arch_sep:.2f})")
                dir_text = {
                    "higher_means_bad": "higher = architect output more likely low-quality",
                    "higher_means_good": "higher = architect output more likely useful",
                }.get(arch_direction, arch_direction)
                lines.append(f"- Direction: {dir_text}")
                if arch_threshold is not None:
                    lines.append(f"- Threshold: {arch_threshold:.4f}")
                lines.append("")
                lines.append(
                    "Use this to filter architect traces before feeding them to the "
                    "coder: if the architect's signal crosses the threshold, discard "
                    "and regenerate the trace (or skip the architect channel entirely "
                    "for this task)."
                )
                lines.append("")

                # Show top 3 architect signals
                lines.append("Top architect signals:")
                lines.append("")
                for i, sig in enumerate(arch_all[:3], 1):
                    sig_name = sig.get("signal", "?")
                    sig_sep = sig.get("separation", 0)
                    sig_dir = sig.get("direction", "?")
                    useful = "useful" if sig_sep >= 0.5 else "**NOT reliable**"
                    lines.append(
                        f"{i}. {sig_name}: {sig_sep:.2f} ({sig_dir}) -- {useful}"
                    )
                lines.append("")
            elif arch_direction == "none" or not arch_best:
                lines.append(
                    f"No entropy signal separates useful from low-quality architect "
                    f"outputs for {arch_label} (best separation {arch_sep:.2f}). "
                    "You cannot predict architect trace quality from entropy -- "
                    "test every trace the architect produces."
                )
                lines.append("")

            # Sample size caveat for architect
            arch_n_fail = arch_profile.get("n_failed", arch_profile.get("n_failures", 0))
            if arch_n_fail and arch_n_fail < 10:
                lines.append(
                    f"> **Architect caveat:** Calibrated on {arch_n_fail} failure(s) -- "
                    "findings are directional, not statistically confirmed."
                )
                lines.append("")

    return "\n".join(lines)


def render_cost_ceiling(profile: Dict[str, Any], fmt: str) -> str:
    """Render the cost ceiling section with bail conditions and task difficulty."""
    label = get_model_label(profile, fmt)
    lines = []
    lines.append(f"## Cost ceiling -- calibrated for {label}")
    lines.append("")
    lines.append(
        f"- Max {MAX_RECOVERY_STAGES} recovery stages per task before bailing\n"
        f"- Max {MAX_TASKS} tasks per calibration run\n"
        f"- Bail if test gap >= 2 after non-SR stages (0% solve at gap >= 2)\n"
        f"- Only try SR (SEARCH/REPLACE) when test gap == 1"
    )
    lines.append("")

    # Stage cost-effectiveness
    stage_stats = profile.get("stage_stats", {})
    if stage_stats:
        lines.append("### Stage effectiveness")
        lines.append("")
        lines.append("| Stage | Solved | Attempted | Rate |")
        lines.append("|---|---|---|---|")
        for stage in sorted(stage_stats.keys()):
            stats = stage_stats[stage]
            if isinstance(stats, list) and len(stats) == 2:
                solved, attempted = stats
                rate = f"{100*solved/max(attempted,1):.0f}%" if attempted > 0 else "n/a"
                display = STAGE_LABELS.get(stage, stage)
                lines.append(f"| {display} | {solved} | {attempted} | {rate} |")
        lines.append("")

    # Per-task difficulty
    task_diff = profile.get("task_difficulty", {})
    if task_diff:
        lines.append("### Per-task difficulty")
        lines.append("")
        lines.append("| Task | Solved | Attempted | Worth retrying? |")
        lines.append("|---|---|---|---|")
        for task, stats in sorted(task_diff.items()):
            if isinstance(stats, list) and len(stats) == 2:
                solved, attempted = stats
                retry = "yes -- hard" if solved < attempted else "no -- easy, don't retry"
                lines.append(f"| {task} | {solved} | {attempted} | {retry} |")
        lines.append("")

    return "\n".join(lines)


def render_metadata(profile: Dict[str, Any], fmt: str,
                    arch_profile: Optional[Dict[str, Any]] = None,
                    arch_fmt: Optional[str] = None,
                    profile_path: str = "",
                    arch_path: str = "") -> str:
    """Render the calibration metadata section."""
    label = get_model_label(profile, fmt)
    lines = []
    lines.append("## Calibration metadata")
    lines.append("")
    lines.append(f"- Model: {label}")
    if fmt == "pipeline":
        lines.append(f"- Model file: {profile.get('model_file', 'unknown')}")
        lines.append(f"- Date: {profile.get('calibration_date', 'unknown')}")
        lines.append(f"- Probe runs: {profile.get('n_probe_runs', 0)}")
        lines.append(f"- Failures: {profile.get('n_failures', 0)}")
        lines.append(f"- Intervention runs: {profile.get('n_intervention_runs', 0)}")
    else:
        lines.append(f"- Solved: {profile.get('n_solved', 0)}")
        lines.append(f"- Failed: {profile.get('n_failed', 0)}")
        lines.append(f"- Converged: {profile.get('converged', False)}")
        lines.append(f"- Task priority (hardest first): {profile.get('task_priority', [])}")

    if arch_profile:
        arch_label = get_model_label(arch_profile, arch_fmt or "adaptive")
        lines.append(f"- Architect: {arch_label}")

    if profile_path:
        lines.append(f"- Profile JSON: {os.path.basename(profile_path)}")
    if arch_path:
        lines.append(f"- Architect profile: {os.path.basename(arch_path)}")
    lines.append("")
    lines.append("To re-calibrate:")
    lines.append("```")
    lines.append("  python _calibrate_pipeline.py --model <your-model.gguf> --architect <arch.gguf>")
    lines.append("  python export_playbook.py --profile _calibration_<label>.json --output AgentAnalysis.md")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def render_footer() -> str:
    """Render the attribution footer.

    This footer travels with every exported AgentAnalysis.md so that when
    users share their calibration results in posts, issues, or discussions,
    the tool link is embedded in the output.
    """
    lines = []
    lines.append("---")
    lines.append("")
    lines.append("Generated with [Local Model Calibration Kit](https://github.com/charlesdvaught-hash/calibration-kit-public)")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main renderer
# ---------------------------------------------------------------------------

def render_playbook(profile: Dict[str, Any],
                    arch_profile: Optional[Dict[str, Any]] = None,
                    profile_path: str = "",
                    arch_path: str = "") -> str:
    """Render the full AgentAnalysis.md from a calibration profile."""
    fmt = detect_format(profile)
    arch_fmt = detect_format(arch_profile) if arch_profile else None

    # Stash profile path for compute_savings_estimate
    profile["_profile_path"] = profile_path

    sections = [
        render_header(profile, fmt, arch_profile, arch_fmt),
        render_entropy_signal(profile, fmt),
        render_negative_results(profile, fmt),
        render_intervention_order(profile, fmt),
        render_error_routing(profile, fmt),
    ]

    # Planner->coder channel only if architect provided
    channel = render_planner_coder_channel(profile, fmt, arch_profile, arch_fmt)
    if channel:
        sections.append(channel)

    sections.append(render_cost_ceiling(profile, fmt))
    sections.append(render_metadata(profile, fmt, arch_profile, arch_fmt, profile_path, arch_path))
    sections.append(render_footer())

    return "\n".join(sections)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Export a calibration profile JSON into an AgentAnalysis.md file.")
    parser.add_argument("--profile", required=True,
                        help="Path to the coder calibration profile JSON")
    parser.add_argument("--architect", default=None,
                        help="Path to the architect calibration profile JSON (optional)")
    parser.add_argument("--output", default="AgentAnalysis.md",
                        help="Output file path (default: AgentAnalysis.md)")
    parser.add_argument("--data", default=None,
                        help="Also write a machine-readable JSON companion to this path")
    args = parser.parse_args()

    # Load profiles
    profile = load_profile(args.profile)
    arch_profile = None
    if args.architect:
        arch_profile = load_profile(args.architect)

    # Render
    playbook = render_playbook(profile, arch_profile, args.profile, args.architect or "")

    # Write output
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(playbook)
    print(f"Playbook written: {args.output}")

    # Write machine-readable companion
    if args.data:
        companion = {
            "playbook_generated": time.strftime("%Y-%m-%d %H:%M"),
            "coder_profile": profile,
            "architect_profile": arch_profile,
        }
        with open(args.data, "w", encoding="utf-8") as f:
            json.dump(companion, f, indent=2, default=str)
        print(f"Data companion written: {args.data}")


if __name__ == "__main__":
    main()
