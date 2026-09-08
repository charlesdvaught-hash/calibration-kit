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
    # Check whether this profile actually has a surviving entropy signal.
    # The old text hardcoded "no entropy signal has survived significance
    # testing" -- true when every model returned none, but a lie once any
    # model's signal cleared correction. The scope boundary must reflect
    # what THIS profile found, not a stale universal claim.
    hv = profile.get("holdout_validation") or {}
    thv = profile.get("task_holdout_validation") or {}
    cov = profile.get("signal_coverage") or {}
    nt = (cov.get("null_test") or {}) if cov.get("ran") else {}
    has_signal = bool(
        hv.get("selected_signal")
        or thv.get("selected_signal")
        or (cov.get("final_combination") and nt.get("usable"))
    )
    if has_signal:
        signal_clause = (
            "this model's calibration found a signal that separates correct "
            "from incorrect generations -- see the entropy section below for "
            "which signal, its direction, and whether it held up on unseen "
            "tasks"
        )
    else:
        signal_clause = (
            "no entropy signal survived significance testing for this model, "
            "so assume the full sweep unless the entropy section below says "
            "otherwise"
        )
    lines.append(
        "> **Scope boundary.** The pipeline can sweep large candidate spaces "
        "-- it may generate many candidates to find the one that fixes an "
        "obscure Python bug. What calibration changes is *how efficiently* "
        "it searches that space. Where a calibrated signal exists it lets "
        "you order candidates and bail early; " + signal_clause + ". "
        "What calibration reliably buys is the repair order and the "
        "per-error-type routing: which strategy to reach for, and when to "
        "stop. It does not give the model context it doesn't have -- if "
        "the model can't see the bug, no amount of sweeping will produce "
        "the right answer."
    )
    lines.append("")
    return "\n".join(lines)



def _antirecommend(etype, table, ete):
    """Name a strategy that is strong elsewhere and useless here.

    The sharpest thing a per-model calibration can tell you is that the
    strategy you would reach for by default is the wrong one for this
    particular error type. That only shows up by comparing across types, so
    compute it explicitly rather than leaving it for the reader to spot."""
    best_elsewhere = None
    for other, otable in (ete or {}).items():
        if other == etype:
            continue
        for name, v in otable.items():
            r = v.get("rate", 0)
            if r >= 0.6 and (best_elsewhere is None or r > best_elsewhere[2]):
                best_elsewhere = (name, other, r)
    if not best_elsewhere:
        return None
    name, other, r_other = best_elsewhere
    here = table.get(name)
    if not here or here.get("rate", 1) > 0.1:
        return None
    return (name, other, r_other, here.get("recovered", 0),
            here.get("attempted", 0))


def render_the_rule(profile: Dict[str, Any], fmt: str = None) -> str:
    """The implementable rule, first thing in the file.

    An agent reading this as standing instructions should hit the decision
    before it hits the evidence. Everything here is derived from what the run
    measured; nothing is asserted that the run did not test."""
    ed = profile.get("entropy_direction", {}) or {}
    st = profile.get("spike_threshold_calibrated", {}) or {}
    order = profile.get("recommended_intervention_order") or []
    ete = profile.get("error_type_effectiveness") or {}
    total = profile.get("total_failures", profile.get("n_failed", 0)) or 0
    recoverable = profile.get("total_recoverable", 0)

    scope = profile.get("scope_note")
    L = ["## The rule", ""]
    if scope:
        L += [f"> **Scope: {profile.get('model_file', 'this file')}"
              + (f" ({profile.get('quantization')})" if profile.get('quantization') else "")
              + ".** " + scope.split(". ", 1)[-1], ""]
    L += [
         "Apply these directly. Every number comes from this model's own "
         "calibration run; the sections below are the evidence behind them.",
         ""]
    n = 1
    cov = profile.get("signal_coverage") or {}
    combo = cov.get("final_combination") if cov.get("ran") else None
    nt = (cov.get("null_test") or {}) if cov.get("ran") else {}
    if combo and nt.get("usable"):
        conds = " OR ".join(
            "`%s %s %s`" % (c["signal"],
                            ">" if c["flag_when"] == "above" else "<",
                            c["threshold"]) for c in combo)
        L.append(f"{n}. **Discard and regenerate if {conds}.** Catches "
                 f"{cov['cv_recall'] * 100:.0f}% of failing generations, at the "
                 f"cost of flagging {cov['cv_fp_rate'] * 100:.0f}% of correct "
                 f"ones (balanced accuracy {cov['cv_balanced_accuracy']} vs "
                 f"chance 0.50). The combination was rebuilt inside each of "
                 f"{cov['folds']} cross-validation folds and scored on records "
                 f"that fold never saw, then checked against "
                 f"{nt['shuffles']} label-shuffled runs "
                 f"(beats {nt['beats_n_shuffles']}, p={nt['empirical_p']}). "
                 f"No single statistic for this model does as well.")
    elif st.get("usable") and st.get("threshold") is not None:
        sig = st.get("signal", "max_entropy")
        cmp_ = ">" if st.get("direction") == "high=bad" else "<"
        L.append(f"{n}. **Gate generation on `{sig}`.** If "
                 f"`{sig} {cmp_} {st['threshold']:.4f}`, discard and "
                 f"regenerate. Balanced accuracy {st.get('balanced_accuracy')} "
                 f"against a chance of 0.50 (effect size d="
                 f"{st.get('cohens_d', 0):+.2f}, adjusted p="
                 f"{st.get('p_adjusted', 'n/a')}). Note this is **not** "
                 f"max_entropy -- the overall entropy level does not separate "
                 f"this model's correct from incorrect output; the *shape* of "
                 f"the trajectory does.")
    else:
        L.append(f"{n}. **Do not gate generation on entropy.** No entropy "
                 f"statistic separates this model's correct from incorrect "
                 f"output well enough to act on. An entropy gate here spends "
                 f"compute and buys nothing.")
    n += 1

    if profile.get("probe_only"):
        L.append(f"{n}. **No repair guidance in this profile.** It was produced "
                 f"with `--probe-only`, which answers the signal question and "
                 f"skips the repair sweep. Run without that flag to get the "
                 f"repair order and per-error-type routing.")
        L.append("")
        return "\n".join(L)

    if order:
        chain = " -> ".join(o["intervention"] for o in order)
        L.append(f"{n}. **On failure, repair in this order:** `{chain}`. "
                 f"Learned by greedy set cover over what actually recovered "
                 f"failures in this run -- `{order[0]['intervention']}` alone "
                 f"recovered {order[0]['new_coverage']} of {total}.")
        n += 1

    for etype, table in ete.items():
        ranked = sorted(table.items(), key=lambda kv: -kv[1].get("rate", 0))
        if not ranked:
            continue
        best, bv = ranked[0]
        rate = bv.get("rate", 0)
        art = "an" if str(etype)[:1].lower() in "aeiou" else "a"
        if rate <= 0:
            L.append(f"{n}. **On {art} {etype} error, stop.** Nothing recovered "
                     f"it -- all {len(ranked)} strategies scored 0/"
                     f"{bv.get('attempted', 0)}. Escalate or drop the task "
                     f"rather than spending retries.")
        elif rate < 0.25:
            L.append(f"{n}. **On {art} {etype} error, expect little.** The best "
                     f"strategy tested, `{best}`, recovered "
                     f"{bv['recovered']}/{bv['attempted']} ({rate * 100:.0f}%). "
                     f"Try it once, then escalate.")
        else:
            rest = ", ".join(f"`{k}` {v['rate'] * 100:.0f}%"
                             for k, v in ranked[1:3])
            anti = _antirecommend(etype, table, ete)
            warn = ""
            if anti:
                nm, other, r_other, rec_here, att_here = anti
                warn = (f" **Do not reach for `{nm}` here** -- it is the "
                        f"strongest strategy on {other} errors "
                        f"({r_other * 100:.0f}%) and recovered "
                        f"{rec_here}/{att_here} of these.")
            L.append(f"{n}. **On {art} {etype} error, route to `{best}` first** "
                     f"({bv['recovered']}/{bv['attempted']}, "
                     f"{rate * 100:.0f}%)"
                     + (f", ahead of {rest}." if rest else ".")
                     + warn)
        n += 1

    if total:
        L.append(f"{n}. **Stop after the chain.** {recoverable} of {total} "
                 f"failures were recoverable by any strategy tested; the other "
                 f"{total - recoverable} were recovered by none of them. "
                 f"Further retries on those are spend with no evidence behind "
                 f"it.")
    L.append("")
    return "\n".join(L)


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
            "high=bad": "higher = more likely wrong",
            "high=good": "higher = more likely correct",
        }.get(_norm_dir(direction), direction)
        lines.append(f"Direction: {dir_text}")
        if threshold is not None:
            lines.append(f"Threshold: {threshold:.4f}")
        lines.append("")

        # Actionable instruction
        if _flags_high(direction):
            lines.append(
                f"When the model generates code and you have multiple candidates "
                f"to test: test the one with the **highest {best_signal}** first. "
                f"It's most likely wrong -- confirming it early saves compute on "
                f"the remaining candidates."
            )
        elif _norm_dir(direction) == "high=good":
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

        # Compute savings. Uses the pipeline's token economics when present --
        # measured from this run's own generation lengths rather than a
        # hardcoded fraction.
        # Single implementation. The former compute_savings_estimate() compared
        # against a direction spelling the pipeline never emits, so it reported
        # zero for every model, and its model was a hardcoded 0.4 fraction of
        # intervention calls rather than a measurement. Retired.
        savings = render_compute_savings(profile)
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
                f"**Entropy direction: {direction}** (separation {sep:.2f}, "
                f"permutation p={ed.get('permutation_p', 'n/a')}). Entropy is "
                "not a usable wrongness predictor for this model, so this "
                "playbook does not gate generation on it."
            )
            if ed.get("power_note"):
                lines.append("")
                lines.append(f"> {ed['power_note']}")
            if ed.get("raw_direction_before_gating") not in (None, "none", "unknown"):
                lines.append("")
                lines.append(
                    f"> Before significance testing the difference pointed "
                    f"`{ed['raw_direction_before_gating']}`. It did not survive "
                    f"a permutation test and is recorded for transparency only "
                    f"-- do not act on it."
                )
        else:
            sig = st.get("signal") or "max_entropy"
            sig_dir = st.get("direction") or direction
            lines.append(f"Signal: {sig} (separation {sep:.2f})")
            lines.append(f"Direction: {sig_dir}")
            lines.append(f"Threshold: {thresh:.4f} "
                         f"(balanced accuracy {accuracy:.2f}, chance 0.50)")
            lines.append(f"Permutation p: {ed.get('permutation_p', 'n/a')}, "
                         f"effect size d={ed.get('observed_effect_cohens_d', 0):+.2f}")
            lines.append(f"OK mean: {ok_mean:.4f}, Fail mean: {fail_mean:.4f}")
            lines.append(f"Samples: {n_ok} correct, {n_fail} incorrect")
        lines.append("")

        # Multi-signal scan, corrected for how many were tested.
        scan = profile.get("signal_scan") or {}
        if scan.get("n_signals_tested"):
            lines.append(f"### Candidate signals tested ({scan['n_signals_tested']}, "
                         f"{scan.get('correction', 'corrected')})")
            lines.append("")
            lines.append("| signal | direction | d | p | p adjusted | usable |")
            lines.append("|---|---|---|---|---|---|")
            for r in scan.get("signals", []):
                lines.append(
                    f"| `{r['signal']}` | {r['direction']} | {r['cohens_d']:+.3f} | "
                    f"{r['p_raw']:.4f} | {r['p_adjusted']:.4f} | "
                    f"{'**yes**' if r['survives_correction'] else 'no'} |")
            lines.append("")
            best = scan.get("best_surviving_signal")
            if best:
                lines.append(
                    f"Usable signal for this model: `{best['signal']}` "
                    f"({best['direction']}, d={best['cohens_d']:+.3f}, "
                    f"adjusted p={best['p_adjusted']}).")
            else:
                lines.append(
                    "No candidate survives correction for the number of "
                    "signals tested. Testing many signals and keeping "
                    "whichever clears p<0.05 finds a 'signal' in pure noise "
                    "roughly as often as signals tested x 5%, which is why "
                    "the correction is applied and why the honest answer here "
                    "is none.")
                nominal = scan.get("nominally_significant_but_not_surviving") or []
                if nominal:
                    lines.append("")
                    lines.append(
                        "Cleared p<0.05 alone but not after correction: "
                        + ", ".join(f"`{x}`" for x in nominal)
                        + ". These are candidates for a pre-registered test on "
                          "a fresh run -- not findings, and not something to "
                          "act on.")
            structural = scan.get("structural_best")
            if structural:
                lines.append("")
                lines.append(
                    f"Structural signal (reported, not a gate): "
                    f"`{structural['signal']}` ({structural['direction']}, "
                    f"d={structural['cohens_d']:+.3f}, "
                    f"adjusted p={structural['p_adjusted']:.4f}). "
                    "Length/thinking-budget statistics can reflect task shape "
                    "or pipeline artifacts rather than wrongness, so they are "
                    "never used as the sole gating signal — though they may "
                    "appear inside product/ratio composites with entropy "
                    "features, and they remain available for failure-type "
                    "routing below.")
            lines.append("")

    # Sample size caveat
    n_fail = profile.get("n_failed", profile.get("n_failures", 0))
    ed_block = profile.get("entropy_direction", {}) or {}
    needed = ed_block.get("repeats_for_80pct_power")
    used = ed_block.get("repeats_used")
    if n_fail and n_fail < 30:
        msg = (f"> **Sample size caveat:** this playbook rests on {n_fail} "
               f"failure(s). Recovery rates below are direct measurements and "
               f"stand on their own, but with this few failures they carry "
               f"wide error bars -- treat the ordering as provisional.")
        if needed and used and needed > used and needed <= 40:
            msg += (f" For the entropy question specifically, `--repeats "
                    f"{needed}` (this run used {used}) would give ~80% power.")
        lines.append(msg)
        lines.append("")

    return "\n".join(lines)


try:
    from _calibrate_pipeline import (normalize_direction as _norm_dir,
                                     flags_high as _flags_high)
except Exception:                                   # pragma: no cover
    def _norm_dir(d):
        d = (d or "").replace("higher_means_", "high=")
        return d if d in ("high=bad", "high=good") else "unknown"

    def _flags_high(d):
        return _norm_dir(d) == "high=bad"


def render_compute_savings(profile: Dict[str, Any]) -> str:
    """Savings in tokens, from the run's own measurements.

    The number that matters is not how accurate the signal is but how much
    compute acting on it saves. That depends on WHEN the signal is readable: a
    rule on a first-ten-token statistic aborts a doomed generation before most
    of its tokens are spent, while a rule on a whole-trajectory statistic can
    only tell you not to bother testing something already generated in full."""
    rr = profile.get("rule_recommendation") or {}
    if not rr.get("ran"):
        return ""
    blocks = []
    for kind, title in (("two_sided", "two-sided rule"), ("bail", "bail rule")):
        blk = rr.get(kind) or {}
        econ = (blk.get("economics") or {}) if blk.get("available") else {}
        b = econ.get("bail")
        if not b:
            continue
        avail = econ.get("signal_available")
        sig = blk["rule"]["signal"]
        L = ["### Compute savings — %s (`%s`)" % (title, sig), ""]
        L.append(f"Measured on this run: average generation "
                 f"{econ['avg_generation_tokens']:.0f} tokens, failure rate "
                 f"{econ['failure_rate'] * 100:.0f}%.")
        L.append("")
        if avail == "early":
            L.append(f"`{sig}` is readable after {EARLY_WINDOW_DOC} tokens, so a "
                     f"flagged generation is aborted having spent "
                     f"{econ['tokens_if_aborted']} tokens instead of "
                     f"{econ['avg_generation_tokens']:.0f}.")
        else:
            L.append(f"`{sig}` needs the finished trajectory, so a flagged "
                     f"generation has already been paid for in full. This rule "
                     f"saves test execution, not generation tokens. A rule on "
                     f"an early-window statistic would save far more, even at "
                     f"a weaker effect size.")
        L.append("")
        L.append("| per 1000 generations | |")
        L.append("|---|---|")
        L.append(f"| failures aborted | {b['failures_aborted_per_1000']:.0f} |")
        L.append(f"| correct work wrongly aborted | "
                 f"{b['correct_wrongly_aborted_per_1000']:.0f} |")
        L.append(f"| tokens saved | {b['tokens_saved']:,} |")
        L.append(f"| tokens wasted on false flags | {b['tokens_wasted']:,} |")
        L.append(f"| **net** | **{b['net_tokens_per_1000']:,} "
                 f"({b['net_pct_of_baseline']:+.1f}% of baseline)** |")
        L.append("")
        t = econ.get("trust")
        if t:
            L.append(f"Trust side: {t['shipped_untested_per_1000']:.0f} of every "
                     f"1000 generations ship without running tests, carrying "
                     f"{t['defects_shipped_per_1000']:.1f} defects. {t['note']}")
            L.append("")
        blocks.append("\n".join(L))
    return "\n".join(blocks)


EARLY_WINDOW_DOC = 10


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

        if _flags_high(direction):
            flagged = sig_val > threshold
        elif _norm_dir(direction) == "high=good":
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


def _flag_recovery_outliers(rates: Dict[str, float], min_gap: float = 0.25) -> set:
    """Flag interventions whose recovery rate stands out sharply above the
    rest -- a signal to hand-inspect recovered samples rather than trust the
    number outright.

    An unusually high recovery rate is not automatically "this intervention
    works great" -- it can also mean the intervention is leaking the shape of
    the answer (e.g. skeleton_fill revealing code structure) rather than
    genuinely repairing the model's reasoning. See CHANGELOG 2026.09.03 for
    the case that motivated this: don't flatly trust or distrust an outlier,
    inspect it.
    """
    if len(rates) < 2:
        return set()
    flagged = set()
    for name, rate in rates.items():
        rest = [v for n, v in rates.items() if n != name]
        if not rest:
            continue
        if rate - max(rest) >= min_gap and rate >= 0.5:
            flagged.add(name)
    return flagged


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

        # Aggregate attempted counts per intervention from the per-error-type
        # table so we can compute an overall recovery rate for outlier
        # detection (coverage_matrix itself has no "attempted" field).
        error_eff = profile.get("error_type_effectiveness", {})
        attempted_by_interv: Dict[str, int] = {}
        for etype_stats in error_eff.values():
            for interv, stats in etype_stats.items():
                attempted_by_interv[interv] = attempted_by_interv.get(interv, 0) + stats.get("attempted", 0)

        rates = {}
        for interv in coverage:
            attempted = attempted_by_interv.get(interv, 0)
            if attempted > 0:
                rates[interv] = coverage.get(interv, {}).get("recovered", 0) / attempted
        outliers = _flag_recovery_outliers(rates)

        lines.append("| # | Intervention | New recoveries | Total recovered |")
        lines.append("|---|---|---|---|")
        for i, rec in enumerate(order, 1):
            interv = rec.get("intervention", "?")
            new_cov = rec.get("new_coverage", 0)
            total_cov = coverage.get(interv, {}).get("recovered", 0)
            flag = " ⚠️ outlier" if interv in outliers else ""
            lines.append(f"| {i} | {interv} | +{new_cov} | {total_cov}{flag} |")
        lines.append("")
        if outliers:
            lines.append(
                f"> ⚠️ **{', '.join(sorted(outliers))}** recovers far more than the "
                "other interventions. A high recovery rate can mean genuine repair, "
                "or it can mean the intervention leaks the shape of the answer "
                "(e.g. skeleton fill revealing code structure) rather than fixing "
                "the model's reasoning. Inspect a few recovered samples by hand "
                "before trusting this number -- don't flatly trust or distrust it."
            )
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
        any_outlier = False
        for etype, interventions in sorted(error_eff.items()):
            rates = {}
            best = None
            best_rate = 0
            for interv, stats in interventions.items():
                if stats.get("attempted", 0) > 0:
                    rate = stats["recovered"] / stats["attempted"]
                    rates[interv] = rate
                    if rate > best_rate:
                        best_rate = rate
                        best = interv
            if best:
                outliers = _flag_recovery_outliers(rates)
                flag = " ⚠️" if best in outliers else ""
                if flag:
                    any_outlier = True
                lines.append(f"| {etype} | {best} | {best_rate:.0%}{flag} |")
            else:
                lines.append(f"| {etype} | (no recovery in calibration) | 0% |")
        lines.append("")
        if any_outlier:
            lines.append(
                "> ⚠️ marks a recovery rate that far outpaces the other "
                "interventions tested for that error type. Inspect a few "
                "recovered samples by hand before trusting it -- it may be "
                "genuine repair, or the intervention may just be leaking the "
                "answer's shape."
            )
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


def render_signal_routing(profile: Dict[str, Any], fmt: str) -> str:
    """Render signal-based pre-test failure routing.

    This is the 'if it fails, try X first' layer. Unlike error-type routing
    (which requires running tests), this uses the generation signal to predict
    the failure mode and recommend an intervention before testing.
    """
    lines = []
    lines.append("## Signal-based failure routing (pre-test)")
    lines.append("")
    lines.append(
        "Which repair to try first, predicted from the generation signal "
        "**before** you run tests. The signal tells you what kind of failure "
        "to expect, which tells you which intervention to reach for."
    )
    lines.append("")

    sfr = profile.get("signal_failure_routing") if fmt == "pipeline" else None

    if not sfr or not sfr.get("ran"):
        reason = sfr.get("reason", "not available") if sfr else "not in profile"
        lines.append(f"> Not available: {reason}.")
        lines.append("")
        lines.append(
            "> To get pre-test routing, run the full pipeline calibrator "
            "(`_calibrate_pipeline.py`) with enough failures for pattern analysis."
        )
        lines.append("")
        return "\n".join(lines)

    split_sig = sfr.get("split_signal", "?")
    threshold = sfr.get("split_threshold", 0)
    sep = sfr.get("separation_score", 0)

    lines.append(
        f"Failures split on **{split_sig}** at {threshold} "
        f"(separation score {sep:.2f}, "
        f"{'stable' if sfr.get('stable') else 'provisional'})."
    )
    lines.append("")

    # Routing rules table
    rules = sfr.get("routing_rules", [])
    if rules:
        lines.append("| Signal condition | Predicted failures | Try first | Recovery |")
        lines.append("|---|---|---|---|")
        for rule in rules:
            types = ", ".join(rule["predicted_error_types"]) if rule["predicted_error_types"] else "various"
            lines.append(
                f"| {rule['when']} | {types} | "
                f"{rule['recommended_first']} | "
                f"{rule['recovery_rate']:.0%} ({rule['recovered']}/{rule['attempted']}) |"
            )
        lines.append("")

    # Cluster details
    for cluster in sfr.get("clusters", []):
        label = cluster["label"]
        count = cluster["count"]
        sig_range = cluster.get("signal_range", [0, 0])
        sig_mean = cluster.get("signal_mean", 0)
        dom = ", ".join(f"{t['type']}({t['count']})" for t in cluster.get("dominant_error_types", []))
        rec_rate = cluster.get("recovery_rate", 0)

        lines.append(f"### Cluster: {label} ({count} failures)")
        lines.append("")
        lines.append(f"- **Signal range:** {sig_range[0]}–{sig_range[1]} (mean {sig_mean})")
        lines.append(f"- **Dominant errors:** {dom}")
        lines.append(f"- **Overall recovery rate:** {rec_rate:.0%}")
        lines.append(f"- **Intervention ranking:**")
        for ir in cluster.get("intervention_ranking", []):
            lines.append(f"  - {ir['intervention']}: {ir['recovered']}/{ir['attempted']} "
                        f"({ir['rate']:.0%})")
        lines.append("")

    note = sfr.get("note", "")
    if note:
        lines.append(f"> {note}")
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
                    "high=bad": "higher = architect output more likely low-quality",
                    "high=good": "higher = architect output more likely useful",
                }.get(_norm_dir(arch_direction), arch_direction)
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
        render_the_rule(profile, fmt),
        render_entropy_signal(profile, fmt),
        render_negative_results(profile, fmt),
        render_intervention_order(profile, fmt),
        render_error_routing(profile, fmt),
        render_signal_routing(profile, fmt),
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
    parser.add_argument("--companion", "--data", dest="data", default=None,
                        help="ALSO WRITE a machine-readable JSON companion to this "
                             "path. This is an OUTPUT, not an input -- do not point "
                             "it at a run's _raw.jsonl. (--data is the old name and "
                             "still works.)")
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
        # --data is an OUTPUT path. Pointed at a run's raw records by mistake it
        # would destroy them, and the raw records are the one artifact a run
        # cannot be recovered from. Refuse rather than overwrite.
        _target = args.data
        if os.path.exists(_target):
            _looks_raw = _target.endswith(".jsonl")
            if not _looks_raw:
                try:
                    with open(_target, encoding="utf-8") as _f:
                        _first = _f.readline().strip()
                    _looks_raw = _first.startswith('{"phase"')
                except OSError:
                    _looks_raw = False
            if _looks_raw:
                print(f"REFUSING to write the companion to {_target}: that path "
                      f"holds a run's raw records, and --companion/--data is an "
                      f"OUTPUT path. Nothing was overwritten. Choose a different "
                      f"path, or omit the flag.")
                return 1
        with open(_target, "w", encoding="utf-8") as f:
            json.dump(companion, f, indent=2, default=str)
        print(f"Data companion written: {_target}")


if __name__ == "__main__":
    main()
