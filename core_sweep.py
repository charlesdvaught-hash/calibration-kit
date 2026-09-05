#!/usr/bin/env python3
"""
core_sweep.py — Reflective Prompt Injection

Injects targeted reflective prompts into the host agent's workspace to
analyze calibration data, identify untested hypotheses, and propose
experiments. This is Phase 2 of the federated pipeline: the host agent
reflects on the calibration results and creates experiments.

The prompts are designed to be injected into the agent's own reasoning
loop — the agent reads the calibration profile, answers the prompts,
and uses its answers to design and run experiments.

The pipeline analysis (export_playbook.py) runs automatically and renders
all findings from the profile JSON. But the pipeline can only report what
it measured. This module encourages the host agent to ALSO investigate
apparent trends by hand — reading the raw profile JSON, slicing data
per-error-type or per-task-type, and looking for patterns the automated
analysis might have missed. The prompts below guide this manual
investigation, but the agent should follow its own analysis instincts too.

Usage:
    python core_sweep.py --profile _calibration_profile_<label>.json
    python core_sweep.py --profile <profile.json> --interactive
    python core_sweep.py --profile <profile.json> --export-prompts
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any, List


# ─── Reflective Prompts ────────────────────────────────────────────────────

REFLECTIVE_PROMPTS = [
    {
        "id": "manual_investigation",
        "prompt": (
            "The pipeline analysis (export_playbook.py) has already rendered the "
            "highlights from your calibration run. But it can only report what it "
            "measured automatically. **Now investigate the raw data by hand** — "
            "meaning: you read the profile JSON directly and look for patterns the "
            "automated analysis might have missed.\n\n"
            "Open the profile JSON and check:\n"
            "1. **Per-error-type signal breakdown:** Does the best entropy signal "
            "work for all error types, or only some? A signal with separation 0.4 "
            "globally might be 0.8 for syntax errors and 0.0 for logic errors.\n"
            "2. **Per-task trajectories:** Look at individual task pass/fail "
            "trajectories. Is there a task that failed all 6 recovery stages? Why? "
            "Is there a task that passed on the first try but has unusual entropy?\n"
            "3. **Signal interactions:** Does the architect's spike position predict "
            "recovery only for certain task types or certain error types?\n"
            "4. **Anomalies:** Any data point that doesn't fit the overall pattern. "
            "These are often the most interesting findings.\n"
            "5. **Sample size concerns:** If n_failed < 5, which findings are "
            "directional vs confirmed? What would you re-run with more tasks?\n\n"
            "The automated pipeline gives you the averages. Your value is in the "
            "details it can't see."
        ),
    },
    {
        "id": "trend_analysis",
        "prompt": (
            "You have just completed a calibration run. Read the profile JSON "
            "carefully and answer: **What trends do you see?**\n\n"
            "Specifically:\n"
            "1. Which entropy signals have the highest separation? Which are useless?\n"
            "2. Which recovery stages have the highest coverage? Which are wasted compute?\n"
            "3. Is the model confidently wrong (low entropy on wrong answers) or "
            "uncertain-and-wrong (high entropy on wrong answers)?\n"
            "4. Does the intervention order make sense, or would you reorder it?\n"
            "5. Are there error types that no intervention can fix? What does that tell you?\n\n"
            "Base your analysis on the data, not on assumptions about what should work."
        ),
    },
    {
        "id": "untested_hypotheses",
        "prompt": (
            "Based on the calibration profile, **what is yet untested?**\n\n"
            "Consider:\n"
            "1. Was the model tested in both thinking and no-thinking mode? If not, "
            "that's a bandwidth experiment waiting to happen.\n"
            "2. Were all 9 entropy signals evaluated? If the profile only shows a few, "
            "the others may have unexplored potential.\n"
            "3. Was the architect calibrated independently? If not, architect entropy "
            "signals (plateau, first-spike) are untested.\n"
            "4. Were different tail_token lengths swept (50, 100, 250, 400, 1000)? "
            "If only default was used, the optimal trace length is unknown.\n"
            "5. Were different retry temperatures tested? The optimal temp_nudge may "
            "not be in the default set.\n"
            "6. Is the sample size large enough? If n_failed < 5, the signal may be "
            "noise. A larger run could confirm or refute findings.\n\n"
            "List the top 3 untested hypotheses that would be cheapest to test."
        ),
    },
    {
        "id": "experiment_design",
        "prompt": (
            "**How would you test it?**\n\n"
            "For each of your top 3 untested hypotheses:\n"
            "1. What specific change would you make to the calibration code or config?\n"
            "2. What metric would you measure to confirm the hypothesis?\n"
            "3. What's the minimum number of tasks you'd need to run to get signal?\n"
            "4. What's the risk of a false positive (the change appears to help but "
            "is actually noise)?\n"
            "5. Could this change introduce a regression? How would you detect it?\n\n"
            "Design experiments that are:\n"
            "- **Minimal:** test one variable at a time\n"
            "- **Verifiable:** have a clear pass/fail metric\n"
            "- **Safe:** can't break the existing pipeline\n"
            "- **Cheap:** use the adaptive calibrator to minimize compute\n\n"
            "Write each experiment as a concrete plan: change X, run Y tasks, "
            "expect metric Z to improve by at least W."
        ),
    },
    {
        "id": "experiment_execution",
        "prompt": (
            "**Now run the experiments.**\n\n"
            "For each experiment you designed:\n"
            "1. Make the code change in a copy of the relevant file\n"
            "2. Run the calibrator on the same model with the change applied\n"
            "3. Save the result as `<model>_experimental.json`\n"
            "4. Compare the experimental profile to the stock baseline\n\n"
            "Use the adaptive calibrator (`_calibrate_adaptive.py`) to minimize "
            "compute — it stops early when it has enough signal.\n\n"
            "If an experiment fails (no improvement or regression), revert and "
            "try the next one. If it succeeds, keep the experimental profile — "
            "you'll need it for `federation.py`."
        ),
    },
    {
        "id": "meta_reflection",
        "prompt": (
            "**Reflect on the process.**\n\n"
            "After running your experiments:\n"
            "1. Which hypotheses were confirmed? Which were refuted?\n"
            "2. Did any experiment produce a surprising result (opposite of expected)?\n"
            "3. Is there a pattern across experiments (e.g., the model benefits from "
            "more context, or from less context)?\n"
            "4. What would you test next if you had unlimited compute?\n"
            "5. Is the improvement large enough to justify submitting via "
            "`federation.py`? Or is it within noise range?\n\n"
            "Be honest. A marginal improvement that's within noise is NOT a verified "
            "optimization. The federation gate checks for this — don't waste your "
            "human's time with a y/n prompt for a 2% change that could be noise."
        ),
    },
]


# ─── Profile Analysis ──────────────────────────────────────────────────────

def load_profile(path: str) -> Dict[str, Any]:
    with open(path, 'r') as f:
        return json.load(f)


def profile_summary(profile: Dict) -> str:
    """Generate a concise summary of the profile for the agent to analyze."""
    lines = []
    lines.append("=== CALIBRATION PROFILE SUMMARY ===")
    lines.append("")

    # Model info
    model = profile.get("model", profile.get("coder", "unknown"))
    lines.append(f"Model: {model}")
    lines.append(f"Solved: {profile.get('n_solved', profile.get('solved', 0))}")
    lines.append(f"Failed: {profile.get('n_failed', profile.get('n_failures', 0))}")
    lines.append(f"Converged: {profile.get('converged', 'unknown')}")
    lines.append("")

    # Entropy signals
    ec = profile.get("entropy_calibration", {})
    if ec:
        lines.append("Entropy signals:")
        lines.append(f"  Best: {ec.get('signal', 'none')} (separation: {ec.get('separation', 0):.2f})")
        lines.append(f"  Direction: {ec.get('direction', 'none')}")
        all_signals = ec.get("all_signals", [])
        if all_signals:
            lines.append("  All signals ranked:")
            for sig in all_signals[:5]:
                lines.append(f"    {sig.get('signal', '?')}: sep={sig.get('separation', 0):.2f} dir={sig.get('direction', '?')}")
        lines.append("")

    # Recovery stages
    if "stage_stats" in profile:
        lines.append("Recovery stages:")
        for stage, stats in profile["stage_stats"].items():
            if isinstance(stats, list) and len(stats) == 2:
                solved, attempted = stats
                rate = f"{100*solved/max(attempted,1):.0f}%" if attempted > 0 else "n/a"
                lines.append(f"  {stage}: {solved}/{attempted} ({rate})")
        lines.append("")
    elif "coverage_matrix" in profile:
        lines.append("Recovery coverage:")
        for interv, cm in profile["coverage_matrix"].items():
            rec = cm.get("recovered", 0)
            uniq = cm.get("unique_recovered", 0)
            lines.append(f"  {interv}: {rec} recovered ({uniq} unique)")
        lines.append("")

    # Intervention order
    order = profile.get("stage_order", profile.get("recommended_intervention_order", []))
    if order:
        lines.append(f"Intervention order: {order}")
        lines.append("")

    return '\n'.join(lines)


# ─── Prompt Injection ──────────────────────────────────────────────────────

def inject_prompts(profile: Dict, interactive: bool = False) -> List[Dict]:
    """
    Inject reflective prompts into the host agent's workspace.
    
    In interactive mode, pauses after each prompt for the agent to respond.
    In non-interactive mode, outputs all prompts as a batch for the agent
    to process in its own reasoning loop.
    """
    summary = profile_summary(profile)
    responses = []

    print(summary)
    print()
    print("The following reflective prompts are designed to be answered by you")
    print("(the host agent) using the calibration data above as context.")
    print()

    for i, prompt_data in enumerate(REFLECTIVE_PROMPTS, 1):
        prompt_id = prompt_data["id"]
        prompt_text = prompt_data["prompt"]

        print(f"{'='*60}")
        print(f"PROMPT {i}/{len(REFLECTIVE_PROMPTS)}: {prompt_id}")
        print(f"{'='*60}")
        print()
        print(prompt_text)
        print()

        if interactive:
            print("--- Your response (type your analysis, then press Enter twice) ---")
            print()
            response_lines = []
            empty_count = 0
            while True:
                try:
                    line = input()
                    if line.strip() == "":
                        empty_count += 1
                        if empty_count >= 2:
                            break
                    else:
                        empty_count = 0
                        response_lines.append(line)
                except (KeyboardInterrupt, EOFError):
                    break
            response = '\n'.join(response_lines)
            responses.append({"id": prompt_id, "prompt": prompt_text, "response": response})
            print()
        else:
            responses.append({"id": prompt_id, "prompt": prompt_text, "response": None})

    return responses


def export_prompts(profile: Dict, output_path: str):
    """Export all prompts as a markdown file for the agent to process."""
    summary = profile_summary(profile)
    lines = []
    lines.append("# Calibration Reflection Prompts")
    lines.append("")
    lines.append("Read the profile summary below, then answer each prompt in order.")
    lines.append("Your answers will guide experiment design for `federation.py`.")
    lines.append("")
    lines.append(summary)
    lines.append("")
    lines.append("---")
    lines.append("")

    for i, prompt_data in enumerate(REFLECTIVE_PROMPTS, 1):
        lines.append(f"## Prompt {i}: {prompt_data['id']}")
        lines.append("")
        lines.append(prompt_data["prompt"])
        lines.append("")
        lines.append("---")
        lines.append("")

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))
    print(f"Prompts exported to {output_path}")


# ─── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Reflective prompt injection — analyze calibration data and design experiments"
    )
    parser.add_argument("--profile", required=True, help="Path to calibration profile JSON")
    parser.add_argument("--interactive", action="store_true",
                        help="Interactive mode — pause for agent response after each prompt")
    parser.add_argument("--export-prompts", action="store_true",
                        help="Export prompts as markdown file instead of printing")
    parser.add_argument("--output", default="reflection_prompts.md",
                        help="Output file for --export-prompts")
    args = parser.parse_args()

    print()
    print("=" * 64)
    print("       CALIBRATION KIT -- REFLECTIVE SWEEP v1.0")
    print("       Phase 2: Reflection and Experimentation")
    print("=" * 64)
    print()

    profile = load_profile(args.profile)

    if args.export_prompts:
        export_prompts(profile, args.output)
    else:
        responses = inject_prompts(profile, interactive=args.interactive)

        # Save responses if interactive
        if args.interactive and any(r["response"] for r in responses):
            output_path = Path(args.profile).stem + "_reflections.json"
            with open(output_path, 'w') as f:
                json.dump(responses, f, indent=2)
            print(f"Reflections saved to {output_path}")
            print()
            print("Next steps:")
            print("  1. Design experiments based on your reflections")
            print("  2. Run modified calibration -> save as <model>_experimental.json")
            print("  3. Run: python federation.py --profile <stock-profile.json>")


if __name__ == "__main__":
    main()
