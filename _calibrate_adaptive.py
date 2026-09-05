# -*- coding: utf-8 -*-
"""Adaptive calibration pipeline.

Goal: calibrate a coder+architect pair in minimum compute, generalizing
to any small model (not hardcoded to Granite/Qwen).

Principles:
1. Run each task ONCE. No repeats of winners.
2. Stop when we have enough failures (not enough records).
3. For failures, try to recover using learned stage ordering.
4. Bump hard tasks up in the plan (tasks that needed recovery get priority).
5. Once we have wins + losses, use entropy signals to order candidates
   (test-first), not to exclude.
6. The only structural assumptions (model-agnostic):
   - S0 first (always cheapest, highest yield)
   - SR only when gap == 1 (0% solve at gap >= 2 across both test models)
   - Bail if gap >= 2 after non-SR stages
7. Everything else (trace vs error ordering, nudge temp, SR preset) is
   LEARNED from the calibration data, not assumed.

Output: _adaptive_calibration_results.jsonl
"""
import sys, os, json, time, gc, re, tempfile, itertools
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
sys.path.insert(0, BENCH_DIR)

import _multifile_assembly as m
import _solve_pipeline as sp
from _final_combined_test_v2 import (
    DynamicCalibrator, coder_prompt_initial, coder_prompt_errors,
    coder_prompt_trace, coder_prompt_bounce, coder_prompt_sr,
    arch_prompt_trace, arch_prompt_reanalyze, arch_prompt_bug, arch_prompt_sr,
    parse_sr, apply_sr, compute_tail_length,
)

OUT = os.path.join(BENCH_DIR, "_adaptive_calibration_results.jsonl")
DOWNLOADS = os.environ.get("CALIBRATION_KIT_MODEL_DIR", os.getcwd())

CODER_SYS = ("You are a Python Coder. Output ONLY the Python code in a ```python block. "
             "No prose. The code must be complete and runnable. Include the exact function/class names specified.")

# ─── Model configs (loaded from CORE_MODEL_CONFIGS or verified separately) ────
# These are the models to calibrate. For the confirmation phase, different
# models will be used. The pipeline must work with whatever is provided.

MODELS_TO_CALIBRATE = [
    {
        "label": "granite",
        "file": "granite-4.1-3b-Q5_K_M.gguf",
        "fmt": "chatml",
        "preset": {"temp": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
                   "repeat_penalty": 1.0, "presence_penalty": 0.0},
        "nudge_temp": 0.1,
        "spike_threshold": 1.25,
        "spike_signal": "max_entropy",
    },
    {
        "label": "qwen3-4b-instruct",
        "file": "Qwen_Qwen3-4B-Instruct-2507-Q5_K_L.gguf",
        "fmt": "chatml",
        "preset": {"temp": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                   "repeat_penalty": 1.0, "presence_penalty": 0.0},
        "nudge_temp": 0.5,
        "spike_threshold": 1.5,
        "spike_signal": "max_entropy",
    },
]

ARCHITECT_CONFIG = {
    "file": "Qwen3.5-text-4B-Q5_K_M.gguf",
    "fmt": "chatml",
    "preset": {"temp": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
               "repeat_penalty": 1.0, "presence_penalty": 0.0},
}

# Architect presets for SR loop (tried in order — calibrator learns which works)
ARCH_PRESETS = {
    "thinking": {"temp": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                 "repeat_penalty": 1.0, "presence_penalty": 1.5},
    "halfway": {"temp": 0.8, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                "repeat_penalty": 1.0, "presence_penalty": 0.75},
    "coding": {"temp": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
               "repeat_penalty": 1.0, "presence_penalty": 0.0},
    "instruct": {"temp": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                 "repeat_penalty": 1.0, "presence_penalty": 1.5},
}
ARCH_TRACE_PRESET = ARCH_PRESETS["thinking"]  # higher temp = better traces (studies confirmed)

# ─── Calibration parameters ───────────────────────────────────────────────────
MIN_FAILURES = 2          # Stop when we have this many failures (enough for signal)
MIN_SOLVES = 2            # Need at least this many solves too
MAX_TASKS = 15            # Hard cap on total tasks to try
MAX_RECOVERY_STAGES = 6   # Max recovery stages per failed task (before bailing)

# Recovery stage definitions (order is LEARNED, not fixed)
# These are the available interventions. The calibrator reorders them
# based on observed effectiveness for THIS model.
RECOVERY_STAGES = {
    "trace":       {"type": "regen",  "needs_arch": True,  "arch_fn": "trace"},
    "reanalyze":   {"type": "regen",  "needs_arch": True,  "arch_fn": "reanalyze"},
    "errors":      {"type": "regen",  "needs_arch": False, "arch_fn": None},
    "trace_nudge": {"type": "regen",  "needs_arch": True,  "arch_fn": "trace", "nudge": True},
    "bounce":      {"type": "regen",  "needs_arch": True,  "arch_fn": "trace"},
    "errors_nudge":{"type": "regen",  "needs_arch": False, "arch_fn": None, "nudge": True},
    "sr_thinking": {"type": "sr",     "needs_arch": True,  "arch_preset": "thinking"},
    "sr_halfway":  {"type": "sr",     "needs_arch": True,  "arch_preset": "halfway"},
    "sr_coding":   {"type": "sr",     "needs_arch": True,  "arch_preset": "coding"},
    "sr_instruct": {"type": "sr",     "needs_arch": True,  "arch_preset": "instruct"},
}

# Default ordering (before calibration data exists)
# Based on structural analysis: trace and reanalyze are highest yield,
# error feedback is cheap, SR is last-resort.
# The calibrator will reorder these once it has data.
DEFAULT_ORDER = ["trace", "reanalyze", "errors", "trace_nudge", "bounce",
                 "errors_nudge", "sr_thinking", "sr_halfway", "sr_coding", "sr_instruct"]


class AdaptiveCalibrator:
    """Learns from calibration tasks and adapts the recovery strategy.

    Tracks:
    1. Per-stage marginal solve rate (which interventions work for this model)
    2. Entropy signals (for test-first ordering of candidates)
    3. Per-task difficulty (which tasks are worth attempting)
    4. Stage ordering (learned, not assumed)

    The calibrator does NOT assume:
    - Trace is better than error (model-dependent)
    - Nudge temp helps (model-dependent)
    - Any specific entropy signal (model-dependent)

    The calibrator DOES assume (structural, model-agnostic):
    - S0 first
    - SR only when gap == 1
    - Bail if gap >= 2 after non-SR stages
    """

    def __init__(self):
        self.samples = []  # (entropy_stats, solved_bool, task_id, stage_that_solved)
        self.stage_stats = {}  # stage_name -> [solved, attempted]
        self.dyn_cal = DynamicCalibrator()
        self.stage_order = list(DEFAULT_ORDER)
        self.tasks_attempted = []
        self.tasks_solved = []
        self.tasks_failed = []
        self.task_difficulty = {}  # task_id -> [solved, attempted]
        self.converged = False
        self.n_solved = 0
        self.n_failed = 0

    def record_task(self, task_id, solved, entropy_stats, stages_run, final_stage):
        """Record a completed task and update all tracking."""
        self.samples.append((entropy_stats, solved, task_id, final_stage))
        self.dyn_cal.add_sample(entropy_stats, solved)

        if task_id not in self.task_difficulty:
            self.task_difficulty[task_id] = [0, 0]
        self.task_difficulty[task_id][1] += 1
        if solved:
            self.task_difficulty[task_id][0] += 1
            self.n_solved += 1
            if task_id not in self.tasks_solved:
                self.tasks_solved.append(task_id)
        else:
            self.n_failed += 1
            if task_id not in self.tasks_failed:
                self.tasks_failed.append(task_id)

        # Track per-stage effectiveness
        for stage in stages_run:
            name = stage["stage"]
            if name not in self.stage_stats:
                self.stage_stats[name] = [0, 0]
            self.stage_stats[name][1] += 1
            if stage["passed"] == stage["total"]:
                self.stage_stats[name][0] += 1

        # Reorder stages by observed effectiveness
        self._reorder_stages()

        # Recalibrate entropy signals (every sample once we have enough)
        if len(self.samples) >= 4:
            self.dyn_cal.recalibrate()

        # Check convergence
        if self.n_failed >= MIN_FAILURES and self.n_solved >= MIN_SOLVES:
            self.converged = True

    def _reorder_stages(self):
        """Reorder recovery stages by observed marginal solve rate."""
        # Map our stage names to the stage_stats keys
        stage_mapping = {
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

        scored = []
        for our_name in DEFAULT_ORDER:
            stats_key = stage_mapping.get(our_name)
            if stats_key and stats_key in self.stage_stats:
                s, a = self.stage_stats[stats_key]
                rate = s / a if a > 0 else 0
            else:
                s, a = 0, 0
                rate = 0  # untested, keep default priority
            scored.append((our_name, rate, a))

        # Sort by solve rate (descending), but keep untested stages in default order
        # among themselves (don't penalize untested stages)
        scored.sort(key=lambda x: (-x[1] if x[2] > 0 else -0.001, DEFAULT_ORDER.index(x[0])))
        self.stage_order = [x[0] for x in scored]

    def get_recovery_order(self):
        """Return the current best-guess ordering of recovery stages."""
        return self.stage_order

    def should_bail(self, best_passed, total):
        """Model-agnostic bail condition: gap >= 2 after non-SR stages."""
        return (total - best_passed) >= 2

    def should_try_sr(self, best_passed, total):
        """Model-agnostic: only try SR when gap == 1."""
        return (total - best_passed) == 1

    def rank_candidates(self, candidates):
        """Rank candidates by entropy signals for test-first ordering."""
        return self.dyn_cal.rank_candidates(candidates)

    def summary(self):
        lines = []
        lines.append(f"  Solved: {self.n_solved}, Failed: {self.n_failed}")
        lines.append(f"  Converged: {self.converged}")
        lines.append(f"  Stage order: {self.stage_order[:6]}")
        lines.append(f"  Entropy: {self.dyn_cal.summary()}")
        if self.stage_stats:
            lines.append(f"  Stage effectiveness:")
            for name, (s, a) in sorted(self.stage_stats.items(), key=lambda x: -x[1][0]/max(x[1][1],1)):
                if a > 0:
                    lines.append(f"    {name}: {s}/{a} = {100*s/a:.0f}%")
        return "\n".join(lines)


def run_recovery_stage(stage_name, coder_llm, coder_config, arch_llm, arch_config,
                       task, best_code, best_passed, failures, last_trace, base_preset, nudge_preset):
    """Run a single recovery stage. Returns (code, passed, total, entropy, trace, calls)."""
    nudge = stage_name.endswith("_nudge")
    preset = nudge_preset if nudge else base_preset
    calls = 0
    trace = last_trace

    stage_info = RECOVERY_STAGES.get(stage_name, {})

    if stage_info.get("type") == "sr":
        # Search/replace stage
        arch_preset_name = stage_info.get("arch_preset", "thinking")
        arch_preset = ARCH_PRESETS.get(arch_preset_name, ARCH_PRESETS["thinking"])

        # Architect generates bug analysis / SR patch
        arch_text, arch_stats, arch_t = sp.gen_architect(
            arch_llm, arch_prompt_sr(task, best_code, failures), arch_preset)
        calls += 1

        # Try to parse and apply the SR
        search, replace = parse_sr(arch_text)
        if search:
            new_code, applied = apply_sr(best_code, search, replace)
            if applied:
                with tempfile.TemporaryDirectory() as td:
                    p, t, f, pt = sp.run_tests_with_failures(new_code, task, td)
                return new_code, p, t, None, trace, calls

        # If architect SR didn't produce a usable patch, try coder SR
        coder_text, coder_ent, coder_t = sp.gen_with_trajectory(
            coder_llm, coder_prompt_sr(task, best_code, arch_text), preset, CODER_SYS)
        calls += 1
        code = m.extract_code(coder_text)
        search, replace = parse_sr(code)
        if search:
            new_code, applied = apply_sr(best_code, search, replace)
            if applied:
                with tempfile.TemporaryDirectory() as td:
                    p, t, f, pt = sp.run_tests_with_failures(new_code, task, td)
                return new_code, p, t, coder_ent, trace, calls

        return best_code, best_passed, len(task["tests"]), None, trace, calls

    # Regen stages
    arch_fn = stage_info.get("arch_fn")
    needs_arch = stage_info.get("needs_arch", False)

    if needs_arch and arch_fn:
        if arch_fn == "trace":
            arch_text, arch_stats, arch_t = sp.gen_architect(
                arch_llm, arch_prompt_trace(task), arch_config["preset"])
            calls += 1
            trace = arch_text
        elif arch_fn == "reanalyze":
            arch_text, arch_stats, arch_t = sp.gen_architect(
                arch_llm, arch_prompt_reanalyze(task, best_code, failures, last_trace or ""),
                arch_config["preset"])
            calls += 1
            trace = arch_text

    # Build the coder prompt based on stage type
    if stage_name == "trace" or stage_name == "trace_nudge":
        tail = compute_tail_length(arch_stats) if needs_arch else None
        prompt = coder_prompt_trace(task, trace, tail_length=tail)
    elif stage_name == "reanalyze":
        tail = compute_tail_length(arch_stats) if needs_arch else None
        prompt = coder_prompt_trace(task, trace, tail_length=tail)
    elif stage_name == "errors" or stage_name == "errors_nudge":
        prompt = coder_prompt_errors(task, failures)
    elif stage_name == "bounce":
        prompt = coder_prompt_bounce(task, best_code, failures, trace)
    else:
        prompt = coder_prompt_initial(task)

    text, ent, t = sp.gen_with_trajectory(coder_llm, prompt, preset, CODER_SYS)
    calls += 1
    code = m.extract_code(text)

    with tempfile.TemporaryDirectory() as td:
        p, tot, f, pt = sp.run_tests_with_failures(code, task, td)

    return code, p, tot, ent, trace, calls


def calibrate_model(coder_config, arch_llm, arch_config, tasks, label):
    """Run adaptive calibration for one coder model.

    Process:
    1. Run each task once at S0.
    2. If solved, record and move on (no repeats).
    3. If failed, try recovery stages in learned order.
    4. Stop recovery when solved or when bail condition met.
    5. Record everything.
    6. Stop calibration when we have enough failures + solves.
    7. Bump hard tasks (needed recovery) up in priority for the plan.
    """
    calibrator = AdaptiveCalibrator()

    # Load coder model
    coder_path = os.path.join(DOWNLOADS, coder_config["file"])
    if not os.path.exists(coder_path):
        print(f"  SKIP: {coder_config['file']} not found", flush=True)
        return None

    print(f"\n{'='*70}", flush=True)
    print(f"Calibrating: {label}", flush=True)
    print(f"{'='*70}", flush=True)

    print(f"  Loading coder...", flush=True)
    coder_llm = m.load_model(coder_path, coder_config["fmt"])
    base_preset = coder_config["preset"]
    nudge_preset = dict(base_preset)
    nudge_preset["temp"] = coder_config["nudge_temp"]
    sp.setup_model_entropy(coder_llm, base_preset, label)

    results = []
    task_priority = []  # tasks ordered by difficulty (hardest first for the plan)

    for task in tasks:
        if calibrator.converged:
            print(f"\n  [converged] {calibrator.n_solved}S + {calibrator.n_failed}F — stopping", flush=True)
            break

        task_id = task["id"]
        total = len(task["tests"])
        task_t0 = time.time()

        print(f"\n  Task: {task_id} ({total} tests)", flush=True)

        # S0: Initial generation
        # For SWE-lite tasks, run architect trace FIRST — the coder can't fix
        # code it can't see. The architect comprehends the source and produces
        # a trace; the coder gets the trace + interfaces (never the source).
        is_swe_lite = task.get("task_type") == "swe_lite"
        calls = 0
        last_trace = ""

        if is_swe_lite:
            # Architect reads the source and produces a trace
            arch_prompt = arch_prompt_trace(task)
            arch_text, arch_stats, at = sp.gen_architect(arch_llm, arch_prompt, ARCH_TRACE_PRESET)
            calls += 1
            last_trace = arch_text
            # Coder gets the trace + interfaces (NOT the source)
            prompt = coder_prompt_trace(task, last_trace)
        else:
            prompt = coder_prompt_initial(task)

        text, ent, t = sp.gen_with_trajectory(coder_llm, prompt, base_preset, CODER_SYS)
        calls += 1
        code = m.extract_code(text)

        with tempfile.TemporaryDirectory() as td:
            p, tot, f, pt = sp.run_tests_with_failures(code, task, td)

        s0_passed = p
        s0_ent = ent
        s0_stage = "S0_arch_trace" if is_swe_lite else "S0_initial"
        stages_run = [{"stage": s0_stage, "passed": p, "total": tot,
                       "entropy": ent, "intervention": "arch_trace" if is_swe_lite else "initial"}]

        best_code = code
        best_passed = p
        last_failures = f
        solved = (p == tot)

        if solved:
            print(f"    S0: SOLVED ({p}/{tot}) — {calls} call, {t:.1f}s", flush=True)
        else:
            print(f"    S0: {p}/{tot} — attempting recovery", flush=True)

            # Recovery: try stages in learned order
            recovery_order = calibrator.get_recovery_order()
            non_sr_stages = [s for s in recovery_order if not s.startswith("sr_")]
            sr_stages = [s for s in recovery_order if s.startswith("sr_")]

            # Phase 1: non-SR stages (always try these — they can rescue any gap)
            for stage_name in non_sr_stages:
                if len(stages_run) - 1 >= MAX_RECOVERY_STAGES:
                    break

                code, p, tot2, ent, last_trace, c = run_recovery_stage(
                    stage_name, coder_llm, coder_config, arch_llm, arch_config,
                    task, best_code, best_passed, last_failures, last_trace,
                    base_preset, nudge_preset)
                calls += c

                if p > best_passed:
                    best_code = code
                    best_passed = p

                # Map stage name to record name
                stage_record_name = {
                    "trace": "S4_trace_baseline", "reanalyze": "S7_reanalyze",
                    "errors": "S2_errors_baseline", "trace_nudge": "S5_trace_nudge",
                    "bounce": "S6_bounce", "errors_nudge": "S3_errors_nudge",
                }.get(stage_name, stage_name)

                stages_run.append({"stage": stage_record_name, "passed": p, "total": tot,
                                   "entropy": ent, "intervention": stage_name})

                print(f"    {stage_name}: {p}/{tot}", flush=True)

                if p == tot:
                    solved = True
                    break

                # Update failures for next stage
                with tempfile.TemporaryDirectory() as td:
                    _, _, last_failures, _ = sp.run_tests_with_failures(best_code, task, td)

            # Phase 2: SR stages (only if gap == 1)
            if not solved and calibrator.should_try_sr(best_passed, tot):
                for stage_name in sr_stages:
                    if len(stages_run) - 1 >= MAX_RECOVERY_STAGES:
                        break

                    code, p, tot2, ent, last_trace, c = run_recovery_stage(
                        stage_name, coder_llm, coder_config, arch_llm, arch_config,
                        task, best_code, best_passed, last_failures, last_trace,
                        base_preset, nudge_preset)
                    calls += c

                    if p > best_passed:
                        best_code = code
                        best_passed = p

                    stage_record_name = {
                        "sr_thinking": "S11_sr_arch_thinking",
                        "sr_halfway": "S12_sr_arch_halfway",
                        "sr_coding": "S13_sr_arch_coding",
                        "sr_instruct": "S14_sr_arch_instruct",
                    }.get(stage_name, stage_name)

                    stages_run.append({"stage": stage_record_name, "passed": p, "total": tot,
                                       "entropy": ent, "intervention": stage_name})

                    print(f"    {stage_name}: {p}/{tot}", flush=True)

                    if p == tot:
                        solved = True
                        break

        # Record the task
        final_stage = stages_run[-1]["stage"] if stages_run else "S0_initial"
        result = {
            "coder": label,
            "task": task_id,
            "ok": solved,
            "passed": best_passed,
            "total": tot,
            "calls": calls,
            "elapsed": time.time() - task_t0,  # real wall-clock seconds, matches _final_combined_test_v2.py's units
            "final_stage": final_stage if solved else "failed",
            "stages": stages_run,
            "s0_entropy": s0_ent,
            "s0_passed": s0_passed,
            "recovery_stages_used": len(stages_run) - 1,
            "calibrator_state": {
                "stage_order": calibrator.stage_order[:6],
                "n_solved": calibrator.n_solved,
                "n_failed": calibrator.n_failed,
                "converged": calibrator.converged,
            },
        }
        results.append(result)

        # Feed back into calibrator
        calibrator.record_task(task_id, solved, s0_ent, stages_run, final_stage)

        # Bump hard tasks up in priority
        if not solved or (solved and len(stages_run) > 2):
            task_priority.insert(0, task_id)  # hard — front of plan
        else:
            task_priority.append(task_id)  # easy — back of plan

        print(f"    Result: {'SOLVED' if solved else 'FAILED'} via {final_stage} "
              f"({calls} calls, {len(stages_run)-1} recovery stages)", flush=True)
        print(f"    Calibrator: {calibrator.n_solved}S + {calibrator.n_failed}F, "
              f"order={calibrator.stage_order[:4]}", flush=True)

    # Final summary
    print(f"\n{'='*70}", flush=True)
    print(f"CALIBRATION COMPLETE: {label}", flush=True)
    print(f"{'='*70}", flush=True)
    print(calibrator.summary(), flush=True)
    print(f"\n  Task priority (hardest first for plan): {task_priority}", flush=True)
    print(f"  Tasks solved: {calibrator.tasks_solved}", flush=True)
    print(f"  Tasks failed: {calibrator.tasks_failed}", flush=True)

    # Save results
    with open(OUT, "a", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    # Save calibration profile
    profile = {
        "coder": label,
        "n_solved": calibrator.n_solved,
        "n_failed": calibrator.n_failed,
        "converged": calibrator.converged,
        "stage_order": calibrator.stage_order,
        "stage_stats": calibrator.stage_stats,
        "task_priority": task_priority,
        "task_difficulty": calibrator.task_difficulty,
        "entropy_calibration": {
            "signal": calibrator.dyn_cal.best_signal,
            "direction": calibrator.dyn_cal.best_direction,
            "threshold": calibrator.dyn_cal.best_threshold,
            "separation": calibrator.dyn_cal.best_separation,
            "all_signals": getattr(calibrator.dyn_cal, 'all_signals', []),
        },
    }
    profile_path = os.path.join(BENCH_DIR, f"_calibration_profile_{label}.json")
    with open(profile_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
    print(f"\n  Profile saved to {profile_path}", flush=True)

    del coder_llm
    gc.collect()
    time.sleep(2)
    return calibrator


def _resolve_model_path(mp):
    if os.path.isabs(mp) and os.path.exists(mp):
        return mp
    full = os.path.join(DOWNLOADS, mp)
    if os.path.exists(full):
        return full
    print(f"ERROR: Model not found: {mp}", flush=True)
    sys.exit(1)


def _build_coder_config(gguf_path, preset_overrides=None, thinking_override=None):
    """Build a coder config for an arbitrary model path.

    NOTE: unlike SKILL.md Step 4 currently implies, this script's recovery
    stages call the architect model throughout (arch_prompt_trace,
    arch_prompt_sr, etc.) — it is NOT a coder-only pipeline despite being
    documented as `python _calibrate_adaptive.py --model your-model.gguf`
    with no architect. --architect is required here; pass the same one you'd
    use with _calibrate_pipeline.py. (Flagging this doc/code mismatch rather
    than quietly rewriting the recovery-stage architect calls under time
    pressure — that needs a real look, not a guess.)
    """
    from _calibrate_pipeline import find_config
    config = find_config(gguf_path)
    if preset_overrides:
        config["preset"] = dict(config["preset"], **preset_overrides)
    if thinking_override is not None:
        config["thinking"] = thinking_override
    return config


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Adaptive (minimum-compute) calibration")
    parser.add_argument("--model", action="append", default=None,
                         help="Path or filename of model to calibrate (can repeat). "
                              "If omitted, falls back to the hardcoded MODELS_TO_CALIBRATE list.")
    parser.add_argument("--architect", default=None,
                         help="Path or filename of architect model. Required if --model is "
                              "given — this script's recovery stages call the architect "
                              "throughout, it is not actually coder-only.")
    parser.add_argument("--temp", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-p", type=float, default=None)
    parser.add_argument("--repeat-penalty", type=float, default=None)
    parser.add_argument("--presence-penalty", type=float, default=None)
    parser.add_argument("--gen-timeout", type=float, default=None,
                        help="Wall-clock budget in seconds for a single "
                             "generation; one that exceeds it is aborted and "
                             "scored as a failure. Default: no limit.")
    thinking_group = parser.add_mutually_exclusive_group()
    thinking_group.add_argument("--thinking", dest="thinking", action="store_true", default=None)
    thinking_group.add_argument("--no-thinking", dest="thinking", action="store_false")
    args = parser.parse_args()

    if args.gen_timeout:
        sp.set_gen_timeout(args.gen_timeout)
        print(f"[timeout] per-generation budget: {args.gen_timeout:.0f}s", flush=True)

    global MODELS_TO_CALIBRATE, ARCHITECT_CONFIG
    if args.model:
        if not args.architect:
            parser.error("--architect is required when --model is given (see "
                          "_build_coder_config's docstring — this script needs an "
                          "architect model even for a single coder)")
        overrides = {}
        for flag, key in (("temp", "temp"), ("top_p", "top_p"), ("top_k", "top_k"),
                           ("min_p", "min_p"), ("repeat_penalty", "repeat_penalty"),
                           ("presence_penalty", "presence_penalty")):
            val = getattr(args, flag)
            if val is not None:
                overrides[key] = val
        MODELS_TO_CALIBRATE = [
            _build_coder_config(_resolve_model_path(mp), overrides, args.thinking)
            for mp in args.model
        ]
        arch_resolved = _resolve_model_path(args.architect)
        from _calibrate_pipeline import find_config as _fc
        ARCHITECT_CONFIG = dict(_fc(arch_resolved), file=os.path.basename(arch_resolved))
        ARCHITECT_CONFIG["_resolved_path"] = arch_resolved

    # Clear output
    with open(OUT, "w", encoding="utf-8") as f:
        pass

    # Load architect
    arch_path = ARCHITECT_CONFIG.get("_resolved_path") or os.path.join(DOWNLOADS, ARCHITECT_CONFIG["file"])
    if not os.path.exists(arch_path):
        print(f"Architect not found: {arch_path}", flush=True)
        return

    print("Loading architect...", flush=True)
    arch_llm = m.load_model(arch_path, ARCHITECT_CONFIG["fmt"])
    arch_config = {"preset": ARCHITECT_CONFIG["preset"], "label": "architect"}
    sp.setup_model_entropy(arch_llm, ARCHITECT_CONFIG["preset"], "architect")

    # Get tasks — drop easy ones both models solve at S0, keep hard + diverse + SWE-lite
    # filter, report, cache, pipeline: both models solved at S0 → no calibration value
    # validator: both models fail → useful
    # merger, counter, scheduler, converter, indexer: diverse wiring tasks
    # fix_offbyone, add_errorhandling, refactor_rename, api_client: SWE-lite (comprehension + repair)
    EASY_TASKS = {"filter", "report", "cache", "pipeline"}
    tasks = [t for t in m.TASKS if t["id"] not in EASY_TASKS]

    for coder_config in MODELS_TO_CALIBRATE:
        calibrate_model(coder_config, arch_llm, arch_config, tasks, coder_config["label"])

    del arch_llm
    gc.collect()
    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
