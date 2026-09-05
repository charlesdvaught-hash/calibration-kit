# -*- coding: utf-8 -*-
"""Final combined test v2 — implements all 33 edits from the review.

Key changes from v1:
  - Syntax-check gate prevents fake passes (syntax error → 0/N immediately)
  - Strengthened tests: error cases check for 'Key not found' message, no Traceback
  - Architect entropy captured (Signal 2: tail-length optimization)
  - Auto-calibration with medium tasks + entropy direction discovery
  - SR patches apply to BEST code so far (incremental), not fixed base
  - Per-test-case tracking (which tests each stage passes)
  - Failure mode classification routes interventions
  - Spike detection respects entropy direction (high_bad vs high_good vs none)
  - Flip matrix: tracks which intervention combination turned wrong→right
  - Full code saved (not truncated)
  - SR search/replace text saved per stage
  - 5 repeats, spike-detection on/off comparison
"""
import sys, os, json, tempfile, subprocess, gc, time, re
try:
    import _sandbox
    _SANDBOX_AVAILABLE = True
except ImportError:
    _SANDBOX_AVAILABLE = False

for _stream in (sys.stdout, sys.stderr):
    # Guarded: when a process is launched with no attached console (pythonw,
    # some Windows background-launch styles), these are None and an
    # unguarded .reconfigure() kills the run on line 1 with a bare
    # AttributeError in a log the user may never look at.
    try:
        _stream.reconfigure(encoding='utf-8', errors='replace')
    except (AttributeError, ValueError, OSError):
        pass

BENCH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BENCH)
import _solve_pipeline as sp
import _multifile_assembly as m

OUT = os.path.join(BENCH, "_final_combined_v3_results.jsonl")  # v3: tail fix + spike fix + keep-original
N_REPEATS = 5

# ─── Correct model configs ───────────────────────────────────────────────────

CODERS = [
    {
        "file": "granite-4.1-3b-Q5_K_M.gguf", "label": "granite", "fmt": "chatml",
        "preset": {"temp": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
                   "repeat_penalty": 1.0, "presence_penalty": 0.0},
        "nudge_temp": 0.1,
        "spike_threshold": 1.25,
        "spike_signal": "max_entropy",
    },
    {
        "file": "Qwen_Qwen3-4B-Instruct-2507-Q5_K_L.gguf", "label": "qwen3-4b-instruct", "fmt": "chatml",
        "preset": {"temp": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                   "repeat_penalty": 1.0, "presence_penalty": 0.0},
        "nudge_temp": 0.5,
        "spike_threshold": 1.5,
        "spike_signal": "max_entropy",
    },
]

ARCHITECT = {
    "file": "Qwen3.5-text-4B-Q5_K_M.gguf", "label": "qwen3.5-text-4b", "fmt": "chatml",
}
ARCH_PRESETS = {
    "thinking": {"temp": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                 "repeat_penalty": 1.0, "presence_penalty": 1.5},
    "halfway":  {"temp": 0.8, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                 "repeat_penalty": 1.0, "presence_penalty": 0.75},
    "coding":   {"temp": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                 "repeat_penalty": 1.0, "presence_penalty": 0.0},
    "instruct": {"temp": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                 "repeat_penalty": 1.0, "presence_penalty": 1.5},
}
ARCH_TRACE_PRESET = ARCH_PRESETS["thinking"]

# ─── Failure mode classification ─────────────────────────────────────────────

def classify_failure(code, failures):
    """Classify the failure mode to route interventions."""
    try:
        compile(code, '<check>', 'exec')
    except SyntaxError as e:
        return "syntax_error"
    fail_text = " ".join(failures).lower()
    if "modulenotfounderror" in fail_text or "importerror" in fail_text or "no module named" in fail_text:
        return "import_error"
    if "traceback" in fail_text:
        return "crash"
    if "key not found" in fail_text or "exit 1" in fail_text or "returncode" in fail_text:
        return "missing_error_handling"
    return "logic_error"

# ─── Prompts ─────────────────────────────────────────────────────────────────

def coder_prompt_initial(task):
    iface = m.build_interface_block(task)
    test_hints = _test_hints(task)
    return (f"{iface}\n\n"
            f"Task: {task['task_desc']}\n\n"
            f"Tests will verify: {test_hints}\n\n"
            f"Write {task['wiring_file']}. Import from the modules above. "
            f"Use their functions — do NOT reinvent them. "
            f"Handle errors gracefully (print a message, exit 1, no traceback). "
            f"Output only the code.")

def coder_prompt_errors(task, failures):
    iface = m.build_interface_block(task)
    fail_text = "\n".join(f"  - {f}" for f in failures[:4])
    return (f"{iface}\n\n"
            f"Task: {task['task_desc']}\n\n"
            f"Your previous code had these test failures:\n{fail_text}\n\n"
            f"Write {task['wiring_file']} again, fixing the issues. "
            f"Handle errors gracefully. Output only the code.")

def coder_prompt_trace(task, trace, tail_length=None):
    iface = m.build_interface_block(task)
    if tail_length and len(trace) > tail_length:
        # Signal 2: tail-length optimization — use the tail of the architect trace
        trace = trace[-tail_length:]
    return (f"{iface}\n\n"
            f"Task: {task['task_desc']}\n\n"
            f"Architect's reasoning:\n{trace.strip()}\n\n"
            f"Write {task['wiring_file']}. Follow the architect's reasoning. "
            f"Output only the code.")

def coder_prompt_bounce(task, code, failures, trace):
    iface = m.build_interface_block(task)
    fail_text = "\n".join(f"  - {f}" for f in failures[:4])
    return (f"{iface}\n\n"
            f"Task: {task['task_desc']}\n\n"
            f"Architect's reasoning:\n{trace.strip()[:600]}\n\n"
            f"Your previous code:\n```python\n{code[:1000]}\n```\n\n"
            f"Test failures:\n{fail_text}\n\n"
            f"Write {task['wiring_file']} again. Use the architect's reasoning "
            f"AND fix the test failures. Output only the code.")

def arch_prompt_trace(task):
    iface = m.build_interface_block(task)
    source = m.build_source_block(task)
    parts = [iface]
    if source:
        parts.append(source)
    parts.append(f"Task: {task['task_desc']}")
    if source:
        parts.append(
            "Analyze the existing code above. Identify the bug, missing feature, or "
            "refactoring target. Think through exactly what needs to change and why. "
            "Write your raw thinking process — what lines are wrong, what the fix is, "
            "what the corrected code should do. Think step by step. "
            "Do not write the code — just your reasoning about the fix.")
    else:
        parts.append(
            f"Think through how to implement {task['wiring_file']}. "
            f"What to import, what functions to call, what order, edge cases. "
            f"Think step by step. Do not write the code — just your reasoning.")
    return "\n\n".join(parts)

def arch_prompt_reanalyze(task, code, failures, prev_trace):
    iface = m.build_interface_block(task)
    source = m.build_source_block(task)
    fail_text = "\n".join(f"  - {f}" for f in failures[:5])
    parts = [iface]
    if source:
        parts.append(source)
    parts.extend([
        f"Task: {task['task_desc']}",
        f"Previous architect reasoning:\n{prev_trace[:500]}",
        f"Code produced:\n```python\n{code[:1000]}\n```",
        f"Test failures:\n{fail_text}",
        "The previous reasoning didn't lead to correct code. "
        "Re-analyze. What did the previous reasoning miss? "
        "What is the ACTUAL bug? Be specific."])
    return "\n\n".join(parts)

def arch_prompt_bug(task, code, failures):
    iface = m.build_interface_block(task)
    source = m.build_source_block(task)
    fail_text = "\n".join(f"  - {f}" for f in failures[:5])
    parts = [iface]
    if source:
        parts.append(source)
    parts.extend([
        f"Task: {task['task_desc']}",
        f"Code that fails:\n```python\n{code[:1500]}\n```",
        f"Test failures:\n{fail_text}",
        "Identify the SPECIFIC bug. Which lines are wrong? "
        "What should they be? Be precise."])
    return "\n\n".join(parts)

def arch_prompt_sr(task, code, failures):
    iface = m.build_interface_block(task)
    source = m.build_source_block(task)
    fail_text = "\n".join(f"  - {f}" for f in failures[:5])
    parts = [iface]
    if source:
        parts.append(source)
    parts.extend([
        f"Task: {task['task_desc']}",
        f"Code that fails:\n```python\n{code[:2000]}\n```",
        f"Test failures:\n{fail_text}",
        "Fix the bug using a SEARCH/REPLACE block:\n"
        "```\n<<<<<<< SEARCH\n<exact lines to find>\n=======\n<replacement lines>\n>>>>>>> REPLACE\n```\n"
        "Output ONLY the SEARCH/REPLACE block."])
    return "\n\n".join(parts)

def coder_prompt_sr(task, code, bug_analysis):
    iface = m.build_interface_block(task)
    return (f"{iface}\n\n"
            f"Task: {task['task_desc']}\n\n"
            f"Current code:\n```python\n{code[:2000]}\n```\n\n"
            f"Bug analysis:\n{bug_analysis.strip()}\n\n"
            f"Fix using SEARCH/REPLACE:\n"
            f"```\n<<<<<<< SEARCH\n<exact lines to find>\n=======\n<replacement lines>\n>>>>>>> REPLACE\n```\n"
            f"Output ONLY the SEARCH/REPLACE block.")

def _test_hints(task):
    """Brief description of what tests check, for the coder prompt."""
    hints = {
        "filter": "correct filtering + JSON output, missing file → error message + exit 1, missing column → nonzero exit, empty result → valid JSON []",
        "report": "correct grouping + sum, missing file → exit 1, empty input → empty dict {}",
        "cache": "set+get roundtrip, get missing key → 'Key not found' + exit 1, delete works",
        "validator": "valid data → exit 0 + output file created, missing field → exit 1 + errors written, missing input → nonzero exit",
        "pipeline": "upper/trim/reverse modes work, empty input → exit 0",
    }
    return hints.get(task["id"], "correct behavior + error handling")

# ─── SR parsing & application ────────────────────────────────────────────────

def parse_sr(text):
    thinking_end = text.find('')
    if thinking_end != -1:
        text = text[thinking_end + len(''):]
    code = text
    m_fenced = re.search(r'```[a-z]*\n(.*?)```', text, re.DOTALL)
    if m_fenced:
        code = m_fenced.group(1)
    for pat in [r'<<<<<<<\s*SEARCH\s*\n(.*?)=======\s*\n(.*?)>>>>>>>?\s*REPLACE?\s*\n?',
                r'<<<<<<<\s*\n(.*?)=======\s*\n(.*?)>>>>>>>\s*\n?']:
        m_sr = re.search(pat, code, re.DOTALL)
        if m_sr:
            return m_sr.group(1).strip(), m_sr.group(2).strip()
    return None, None

def apply_sr(code, search, replace):
    if not search:
        return code, False
    if search in code:
        return code.replace(search, replace, 1), True
    code_lines = code.split('\n')
    search_lines = search.split('\n')
    for i in range(len(code_lines) - len(search_lines) + 1):
        if all(cl.strip() == sl.strip() for cl, sl in
               zip(code_lines[i:i+len(search_lines)], search_lines)):
            new = code_lines[:i] + replace.split('\n') + code_lines[i+len(search_lines):]
            return '\n'.join(new), True
    return code, False

# ─── Test execution with syntax gate ─────────────────────────────────────────

def run_tests(code, task, tmpdir):
    # Syntax check gate — prevent fake passes
    try:
        compile(code, '<wiring>', 'exec')
    except SyntaxError as e:
        total = len(task["tests"])
        return 0, total, [f"SYNTAX ERROR: {e}"] * total, [(t[0], False, f"SYNTAX ERROR: {e}") for t in task["tests"]]

    for sib in task["siblings"]:
        with open(os.path.join(tmpdir, sib["filename"]), "w", encoding="utf-8") as f:
            f.write(sib["source"])
    _emit = _sandbox.get_prelude(tmpdir) + code if _SANDBOX_AVAILABLE else code
    with open(os.path.join(tmpdir, task["wiring_file"]), "w", encoding="utf-8") as f:
        f.write(_emit)
    passed = 0; total = len(task["tests"]); failures = []; per_test = []
    for test_name, test_code in task["tests"]:
        test_file = os.path.join(tmpdir, f"_test_{test_name}.py")
        wn = task["wiring_file"]
        tc = test_code.replace(f"'{wn}'", f"os.path.join(r'{tmpdir}', '{wn}')"
                              ).replace(f'"{wn}"', f"os.path.join(r'{tmpdir}', '{wn}')")
        full = f"import sys, os, json, csv, tempfile\nsys.path.insert(0, r'{tmpdir}')\n{tc}\n"
        with open(test_file, "w", encoding="utf-8") as f:
            f.write(full)
        try:
            r = subprocess.run([sys.executable, test_file], capture_output=True,
                             text=True, timeout=15, cwd=tmpdir)
            if "PASS" in r.stdout:
                passed += 1
                per_test.append((test_name, True, ""))
            else:
                out = (r.stdout.strip() or r.stderr.strip())[:150]
                failures.append(f"{test_name}: {out}")
                per_test.append((test_name, False, out))
        except subprocess.TimeoutExpired:
            failures.append(f"{test_name}: TIMEOUT")
            per_test.append((test_name, False, "TIMEOUT"))
        except Exception as e:
            failures.append(f"{test_name}: {e}")
            per_test.append((test_name, False, str(e)))
    return passed, total, failures, per_test

# ─── Generation helpers ──────────────────────────────────────────────────────

def gen_coder(llm, prompt, preset, temp=None):
    p = dict(preset)
    if temp is not None:
        p["temp"] = temp
    return sp.gen_with_trajectory(llm, prompt, p, sp.CODER_SYS)

def gen_arch(arch_llm, prompt, preset):
    """Returns (text, arch_entropy_stats, elapsed) — architect entropy captured."""
    return sp.gen_architect(arch_llm, prompt, preset)

# ─── Signal 2: tail-length from architect entropy ───────────────────────────

def compute_tail_length(arch_stats):
    """Determine how much of the architect trace to inject into the coder.

    v1 used the FULL trace and got S4: 4/9 (44%) on Granite.
    v2 truncated to 200 chars and got S4: 0/15 (0%) — the dead zone.
    v3 tried 40 chars (short tail) and got S4: 1/15 (7%) — better than
    200 but far worse than v1's full trace.

    The architect (Qwen3.5-text-4B, a BASE text model) always plateaus
    at ~0.001 plateau_start_pct because it's generating fluent prose —
    low entropy doesn't mean it converged on the right answer, it just
    means it's confident in its language model output. So plateau-based
    tail selection is useless for the architect.

    The tail-length study (_targeted_vs_tail.py) showed short tails (12-40)
    help when the architect was told to DESIGN A PROMPT and we took the
    tail of that. But here the architect is reasoning about IMPLEMENTATION
    — the full trace is what v1 used successfully.

    Default: full trace (None). This matches v1's working behavior."""
    return None  # full trace — v1 default that got 44% on S4

# ─── Dynamic calibration: learn from actual task results ────────────────────

class DynamicCalibrator:
    """Accumulates (entropy_stats, solved) pairs from actual task runs and
    re-calibrates which entropy signal best predicts wrongness for THIS model
    on THESE tasks. After enough samples, updates the coder config to route
    interventions based on the discovered signal.

    The signal search showed different models have different best signals:
    - Granite: n_tokens (long output = struggling), spike_position (late spike = uncertain)
    - Qwen: plateau_start (early plateau = locked in wrong), max_entropy (inverted: high = correct)

    So we can't assume max_entropy is always the right signal. We discover it.
    """

    # Signals to evaluate (field name, direction: higher_means_bad or higher_means_good)
    CANDIDATE_SIGNALS = [
        ("max_entropy", "higher_means_bad"),
        ("mean_entropy", "higher_means_bad"),
        ("head_entropy", "higher_means_good"),  # high head = found path early
        ("n_tokens", "higher_means_bad"),        # long output = struggling
        ("n_semantic", "higher_means_bad"),      # more tokens = struggling
        ("spike_position", "higher_means_bad"),  # late spike = uncertain late
        ("spike_position_pct", "higher_means_bad"),
        ("plateau_start", "higher_means_good"),  # late plateau = kept exploring
        ("plateau_start_pct", "higher_means_good"),
    ]

    def __init__(self):
        self.samples = []  # list of (entropy_dict, solved_bool)
        self.best_signal = None
        self.best_direction = "none"
        self.best_threshold = None
        self.best_separation = 0
        self.recalibrated = False

    def add_sample(self, entropy_stats, solved):
        """Add a completed task's entropy + outcome."""
        if not entropy_stats:
            return
        self.samples.append((entropy_stats, solved))

    def recalibrate(self):
        """Find the best separating signal from accumulated samples.
        Returns (signal_name, direction, threshold, separation_ratio) or None."""
        if len(self.samples) < 4:  # need at least a few right and wrong
            return None

        solved = [e for e, s in self.samples if s]
        failed = [e for e, s in self.samples if not s]
        if len(solved) < 2 or len(failed) < 2:
            return None  # need both right and wrong answers

        best = None
        for signal_name, default_direction in self.CANDIDATE_SIGNALS:
            s_vals = [e.get(signal_name, 0) for e in solved if e.get(signal_name) is not None]
            f_vals = [e.get(signal_name, 0) for e in failed if e.get(signal_name) is not None]
            if len(s_vals) < 2 or len(f_vals) < 2:
                continue

            s_avg = sum(s_vals) / len(s_vals)
            f_avg = sum(f_vals) / len(f_vals)

            # Compute separation ratio (0 = no separation, 1 = perfect)
            s_min, s_max = min(s_vals), max(s_vals)
            f_min, f_max = min(f_vals), max(f_vals)
            overlap = max(0, min(s_max, f_max) - max(s_min, f_min))
            range_all = max(s_max, f_max) - min(s_min, f_min)
            sep_ratio = 1 - (overlap / range_all) if range_all > 0 else 0

            # Determine actual direction from data (not default)
            if f_avg > s_avg:
                direction = "higher_means_bad"
            elif s_avg > f_avg:
                direction = "higher_means_good"
            else:
                direction = "none"
                sep_ratio = 0

            if best is None or sep_ratio > best[2]:
                best = (signal_name, direction, sep_ratio, s_vals, f_vals)

        if not best or best[2] < 0.15:  # need at least 15% separation
            self.best_signal = None
            self.best_direction = "none"
            self.best_threshold = None
            self.best_separation = 0
            self.recalibrated = True
            return None

        signal_name, direction, sep_ratio, s_vals, f_vals = best

        # Set threshold at the midpoint between solved and failed distributions
        # For higher_means_bad: threshold = max(solved) + (min(failed) - max(solved)) / 2
        # For higher_means_good: threshold = min(solved) - (min(solved) - max(failed)) / 2
        if direction == "higher_means_bad":
            threshold = (max(s_vals) + min(f_vals)) / 2
        else:
            threshold = (min(s_vals) + max(f_vals)) / 2

        self.best_signal = signal_name
        self.best_direction = direction
        self.best_threshold = threshold
        self.best_separation = sep_ratio
        self.recalibrated = True

        # Also track ALL useful signals (sep >= 0.15) for candidate ranking.
        # The best signal is used for should_retry (discard/regen).
        # The full list is used for rank_candidates (test-first ordering).
        # Different signals may be useful for different purposes:
        # - Granite: spike_position (sep=0.77) best for retry,
        #   but plateau_start also useful for ordering
        # - Qwen: plateau_start (sep=1.00) best — all failures plateau at 1,
        #   solved cases spread 1-12. plateau_start >= 2 means test first.
        self.all_signals = []
        for signal_name2, _ in self.CANDIDATE_SIGNALS:
            s_vals2 = [e.get(signal_name2, 0) for e in solved if e.get(signal_name2) is not None]
            f_vals2 = [e.get(signal_name2, 0) for e in failed if e.get(signal_name2) is not None]
            if len(s_vals2) < 2 or len(f_vals2) < 2:
                continue
            s_avg2 = sum(s_vals2) / len(s_vals2)
            f_avg2 = sum(f_vals2) / len(f_vals2)
            if f_avg2 > s_avg2:
                dir2 = "higher_means_bad"
            elif s_avg2 > f_avg2:
                dir2 = "higher_means_good"
            else:
                continue
            s_min2, s_max2 = min(s_vals2), max(s_vals2)
            f_min2, f_max2 = min(f_vals2), max(f_vals2)
            overlap2 = max(0, min(s_max2, f_max2) - max(s_min2, f_min2))
            range2 = max(s_max2, f_max2) - min(s_min2, f_min2)
            sep2 = 1 - (overlap2 / range2) if range2 > 0 else 0
            if sep2 < 0.15:
                continue
            if dir2 == "higher_means_bad":
                thresh2 = (max(s_vals2) + min(f_vals2)) / 2
            else:
                thresh2 = (min(s_vals2) + max(f_vals2)) / 2
            self.all_signals.append({
                "signal": signal_name2, "direction": dir2,
                "threshold": thresh2, "separation": sep2,
            })
        # Sort by separation (best first)
        self.all_signals.sort(key=lambda x: -x["separation"])

        return (signal_name, direction, threshold, sep_ratio)

    def should_retry(self, entropy_stats):
        """Based on dynamic calibration, should we retry this generation?
        Returns (should_retry, reason)."""
        if not self.recalibrated or self.best_signal is None:
            return False, "no signal"
        val = entropy_stats.get(self.best_signal, 0)
        if val is None:
            return False, "signal missing"
        if self.best_direction == "higher_means_bad" and val > self.best_threshold:
            return True, f"{self.best_signal}={val:.4f} > {self.best_threshold:.4f}"
        if self.best_direction == "higher_means_good" and val < self.best_threshold:
            return True, f"{self.best_signal}={val:.4f} < {self.best_threshold:.4f}"
        return False, f"{self.best_signal}={val:.4f} OK"

    def recommend_intervention(self, entropy_stats, failure_mode):
        """Based on the discovered signal + failure mode, which intervention
        to try FIRST. Returns intervention name."""
        if not self.recalibrated or self.best_signal is None:
            # No signal — use default routing
            if failure_mode == "syntax_error":
                return "regen"
            return "error_feedback"

        val = entropy_stats.get(self.best_signal, 0)

        # Route based on which signal predicts wrongness
        if self.best_signal in ("spike_position", "spike_position_pct"):
            # Late spike = model was uncertain → architect trace helps it find path
            return "arch_trace"
        if self.best_signal in ("n_tokens", "n_semantic"):
            # Long output = struggling → error feedback to focus
            return "error_feedback"
        if self.best_signal in ("plateau_start", "plateau_start_pct"):
            # Early plateau = locked in wrong → need architect to break out
            return "arch_trace"
        if self.best_signal in ("max_entropy", "mean_entropy"):
            # Entropy-based → temp sweep might help
            return "temp_sweep"
        if self.best_signal == "head_entropy":
            # Low head = didn't find path → architect trace for structure
            return "arch_trace"

        return "error_feedback"

    def rank_candidates(self, candidates):
        """Rank candidates by how 'likely right' they look based on ALL
        discovered signals. For test-first ordering only — does NOT exclude
        any candidate.

        Args:
            candidates: list of (code, entropy_stats) tuples

        Returns:
            list of (code, entropy_stats, score, reasons) sorted by score
            descending (highest score = test first).

        Score is the sum of per-signal votes. Each signal that says 'looks
        right' adds +separation, each that says 'looks wrong' subtracts.
        Signals with higher separation weigh more.
        """
        if not self.recalibrated or not self.all_signals:
            # No signals — return in original order
            return [(c, e, 0.0, []) for c, e in candidates]

        ranked = []
        for code, ent in candidates:
            score = 0.0
            reasons = []
            for sig_info in self.all_signals:
                sig = sig_info["signal"]
                direction = sig_info["direction"]
                thresh = sig_info["threshold"]
                sep = sig_info["separation"]
                val = ent.get(sig, 0) if ent else 0
                if val is None:
                    continue
                if direction == "higher_means_good":
                    if val > thresh:
                        score += sep
                        reasons.append(f"{sig}={val:.2f}>{thresh:.2f} (+{sep:.2f})")
                    else:
                        score -= sep
                        reasons.append(f"{sig}={val:.2f}<{thresh:.2f} (-{sep:.2f})")
                elif direction == "higher_means_bad":
                    if val < thresh:
                        score += sep
                        reasons.append(f"{sig}={val:.2f}<{thresh:.2f} (+{sep:.2f})")
                    else:
                        score -= sep
                        reasons.append(f"{sig}={val:.2f}>{thresh:.2f} (-{sep:.2f})")
            ranked.append((code, ent, score, reasons))

        ranked.sort(key=lambda x: -x[2])
        return ranked

    def summary(self):
        if not self.recalibrated:
            return f"not yet recalibrated ({len(self.samples)} samples)"
        if self.best_signal is None:
            return f"no usable signal ({len(self.samples)} samples, need both right+wrong)"
        top = ", ".join(f"{s['signal']}:{s['separation']:.2f}" for s in self.all_signals[:3])
        return (f"best={self.best_signal}({self.best_separation:.2f}) "
                f"all=[{top}] "
                f"({len(self.samples)} samples)")


# ─── Pipeline ────────────────────────────────────────────────────────────────

def solve(coder_llm, coder_config, arch_llm, task, repeat, spike_detection_on=True,
          dyn_cal=None):
    """Full pipeline with failure-mode routing, architect entropy capture,
    incremental SR, and per-test tracking.

    dyn_cal: optional DynamicCalibrator that learns from actual task results
    and routes interventions based on the discovered entropy signal."""
    stages = []
    calls = 0
    elapsed = 0.0
    best_code = ""; best_passed = 0
    best_per_test = []
    total_tests = len(task["tests"])
    nudge = coder_config["nudge_temp"]
    base = coder_config["preset"]
    entropy_dir = coder_config.get("entropy_direction", "high_bad")
    last_trace = ""
    last_arch_stats = None
    last_code = ""; last_failures = []
    flip_source = None  # which intervention flipped wrong→right

    def test_and_track(code, stage_name, intervention_type, **extra):
        nonlocal best_code, best_passed, best_per_test, last_code, last_failures, flip_source
        with tempfile.TemporaryDirectory() as td:
            p, t, f, pt = run_tests(code, task, td)
        was_failing = best_passed < total_tests
        if p > best_passed:
            best_code = code; best_passed = p; best_per_test = pt
            if was_failing and p == total_tests:
                flip_source = intervention_type
        last_code = code; last_failures = f
        fmode = classify_failure(code, f)
        stages.append({"stage": stage_name, "passed": p, "total": t,
                       "failure_mode": fmode, "intervention": intervention_type,
                       "per_test": [{"name": n, "ok": ok, "detail": d} for n, ok, d in pt],
                       **extra})
        return p, t, f

    # ── S0: Initial gen (spike detection + noise reduction) ──────────────────
    text, ent, t = gen_coder(coder_llm, coder_prompt_initial(task), base)
    calls += 1; elapsed += t
    code = m.extract_code(text)
    spike = ent.get(coder_config["spike_signal"], 0)
    plateau = ent.get("plateau", False)

    # Spike detection: use dynamic calibrator if available, else static config
    dyn_retry_reason = None
    if dyn_cal and dyn_cal.recalibrated and spike_detection_on:
        spike_triggered, dyn_retry_reason = dyn_cal.should_retry(ent)
    elif entropy_dir == "high_bad" and spike_detection_on:
        spike_triggered = spike > coder_config["spike_threshold"] or plateau
    elif entropy_dir == "high_good" and spike_detection_on:
        spike_triggered = spike < 0.01 and ent.get("mean_entropy", 0) < 0.01
    else:
        spike_triggered = False

    p, tot, fail = test_and_track(code, "S0_initial", "initial",
                                  spike=spike, spike_triggered=spike_triggered,
                                  entropy=ent, entropy_dir=entropy_dir,
                                  dyn_signal=dyn_cal.best_signal if dyn_cal else None,
                                  dyn_reason=dyn_retry_reason)
    if p == tot:
        return _record(coder_config, task, repeat, "S0_initial", stages, calls, elapsed,
                       best_code, best_passed, total_tests, flip_source, best_per_test, dyn_cal=dyn_cal)

    # ── S1: Spike retry (keep original + redo, pick best) ─────────────────────
    if spike_triggered and spike_detection_on:
        text, ent2, t2 = gen_coder(coder_llm, coder_prompt_initial(task), base, temp=nudge)
        calls += 1; elapsed += t2
        code = m.extract_code(text)
        p, tot, fail = test_and_track(code, "S1_spike_retry", "spike_retry",
                                      temp=nudge, entropy=ent2)
        if p == tot:
            return _record(coder_config, task, repeat, "S1_spike_retry", stages, calls, elapsed,
                           best_code, best_passed, total_tests, flip_source, best_per_test, dyn_cal=dyn_cal)
        # Use the BEST candidate (original or retry) for subsequent routing,
        # not just the retry. v2 data showed the retry was worse than the
        # original in 4/16 Granite cases — discarding the original lost
        # better answers.
        code = best_code
        fail = last_failures

    # ── Route based on failure mode ──────────────────────────────────────────
    fmode = classify_failure(code, fail)

    # ── S2: Test-code retry at BASELINE temp ─────────────────────────────────
    text, ent3, t3 = gen_coder(coder_llm, coder_prompt_errors(task, fail), base)
    calls += 1; elapsed += t3
    code = m.extract_code(text)
    p, tot, fail = test_and_track(code, "S2_errors_baseline", "error_messages",
                                  temp=base["temp"], entropy=ent3)
    if p == tot:
        return _record(coder_config, task, repeat, "S2_errors_baseline", stages, calls, elapsed,
                       best_code, best_passed, total_tests, flip_source, best_per_test, dyn_cal=dyn_cal)

    # ── S3: Test-code retry at NUDGE temp ────────────────────────────────────
    text, ent4, t4 = gen_coder(coder_llm, coder_prompt_errors(task, fail), base, temp=nudge)
    calls += 1; elapsed += t4
    code = m.extract_code(text)
    p, tot, fail = test_and_track(code, "S3_errors_nudge", "error_messages+nudge",
                                  temp=nudge, entropy=ent4)
    if p == tot:
        return _record(coder_config, task, repeat, "S3_errors_nudge", stages, calls, elapsed,
                       best_code, best_passed, total_tests, flip_source, best_per_test, dyn_cal=dyn_cal)

    # ── S4: Architect trace → coder at BASELINE temp ─────────────────────────
    # Signal 2: capture architect entropy, compute tail length
    arch_text, arch_stats, at = gen_arch(arch_llm, arch_prompt_trace(task), ARCH_TRACE_PRESET)
    calls += 1; elapsed += at
    last_arch_stats = arch_stats
    last_trace = arch_text
    tail_len = compute_tail_length(arch_stats)
    text, ent5, t5 = gen_coder(coder_llm, coder_prompt_trace(task, arch_text, tail_len), base)
    calls += 1; elapsed += t5
    code = m.extract_code(text)
    p, tot, fail = test_and_track(code, "S4_trace_baseline", "arch_trace",
                                  temp=base["temp"], arch_len=len(arch_text),
                                  arch_entropy=arch_stats, arch_tail=tail_len, entropy=ent5)
    if p == tot:
        return _record(coder_config, task, repeat, "S4_trace_baseline", stages, calls, elapsed,
                       best_code, best_passed, total_tests, flip_source, best_per_test, dyn_cal=dyn_cal)

    # ── S5: Architect trace → coder at NUDGE temp ────────────────────────────
    text, ent6, t6 = gen_coder(coder_llm, coder_prompt_trace(task, arch_text, tail_len), base, temp=nudge)
    calls += 1; elapsed += t6
    code = m.extract_code(text)
    p, tot, fail = test_and_track(code, "S5_trace_nudge", "arch_trace+nudge",
                                  temp=nudge, arch_len=len(arch_text),
                                  arch_tail=tail_len, entropy=ent6)
    if p == tot:
        return _record(coder_config, task, repeat, "S5_trace_nudge", stages, calls, elapsed,
                       best_code, best_passed, total_tests, flip_source, best_per_test, dyn_cal=dyn_cal)

    # ── S6: Bounce-back: errors + trace + prev code → coder at nudge ─────────
    text, ent7, t7 = gen_coder(coder_llm, coder_prompt_bounce(task, code, fail, arch_text),
                               base, temp=nudge)
    calls += 1; elapsed += t7
    code = m.extract_code(text)
    p, tot, fail = test_and_track(code, "S6_bounce", "errors+trace+bounce",
                                  temp=nudge, entropy=ent7)
    if p == tot:
        return _record(coder_config, task, repeat, "S6_bounce", stages, calls, elapsed,
                       best_code, best_passed, total_tests, flip_source, best_per_test, dyn_cal=dyn_cal)

    # ── S7: Re-analysis: architect sees new errors → new trace → coder ───────
    arch_text2, arch_stats2, at2 = gen_arch(arch_llm, arch_prompt_reanalyze(task, code, fail, arch_text),
                                            ARCH_TRACE_PRESET)
    calls += 1; elapsed += at2
    last_trace = arch_text2
    tail_len2 = compute_tail_length(arch_stats2)
    text, ent8, t8 = gen_coder(coder_llm, coder_prompt_trace(task, arch_text2, tail_len2), base, temp=nudge)
    calls += 1; elapsed += t8
    code = m.extract_code(text)
    p, tot, fail = test_and_track(code, "S7_reanalyze", "reanalysis",
                                  temp=nudge, arch_len=len(arch_text2),
                                  arch_entropy=arch_stats2, arch_tail=tail_len2, entropy=ent8)
    if p == tot:
        return _record(coder_config, task, repeat, "S7_reanalyze", stages, calls, elapsed,
                       best_code, best_passed, total_tests, flip_source, best_per_test, dyn_cal=dyn_cal)

    # ── SR LOOP (incremental — patches BEST code so far) ─────────────────────
    # S8: Coder generates SR at baseline temp (no architect — control)
    fail_text = "\n".join(f"  - {f}" for f in fail[:5])
    sr_text, sr_ent, sr_t = gen_coder(coder_llm, coder_prompt_sr(task, best_code, fail_text), base)
    calls += 1; elapsed += sr_t
    search, replace = parse_sr(sr_text)
    sr_valid = search is not None
    sr_applied = False; p9 = 0; tot9 = total_tests
    sr_code9 = best_code
    if sr_valid:
        sr_code9, sr_applied = apply_sr(best_code, search, replace)
        if sr_applied:
            with tempfile.TemporaryDirectory() as td:
                p9, tot9, fail9, pt9 = run_tests(sr_code9, task, td)
            if p9 > best_passed:
                best_code = sr_code9; best_passed = p9; best_per_test = pt9
                if p9 == total_tests:
                    flip_source = "sr_coder_no_arch"
    stages.append({"stage": "S8_sr_coder_no_arch", "passed": p9, "total": tot9,
                   "failure_mode": classify_failure(sr_code9, fail),
                   "intervention": "sr_coder_no_arch",
                   "sr_valid": sr_valid, "sr_applied": sr_applied,
                   "sr_search": (search or "")[:200], "sr_replace": (replace or "")[:200],
                   "per_test": [{"name": n, "ok": ok, "detail": d} for n, ok, d in (pt9 if sr_applied else [])],
                   "entropy": sr_ent})
    if p9 == tot9 and sr_applied:
        return _record(coder_config, task, repeat, "S8_sr_coder_no_arch", stages, calls, elapsed,
                       best_code, best_passed, total_tests, flip_source, best_per_test, dyn_cal=dyn_cal)

    # S9: Coder generates SR at nudge temp (temp sweep)
    sr_text2, sr_ent2, sr_t2 = gen_coder(coder_llm, coder_prompt_sr(task, best_code, fail_text),
                                         base, temp=nudge)
    calls += 1; elapsed += sr_t2
    search2, replace2 = parse_sr(sr_text2)
    sr_valid2 = search2 is not None; sr_applied2 = False; p10 = 0; tot10 = total_tests
    sr_code10 = best_code
    if sr_valid2:
        sr_code10, sr_applied2 = apply_sr(best_code, search2, replace2)
        if sr_applied2:
            with tempfile.TemporaryDirectory() as td:
                p10, tot10, fail10, pt10 = run_tests(sr_code10, task, td)
            if p10 > best_passed:
                best_code = sr_code10; best_passed = p10; best_per_test = pt10
                if p10 == total_tests:
                    flip_source = "sr_coder_nudge"
    stages.append({"stage": "S9_sr_coder_nudge", "passed": p10, "total": tot10,
                   "failure_mode": classify_failure(sr_code10, fail),
                   "intervention": "sr_coder+nudge",
                   "sr_valid": sr_valid2, "sr_applied": sr_applied2,
                   "sr_search": (search2 or "")[:200], "sr_replace": (replace2 or "")[:200],
                   "per_test": [{"name": n, "ok": ok, "detail": d} for n, ok, d in (pt10 if sr_applied2 else [])],
                   "temp": nudge, "entropy": sr_ent2})
    if p10 == tot10 and sr_applied2:
        return _record(coder_config, task, repeat, "S9_sr_coder_nudge", stages, calls, elapsed,
                       best_code, best_passed, total_tests, flip_source, best_per_test, dyn_cal=dyn_cal)

    # S10: Architect bug analysis → coder generates SR (architect guidance)
    bug_text, bug_stats, bt = gen_arch(arch_llm, arch_prompt_bug(task, best_code, fail), ARCH_TRACE_PRESET)
    calls += 1; elapsed += bt
    sr_text3, sr_ent3, sr_t3 = gen_coder(coder_llm, coder_prompt_sr(task, best_code, bug_text), base)
    calls += 1; elapsed += sr_t3
    search3, replace3 = parse_sr(sr_text3)
    sr_valid3 = search3 is not None; sr_applied3 = False; p11 = 0; tot11 = total_tests
    sr_code11 = best_code
    if sr_valid3:
        sr_code11, sr_applied3 = apply_sr(best_code, search3, replace3)
        if sr_applied3:
            with tempfile.TemporaryDirectory() as td:
                p11, tot11, fail11, pt11 = run_tests(sr_code11, task, td)
            if p11 > best_passed:
                best_code = sr_code11; best_passed = p11; best_per_test = pt11
                if p11 == total_tests:
                    flip_source = "sr_arch_guided"
    stages.append({"stage": "S10_sr_arch_guided", "passed": p11, "total": tot11,
                   "failure_mode": classify_failure(sr_code11, fail),
                   "intervention": "sr_arch_guided",
                   "sr_valid": sr_valid3, "sr_applied": sr_applied3,
                   "sr_search": (search3 or "")[:200], "sr_replace": (replace3 or "")[:200],
                   "per_test": [{"name": n, "ok": ok, "detail": d} for n, ok, d in (pt11 if sr_applied3 else [])],
                   "arch_entropy": bug_stats, "entropy": sr_ent3})
    if p11 == tot11 and sr_applied3:
        return _record(coder_config, task, repeat, "S10_sr_arch_guided", stages, calls, elapsed,
                       best_code, best_passed, total_tests, flip_source, best_per_test, dyn_cal=dyn_cal)

    # S11-S14: Architect generates SR directly at 4 configs
    for arch_label in ["thinking", "halfway", "coding", "instruct"]:
        arch_preset = ARCH_PRESETS[arch_label]
        sr_arch_text, sr_arch_stats, sr_arch_t = gen_arch(arch_llm, arch_prompt_sr(task, best_code, fail), arch_preset)
        calls += 1; elapsed += sr_arch_t
        search_a, replace_a = parse_sr(sr_arch_text)
        sr_valid_a = search_a is not None; sr_applied_a = False
        p_a = 0; tot_a = total_tests; sr_code_a = best_code
        if sr_valid_a:
            sr_code_a, sr_applied_a = apply_sr(best_code, search_a, replace_a)
            if sr_applied_a:
                with tempfile.TemporaryDirectory() as td:
                    p_a, tot_a, fail_a, pt_a = run_tests(sr_code_a, task, td)
                if p_a > best_passed:
                    best_code = sr_code_a; best_passed = p_a; best_per_test = pt_a
                    if p_a == total_tests:
                        flip_source = f"sr_arch_{arch_label}"
        stage_num = 11 + ["thinking", "halfway", "coding", "instruct"].index(arch_label)
        stages.append({"stage": f"S{stage_num}_sr_arch_{arch_label}", "passed": p_a, "total": tot_a,
                       "failure_mode": classify_failure(sr_code_a, fail),
                       "intervention": f"sr_arch_{arch_label}",
                       "sr_valid": sr_valid_a, "sr_applied": sr_applied_a,
                       "sr_search": (search_a or "")[:200], "sr_replace": (replace_a or "")[:200],
                       "per_test": [{"name": n, "ok": ok, "detail": d} for n, ok, d in (pt_a if sr_applied_a else [])],
                       "arch_config": arch_label, "arch_entropy": sr_arch_stats})
        if p_a == tot_a and sr_applied_a:
            return _record(coder_config, task, repeat, f"S{stage_num}_sr_arch_{arch_label}",
                          stages, calls, elapsed, best_code, best_passed, total_tests,
                          flip_source, best_per_test)

    # ── All stages failed ────────────────────────────────────────────────────
    return _record(coder_config, task, repeat, "failed", stages, calls, elapsed,
                   best_code, best_passed, total_tests, flip_source, best_per_test, dyn_cal=dyn_cal)

def _record(coder_config, task, repeat, final_stage, stages, calls, elapsed,
            best_code, best_passed, total_tests, flip_source, best_per_test,
            dyn_cal=None):
    rec = {
        "coder": coder_config["label"],
        "coder_temp": coder_config["preset"]["temp"],
        "coder_nudge": coder_config["nudge_temp"],
        "spike_threshold": coder_config["spike_threshold"],
        "threshold_source": coder_config.get("threshold_source", "unknown"),
        "calibrated_spike": coder_config.get("calibrated_spike", None),
        "calibrated_plateau": coder_config.get("calibrated_plateau", None),
        "entropy_direction": coder_config.get("entropy_direction", "unknown"),
        "calibration_data": coder_config.get("calibration_data", []),
        "task": task["id"],
        "repeat": repeat,
        "final_stage": final_stage,
        "passed": best_passed,
        "total": total_tests,
        "ok": best_passed == total_tests,
        "calls": calls,
        "elapsed": elapsed,
        "flip_source": flip_source,
        "stages": stages,
        "per_test": [{"name": n, "ok": ok, "detail": d} for n, ok, d in best_per_test],
        "code": best_code,  # FULL code, not truncated
    }
    if dyn_cal:
        rec["dynamic_calibration"] = {
            "signal": dyn_cal.best_signal,
            "direction": dyn_cal.best_direction,
            "threshold": dyn_cal.best_threshold,
            "separation": dyn_cal.best_separation,
            "n_samples": len(dyn_cal.samples),
            "recalibrated": dyn_cal.recalibrated,
            "all_signals": dyn_cal.all_signals if hasattr(dyn_cal, 'all_signals') else [],
        }
    return rec

# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70, flush=True)
    print("FINAL COMBINED TEST v2", flush=True)
    print(f"  2 coders x {len(m.TASKS)} tasks x {N_REPEATS} repeats x 2 conditions (spike on/off)", flush=True)
    print(f"  Pipeline: S0-S7 (full regen) -> S8-S14 (SR loop, incremental)", flush=True)
    print(f"  Tests: syntax-gated, traceback-checked, message-verified", flush=True)
    print(f"  Signal 2: architect entropy -> tail-length optimization", flush=True)
    print(f"  Entropy direction: auto-discovered per model", flush=True)
    print(f"  Flip matrix: tracks which intervention turned wrong->right", flush=True)
    print("=" * 70, flush=True)

    existing = []
    if os.path.exists(OUT):
        with open(OUT, encoding='utf-8') as f:
            for line in f:
                try: existing.append(json.loads(line))
                except: pass
    done_keys = {(r['coder'], r['task'], r['repeat'], r.get('spike_on', True))
                 for r in existing}
    all_results = list(existing)

    # Load architect
    arch_path = os.path.join(os.environ.get("CALIBRATION_KIT_MODEL_DIR", os.getcwd()), ARCHITECT["file"])
    if not os.path.exists(arch_path):
        print(f"  FATAL: Architect not found: {arch_path}", flush=True)
        return
    print(f"\n  Loading architect: {ARCHITECT['file']}...", flush=True)
    t0 = time.time()
    arch_llm = m.load_model(arch_path, "chatml")
    print(f"  Loaded in {time.time()-t0:.1f}s", flush=True)
    sp.setup_model_entropy(arch_llm, ARCH_TRACE_PRESET, "architect")

    for cc in CODERS:
        coder_path = os.path.join(os.environ.get("CALIBRATION_KIT_MODEL_DIR", os.getcwd()), cc["file"])
        if not os.path.exists(coder_path):
            print(f"\n  SKIP {cc['label']}: not found", flush=True)
            continue

        print(f"\n{'='*60}", flush=True)
        print(f"  Coder: {cc['label']}", flush=True)
        print(f"  Baseline: temp={cc['preset']['temp']} top_p={cc['preset']['top_p']} "
              f"top_k={cc['preset']['top_k']} pp={cc['preset']['presence_penalty']}", flush=True)
        print(f"  Nudge temp: {cc['nudge_temp']}", flush=True)
        print(f"{'='*60}", flush=True)

        print(f"  Loading...", flush=True)
        t0 = time.time()
        coder_llm = m.load_model(coder_path, cc["fmt"])
        print(f"  Loaded in {time.time()-t0:.1f}s", flush=True)

        # Calibration with medium tasks + entropy direction discovery
        original_threshold = cc["spike_threshold"]
        struggle_base, spike_thresh, plateau_thresh, entropy_dir, cal_data = (
            sp.setup_model_entropy(coder_llm, cc["preset"], cc["label"]))
        threshold_source = "config_default"
        if spike_thresh >= 0.5 and spike_thresh <= original_threshold:
            cc["spike_threshold"] = spike_thresh
            threshold_source = "calibrated"
        elif spike_thresh < 0.5:
            print(f"  [calibration degenerated] spike_thresh={spike_thresh:.4f} "
                  f"too low, keeping config default={original_threshold}", flush=True)
        else:
            print(f"  [calibration] spike_thresh={spike_thresh:.4f} > config default={original_threshold}, "
                  f"keeping config default", flush=True)
        print(f"  [entropy] spike={cc['spike_threshold']} ({threshold_source}) "
              f"plateau={plateau_thresh} direction={entropy_dir}", flush=True)
        cc["threshold_source"] = threshold_source
        cc["calibrated_spike"] = spike_thresh
        cc["calibrated_plateau"] = plateau_thresh
        cc["entropy_direction"] = entropy_dir
        cc["calibration_data"] = cal_data

        # Dynamic calibrator: learns from actual task results which signal
        # predicts wrongness for THIS model on THESE tasks
        dyn_cal = DynamicCalibrator()

        # Run both conditions: spike detection ON and OFF
        for spike_on in [True, False]:
            cond_label = "spike_on" if spike_on else "spike_off"
            print(f"\n  --- Condition: {cond_label} ---", flush=True)

            for task in m.TASKS:
                for rep in range(N_REPEATS):
                    key = (cc["label"], task["id"], rep, spike_on)
                    if key in done_keys:
                        ex = next((r for r in existing if r['coder']==cc['label']
                                   and r['task']==task['id'] and r['repeat']==rep
                                   and r.get('spike_on', True) == spike_on), None)
                        if ex:
                            print(f"    {task['id']:<12} r{rep}: {ex['passed']}/{ex['total']} "
                                  f"via {ex['final_stage']} (SKIP)", flush=True)
                        continue

                    rec = solve(coder_llm, cc, arch_llm, task, rep,
                                spike_detection_on=spike_on, dyn_cal=dyn_cal)
                    rec["spike_on"] = spike_on
                    all_results.append(rec)
                    with open(OUT, 'a', encoding='utf-8') as f:
                        f.write(json.dumps(rec) + '\n')

                    status = "SOLVED" if rec["ok"] else f"{rec['passed']}/{rec['total']}"
                    flip = f" flip={rec['flip_source']}" if rec["flip_source"] else ""
                    print(f"    {task['id']:<12} r{rep}: {status:<10} via {rec['final_stage']}"
                          f" ({rec['calls']} calls, {rec['elapsed']:.1f}s){flip}", flush=True)

                    # Feed result to dynamic calibrator
                    s0 = next((s for s in rec.get('stages', []) if s['stage'] == 'S0_initial'), None)
                    if s0 and s0.get('entropy'):
                        dyn_cal.add_sample(s0['entropy'], rec['ok'])

                    # Re-calibrate after every 5 completed tasks
                    if len(dyn_cal.samples) % 5 == 0 and len(dyn_cal.samples) >= 4:
                        result = dyn_cal.recalibrate()
                        if result:
                            sig, direction, thresh, sep = result
                            all_sigs = ", ".join(
                                f"{s['signal']}:{s['separation']:.2f}"
                                for s in dyn_cal.all_signals[:3])
                            print(f"    [dynamic-cal] {cc['label']}: "
                                  f"best={sig}({sep:.2f}) all=[{all_sigs}] "
                                  f"({len(dyn_cal.samples)} samples)", flush=True)
                        elif dyn_cal.recalibrated and dyn_cal.best_signal is None:
                            print(f"    [dynamic-cal] {cc['label']}: no usable signal "
                                  f"({len(dyn_cal.samples)} samples)", flush=True)

        del coder_llm; gc.collect(); time.sleep(2)

    del arch_llm; gc.collect()

    # ─── Summary ─────────────────────────────────────────────────────────────
    print(f"\n{'='*70}", flush=True)
    print("SUMMARY v2", flush=True)
    print(f"{'='*70}", flush=True)

    for cc in CODERS:
        cl = cc["label"]
        for spike_on in [True, False]:
            cond = "spike_on" if spike_on else "spike_off"
            recs = [r for r in all_results if r['coder']==cl and r.get('spike_on', True) == spike_on]
            if not recs: continue
            solved = sum(1 for r in recs if r['ok'])
            print(f"\n  {cl} ({cond}): {solved}/{len(recs)} solved ({100*solved/len(recs):.0f}%)", flush=True)

            # Stage breakdown
            stage_counts = {}
            for r in recs:
                if r['ok']:
                    stage_counts[r['final_stage']] = stage_counts.get(r['final_stage'], 0) + 1
            if stage_counts:
                print(f"    Solved by stage:", flush=True)
                for s in sorted(stage_counts.keys()):
                    print(f"      {s}: {stage_counts[s]}", flush=True)

            # Flip matrix
            flips = {}
            for r in recs:
                if r.get('flip_source'):
                    flips[r['flip_source']] = flips.get(r['flip_source'], 0) + 1
            if flips:
                print(f"    Flip matrix (wrong->right):", flush=True)
                for f, c in sorted(flips.items(), key=lambda x: -x[1]):
                    print(f"      {f}: {c}", flush=True)

            # SR stats
            sr_stages = [r for r in recs if any('sr_' in s.get('stage','') for s in r.get('stages',[]))]
            if sr_stages:
                print(f"    SR loop stats:", flush=True)
                for sname in ["S8_sr_coder_no_arch","S9_sr_coder_nudge","S10_sr_arch_guided",
                              "S11_sr_arch_thinking","S12_sr_arch_halfway","S13_sr_arch_coding",
                              "S14_sr_arch_instruct"]:
                    stage_recs = [s for r in sr_stages for s in r['stages'] if s.get('stage')==sname]
                    if stage_recs:
                        valid = sum(1 for s in stage_recs if s.get('sr_valid'))
                        applied = sum(1 for s in stage_recs if s.get('sr_applied'))
                        solved_s = sum(1 for s in stage_recs if s.get('passed',0)==s.get('total',0))
                        print(f"      {sname}: valid={valid}/{len(stage_recs)} "
                              f"applied={applied}/{len(stage_recs)} solved={solved_s}/{len(stage_recs)}", flush=True)

        # Compare spike on vs off
        on_recs = [r for r in all_results if r['coder']==cl and r.get('spike_on', True)]
        off_recs = [r for r in all_results if r['coder']==cl and not r.get('spike_on', True)]
        if on_recs and off_recs:
            on_solved = sum(1 for r in on_recs if r['ok'])
            off_solved = sum(1 for r in off_recs if r['ok'])
            print(f"\n  {cl} spike detection: ON={on_solved}/{len(on_recs)} OFF={off_solved}/{len(off_recs)}", flush=True)

        # Entropy direction
        print(f"  {cl} entropy direction: {cc.get('entropy_direction', 'unknown')}", flush=True)

    # Per-task
    print(f"\n  Per-task:", flush=True)
    for task in m.TASKS:
        tid = task["id"]
        line = f"    {tid}:"
        for cc in CODERS:
            for spike_on in [True, False]:
                cond = "on" if spike_on else "off"
                recs = [r for r in all_results if r['coder']==cc["label"] and r['task']==tid
                        and r.get('spike_on', True) == spike_on]
                if recs:
                    s = sum(1 for r in recs if r['ok'])
                    line += f"  {cc['label']}({cond})={s}/{len(recs)}"
        print(line, flush=True)

    print(f"\n  Results saved to {OUT}", flush=True)

if __name__ == "__main__":
    main()
