# -*- coding: utf-8 -*-
"""Architect-skeleton variants on HARD single-function tasks.

Tests whether architect-made skeletons with different inline guidance
help coders solve genuinely difficult algorithmic problems.

Variants:
  A_plain   : architect writes plain skeleton (signature + pass), coder fills
  A_steps   : architect writes skeleton with inline step1/step2 notes, coder fills
  A_edges   : architect writes skeleton with inline edge-case warnings, coder fills
  A_trace   : architect writes thinking trace, coder writes full function from trace
  A_combo   : architect writes trace AND skeleton, coder gets both, fills skeleton
  A_save    : architect plain skeleton + "save complex parts for last" instruction

Hard tasks (from _hard_task_screening.py, genuinely sticky for 3-4B models):
  rle_decode, missing_ranges, merge_intervals, normalize_path

Reuses model loading + entropy capture from _solve_pipeline.
"""
import sys, os, json, tempfile, time, gc, re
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

OUT = os.path.join(BENCH, "_arch_skel_hard_results.jsonl")
N_REPEATS = 3

# ─── Hard tasks (single-function, eval-based testing) ───────────────────────

HARD_TASKS = [
    {
        "id": "rle_decode",
        "filename": "rle_decode.py",
        "func_name": "rle_decode",
        "desc": (
            "Build a Python module with a function rle_decode(s) that decodes a run-length encoded "
            "string. Letters are followed by an optional count (positive integer). "
            "rle_decode('a3b2') returns 'aaabb'. rle_decode('abc') returns 'abc'. "
            "rle_decode('') returns ''. Counts are only the digits immediately after a letter; "
            "a letter with no count means one occurrence."
        ),
        "tests": [
            ("rle_decode('a3b2')", "'aaabb'"),
            ("rle_decode('abc')", "'abc'"),
            ("rle_decode('')", "''"),
            ("rle_decode('a10')", "'aaaaaaaaaa'"),
            ("rle_decode('x1y2z')", "'xyyz'"),
        ],
    },
    {
        "id": "missing_ranges",
        "filename": "missing_ranges.py",
        "func_name": "find_missing_ranges",
        "desc": (
            "Build a Python module with a function find_missing_ranges(nums, lower, upper) that "
            "returns a list of strings representing the ranges of numbers missing from the sorted "
            "unique list nums within [lower, upper] inclusive. A single missing number is reported "
            "as 'x', a range as 'x->y'. nums is sorted ascending and contains unique values inside "
            "the bounds."
        ),
        "tests": [
            ("find_missing_ranges([0,1,3,50,75], 0, 99)", "['2','4->49','51->74','76->99']"),
            ("find_missing_ranges([], 1, 1)", "['1']"),
            ("find_missing_ranges([], 1, 3)", "['1->3']"),
            ("find_missing_ranges([1,2,3], 1, 3)", "[]"),
            ("find_missing_ranges([2], 1, 3)", "['1','3']"),
        ],
    },
    {
        "id": "merge_intervals",
        "filename": "merge_intervals.py",
        "func_name": "merge",
        "desc": (
            "Build a Python module with a function merge(intervals) that takes a list of "
            "[start, end] intervals and returns a new list of merged intervals covering the same "
            "ranges with no overlaps. Intervals may be unsorted. Empty list returns empty list. "
            "Touching intervals (e.g. [1,2] and [2,3]) should be merged."
        ),
        "tests": [
            ("merge([[1,3],[2,6],[8,10],[15,18]])", "[[1,6],[8,10],[15,18]]"),
            ("merge([[1,4],[4,5]])", "[[1,5]]"),
            ("merge([])", "[]"),
            ("merge([[1,4],[0,4]])", "[[0,4]]"),
            ("merge([[1,4],[2,3]])", "[[1,4]]"),
        ],
    },
    {
        "id": "normalize_path",
        "filename": "normalize_path.py",
        "func_name": "normalize",
        "desc": (
            "Build a Python module with a function normalize(path) that simplifies a Unix-style "
            "absolute path. '.' is ignored, '..' goes up one level (but never above root), "
            "multiple slashes collapse, and the result always starts with '/'. "
            "normalize('/a/./b/../../c/') returns '/c'. normalize('/../') returns '/'."
        ),
        "tests": [
            ("normalize('/a/./b/../../c/')", "'/c'"),
            ("normalize('/../')", "'/'"),
            ("normalize('/home//foo/')", "'/home/foo'"),
            ("normalize('/a/b/c/./../../d/')", "'/a/d'"),
            ("normalize('/')", "'/'"),
        ],
    },
]

# The four tasks above are the original bank. The rest live in _task_bank.py,
# which also carries a reference implementation per task and a validator --
# run `python _task_bank.py` to prove every expected value is correct.
#
# Why the bank is large: at temperature 0 a model is deterministic, so one task
# yields exactly one independent observation and --repeats only duplicates it.
# The task count IS the sample size for every statistic the kit reports.
try:
    import _task_bank as _tb
    HARD_TASKS = HARD_TASKS + _tb.FUNCTION_TASKS
except ImportError:  # bank absent -- run on the original four
    pass


# ─── Testing (eval-based) ───────────────────────────────────────────────────

def test_function_code(code, task, tmpdir):
    """Write code to file, import, run eval tests. Returns (passed, total, failures).

    Supports two test formats:
      1. (expr, expected) — eval-based: repr(eval(expr)) == repr(eval(expected))
      2. ("__FULL_CHECK__", check_code) — exec-based: runs the check function
         (used by HumanEval tasks whose tests have setup code that can't be
         inlined into a single eval expression). The check_code is exec'd in
         a namespace where the module is already imported; if it completes
         without an AssertionError, the test passes.
    """
    fp = os.path.join(tmpdir, task["filename"])
    if _SANDBOX_AVAILABLE:
        code = _sandbox.get_prelude(tmpdir) + code
    with open(fp, "w", encoding="utf-8") as f:
        f.write(code)
    mod = task["filename"].replace(".py", "")
    runner = f"import sys\nsys.path.insert(0,r'{tmpdir}')\nfrom {mod} import *\n"
    passed = 0
    total = len(task["tests"])
    failures = []
    for expr, expected in task["tests"]:
        if expr == "__FULL_CHECK__":
            # Exec-based test: run the check function, pass if no assertion fails
            test_code = (runner + "\n" + expected
                         + f"\ncheck({task['func_name']})\nprint('PASS')\n")
            try:
                r = subprocess.run([sys.executable, "-c", test_code],
                                   capture_output=True, text=True, timeout=30,
                                   cwd=tmpdir)
            except subprocess.TimeoutExpired:
                # A hung test (e.g. an infinite loop in the generated code)
                # must fail the test, not crash the whole calibration run.
                failures.append(f"{task.get('func_name', expr)}: TIMEOUT (30s)")
                continue
        else:
            test_code = runner + f"\nresult = repr({expr})\nexpected = repr({expected})\nassert result == expected, f'got {{result}}, expected {{expected}}'\nprint('PASS')\n"
            try:
                r = subprocess.run([sys.executable, "-c", test_code],
                                   capture_output=True, text=True, timeout=10,
                                   cwd=tmpdir)
            except subprocess.TimeoutExpired:
                failures.append(f"{expr}: TIMEOUT (10s)")
                continue
        if r.returncode == 0:
            passed += 1
        else:
            failures.append(f"{expr}: {r.stderr.strip()[:150]}")
    return passed, total, failures

import subprocess

# ─── Architect prompt builders (function-level) ─────────────────────────────

def arch_prompt_plain_skel(task):
    return (
        f"Task: {task['desc']}\n\n"
        f"Write ONLY the skeleton of {task['filename']}: the function signature with "
        f"correct parameters, a docstring, and 'pass' as the body. "
        f"Do not implement the logic yet. Output only the code in a python code block."
    )

def arch_prompt_step_skel(task):
    return (
        f"Task: {task['desc']}\n\n"
        f"Write the skeleton of {task['filename']}: the function signature with docstring. "
        f"INSIDE the function, put inline step comments showing the algorithm plan: "
        f"# Step 1: ... # Step 2: ... etc. Each step should be one logical operation. "
        f"Leave 'pass' at the end. Output only the code in a python code block."
    )

def arch_prompt_edge_skel(task):
    return (
        f"Task: {task['desc']}\n\n"
        f"Write the skeleton of {task['filename']}: the function signature with docstring. "
        f"INSIDE the function, put inline WARNING comments about edge cases: "
        f"# WARNING: <what could go wrong> for each edge case. "
        f"Think about: empty inputs, boundary values, single elements, off-by-one errors. "
        f"Leave 'pass' at the end. Output only the code in a python code block."
    )

def arch_prompt_trace(task):
    return (
        f"Task: {task['desc']}\n\n"
        f"Think through how you would implement this function. "
        f"Write your reasoning: what data structure to use, what to iterate over, "
        f"how to handle edge cases. Think step by step. "
        f"Do not write the code — just your reasoning."
    )

def arch_prompt_trace_plus_skel(task):
    return (
        f"Task: {task['desc']}\n\n"
        f"First, think through how you would implement this function (2-4 sentences). "
        f"Then, write the skeleton: function signature, docstring, 'pass'. "
        f"Put your reasoning BEFORE the code block, and the skeleton IN a python code block."
    )

# ─── Coder prompt builders ─────────────────────────────────────────────────

def fill_prompt_plain(task, skeleton, extra=""):
    base = (
        f"Task: {task['desc']}\n\n"
        f"Here is your skeleton for {task['filename']}:\n"
        f"```python\n{skeleton}\n```\n\n"
        f"Now implement the function. Replace 'pass' with the actual logic. "
        f"Output the COMPLETE file. Output only the code."
    )
    return base + f"\n\n{extra}" if extra else base

def coder_prompt_from_trace(task, trace):
    return (
        f"Task: {task['desc']}\n\n"
        f"Architect's reasoning:\n{trace.strip()}\n\n"
        f"Write {task['filename']}. Output only the code in a python code block."
    )

def coder_prompt_trace_plus_skel(task, trace, skeleton):
    return (
        f"Task: {task['desc']}\n\n"
        f"Architect's reasoning:\n{trace.strip()}\n\n"
        f"Here is the architect's skeleton:\n"
        f"```python\n{skeleton}\n```\n\n"
        f"Implement the function following the architect's reasoning. "
        f"Output the COMPLETE file. Output only the code."
    )

SAVE_COMPLEX_INSTR = (
    "IMPORTANT: Implement the simple parts first (the main loop, basic cases). "
    "Save the complex parts (edge cases, boundary conditions, empty inputs) for last. "
    "Fill in each part one at a time."
)

# ─── Variants ───────────────────────────────────────────────────────────────

VARIANTS = ["A_plain", "A_steps", "A_edges", "A_trace", "A_combo", "A_save"]

def run_variant(variant, coder_llm, coder_config, arch_llm, arch_config, task, repeat):
    preset = coder_config["preset"]
    arch_preset = arch_config["preset"]
    stages = []
    calls = 0
    total_elapsed = 0.0

    def _arch_gen(prompt):
        nonlocal calls, total_elapsed
        text, t = sp.gen_architect(arch_llm, prompt, arch_preset)
        calls += 1; total_elapsed += t
        return text, t

    if variant == "A_plain":
        text, t = _arch_gen(arch_prompt_plain_skel(task))
        skeleton = m.extract_code(text)
        stages.append({"stage": "arch_skel", "elapsed": t, "skel_len": len(skeleton)})
        coder_prompt = fill_prompt_plain(task, skeleton)

    elif variant == "A_steps":
        text, t = _arch_gen(arch_prompt_step_skel(task))
        skeleton = m.extract_code(text)
        stages.append({"stage": "arch_skel_steps", "elapsed": t, "skel_len": len(skeleton)})
        coder_prompt = fill_prompt_plain(task, skeleton)

    elif variant == "A_edges":
        text, t = _arch_gen(arch_prompt_edge_skel(task))
        skeleton = m.extract_code(text)
        stages.append({"stage": "arch_skel_edges", "elapsed": t, "skel_len": len(skeleton)})
        coder_prompt = fill_prompt_plain(task, skeleton)

    elif variant == "A_trace":
        text, t = _arch_gen(arch_prompt_trace(task))
        trace = text
        stages.append({"stage": "arch_trace", "elapsed": t, "trace_len": len(trace)})
        coder_prompt = coder_prompt_from_trace(task, trace)

    elif variant == "A_combo":
        text, t = _arch_gen(arch_prompt_trace_plus_skel(task))
        code_match = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
        if code_match:
            skeleton = code_match.group(1).strip()
            trace = text[:code_match.start()].strip()
        else:
            skeleton = m.extract_code(text)
            trace = text
        stages.append({"stage": "arch_trace+skel", "elapsed": t,
                       "trace_len": len(trace), "skel_len": len(skeleton)})
        coder_prompt = coder_prompt_trace_plus_skel(task, trace, skeleton)

    elif variant == "A_save":
        text, t = _arch_gen(arch_prompt_plain_skel(task))
        skeleton = m.extract_code(text)
        stages.append({"stage": "arch_skel", "elapsed": t, "skel_len": len(skeleton)})
        coder_prompt = fill_prompt_plain(task, skeleton, extra=SAVE_COMPLEX_INSTR)

    # Coder call
    coder_text, coder_ent, coder_t = sp.gen_with_trajectory(
        coder_llm, coder_prompt, preset, sp.CODER_SYS)
    calls += 1; total_elapsed += coder_t
    code = m.extract_code(coder_text)

    # Test
    with tempfile.TemporaryDirectory() as td:
        passed, total, failures = test_function_code(code, task, td)
    stages.append({"stage": "coder", "passed": passed, "total": total,
                   "entropy": coder_ent, "elapsed": coder_t, "failures": failures[:3]})

    return {
        "variant": variant, "coder": coder_config["label"],
        "task": task["id"], "repeat": repeat,
        "passed": passed, "total": total, "ok": passed == total,
        "calls": calls, "elapsed": total_elapsed,
        "stages": stages, "code": code[:3000],
    }

# ─── Main ───────────────────────────────────────────────────────────────────

def main():
    print("=" * 70, flush=True)
    print("ARCHITECT SKELETON VARIANTS — HARD TASKS", flush=True)
    print(f"  {len(VARIANTS)} variants x {len(sp.CODERS)} coders x {len(HARD_TASKS)} tasks x {N_REPEATS} repeats", flush=True)
    print(f"  Variants: {', '.join(VARIANTS)}", flush=True)
    print(f"  Tasks: {', '.join(t['id'] for t in HARD_TASKS)}", flush=True)
    print("=" * 70, flush=True)

    existing = []
    if os.path.exists(OUT):
        with open(OUT, encoding='utf-8') as f:
            for line in f:
                try: existing.append(json.loads(line))
                except: pass
    done_keys = {(r['variant'], r['coder'], r['task'], r['repeat']) for r in existing}
    all_results = list(existing)

    # Load architect once
    arch_path = os.path.join(os.environ.get("CALIBRATION_KIT_MODEL_DIR", os.getcwd()), sp.ARCHITECT["file"])
    print(f"\n  Loading architect: {sp.ARCHITECT['label']}...", flush=True)
    t0 = time.time()
    arch_llm = m.load_model(arch_path, sp.ARCHITECT["fmt"])
    print(f"  Loaded in {time.time()-t0:.1f}s", flush=True)

    # Build structural blacklist + calibrate for architect
    sp.setup_model_entropy(arch_llm, sp.ARCHITECT["preset"], label=sp.ARCHITECT["label"])

    for coder_config in sp.CODERS:
        coder_path = os.path.join(os.environ.get("CALIBRATION_KIT_MODEL_DIR", os.getcwd()), coder_config["file"])
        if not os.path.exists(coder_path):
            print(f"\n  SKIP {coder_config['label']}: not found", flush=True)
            continue

        print(f"\n{'='*60}", flush=True)
        print(f"  Coder: {coder_config['label']}", flush=True)
        print(f"{'='*60}", flush=True)

        print(f"  Loading...", flush=True)
        t0 = time.time()
        coder_llm = m.load_model(coder_path, coder_config["fmt"])
        print(f"  Loaded in {time.time()-t0:.1f}s", flush=True)

        # Build structural blacklist + calibrate thresholds for this coder
        struggle_base, spike_threshold, _plateau, _ed, _cd = sp.setup_model_entropy(
            coder_llm, coder_config["preset"], label=coder_config["label"])
        coder_config["struggle_base"] = struggle_base
        coder_config["spike_threshold"] = spike_threshold

        for variant in VARIANTS:
            print(f"\n  --- {variant} ---", flush=True)
            for task in HARD_TASKS:
                for rep in range(N_REPEATS):
                    key = (variant, coder_config["label"], task["id"], rep)
                    if key in done_keys:
                        print(f"    {task['id']:<18} r{rep}: SKIP", flush=True)
                        continue

                    t0 = time.time()
                    result = run_variant(variant, coder_llm, coder_config,
                                         arch_llm, sp.ARCHITECT, task, rep)

                    status = "SOLVED" if result["ok"] else f"{result['passed']}/{result['total']}"
                    ent = result["stages"][-1]["entropy"].get("max_entropy", 0) if result["stages"] else 0
                    print(f"    {task['id']:<18} r{rep}: {status:<8} calls={result['calls']} "
                          f"time={result['elapsed']:.1f}s max_ent={ent:.3f}", flush=True)

                    all_results.append(result)
                    with open(OUT, 'a', encoding='utf-8') as f:
                        f.write(json.dumps(result) + '\n')

        del coder_llm
        gc.collect()
        time.sleep(2)

    del arch_llm
    gc.collect()

    # ─── Summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*70}", flush=True)
    print("SUMMARY", flush=True)
    print(f"{'='*70}", flush=True)

    task_ids = [t["id"] for t in HARD_TASKS]
    coder_labels = [c["label"] for c in sp.CODERS]

    # Per-variant per-coder
    for variant in VARIANTS:
        print(f"\n  {variant}:", flush=True)
        header = f"    {'Coder':<22} " + " ".join(f"{t:>16}" for t in task_ids) + f" {'Total':>8} {'Calls':>6} {'Time':>7}"
        print(header, flush=True)
        print(f"    {'-'*22} " + " ".join(f"{'-'*16}" for _ in task_ids) + f" {'-'*8} {'-'*6} {'-'*7}", flush=True)
        for cl in coder_labels:
            cells = []
            tp = tt = tc = tm = 0
            for tid in task_ids:
                recs = [r for r in all_results if r["variant"] == variant and r["coder"] == cl and r["task"] == tid]
                p = sum(r["passed"] for r in recs)
                t = sum(r["total"] for r in recs)
                c = sum(r["calls"] for r in recs)
                tme = sum(r["elapsed"] for r in recs)
                tp += p; tt += t; tc += c; tm += tme
                cells.append(f"{p}/{t}" if t else "—")
            print(f"    {cl:<22} " + " ".join(f"{c:>16}" for c in cells) +
                  f" {tp}/{tt:>3} {tc:>6} {tm:>6.0f}s", flush=True)

    # Variant ranking
    print(f"\n  Variant ranking:", flush=True)
    print(f"    {'Variant':<12} {'Tests':>10} {'Solved':>8} {'Calls':>8} {'Time':>8}", flush=True)
    print(f"    {'-'*12} {'-'*10} {'-'*8} {'-'*8} {'-'*8}", flush=True)
    for variant in VARIANTS:
        recs = [r for r in all_results if r["variant"] == variant]
        p = sum(r["passed"] for r in recs)
        t = sum(r["total"] for r in recs)
        c = sum(r["calls"] for r in recs)
        tme = sum(r["elapsed"] for r in recs)
        solved = sum(1 for r in recs if r["ok"])
        print(f"    {variant:<12} {p:>4}/{t:<5} {solved:>8} {c:>8} {tme:>7.0f}s", flush=True)

    print(f"\n  Results saved to {OUT}", flush=True)

if __name__ == "__main__":
    main()
