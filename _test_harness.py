# -*- coding: utf-8 -*-
"""Test harness — modular test bundles the pipeline can call as needed.

Tests are grouped into bundles so the pipeline can run targeted checks:
  - syntax:   cheap syntax check (no subprocess needed)
  - happy:     does the code work on valid input?
  - errors:    does it handle errors gracefully (no traceback)?
  - edge:      edge cases (empty input, missing columns, etc.)
  - all:       every test (full verification)

Each bundle returns:
  (passed, total, failures, per_test)
  where per_test = [(name, ok, detail), ...]

The pipeline can use this to:
  1. Run syntax first (cheap gate — skip everything if it fails)
  2. Run happy path to see if the code works at all
  3. Run error tests to see if error handling is the issue
  4. Run only failing tests after a patch (targeted verification)
  5. Run all tests for final verification
"""
import sys, os, json, tempfile, subprocess, ast

try:
    import _sandbox
    _SANDBOX_AVAILABLE = True
except ImportError:
    _SANDBOX_AVAILABLE = False

# ─── Bundle definitions ─────────────────────────────────────────────────────
# Each task's tests are classified into bundles.
# This is task-specific because different tasks test different things.

BUNDLES = {
    "filter": {
        "syntax":   [],  # syntax check is always done separately
        "happy":    ["correct_filtering"],
        "errors":   ["missing_file", "missing_column"],
        "edge":     ["empty_result"],
        "all":      ["correct_filtering", "missing_file", "missing_column", "empty_result"],
    },
    "report": {
        "syntax":   [],
        "happy":    ["correct_grouping_sum"],
        "errors":   ["missing_file"],
        "edge":     ["empty_input"],
        "all":      ["correct_grouping_sum", "missing_file", "empty_input"],
    },
    "cache": {
        "syntax":   [],
        "happy":    ["set_get_roundtrip"],
        "errors":   ["get_missing"],
        "edge":     ["delete"],
        "all":      ["set_get_roundtrip", "get_missing", "delete"],
    },
    "validator": {
        "syntax":   [],
        "happy":    ["valid_data"],
        "errors":   ["missing_field", "missing_input"],
        "edge":     [],
        "all":      ["valid_data", "missing_field", "missing_input"],
    },
    "pipeline": {
        "syntax":   [],
        "happy":    ["upper_mode"],
        "errors":   [],
        "edge":     ["trim_mode", "reverse_mode", "empty_input"],
        "all":      ["upper_mode", "trim_mode", "reverse_mode", "empty_input"],
    },
}


def syntax_check(code):
    """Cheap syntax gate — no subprocess needed.
    Returns (ok, error_msg)."""
    try:
        compile(code, '<wiring>', 'exec')
        return True, ""
    except SyntaxError as e:
        return False, f"SYNTAX ERROR: {e}"


def run_bundle(code, task, bundle_name, tmpdir=None, sandbox=True):
    """Run a specific bundle of tests for a task.

    Args:
        code: the generated wiring code
        task: task dict from _multifile_assembly.TASKS
        bundle_name: "syntax", "happy", "errors", "edge", "all", or a list of test names
        tmpdir: optional temp dir (created if not provided)
        sandbox: if True, prepend sandbox prelude to model's generated code.
            The sandbox blocks network, subprocess, ctypes, and writes outside
            tmpdir in the model's code. See _sandbox.py for limitations.
            Set to False only if you understand the risks.

    Returns:
        (passed, total, failures, per_test)
        per_test = [(name, ok, detail), ...]
    """
    # Syntax gate first — if it fails, everything fails
    ok, err = syntax_check(code)
    if not ok:
        task_id = task["id"]
        if bundle_name == "syntax":
            return 0, 1, [err], [("syntax", False, err)]
        # For non-syntax bundles, get the test names
        if isinstance(bundle_name, str):
            test_names = BUNDLES.get(task_id, {}).get(bundle_name, [])
        else:
            test_names = bundle_name
        total = len(test_names) if test_names else 1
        return 0, total, [err] * total, [(name, False, err) for name in test_names]

    # Resolve bundle to test names
    task_id = task["id"]
    if bundle_name == "syntax":
        return 1, 1, [], [("syntax", True, "")]

    if isinstance(bundle_name, str):
        test_names = BUNDLES.get(task_id, {}).get(bundle_name, [])
    elif isinstance(bundle_name, list):
        test_names = bundle_name
    else:
        test_names = BUNDLES.get(task_id, {}).get("all", [])

    if not test_names:
        return 0, 0, [], []

    # Filter task tests to only the requested bundle
    selected_tests = [(name, code) for name, code in task["tests"] if name in test_names]
    
    own_tmpdir = tmpdir is None
    if own_tmpdir:
        tmpdir = tempfile.mkdtemp()

    try:
        # Write sibling files
        for sib in task["siblings"]:
            with open(os.path.join(tmpdir, sib["filename"]), "w", encoding="utf-8") as f:
                f.write(sib["source"])
        # Write wiring file (with sandbox prelude if enabled)
        if sandbox and _SANDBOX_AVAILABLE:
            code = _sandbox.get_prelude(tmpdir) + code
        with open(os.path.join(tmpdir, task["wiring_file"]), "w", encoding="utf-8") as f:
            f.write(code)

        passed = 0
        total = len(selected_tests)
        failures = []
        per_test = []

        # Batch all tests in this bundle into one subprocess.
        # One interpreter startup instead of N. Each test still creates
        # its own temp dir and subprocess-runs the wiring file individually
        # — just orchestrated from one parent process instead of N harness
        # subprocesses.
        wn = task["wiring_file"]

        # Write each test to its own file (avoids string escaping issues)
        test_files = []
        for test_name, test_code in selected_tests:
            tc = test_code.replace(f"'{wn}'", f"os.path.join(r'{tmpdir}', '{wn}')"
                                  ).replace(f'"{wn}"', f"os.path.join(r'{tmpdir}', '{wn}')")
            full = f"import sys, os, json, csv, tempfile, subprocess\nsys.path.insert(0, r'{tmpdir}')\n{tc}\n"
            test_file = os.path.join(tmpdir, f"_test_{test_name}.py")
            with open(test_file, "w", encoding="utf-8") as f:
                f.write(full)
            test_files.append((test_name, test_file))

        # Write a batch runner that exec()s each test file in sequence
        batch_lines = [
            "import sys, os, json, runpy",
            f"sys.path.insert(0, r'{tmpdir}')",
            "_results = []",
        ]
        for test_name, test_file in test_files:
            batch_lines.append(f"try:")
            batch_lines.append(f"    runpy.run_path(r'{test_file}', run_name='__main__')")
            batch_lines.append(f"    _results.append([{test_name!r}, True, ''])")
            batch_lines.append(f"except Exception as _e:")
            batch_lines.append(f"    _results.append([{test_name!r}, False, str(_e)[:150]])")
        batch_lines.append("print('BATCH_RESULTS:' + json.dumps(_results))")
        batch_source = "\n".join(batch_lines)

        batch_file = os.path.join(tmpdir, "_test_batch.py")
        with open(batch_file, "w", encoding="utf-8") as f:
            f.write(batch_source)

        try:
            # Timeout scales with test count — each test may subprocess-run
            # the wiring file with its own 10s timeout, plus overhead.
            batch_timeout = max(15, 15 * len(selected_tests))
            r = subprocess.run([sys.executable, batch_file], capture_output=True,
                             text=True, timeout=batch_timeout, cwd=tmpdir)
            # Parse batch results
            results_parsed = False
            for line in r.stdout.splitlines():
                if line.startswith("BATCH_RESULTS:"):
                    try:
                        batch_results = json.loads(line[len("BATCH_RESULTS:"):])
                        for name, ok, detail in batch_results:
                            if ok:
                                passed += 1
                                per_test.append((name, True, ""))
                            else:
                                failures.append(f"{name}: {detail}")
                                per_test.append((name, False, detail))
                        results_parsed = True
                    except (json.JSONDecodeError, ValueError):
                        pass
            if not results_parsed:
                # Batch runner crashed before printing results — treat all as failed
                out = (r.stdout.strip() or r.stderr.strip())[:200]
                for test_name, _ in selected_tests:
                    failures.append(f"{test_name}: BATCH_ERROR: {out}")
                    per_test.append((test_name, False, f"BATCH_ERROR: {out}"))
        except subprocess.TimeoutExpired:
            for test_name, _ in selected_tests:
                failures.append(f"{test_name}: TIMEOUT")
                per_test.append((test_name, False, "TIMEOUT"))
        except Exception as e:
            for test_name, _ in selected_tests:
                failures.append(f"{test_name}: {e}")
                per_test.append((test_name, False, str(e)))

        return passed, total, failures, per_test
    finally:
        if own_tmpdir:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)


def run_all(code, task, tmpdir=None, sandbox=True):
    """Run all tests for a task. Convenience wrapper."""
    return run_bundle(code, task, "all", tmpdir, sandbox=sandbox)


def run_failing(code, task, failing_test_names, tmpdir=None, sandbox=True):
    """Run only specific failing tests — for targeted verification after a patch."""
    return run_bundle(code, task, list(failing_test_names), tmpdir, sandbox=sandbox)


def classify_failures(per_test, task_id=None):
    """Classify which bundles the failures belong to.
    Returns dict: {bundle_name: [failing_test_names]}"""
    failing = [name for name, ok, _ in per_test if not ok]
    result = {}
    for name in failing:
        for task_key, bundles in BUNDLES.items():
            if task_id and task_key != task_id:
                continue
            for bundle_name, test_list in bundles.items():
                if name in test_list:
                    result.setdefault(bundle_name, []).append(name)
    return result


def failure_summary(per_test):
    """Human-readable summary of what's failing and why.
    Useful for feeding back to the model."""
    lines = []
    for name, ok, detail in per_test:
        if not ok:
            lines.append(f"  - {name}: {detail[:120]}")
    if not lines:
        return "All tests passed."
    return "Test failures:\n" + "\n".join(lines)


def get_test_hints(task_id):
    """Get human-readable description of what each bundle tests.
    Useful for prompt construction."""
    hints = {
        "filter": {
            "happy": "correctly filters CSV rows and outputs JSON",
            "errors": "handles missing input file (exit 1, no traceback) and missing column (nonzero exit, no traceback)",
            "edge": "returns empty JSON list [] when no rows match",
        },
        "report": {
            "happy": "correctly groups records and sums values per group",
            "errors": "handles missing input file (exit 1, no traceback)",
            "edge": "returns empty dict {} for empty input",
        },
        "cache": {
            "happy": "set then get returns the same value",
            "errors": "get on missing key prints 'Key not found' and exits 1 (no traceback)",
            "edge": "delete removes the key so subsequent get fails",
        },
        "validator": {
            "happy": "valid data exits 0 and creates output file",
            "errors": "missing field exits 1 and writes errors to output; missing input exits nonzero (no traceback)",
            "edge": "",
        },
        "pipeline": {
            "happy": "upper mode converts to uppercase",
            "errors": "",
            "edge": "trim and reverse modes work; empty input exits 0",
        },
    }
    return hints.get(task_id, {})
