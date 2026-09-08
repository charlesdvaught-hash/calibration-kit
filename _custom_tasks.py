# -*- coding: utf-8 -*-
"""_custom_tasks.py — load and validate a buyer's own calibration tasks.

WHY THIS EXISTS
---------------
The built-in bank is tuned to the "cusp of failure" region for small coding
models, but the most informative tasks for a deployment are the ones the
deployment actually runs. This module lets a buyer point the kit at their
own pass/fail function tasks (`calibrate.py run --tasks my_tasks.json`).

A custom task has the same schema as the built-in bank:

    {
      "id":        "unique_snake_name",
      "filename":  "module_name.py",
      "func_name": "function_the_tests_call",
      "desc":      "the prompt. Must fully determine behaviour: every edge "
                   "case a test checks has to be answerable from this text "
                   "alone. An ambiguous desc produces failures that measure "
                   "the prompt, not the model.",
      "tests":     [["expr", "expected_expr"], ...],
      "reference": "a known-good implementation (source string)"
    }

The file itself is either a list of task objects or an object with a
"tasks" list.

VALIDATION IS NOT OPTIONAL
--------------------------
Every expected value is proven against the task's own `reference` by running
it in the same sandboxed harness the pipeline uses. A wrong ground-truth
answer silently corrupts every downstream statistic, and that failure mode
is invisible without this check. `calibrate.py validate-tasks FILE` runs
the proof standalone before any GPU time is spent.

Custom tasks are FUNCTION tasks only in v1 — the multi-file assembly task
format is internal and not part of the buyer-facing schema.
"""

import ast
import json
import os
import tempfile

REQUIRED_FIELDS = ("id", "filename", "func_name", "desc", "tests", "reference")


class TaskFileError(ValueError):
    """Raised for any problem that makes a task file untrustworthy."""


def load_task_file(path, prove=True):
    """Load and validate a custom task file. Returns a list of task dicts.

    With prove=True (the default) every reference implementation is executed
    against its own tests in a temp dir — the same check `python
    _task_bank.py` performs on the built-in bank. A task file that fails
    validation is refused, not warned about: bad ground truth is worse than
    no tasks.
    """
    if not os.path.exists(path):
        raise TaskFileError(f"task file not found: {path}")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except ValueError as e:
        raise TaskFileError(f"{path} is not valid JSON: {e}")

    tasks = data.get("tasks") if isinstance(data, dict) else data
    if not isinstance(tasks, list) or not tasks:
        raise TaskFileError(f"{path}: expected a list of tasks or "
                            f'{{"tasks": [...]}}')

    seen = set()
    for i, t in enumerate(tasks):
        where = f"task #{i + 1} ({t.get('id', '?') if isinstance(t, dict) else '?'})"
        if not isinstance(t, dict):
            raise TaskFileError(f"{where}: task must be a JSON object")
        for fld in REQUIRED_FIELDS:
            if fld not in t:
                raise TaskFileError(f"{where}: missing required field '{fld}'")
        if t["id"] in seen:
            raise TaskFileError(f"{where}: duplicate id '{t['id']}'")
        seen.add(t["id"])
        if not str(t["filename"]).endswith(".py"):
            raise TaskFileError(f"{where}: filename must be a .py module name")
        if not isinstance(t["tests"], list) or not t["tests"]:
            raise TaskFileError(f"{where}: tests must be a non-empty list")
        for pair in t["tests"]:
            if not (isinstance(pair, (list, tuple)) and len(pair) == 2):
                raise TaskFileError(
                    f"{where}: each test must be [expr, expected_expr]")
        try:
            ast.parse(t["reference"])
        except SyntaxError as e:
            raise TaskFileError(f"{where}: reference does not compile: {e}")
        if t["func_name"] not in t["reference"]:
            raise TaskFileError(
                f"{where}: reference does not define '{t['func_name']}'")

    if prove:
        prove_tasks(tasks)
    return tasks


def prove_tasks(tasks, verbose=True):
    """Run every reference implementation against its own tests.

    Returns a list of (task_id, passed, total) and raises TaskFileError on
    the first task whose reference fails any of its tests — the file's
    expected values cannot be trusted.
    """
    import _arch_skel_hard as h
    results = []
    for t in tasks:
        with tempfile.TemporaryDirectory() as td:
            passed, total, failures = h.test_function_code(
                t["reference"], t, td)
        results.append((t["id"], passed, total))
        if verbose:
            status = "ok" if passed == total else "WRONG GROUND TRUTH"
            print(f"  {t['id']:<30} {passed}/{total} reference tests {status}",
                  flush=True)
        if passed != total:
            raise TaskFileError(
                f"task '{t['id']}': its own reference implementation fails "
                f"{total - passed} of {total} tests. First failure: "
                f"{failures[0] if failures else 'unknown'}. The expected "
                f"values in this task cannot be trusted — fix them before "
                f"calibrating on it.")
    return results
