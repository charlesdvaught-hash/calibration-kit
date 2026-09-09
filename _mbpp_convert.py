#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert MBPP (Mostly Basic Python Problems) tasks to the calibration
kit's task format.

MBPP format (sanitized):
    task_id: int
    prompt: "Write a function to ..."
    code: "def func_name(...):\n    ..."
    test_imports: ["import math", ...]
    test_list: ["assert func_name(args) == expected", ...]

MBPP format (full):
    task_id: int
    text: "Write a function to ..."
    code: "R = 3\r\nC = 3\r\ndef min_cost(...):\n    ..."
    test_list: ["assert func_name(args) == expected", ...]
    test_setup_code: ""  (usually empty)
    challenge_test_list: [...]  (harder tests, often empty)

Kit format:
    id: "mbpp_1"
    filename: "mbpp_1.py"
    func_name: "min_cost"
    desc: "Write a function to find the minimum cost path..."
    tests: [("min_cost([[1,2,3],[4,5,6],[7,8,9]], 2, 2)", "8"), ...]
    reference: "def min_cost(...):\n    ..."

The conversion:
  1. Extract the description from the `text`/`prompt` field
  2. Extract the function name from `code` via AST parsing
  3. Parse each assert in `test_list` into (expr, expected) pairs
  4. For asserts without == (bare asserts), use (expr, "True")
  5. Strip setup code from `code` that isn't part of the function
     (module-level constants like R=3, C=3 are kept in the reference
     so they're available via `from mod import *`)

Run `python _mbpp_convert.py` to download MBPP, generate
_mbpp_tasks.json, and validate every task against its solution.
"""
import ast
import json
import os
import re
import subprocess
import sys
import tempfile

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError, OSError):
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT = os.path.join(HERE, "_mbpp_tasks.json")
DATA_DIR = os.path.join(HERE, "_mbpp_data")


def download_mbpp():
    """Download the MBPP sanitized dataset from HuggingFace."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: huggingface datasets not installed.", file=sys.stderr)
        print("Run: pip install datasets", file=sys.stderr)
        sys.exit(1)

    print("Downloading MBPP sanitized dataset from HuggingFace...", flush=True)
    ds = load_dataset("google-research-datasets/mbpp", "sanitized",
                      cache_dir=DATA_DIR)
    # sanitized has: source_file, task_id, prompt, code, test_imports, test_list
    # All in the 'test' split (427 examples)
    split = ds.get("test") or ds[list(ds.keys())[0]]
    print(f"  Loaded {len(split)} tasks from sanitized split", flush=True)
    return split


def extract_function_name(code):
    """Get the first function name from the code via AST."""
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return node.name
    except SyntaxError:
        pass
    m = re.search(r'def\s+(\w+)\s*\(', code)
    return m.group(1) if m else None


def parse_assert(assert_str):
    """Parse a single assert statement into (expr, expected) pair.

    Handles:
      assert func(args) == expected  -> (func(args), repr_of_expected)
      assert func(args) != expected  -> (func(args) != expected, True)
      assert func(args)              -> (func(args), True)
      assert func(args) in [...]     -> (func(args) in [...], True)
      assert func(args) is None      -> (func(args) is None, True)

    Returns (expr, expected) or None if unparseable.
    """
    s = assert_str.strip()
    if not s.startswith("assert "):
        return None
    s = s[len("assert "):].strip()
    # Remove trailing message: assert X, "msg"
    # (MBPP usually doesn't have these, but handle it)
    # We need to be careful: the message could contain commas inside strings.
    # Use AST to parse the assert body.

    try:
        tree = ast.parse(s, mode='eval')
        expr = tree.body

        # assert X == Y
        if (isinstance(expr, ast.Compare)
                and len(expr.ops) == 1
                and isinstance(expr.ops[0], ast.Eq)
                and len(expr.comparators) == 1):
            left = ast.unparse(expr.left)
            right = ast.unparse(expr.comparators[0])
            return (left, right)

        # assert X != Y -> (X != Y, True)
        if (isinstance(expr, ast.Compare)
                and len(expr.ops) == 1
                and isinstance(expr.ops[0], ast.NotEq)
                and len(expr.comparators) == 1):
            left = ast.unparse(expr.left)
            right = ast.unparse(expr.comparators[0])
            return (f"{left} != {right}", "True")

        # assert X in Y -> (X in Y, True)
        if (isinstance(expr, ast.Compare)
                and len(expr.ops) == 1
                and isinstance(expr.ops[0], ast.In)
                and len(expr.comparators) == 1):
            left = ast.unparse(expr.left)
            right = ast.unparse(expr.comparators[0])
            return (f"{left} in {right}", "True")

        # assert X not in Y -> (X not in Y, True)
        if (isinstance(expr, ast.Compare)
                and len(expr.ops) == 1
                and isinstance(expr.ops[0], ast.NotIn)
                and len(expr.comparators) == 1):
            left = ast.unparse(expr.left)
            right = ast.unparse(expr.comparators[0])
            return (f"{left} not in {right}", "True")

        # assert X is None -> (X is None, True)
        if (isinstance(expr, ast.Compare)
                and len(expr.ops) == 1
                and isinstance(expr.ops[0], ast.Is)
                and len(expr.comparators) == 1):
            left = ast.unparse(expr.left)
            right = ast.unparse(expr.comparators[0])
            return (f"{left} is {right}", "True")

        # assert X is not None -> (X is not None, True)
        if (isinstance(expr, ast.Compare)
                and len(expr.ops) == 1
                and isinstance(expr.ops[0], ast.IsNot)
                and len(expr.comparators) == 1):
            left = ast.unparse(expr.left)
            right = ast.unparse(expr.comparators[0])
            return (f"{left} is not {right}", "True")

        # assert X > Y, assert X < Y, etc. -> (X op Y, True)
        if isinstance(expr, ast.Compare):
            full = ast.unparse(expr)
            return (full, "True")

        # assert func(args) -> (func(args), True)
        if isinstance(expr, (ast.Call, ast.Name, ast.Attribute)):
            return (ast.unparse(expr), "True")

        # Any other expression: (expr, True)
        return (ast.unparse(expr), "True")

    except SyntaxError:
        return None
    except Exception:
        return None


def strip_setup_code(code, func_name):
    """Keep the full code as reference.

    MBPP solutions sometimes have module-level constants (R=3, C=3) before
    the function definition. The kit's test runner does `from mod import *`
    so these constants are available in the test namespace. We keep the
    full code as the reference.
    """
    return code.strip()


def convert_mbpp(split):
    """Convert all MBPP tasks to the kit's format."""
    tasks = []
    skipped = 0

    for i in range(len(split)):
        row = split[i]
        task_id = row['task_id']
        # sanitized uses 'prompt', full uses 'text'
        desc = row.get('prompt') or row.get('text') or ""
        code = row['code']
        test_list = row.get('test_list') or []
        test_imports = row.get('test_imports') or []

        kit_id = f"mbpp_{task_id}"

        # Extract function name
        func_name = extract_function_name(code)
        if not func_name:
            skipped += 1
            continue

        # Parse tests
        tests = []
        for assert_str in test_list:
            parsed = parse_assert(assert_str)
            if parsed is None:
                skipped += 1
                break
            tests.append(parsed)

        if not tests:
            skipped += 1
            continue

        # Build reference (full code, including any module-level setup)
        reference = strip_setup_code(code, func_name)

        # Prepend test imports to the reference so they're available
        # via `from mod import *`
        if test_imports:
            reference = "\n".join(test_imports) + "\n" + reference

        task = {
            "id": kit_id,
            "filename": f"{kit_id}.py",
            "func_name": func_name,
            "desc": desc.strip(),
            "tests": tests,
            "reference": reference,
            "source": "mbpp",
            "mbpp_task_id": task_id,
        }
        tasks.append(task)

    return tasks, skipped


def validate_task(task):
    """Run the task's reference implementation against its tests.
    Returns (passed, total, failures)."""
    import _arch_skel_hard as h
    with tempfile.TemporaryDirectory() as td:
        passed, total, failures = h.test_function_code(
            task["reference"], task, td)
    return passed, total, failures


def estimate_difficulty(task):
    """Rough difficulty estimate for sorting.
    Higher = harder. Based on code length and test count."""
    code_len = len(task["reference"])
    n_tests = len(task["tests"])
    # Also count branches/loops in the reference as complexity signals
    complexity = 0
    try:
        tree = ast.parse(task["reference"])
        for node in ast.walk(tree):
            if isinstance(node, (ast.If, ast.For, ast.While,
                                 ast.Try, ast.With)):
                complexity += 1
    except SyntaxError:
        complexity = 5
    return code_len + n_tests * 50 + complexity * 100


def main():
    split = download_mbpp()

    print("\nConverting MBPP tasks to kit format...", flush=True)
    tasks, skipped = convert_mbpp(split)
    print(f"Converted: {len(tasks)} tasks, skipped: {skipped}", flush=True)

    # Validate against canonical solutions
    print("\nValidating against canonical solutions...", flush=True)
    valid = []
    invalid = 0
    for task in tasks:
        passed, total, failures = validate_task(task)
        if passed == total:
            valid.append(task)
        else:
            invalid += 1
            if invalid <= 10:
                print(f"  FAIL {task['id']}: {passed}/{total} - "
                      f"{failures[:2]}", flush=True)

    print(f"\nValidation: {len(valid)}/{len(tasks)} tasks pass with "
          f"canonical solution", flush=True)
    if invalid:
        print(f"  ({invalid} tasks have solutions that fail their own tests "
              f"— excluded)", flush=True)

    # Sort by difficulty (easiest first)
    valid.sort(key=estimate_difficulty)

    # Write output
    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump(valid, f, indent=2, ensure_ascii=False)
    print(f"\nWritten {len(valid)} tasks to {OUTPUT}", flush=True)

    # Summary
    total_tests = sum(len(t["tests"]) for t in valid)
    print(f"\nSummary: {len(valid)} tasks, {total_tests} total test cases")
    print(f"Difficulty range: {estimate_difficulty(valid[0])} (easiest) "
          f"to {estimate_difficulty(valid[-1])} (hardest)")

    return valid


if __name__ == "__main__":
    main()
