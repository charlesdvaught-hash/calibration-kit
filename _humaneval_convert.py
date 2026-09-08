#!/usr/bin/env python3
"""Convert HumanEval tasks to the calibration kit's task format.

HumanEval format:
    task_id: "HumanEval/0"
    prompt: "from typing import List\n\ndef has_close_elements(...):\n    ..."
    canonical_solution: "    return ..."
    test: "def check(candidate):\n    assert candidate(...) == ...\n"
    entry_point: "has_close_elements"

Kit format:
    id: "humaneval_0"
    filename: "humaneval_0.py"
    func_name: "has_close_elements"
    desc: "Given a list of floating point numbers..."
    tests: [("has_close_elements([1.0, 2.0, 3.0], 0.5)", "True"), ...]
    reference: "from typing import List\n\ndef has_close_elements(...):\n    ..."

The conversion:
  1. Extract the docstring from the prompt as `desc`
  2. Use prompt + canonical_solution as `reference`
  3. Parse the check function's asserts into (expr, expected) pairs
  4. For asserts with setup code, wrap the entire check function as one test

Run `python _humaneval_convert.py` to generate _humaneval_tasks.json and
validate every task against its canonical solution.
"""
import ast
import json
import os
import re
import subprocess
import sys
import tempfile

try:
    import pandas as pd
except ImportError:
    print("pandas is required: pip install pandas pyarrow", file=sys.stderr)
    sys.exit(1)

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

HERE = os.path.dirname(os.path.abspath(__file__))
PARQUET = os.path.join(HERE, "_humaneval_data", "openai_humaneval",
                       "test-00000-of-00001.parquet")
OUTPUT = os.path.join(HERE, "_humaneval_tasks.json")


def extract_docstring(prompt):
    """Extract the docstring from a HumanEval prompt.

    The prompt is: [imports]\n\ndef func_name(...):\n    \"\"\"docstring\"\"\"
    We want just the docstring text, without the triple quotes or the
    function signature. If there's no docstring, use the full prompt."""
    try:
        tree = ast.parse(prompt)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if (node.body and isinstance(node.body[0], ast.Expr)
                        and isinstance(node.body[0].value, ast.Constant)
                        and isinstance(node.body[0].value.value, str)):
                    return node.body[0].value.value.strip()
    except SyntaxError:
        pass
    # Fallback: regex for triple-quoted strings
    m = re.search(r'"""(.*?)"""', prompt, re.DOTALL)
    if m:
        return m.group(1).strip()
    # Last resort: return the prompt minus imports
    return prompt.strip()


def extract_function_name(prompt):
    """Get the function name from the prompt."""
    try:
        tree = ast.parse(prompt)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return node.name
    except SyntaxError:
        pass
    m = re.search(r'def\s+(\w+)\s*\(', prompt)
    return m.group(1) if m else "unknown"


def extract_imports(prompt):
    """Get import statements from the prompt (needed for the reference)."""
    try:
        tree = ast.parse(prompt)
        imports = []
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imports.append(ast.get_source_segment(prompt, node))
        return "\n".join(imports)
    except SyntaxError:
        return ""


def replace_candidate(expr_src, entry_point):
    """Replace 'candidate' with the entry_point name in an expression string."""
    # AST-based replacement is safer than regex
    try:
        tree = ast.parse(expr_src, mode='eval')
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == "candidate":
                node.id = entry_point
        return ast.unparse(tree.body)
    except SyntaxError:
        # Fallback: word-boundary regex
        return re.sub(r'\bcandidate\b', entry_point, expr_src)


def convert_asserts(test_code, entry_point):
    """Convert a HumanEval check function's asserts to (expr, expected) pairs.

    Returns (tests, used_full_check). If used_full_check is True, the tests
    list contains a single entry that runs the entire check function —
    used when the asserts have setup code that can't be inlined."""
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return [], True

    func = tree.body[0] if tree.body else None
    if not isinstance(func, ast.FunctionDef):
        return [], True

    body = func.body
    # Strip trivial statements: comments (string constants), print calls, pass
    real_statements = []
    for stmt in body:
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Constant):
                continue  # docstring or comment
            if (isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Name)
                    and stmt.value.func.id == "print"):
                continue  # print statement
        real_statements.append(stmt)

    # Check if all remaining statements are asserts
    all_asserts = all(isinstance(s, ast.Assert) for s in real_statements)

    if all_asserts:
        # Convert each assert to (expr, expected)
        tests = []
        for stmt in real_statements:
            assert_stmt = stmt
            test = ast.unparse(assert_stmt.test)
            # Handle "assert X == Y" → (X, Y)
            # Handle "assert X" → (X, True)
            # Handle "assert X == Y, msg" → (X, Y) (ignore msg)
            try:
                test_tree = ast.parse(test, mode='eval')
                expr = test_tree.body
                if (isinstance(expr, ast.Compare)
                        and len(expr.ops) == 1
                        and isinstance(expr.ops[0], ast.Eq)
                        and len(expr.comparators) == 1):
                    left = ast.unparse(expr.left)
                    right = ast.unparse(expr.comparators[0])
                    left = replace_candidate(left, entry_point)
                    right = replace_candidate(right, entry_point)
                    tests.append((left, right))
                elif (isinstance(expr, ast.Compare)
                      and len(expr.ops) == 1
                      and isinstance(expr.ops[0], ast.Is)
                      and len(expr.comparators) == 1):
                    left = ast.unparse(expr.left)
                    right = ast.unparse(expr.comparators[0])
                    left = replace_candidate(left, entry_point)
                    right = replace_candidate(right, entry_point)
                    # "X is None" → (X is None, True)
                    tests.append((f"{left} is {right}", "True"))
                elif (isinstance(expr, ast.Compare)
                      and len(expr.ops) == 1
                      and isinstance(expr.ops[0], ast.IsNot)
                      and len(expr.comparators) == 1):
                    left = ast.unparse(expr.left)
                    right = ast.unparse(expr.comparators[0])
                    left = replace_candidate(left, entry_point)
                    right = replace_candidate(right, entry_point)
                    tests.append((f"{left} is not {right}", "True"))
                elif isinstance(expr, ast.Call) or isinstance(expr, ast.Name):
                    # "assert X" → (X, True)
                    replaced = replace_candidate(test, entry_point)
                    tests.append((replaced, "True"))
                else:
                    # Any other boolean expression
                    replaced = replace_candidate(test, entry_point)
                    tests.append((replaced, "True"))
            except Exception:
                # If we can't parse this assert, fall back to full check
                return [], True
        return tests, False
    else:
        # Has setup code — wrap the entire check function as one test
        return [], True


def make_full_check_test(test_code, entry_point, filename):
    """Create a single test that runs the entire check function.

    The test expression imports the module and runs check(entry_point).
    Since the kit's test runner does repr(eval(expr)) == repr(eval(expected)),
    we need an expression that returns True when all asserts pass."""
    # Replace 'candidate' with the entry_point in the check function
    modified = replace_candidate(test_code, entry_point)
    # The test runner evaluates: result = repr(eval(expr))
    # We need expr to be a single expression. Use exec inside a lambda.
    # Actually, the test runner does: result = repr(eval(expr))
    # We can't use multi-line code in eval. So we need a different approach.
    #
    # The test runner code is:
    #   test_code = runner + f"\nresult = repr({expr})\nexpected = repr({expected})\n..."
    #
    # We can make expr a function call that execs the check code:
    #   (lambda: (exec("def check(...):..."), check(entry_point))[-1])()
    # But exec inside eval is messy. Instead, we return a special marker
    # and the converter stores the full test code separately.
    #
    # Actually, the simplest approach: store the test as a code string
    # that will be exec'd, not eval'd. We mark it with a prefix.
    return ("__FULL_CHECK__", modified)


def build_reference(prompt, canonical_solution):
    """Combine the prompt and canonical solution into a complete function."""
    # The prompt ends with the function signature (and maybe a docstring)
    # The canonical solution is the indented body
    return prompt.rstrip() + "\n" + canonical_solution


def convert_humaneval():
    """Convert all HumanEval tasks to the kit's format."""
    df = pd.read_parquet(PARQUET)
    tasks = []
    skipped = 0

    for i in range(len(df)):
        row = df.iloc[i]
        task_id = row['task_id']  # "HumanEval/0"
        prompt = row['prompt']
        canonical = row['canonical_solution']
        test_code = row['test']
        entry_point = row['entry_point']

        # Numeric ID from "HumanEval/N"
        num = task_id.split('/')[-1]
        kit_id = f"humaneval_{num}"

        # Extract description from docstring
        desc = extract_docstring(prompt)
        if not desc:
            desc = f"Implement the function {entry_point} as described in the prompt."

        # Build reference (complete function)
        reference = build_reference(prompt, canonical)

        # Convert tests
        tests, used_full_check = convert_asserts(test_code, entry_point)

        if used_full_check:
            # Store the full check function as a special test
            full_test = make_full_check_test(test_code, entry_point,
                                             f"{kit_id}.py")
            tests = [full_test]

        if not tests:
            skipped += 1
            continue

        task = {
            "id": kit_id,
            "filename": f"{kit_id}.py",
            "func_name": entry_point,
            "desc": desc,
            "tests": tests,
            "reference": reference,
            "source": "humaneval",
            "humaneval_task_id": task_id,
            "has_full_check": used_full_check,
        }
        tasks.append(task)

    return tasks, skipped


def validate_task(task):
    """Run the task's reference implementation against its tests.
    Returns (passed, total, failures)."""
    ref = task["reference"]
    entry = task["func_name"]
    filename = task["filename"]
    mod = filename.replace(".py", "")

    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, filename)
        with open(fp, "w", encoding="utf-8") as f:
            f.write(ref)

        passed = 0
        total = len(task["tests"])
        failures = []

        for expr, expected in task["tests"]:
            if expr == "__FULL_CHECK__":
                # Run the full check function
                check_code = expected  # The modified check function
                runner = (f"import sys\n"
                          f"sys.path.insert(0, r'{td}')\n"
                          f"from {mod} import *\n"
                          f"{check_code}\n"
                          f"check({entry})\n"
                          f"print('PASS')\n")
                r = subprocess.run([sys.executable, "-c", runner],
                                   capture_output=True, text=True, timeout=10,
                                   cwd=td)
                if r.returncode == 0:
                    passed += 1
                else:
                    failures.append(f"full_check: {r.stderr.strip()[:150]}")
            else:
                runner = (f"import sys\n"
                          f"sys.path.insert(0, r'{td}')\n"
                          f"from {mod} import *\n")
                test_code = (runner + f"\nresult = repr({expr})\n"
                             f"expected = repr({expected})\n"
                             f"assert result == expected, "
                             f"f'got {{result}}, expected {{expected}}'\n"
                             f"print('PASS')\n")
                r = subprocess.run([sys.executable, "-c", test_code],
                                   capture_output=True, text=True, timeout=10,
                                   cwd=td)
                if r.returncode == 0:
                    passed += 1
                else:
                    failures.append(f"{expr}: {r.stderr.strip()[:150]}")

    return passed, total, failures


def main():
    if not os.path.exists(PARQUET):
        print(f"ERROR: HumanEval data not found at {PARQUET}", file=sys.stderr)
        print("Run: hf download openai/openai_humaneval --repo-type dataset "
              "--local-dir _humaneval_data", file=sys.stderr)
        sys.exit(1)

    print("Converting HumanEval tasks to kit format...", flush=True)
    tasks, skipped = convert_humaneval()
    print(f"Converted: {len(tasks)} tasks, skipped: {skipped}", flush=True)

    # Count test types
    full_check = sum(1 for t in tasks if t["has_full_check"])
    per_test = len(tasks) - full_check
    print(f"  Per-test granularity: {per_test}", flush=True)
    print(f"  Full-check (task-level): {full_check}", flush=True)

    # Validate against canonical solutions
    print("\nValidating against canonical solutions...", flush=True)
    ok = 0
    bad = 0
    for task in tasks:
        passed, total, failures = validate_task(task)
        if passed == total:
            ok += 1
        else:
            bad += 1
            print(f"  FAIL {task['id']}: {passed}/{total} - "
                  f"{failures[:2]}", flush=True)

    print(f"\nValidation: {ok}/{len(tasks)} tasks pass with canonical solution")
    if bad:
        print(f"WARNING: {bad} tasks have canonical solutions that fail "
              f"their own tests. These need investigation before use.")

    # Write output
    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2, ensure_ascii=False)
    print(f"\nWritten to {OUTPUT}")

    # Summary
    total_tests = sum(len(t["tests"]) for t in tasks)
    print(f"\nSummary: {len(tasks)} tasks, {total_tests} total test cases")


if __name__ == "__main__":
    main()
