# -*- coding: utf-8 -*-
"""Multi-file assembly benchmark — tests 6 prompt/context strategies for writing
glue code that imports from pre-written sibling modules.

Architecture:
  - 1 coder (Granite 4.1 3B — best coder from 33-model sweep, 88%)
  - 3 architects (VibeThinker-3B, Qwen3.5-text-4B, Qwen3.5-2B — top 3 from config sweep)
  - 5 multi-file tasks (2 sibling modules + 1 wiring file per task)
  - 6 conditions (control, A, B, C, D, E)
  - 3 repeats per condition per task

Conditions:
  control: coder one-shot, no sibling context
  A: architect writes natural-language prompt embedding interfaces
  B: pipeline pre-harvests interfaces, coder gets structured tool bundle
  C: architect sends thinking trace + pipeline attaches interfaces
  D: few-shot wiring example + harvested interfaces
  E: two-call split — skeleton first, then fill

Usage:
    python _multifile_assembly.py
"""
import sys, os, json, tempfile, subprocess, ast, re, gc, time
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

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BENCH_DIR)
DOWNLOADS = os.environ.get("CALIBRATION_KIT_MODEL_DIR", os.getcwd())
OUT = os.path.join(BENCH_DIR, "_multifile_assembly_results.jsonl")

N_REPEATS = 3

# ─── Models ─────────────────────────────────────────────────────────────────
CODER = {
    "file": "granite-4.1-3b-Q5_K_M.gguf", "label": "granite",
    "fmt": "chatml",
    "preset": {"temp": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "repeat_penalty": 1.0},
}

ARCHITECTS = [
    {"file": "VibeThinker-3B.Q8_0.gguf", "label": "vibethinker-3b",
     "fmt": "chatml",
     "preset": {"temp": 0.7, "top_p": 0.8, "top_k": 0, "min_p": 0.0, "repeat_penalty": 1.0}},
    {"file": "Qwen3.5-text-4B-Q5_K_M.gguf", "label": "qwen3.5-text-4b",
     "fmt": "chatml",
     "preset": {"temp": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.0}},
    {"file": "Qwen3.5-2B.Q5_K_M.gguf", "label": "qwen3.5-2b",
     "fmt": "chatml",
     "preset": {"temp": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.0}},
]

STOP = ["<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|end|>", "</s>", "Here"]

CODER_SYS = (
    "You are a Python Coder. Output ONLY the Python code in a ```python block. "
    "No prose. The code must be complete and runnable. Include the exact function/class names specified."
)

ARCHITECT_SYS = (
    "You are a Software Architect. You design how modules wire together. "
    "Be precise about which functions to call and in what order. "
    "Do not write the implementation code — describe the wiring."
)

# ─── Tasks ──────────────────────────────────────────────────────────────────
# Each task has:
#   id, wiring_file (the file the coder writes)
#   siblings: list of {filename, source, interfaces (human-readable description)}
#   task_desc: what the wiring file should do
#   tests: list of (description, test_code) — test_code is Python that runs in a
#          temp dir with all sibling files + the generated wiring file present.

TASKS = [
    # ── Task 1: run_filter.py ────────────────────────────────────────────────
    {
        "id": "filter",
        "wiring_file": "run_filter.py",
        "task_desc": (
            "Write a CLI tool that reads a CSV file, filters rows by a column value, "
            "and writes the matching rows as JSON. Accept args: --input <csv_path>, "
            "--column <name>, --value <val>, --output <json_path>. "
            "Print 'Filtered N rows' to stdout. "
            "Handle missing input file with a clear error message and exit code 1. "
            "Handle a column name that does not exist in the CSV the same way: "
            "a clear error message and a nonzero exit code, not a crash."
        ),
        "siblings": [
            {
                "filename": "csv_reader.py",
                "source": (
                    "import csv, json\n\n"
                    "def read_csv(path):\n"
                    "    with open(path, newline='', encoding='utf-8') as f:\n"
                    "        reader = csv.DictReader(f)\n"
                    "        return list(reader)\n\n"
                    "def write_json(rows, path):\n"
                    "    with open(path, 'w', encoding='utf-8') as f:\n"
                    "        json.dump(rows, f, indent=2)\n"
                ),
                "interfaces": "csv_reader.py: read_csv(path: str) -> list[dict], write_json(rows: list[dict], path: str) -> None",
            },
            {
                "filename": "filter_rows.py",
                "source": (
                    "def filter_by_column(rows, column, value):\n"
                    "    if rows and column not in rows[0]:\n"
                    "        raise KeyError(f'Column {column} not found')\n"
                    "    return [r for r in rows if r.get(column) == value]\n\n"
                    "def filter_by_predicate(rows, predicate):\n"
                    "    return [r for r in rows if predicate(r)]\n"
                ),
                "interfaces": "filter_rows.py: filter_by_column(rows: list[dict], column: str, value: str) -> list[dict], filter_by_predicate(rows: list[dict], predicate: callable) -> list[dict]",
            },
        ],
        "tests": [
            ("correct_filtering", _t_filter_correct := """
import subprocess, json, csv, os, tempfile
d = tempfile.mkdtemp()
csv_path = os.path.join(d, 'data.csv')
with open(csv_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['name', 'city'])
    w.writeheader()
    w.writerow({'name': 'Alice', 'city': 'NYC'})
    w.writerow({'name': 'Bob', 'city': 'LA'})
    w.writerow({'name': 'Carol', 'city': 'NYC'})
out_path = os.path.join(d, 'out.json')
r = subprocess.run([sys.executable, 'run_filter.py', '--input', csv_path, '--column', 'city', '--value', 'NYC', '--output', out_path],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
with open(out_path) as f:
    data = json.load(f)
assert len(data) == 2, f'expected 2 rows, got {len(data)}'
assert all(r['city'] == 'NYC' for r in data)
print('PASS')
"""),
            ("missing_file", _t_filter_missing := """
import subprocess, tempfile, os
d = tempfile.mkdtemp()
r = subprocess.run([sys.executable, 'run_filter.py', '--input', 'nope.csv', '--column', 'x', '--value', 'y', '--output', 'out.json'],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 1, f'expected exit 1, got {r.returncode}'
assert 'Traceback' not in r.stderr, f'crashed instead of handling error: {r.stderr[:200]}'
assert r.stderr.strip() or r.stdout.strip(), 'no error message printed'
print('PASS')
"""),
            ("missing_column", _t_filter_col := """
import subprocess, csv, tempfile, os
d = tempfile.mkdtemp()
csv_path = os.path.join(d, 'data.csv')
with open(csv_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['name'])
    w.writeheader()
    w.writerow({'name': 'Alice'})
r = subprocess.run([sys.executable, 'run_filter.py', '--input', csv_path, '--column', 'missing', '--value', 'x', '--output', os.path.join(d, 'o.json')],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode != 0, f'expected nonzero exit, got {r.returncode}'
assert 'Traceback' not in r.stderr, f'crashed instead of handling error: {r.stderr[:200]}'
print('PASS')
"""),
            ("empty_result", _t_filter_empty := """
import subprocess, csv, json, tempfile, os
d = tempfile.mkdtemp()
csv_path = os.path.join(d, 'data.csv')
with open(csv_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['name', 'city'])
    w.writeheader()
    w.writerow({'name': 'Alice', 'city': 'NYC'})
out_path = os.path.join(d, 'out.json')
r = subprocess.run([sys.executable, 'run_filter.py', '--input', csv_path, '--column', 'city', '--value', 'LA', '--output', out_path],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
with open(out_path) as f:
    data = json.load(f)
assert data == [], f'expected empty list, got {data}'
print('PASS')
"""),
        ],
    },

    # ── Task 2: run_report.py ────────────────────────────────────────────────
    {
        "id": "report",
        "wiring_file": "run_report.py",
        "task_desc": (
            "Write a CLI tool that loads records from a JSON file, groups them by a column, "
            "sums another column per group, and saves the report as JSON. "
            "The output JSON is a plain object mapping each group name to its "
            "sum — no wrapper keys — so an empty input file produces {}. "
            "Accept args: --input <json_path>, --group-by <column>, --sum <column>, --output <json_path>. "
            "Print 'Report saved with N groups' to stdout. "
            "Handle missing input file with exit code 1."
        ),
        "siblings": [
            {
                "filename": "data_loader.py",
                "source": (
                    "import json\n\n"
                    "def load_records(path):\n"
                    "    with open(path, encoding='utf-8') as f:\n"
                    "        return json.load(f)\n\n"
                    "def save_report(data, path):\n"
                    "    with open(path, 'w', encoding='utf-8') as f:\n"
                    "        json.dump(data, f, indent=2)\n"
                ),
                "interfaces": "data_loader.py: load_records(path: str) -> list[dict], save_report(data: dict, path: str) -> None",
            },
            {
                "filename": "aggregator.py",
                "source": (
                    "def sum_by_key(records, key):\n"
                    "    total = 0\n"
                    "    for r in records:\n"
                    "        total += r.get(key, 0)\n"
                    "    return total\n\n"
                    "def group_by(records, key):\n"
                    "    groups = {}\n"
                    "    for r in records:\n"
                    "        val = r.get(key, 'unknown')\n"
                    "        groups.setdefault(val, []).append(r)\n"
                    "    return groups\n"
                ),
                "interfaces": "aggregator.py: sum_by_key(records: list[dict], key: str) -> float, group_by(records: list[dict], key: str) -> dict[str, list[dict]]",
            },
        ],
        "tests": [
            ("correct_grouping_sum", """
import subprocess, json, tempfile, os
d = tempfile.mkdtemp()
inp = os.path.join(d, 'data.json')
json.dump([{'group': 'A', 'amount': 10}, {'group': 'A', 'amount': 20}, {'group': 'B', 'amount': 5}], open(inp, 'w'))
out = os.path.join(d, 'report.json')
r = subprocess.run([sys.executable, 'run_report.py', '--input', inp, '--group-by', 'group', '--sum', 'amount', '--output', out],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
data = json.load(open(out))
assert data.get('A') == 30, f'A should be 30, got {data.get("A")}'
assert data.get('B') == 5, f'B should be 5, got {data.get("B")}'
print('PASS')
"""),
            ("missing_file", """
import subprocess, tempfile, os
d = tempfile.mkdtemp()
r = subprocess.run([sys.executable, 'run_report.py', '--input', 'nope.json', '--group-by', 'x', '--sum', 'y', '--output', 'o.json'],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 1, f'expected exit 1, got {r.returncode}'
assert 'Traceback' not in r.stderr, f'crashed instead of handling error: {r.stderr[:200]}'
assert r.stderr.strip() or r.stdout.strip(), 'no error message printed'
print('PASS')
"""),
            ("empty_input", """
import subprocess, json, tempfile, os
d = tempfile.mkdtemp()
inp = os.path.join(d, 'data.json')
json.dump([], open(inp, 'w'))
out = os.path.join(d, 'report.json')
r = subprocess.run([sys.executable, 'run_report.py', '--input', inp, '--group-by', 'group', '--sum', 'amount', '--output', out],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
data = json.load(open(out))
assert data == {}, f'expected empty dict, got {data}'
print('PASS')
"""),
        ],
    },

    # ── Task 3: run_cache.py ─────────────────────────────────────────────────
    {
        "id": "cache",
        "wiring_file": "run_cache.py",
        "task_desc": (
            "Write a CLI key-value cache tool. Accept subcommands: "
            "--set key value, --get key, --delete key, --list. "
            "Values are serialized before storing and deserialized on retrieval. "
            "Print the result of --get and --list to stdout. "
            "If --get on a missing key, print 'Key not found' and exit 1."
        ),
        "siblings": [
            {
                "filename": "store.py",
                "source": (
                    "import json, os\n\n"
                    "_path = 'cache_store.json'\n\n"
                    "def _load():\n"
                    "    if os.path.exists(_path):\n"
                    "        with open(_path, encoding='utf-8') as f:\n"
                    "            return json.load(f)\n"
                    "    return {}\n\n"
                    "def _save(data):\n"
                    "    with open(_path, 'w', encoding='utf-8') as f:\n"
                    "        json.dump(data, f)\n\n"
                    "def get(key):\n"
                    "    return _load().get(key)\n\n"
                    "def set(key, value):\n"
                    "    data = _load()\n"
                    "    data[key] = value\n"
                    "    _save(data)\n\n"
                    "def delete(key):\n"
                    "    data = _load()\n"
                    "    if key in data:\n"
                    "        del data[key]\n"
                    "        _save(data)\n\n"
                    "def list_keys():\n"
                    "    return sorted(_load().keys())\n"
                ),
                "interfaces": "store.py: get(key: str) -> str|None, set(key: str, value: str) -> None, delete(key: str) -> None, list_keys() -> list[str]",
            },
            {
                "filename": "serializer.py",
                "source": (
                    "import json\n\n"
                    "def serialize(obj):\n"
                    "    return json.dumps(obj)\n\n"
                    "def deserialize(data):\n"
                    "    return json.loads(data)\n"
                ),
                "interfaces": "serializer.py: serialize(obj) -> str, deserialize(data: str) -> obj",
            },
        ],
        "tests": [
            ("set_get_roundtrip", """
import subprocess, sys, tempfile, os
d = tempfile.mkdtemp()
# set a value
r = subprocess.run([sys.executable, 'run_cache.py', '--set', 'mykey', 'myvalue'],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'set failed: {r.stderr}'
# get it back
r = subprocess.run([sys.executable, 'run_cache.py', '--get', 'mykey'],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'get failed: {r.stderr}'
assert 'myvalue' in r.stdout, f'expected myvalue in stdout, got {r.stdout}'
print('PASS')
"""),
            ("get_missing", """
import subprocess, sys, tempfile, os
d = tempfile.mkdtemp()
r = subprocess.run([sys.executable, 'run_cache.py', '--get', 'nonexistent'],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 1, f'expected exit 1, got {r.returncode}'
assert 'Traceback' not in r.stderr, f'crashed instead of handling error: {r.stderr[:200]}'
assert 'Key not found' in r.stdout or 'Key not found' in r.stderr, f'expected Key not found message, got stdout={r.stdout!r} stderr={r.stderr!r}'
print('PASS')
"""),
            ("delete", """
import subprocess, sys, tempfile, os
d = tempfile.mkdtemp()
r1 = subprocess.run([sys.executable, 'run_cache.py', '--set', 'k', 'v'], cwd=d, timeout=10, capture_output=True, text=True)
assert r1.returncode == 0, f'set failed: {r1.stderr}'
r2 = subprocess.run([sys.executable, 'run_cache.py', '--delete', 'k'], cwd=d, timeout=10, capture_output=True, text=True)
assert r2.returncode == 0, f'delete failed: {r2.stderr}'
r = subprocess.run([sys.executable, 'run_cache.py', '--get', 'k'],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 1, f'expected exit 1 after delete, got {r.returncode}'
assert 'Traceback' not in r.stderr, f'crashed on get after delete: {r.stderr[:200]}'
assert 'Key not found' in r.stdout or 'Key not found' in r.stderr, f'expected Key not found after delete, got stdout={r.stdout!r} stderr={r.stderr!r}'
print('PASS')
"""),
        ],
    },

    # ── Task 4: run_validator.py ─────────────────────────────────────────────
    {
        "id": "validator",
        "wiring_file": "run_validator.py",
        "task_desc": (
            "Write a CLI tool that loads a JSON file, validates it against a schema JSON file, "
            "and writes validation errors to an output file. "
            "Accept args: --input <json_path>, --schema <schema_path>, --output <error_path>. "
            "Exit 0 if valid, exit 1 if validation errors found. "
            "Always write the output file: the list of error strings, which is "
            "an empty list when the data is valid."
        ),
        "siblings": [
            {
                "filename": "schema.py",
                "source": (
                    "_TYPE_MAP = {'str': str, 'int': int, 'float': (int, float), "
                    "'bool': bool, 'list': list, 'dict': dict}\n\n"
                    "def validate(data, schema):\n"
                    "    errors = get_errors(data, schema)\n"
                    "    return len(errors) == 0\n\n"
                    "def get_errors(data, schema):\n"
                    "    errors = []\n"
                    "    for field, field_type in schema.items():\n"
                    "        if field not in data:\n"
                    "            errors.append(f'Missing required field: {field}')\n"
                    "        elif not isinstance(data[field], _TYPE_MAP.get(field_type, object)):\n"
                    "            errors.append(f'Field {field} has wrong type: expected {field_type}')\n"
                    "    return errors\n"
                ),
                "interfaces": "schema.py: validate(data: dict, schema: dict) -> bool, get_errors(data: dict, schema: dict) -> list[str]",
            },
            {
                "filename": "loader.py",
                "source": (
                    "import json\n\n"
                    "def load_json(path):\n"
                    "    with open(path, encoding='utf-8') as f:\n"
                    "        return json.load(f)\n\n"
                    "def save_json(data, path):\n"
                    "    with open(path, 'w', encoding='utf-8') as f:\n"
                    "        json.dump(data, f, indent=2)\n"
                ),
                "interfaces": "loader.py: load_json(path: str) -> dict, save_json(data, path: str) -> None",
            },
        ],
        "tests": [
            ("valid_data", """
import subprocess, json, tempfile, os
d = tempfile.mkdtemp()
inp = os.path.join(d, 'data.json')
json.dump({'name': 'Alice', 'age': 30}, open(inp, 'w'))
sch = os.path.join(d, 'schema.json')
json.dump({'name': 'str', 'age': 'int'}, open(sch, 'w'))
out = os.path.join(d, 'errors.json')
r = subprocess.run([sys.executable, 'run_validator.py', '--input', inp, '--schema', sch, '--output', out],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'expected exit 0, got {r.returncode}: {r.stderr}'
assert os.path.exists(out), f'output file {out} was not created on valid case'
print('PASS')
"""),
            ("missing_field", """
import subprocess, json, tempfile, os
d = tempfile.mkdtemp()
inp = os.path.join(d, 'data.json')
json.dump({'name': 'Alice'}, open(inp, 'w'))
sch = os.path.join(d, 'schema.json')
json.dump({'name': 'str', 'age': 'int'}, open(sch, 'w'))
out = os.path.join(d, 'errors.json')
r = subprocess.run([sys.executable, 'run_validator.py', '--input', inp, '--schema', sch, '--output', out],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 1, f'expected exit 1, got {r.returncode}'
assert 'Traceback' not in r.stderr, f'crashed instead of handling error: {r.stderr[:200]}'
errors = json.load(open(out))
assert any('age' in e for e in errors), f'expected age error, got {errors}'
print('PASS')
"""),
            ("missing_input", """
import subprocess, tempfile, os
d = tempfile.mkdtemp()
sch = os.path.join(d, 'schema.json')
import json; json.dump({}, open(sch, 'w'))
r = subprocess.run([sys.executable, 'run_validator.py', '--input', 'nope.json', '--schema', sch, '--output', os.path.join(d, 'e.json')],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode != 0, f'expected nonzero exit, got {r.returncode}'
assert 'Traceback' not in r.stderr, f'crashed instead of handling error: {r.stderr[:200]}'
print('PASS')
"""),
        ],
    },

    # ── Task 5: run_pipeline.py ──────────────────────────────────────────────
    {
        "id": "pipeline",
        "wiring_file": "run_pipeline.py",
        "task_desc": (
            "Write a CLI tool that reads lines from a file, transforms each line, "
            "and writes the result to an output file. "
            "Accept args: --input <path>, --output <path>, --mode <upper|trim|reverse>. "
            "Print 'Processed N lines' to stdout."
        ),
        "siblings": [
            {
                "filename": "reader.py",
                "source": (
                    "def read_lines(path):\n"
                    "    with open(path, encoding='utf-8') as f:\n"
                    "        return f.read().splitlines()\n\n"
                    "def write_lines(lines, path):\n"
                    "    with open(path, 'w', encoding='utf-8') as f:\n"
                    "        f.write('\\n'.join(lines) + '\\n')\n"
                ),
                "interfaces": "reader.py: read_lines(path: str) -> list[str], write_lines(lines: list[str], path: str) -> None",
            },
            {
                "filename": "transformer.py",
                "source": (
                    "def transform(line, mode):\n"
                    "    if mode == 'upper':\n"
                    "        return line.upper()\n"
                    "    elif mode == 'trim':\n"
                    "        return line.strip()\n"
                    "    elif mode == 'reverse':\n"
                    "        return line[::-1]\n"
                    "    return line\n"
                ),
                "interfaces": "transformer.py: transform(line: str, mode: str) -> str  (modes: 'upper', 'trim', 'reverse')",
            },
        ],
        "tests": [
            ("upper_mode", """
import subprocess, tempfile, os
d = tempfile.mkdtemp()
inp = os.path.join(d, 'in.txt')
open(inp, 'w').write('hello\\nworld\\n')
out = os.path.join(d, 'out.txt')
r = subprocess.run([sys.executable, 'run_pipeline.py', '--input', inp, '--output', out, '--mode', 'upper'],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
result = open(out).read()
assert 'HELLO' in result and 'WORLD' in result, f'expected uppercase, got {result}'
print('PASS')
"""),
            ("trim_mode", """
import subprocess, tempfile, os
d = tempfile.mkdtemp()
inp = os.path.join(d, 'in.txt')
open(inp, 'w').write('  hello  \\n  world  \\n')
out = os.path.join(d, 'out.txt')
r = subprocess.run([sys.executable, 'run_pipeline.py', '--input', inp, '--output', out, '--mode', 'trim'],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
result = open(out).read().splitlines()
assert result[0] == 'hello', f'expected trimmed, got {result}'
print('PASS')
"""),
            ("reverse_mode", """
import subprocess, tempfile, os
d = tempfile.mkdtemp()
inp = os.path.join(d, 'in.txt')
open(inp, 'w').write('abc\\ndef\\n')
out = os.path.join(d, 'out.txt')
r = subprocess.run([sys.executable, 'run_pipeline.py', '--input', inp, '--output', out, '--mode', 'reverse'],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
result = open(out).read().splitlines()
assert result[0] == 'cba', f'expected reversed, got {result}'
print('PASS')
"""),
            ("empty_input", """
import subprocess, tempfile, os
d = tempfile.mkdtemp()
inp = os.path.join(d, 'empty.txt')
open(inp, 'w').write('')
out = os.path.join(d, 'out.txt')
r = subprocess.run([sys.executable, 'run_pipeline.py', '--input', inp, '--output', out, '--mode', 'upper'],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
print('PASS')
"""),
        ],
    },

    # ── Task 6: run_merger.py — merge two sorted files with dedup ─────────────
    {
        "id": "merger",
        "wiring_file": "run_merger.py",
        "task_desc": (
            "Write a CLI tool that reads two sorted text files, merges them into one "
            "sorted output, removing duplicate lines. Accept args: --input1 <path>, "
            "--input2 <path>, --output <path>. Print 'Merged N lines' to stdout. "
            "If either input file is missing, print an error and exit 1."
        ),
        "siblings": [
            {
                "filename": "file_io.py",
                "source": (
                    "def read_lines(path):\n"
                    "    with open(path, encoding='utf-8') as f:\n"
                    "        return [line.rstrip('\\n') for line in f if line.strip()]\n\n"
                    "def write_lines(lines, path):\n"
                    "    with open(path, 'w', encoding='utf-8') as f:\n"
                    "    for line in lines:\n"
                    "        f.write(line + '\\n')\n"
                ),
                "interfaces": "file_io.py: read_lines(path: str) -> list[str], write_lines(lines: list[str], path: str) -> None",
            },
            {
                "filename": "merge_util.py",
                "source": (
                    "def merge_sorted(a, b):\n"
                    "    result = []\n"
                    "    i = j = 0\n"
                    "    while i < len(a) and j < len(b):\n"
                    "        if a[i] <= b[j]:\n"
                    "            if not result or result[-1] != a[i]:\n"
                    "                result.append(a[i])\n"
                    "            i += 1\n"
                    "        else:\n"
                    "            if not result or result[-1] != b[j]:\n"
                    "                result.append(b[j])\n"
                    "            j += 1\n"
                    "    for k in range(i, len(a)):\n"
                    "        if not result or result[-1] != a[k]:\n"
                    "            result.append(a[k])\n"
                    "    for k in range(j, len(b)):\n"
                    "        if not result or result[-1] != b[k]:\n"
                    "            result.append(b[k])\n"
                    "    return result\n"
                ),
                "interfaces": "merge_util.py: merge_sorted(a: list[str], b: list[str]) -> list[str]  (merges two sorted lists, removes duplicates)",
            },
        ],
        "tests": [
            ("correct_merge", """
import subprocess, tempfile, os
d = tempfile.mkdtemp()
f1 = os.path.join(d, 'a.txt')
f2 = os.path.join(d, 'b.txt')
open(f1, 'w').write('apple\\ncherry\\nelderberry\\n')
open(f2, 'w').write('banana\\ncherry\\nfig\\n')
out = os.path.join(d, 'out.txt')
r = subprocess.run([sys.executable, 'run_merger.py', '--input1', f1, '--input2', f2, '--output', out],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
result = open(out).read().splitlines()
assert result == ['apple', 'banana', 'cherry', 'elderberry', 'fig'], f'got {result}'
print('PASS')
"""),
            ("dedup_same_file", """
import subprocess, tempfile, os
d = tempfile.mkdtemp()
f1 = os.path.join(d, 'a.txt')
f2 = os.path.join(d, 'b.txt')
open(f1, 'w').write('a\\nb\\nc\\n')
open(f2, 'w').write('a\\nb\\nc\\n')
out = os.path.join(d, 'out.txt')
r = subprocess.run([sys.executable, 'run_merger.py', '--input1', f1, '--input2', f2, '--output', out],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
result = open(out).read().splitlines()
assert result == ['a', 'b', 'c'], f'duplicates not removed: {result}'
print('PASS')
"""),
            ("missing_file", """
import subprocess, tempfile, os
d = tempfile.mkdtemp()
f1 = os.path.join(d, 'a.txt')
open(f1, 'w').write('a\\n')
out = os.path.join(d, 'out.txt')
r = subprocess.run([sys.executable, 'run_merger.py', '--input1', f1, '--input2', 'nope.txt', '--output', out],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 1, f'expected exit 1, got {r.returncode}'
assert 'Traceback' not in r.stderr, f'crashed: {r.stderr[:200]}'
print('PASS')
"""),
        ],
    },

    # ── Task 7: run_counter.py — word frequency counter with stop words ───────
    {
        "id": "counter",
        "wiring_file": "run_counter.py",
        "task_desc": (
            "Write a CLI tool that counts word frequencies in a text file, "
            "excluding stop words. Accept args: --input <path>, --stop <path>, "
            "--output <json_path>. The stop words file has one word per line. "
            "Output a JSON object mapping word -> count, sorted by count descending. "
            "Print 'Counted N unique words' to stdout. Missing input → exit 1."
        ),
        "siblings": [
            {
                "filename": "text_proc.py",
                "source": (
                    "import re\n\n"
                    "def tokenize(text):\n"
                    "    return [w.lower() for w in re.findall(r'[a-zA-Z]+', text)]\n\n"
                    "def load_stopwords(path):\n"
                    "    with open(path, encoding='utf-8') as f:\n"
                    "        return set(line.strip().lower() for line in f if line.strip())\n"
                ),
                "interfaces": "text_proc.py: tokenize(text: str) -> list[str], load_stopwords(path: str) -> set[str]",
            },
            {
                "filename": "freq.py",
                "source": (
                    "from collections import Counter\n\n"
                    "def count_words(words, stopwords):\n"
                    "    filtered = [w for w in words if w not in stopwords]\n"
                    "    return Counter(filtered)\n\n"
                    "def sort_by_count(counter):\n"
                    "    return dict(sorted(counter.items(), key=lambda x: (-x[1], x[0])))\n"
                ),
                "interfaces": "freq.py: count_words(words: list[str], stopwords: set[str]) -> Counter, sort_by_count(counter: Counter) -> dict[str, int]",
            },
        ],
        "tests": [
            ("correct_count", """
import subprocess, json, tempfile, os
d = tempfile.mkdtemp()
inp = os.path.join(d, 'text.txt')
open(inp, 'w').write('the cat sat on the mat\\nthe dog sat too\\n')
stop = os.path.join(d, 'stop.txt')
open(stop, 'w').write('the\\non\\ntoo\\n')
out = os.path.join(d, 'out.json')
r = subprocess.run([sys.executable, 'run_counter.py', '--input', inp, '--stop', stop, '--output', out],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
data = json.load(open(out))
assert data.get('cat') == 1, f'cat should be 1, got {data.get("cat")}'
assert data.get('sat') == 2, f'sat should be 2, got {data.get("sat")}'
assert 'the' not in data, f'the should be filtered as stop word'
assert 'too' not in data, f'too should be filtered'
print('PASS')
"""),
            ("sorted_descending", """
import subprocess, json, tempfile, os
d = tempfile.mkdtemp()
inp = os.path.join(d, 'text.txt')
open(inp, 'w').write('apple apple apple banana banana cherry\\n')
stop = os.path.join(d, 'stop.txt')
open(stop, 'w').write('')
out = os.path.join(d, 'out.json')
r = subprocess.run([sys.executable, 'run_counter.py', '--input', inp, '--stop', stop, '--output', out],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
data = json.load(open(out))
keys = list(data.keys())
assert keys[0] == 'apple', f'first should be apple (3), got {keys[0]}'
assert keys[1] == 'banana', f'second should be banana (2), got {keys[1]}'
print('PASS')
"""),
            ("missing_input", """
import subprocess, tempfile, os
d = tempfile.mkdtemp()
stop = os.path.join(d, 'stop.txt')
open(stop, 'w').write('')
out = os.path.join(d, 'out.json')
r = subprocess.run([sys.executable, 'run_counter.py', '--input', 'nope.txt', '--stop', stop, '--output', out],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 1, f'expected exit 1, got {r.returncode}'
assert 'Traceback' not in r.stderr, f'crashed: {r.stderr[:200]}'
print('PASS')
"""),
        ],
    },

    # ── Task 8: run_scheduler.py — state machine for task scheduling ──────────
    {
        "id": "scheduler",
        "wiring_file": "run_scheduler.py",
        "task_desc": (
            "Write a CLI tool that processes a list of tasks from a JSON file and "
            "outputs their execution schedule. Each task has: id, priority (1-3), "
            "depends_on (list of task ids). Output a JSON list of task ids in execution "
            "order: tasks with no dependencies first, then tasks whose dependencies "
            "are all done. Within each level, order by priority (1 highest). "
            "Accept args: --input <json_path>, --output <json_path>. "
            "If a task has a circular dependency, print 'Circular dependency detected' "
            "and exit 1. Missing input → exit 1."
        ),
        "siblings": [
            {
                "filename": "task_loader.py",
                "source": (
                    "import json\n\n"
                    "def load_tasks(path):\n"
                    "    with open(path, encoding='utf-8') as f:\n"
                    "        return json.load(f)\n\n"
                    "def save_schedule(order, path):\n"
                    "    with open(path, 'w', encoding='utf-8') as f:\n"
                    "    json.dump(order, f, indent=2)\n"
                ),
                "interfaces": "task_loader.py: load_tasks(path: str) -> list[dict], save_schedule(order: list[str], path: str) -> None",
            },
            {
                "filename": "dependency.py",
                "source": (
                    "def has_circular_dep(tasks):\n"
                    "    task_map = {t['id']: t for t in tasks}\n"
                    "    visited = set()\n"
                    "    stack = set()\n"
                    "    def check(tid):\n"
                    "        if tid in stack:\n"
                    "            return True\n"
                    "        if tid in visited:\n"
                    "            return False\n"
                    "        visited.add(tid)\n"
                    "        stack.add(tid)\n"
                    "        task = task_map.get(tid)\n"
                    "        if task:\n"
                    "            for dep in task.get('depends_on', []):\n"
                    "                if check(dep):\n"
                    "                    return True\n"
                    "        stack.discard(tid)\n"
                    "        return False\n"
                    "    return any(check(t['id']) for t in tasks)\n\n"
                    "def topological_sort(tasks):\n"
                    "    task_map = {t['id']: t for t in tasks}\n"
                    "    done = set()\n"
                    "    order = []\n"
                    "    remaining = list(tasks)\n"
                    "    while remaining:\n"
                    "        ready = [t for t in remaining if all(d in done for d in t.get('depends_on', []))]\n"
                    "        if not ready:\n"
                    "            return None\n"
                    "        ready.sort(key=lambda t: (t.get('priority', 3), t['id']))\n"
                    "        for t in ready:\n"
                    "            order.append(t['id'])\n"
                    "            done.add(t['id'])\n"
                    "            remaining.remove(t)\n"
                    "    return order\n"
                ),
                "interfaces": "dependency.py: has_circular_dep(tasks: list[dict]) -> bool, topological_sort(tasks: list[dict]) -> list[str]|None  (returns task ids in execution order, or None if cycle)",
            },
        ],
        "tests": [
            ("correct_order", """
import subprocess, json, tempfile, os
d = tempfile.mkdtemp()
inp = os.path.join(d, 'tasks.json')
json.dump([
    {'id': 'c', 'priority': 2, 'depends_on': ['a', 'b']},
    {'id': 'a', 'priority': 1, 'depends_on': []},
    {'id': 'b', 'priority': 2, 'depends_on': ['a']},
], open(inp, 'w'))
out = os.path.join(d, 'out.json')
r = subprocess.run([sys.executable, 'run_scheduler.py', '--input', inp, '--output', out],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
order = json.load(open(out))
assert order == ['a', 'b', 'c'], f'expected [a,b,c], got {order}'
print('PASS')
"""),
            ("priority_ordering", """
import subprocess, json, tempfile, os
d = tempfile.mkdtemp()
inp = os.path.join(d, 'tasks.json')
json.dump([
    {'id': 'x', 'priority': 3, 'depends_on': []},
    {'id': 'y', 'priority': 1, 'depends_on': []},
    {'id': 'z', 'priority': 2, 'depends_on': []},
], open(inp, 'w'))
out = os.path.join(d, 'out.json')
r = subprocess.run([sys.executable, 'run_scheduler.py', '--input', inp, '--output', out],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
order = json.load(open(out))
assert order == ['y', 'z', 'x'], f'priority order should be y(1),z(2),x(3), got {order}'
print('PASS')
"""),
            ("circular_dep", """
import subprocess, json, tempfile, os
d = tempfile.mkdtemp()
inp = os.path.join(d, 'tasks.json')
json.dump([
    {'id': 'a', 'priority': 1, 'depends_on': ['b']},
    {'id': 'b', 'priority': 1, 'depends_on': ['a']},
], open(inp, 'w'))
out = os.path.join(d, 'out.json')
r = subprocess.run([sys.executable, 'run_scheduler.py', '--input', inp, '--output', out],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 1, f'expected exit 1 for circular dep, got {r.returncode}'
assert 'Circular' in r.stdout or 'Circular' in r.stderr, f'expected Circular message, got stdout={r.stdout!r}'
print('PASS')
"""),
        ],
    },

    # ── Task 9: run_converter.py — CSV to JSONL with type inference ───────────
    {
        "id": "converter",
        "wiring_file": "run_converter.py",
        "task_desc": (
            "Write a CLI tool that converts a CSV file to JSONL (JSON Lines) format. "
            "For each row, infer the type of each value: if it's all digits, convert to int; "
            "if it looks like a float, convert to float; otherwise keep as string. "
            "Accept args: --input <csv_path>, --output <jsonl_path>. "
            "Print 'Converted N rows' to stdout. Empty CSV (header only) → write empty output. "
            "Missing input → exit 1."
        ),
        "siblings": [
            {
                "filename": "csv_util.py",
                "source": (
                    "import csv\n\n"
                    "def read_csv(path):\n"
                    "    with open(path, newline='', encoding='utf-8') as f:\n"
                    "        reader = csv.DictReader(f)\n"
                    "        return list(reader)\n"
                ),
                "interfaces": "csv_util.py: read_csv(path: str) -> list[dict]",
            },
            {
                "filename": "type_infer.py",
                "source": (
                    "def infer_type(value):\n"
                    "    if value is None or value == '':\n"
                    "        return ''\n"
                    "    try:\n"
                    "        return int(value)\n"
                    "    except ValueError:\n"
                    "        pass\n"
                    "    try:\n"
                    "        return float(value)\n"
                    "    except ValueError:\n"
                    "        pass\n"
                    "    return value\n\n"
                    "def convert_row(row):\n"
                    "    return {k: infer_type(v) for k, v in row.items()}\n"
                ),
                "interfaces": "type_infer.py: infer_type(value: str) -> int|float|str, convert_row(row: dict) -> dict",
            },
        ],
        "tests": [
            ("correct_types", """
import subprocess, json, tempfile, os
d = tempfile.mkdtemp()
inp = os.path.join(d, 'data.csv')
open(inp, 'w').write('name,age,score\\nAlice,30,95.5\\nBob,25,88.0\\n')
out = os.path.join(d, 'out.jsonl')
r = subprocess.run([sys.executable, 'run_converter.py', '--input', inp, '--output', out],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
lines = open(out).read().strip().split('\\n')
assert len(lines) == 2, f'expected 2 rows, got {len(lines)}'
row1 = json.loads(lines[0])
assert row1['name'] == 'Alice', f'name should be string, got {row1}'
assert row1['age'] == 30, f'age should be int 30, got {row1["age"]} (type {type(row1["age"]).__name__})'
assert row1['score'] == 95.5, f'score should be float 95.5, got {row1["score"]}'
print('PASS')
"""),
            ("header_only", """
import subprocess, tempfile, os
d = tempfile.mkdtemp()
inp = os.path.join(d, 'data.csv')
open(inp, 'w').write('name,age\\n')
out = os.path.join(d, 'out.jsonl')
r = subprocess.run([sys.executable, 'run_converter.py', '--input', inp, '--output', out],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
content = open(out).read().strip()
assert content == '', f'expected empty output for header-only CSV, got {content!r}'
print('PASS')
"""),
            ("missing_input", """
import subprocess, tempfile, os
d = tempfile.mkdtemp()
out = os.path.join(d, 'out.jsonl')
r = subprocess.run([sys.executable, 'run_converter.py', '--input', 'nope.csv', '--output', out],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 1, f'expected exit 1, got {r.returncode}'
assert 'Traceback' not in r.stderr, f'crashed: {r.stderr[:200]}'
print('PASS')
"""),
        ],
    },

    # ── Task 10: run_indexer.py — build an inverted index from documents ──────
    {
        "id": "indexer",
        "wiring_file": "run_indexer.py",
        "task_desc": (
            "Write a CLI tool that builds an inverted index from a JSON file of documents. "
            "Each document has: id (str), text (str). The inverted index maps each word "
            "to a list of document ids that contain it (sorted, no duplicates). "
            "Accept args: --input <json_path>, --output <json_path>. "
            "Output a JSON object: {word: [doc_ids]}. "
            "Print 'Indexed N documents' to stdout. Missing input → exit 1."
        ),
        "siblings": [
            {
                "filename": "doc_loader.py",
                "source": (
                    "import json\n\n"
                    "def load_docs(path):\n"
                    "    with open(path, encoding='utf-8') as f:\n"
                    "        return json.load(f)\n\n"
                    "def save_index(index, path):\n"
                    "    with open(path, 'w', encoding='utf-8') as f:\n"
                    "    json.dump(index, f, indent=2)\n"
                ),
                "interfaces": "doc_loader.py: load_docs(path: str) -> list[dict], save_index(index: dict, path: str) -> None",
            },
            {
                "filename": "index_util.py",
                "source": (
                    "import re\n"
                    "from collections import defaultdict\n\n"
                    "def tokenize(text):\n"
                    "    return [w.lower() for w in re.findall(r'[a-zA-Z]+', text)]\n\n"
                    "def build_index(docs):\n"
                    "    index = defaultdict(set)\n"
                    "    for doc in docs:\n"
                    "        doc_id = doc['id']\n"
                    "        for word in tokenize(doc.get('text', '')):\n"
                    "            index[word].add(doc_id)\n"
                    "    return {k: sorted(v) for k, v in index.items()}\n"
                ),
                "interfaces": "index_util.py: tokenize(text: str) -> list[str], build_index(docs: list[dict]) -> dict[str, list[str]]",
            },
        ],
        "tests": [
            ("correct_index", """
import subprocess, json, tempfile, os
d = tempfile.mkdtemp()
inp = os.path.join(d, 'docs.json')
json.dump([
    {'id': 'doc1', 'text': 'the quick brown fox'},
    {'id': 'doc2', 'text': 'the lazy dog'},
    {'id': 'doc3', 'text': 'quick brown dog'},
], open(inp, 'w'))
out = os.path.join(d, 'out.json')
r = subprocess.run([sys.executable, 'run_indexer.py', '--input', inp, '--output', out],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
index = json.load(open(out))
assert index.get('quick') == ['doc1', 'doc3'], f'quick should be in doc1,doc3, got {index.get("quick")}'
assert index.get('the') == ['doc1', 'doc2'], f'the should be in doc1,doc2, got {index.get("the")}'
assert index.get('fox') == ['doc1'], f'fox should be in doc1 only, got {index.get("fox")}'
print('PASS')
"""),
            ("no_duplicates", """
import subprocess, json, tempfile, os
d = tempfile.mkdtemp()
inp = os.path.join(d, 'docs.json')
json.dump([
    {'id': 'doc1', 'text': 'apple apple apple'},
], open(inp, 'w'))
out = os.path.join(d, 'out.json')
r = subprocess.run([sys.executable, 'run_indexer.py', '--input', inp, '--output', out],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
index = json.load(open(out))
assert index.get('apple') == ['doc1'], f'apple should appear once in list, got {index.get("apple")}'
print('PASS')
"""),
            ("missing_input", """
import subprocess, tempfile, os
d = tempfile.mkdtemp()
out = os.path.join(d, 'out.json')
r = subprocess.run([sys.executable, 'run_indexer.py', '--input', 'nope.json', '--output', out],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 1, f'expected exit 1, got {r.returncode}'
assert 'Traceback' not in r.stderr, f'crashed: {r.stderr[:200]}'
print('PASS')
"""),
        ],
    },

    # ── Task 11: fix_bug.py — SWE-lite: fix an off-by-one in existing code ───
    # The architect reads the full source, identifies the bug, and produces a trace.
    # The coder gets the architect's trace + interfaces + task — it writes the fixed version.
    # The coder never reads the original code directly.
    {
        "id": "fix_offbyone",
        "task_type": "swe_lite",
        "wiring_file": "fix_bug.py",
        "task_desc": (
            "The file pagination.py has a bug. Its paginate() function returns one extra "
            "item on each page (off-by-one in the end index). Write the CORRECTED version "
            "of pagination.py. The fix: the end index for slicing should be start + page_size, "
            "not start + page_size + 1. Write the complete fixed file."
        ),
        "siblings": [
            {
                "filename": "pagination.py",
                "source": (
                    "def paginate(items, page_size):\n"
                    "    pages = []\n"
                    "    for i in range(0, len(items), page_size):\n"
                    "        page = items[i:i + page_size + 1]  # BUG: +1 causes off-by-one\n"
                    "        pages.append(page)\n"
                    "    return pages\n"
                ),
                "interfaces": "pagination.py: paginate(items: list, page_size: int) -> list[list]  (BUG: returns one extra item per page)",
            },
        ],
        "tests": [
            ("correct_pagination", """
import subprocess, tempfile, os, sys
d = tempfile.mkdtemp()
r = subprocess.run([sys.executable, '-c', '''
import sys
sys.path.insert(0, ".")
from fix_bug import paginate
result = paginate([1,2,3,4,5,6,7], 3)
assert result == [[1,2,3],[4,5,6],[7]], f"got {result}"
print("PASS")
'''], capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'failed: {r.stderr}'
assert 'PASS' in r.stdout, f'assertion failed: {r.stdout} {r.stderr}'
"""),
            ("empty_list", """
import subprocess, sys, tempfile, os
d = tempfile.mkdtemp()
r = subprocess.run([sys.executable, '-c', '''
import sys
sys.path.insert(0, ".")
from fix_bug import paginate
result = paginate([], 3)
assert result == [], f"got {result}"
print("PASS")
'''], capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'failed: {r.stderr}'
assert 'PASS' in r.stdout, f'failed: {r.stdout} {r.stderr}'
"""),
            ("single_page", """
import subprocess, sys, tempfile, os
d = tempfile.mkdtemp()
r = subprocess.run([sys.executable, '-c', '''
import sys
sys.path.insert(0, ".")
from fix_bug import paginate
result = paginate([1,2], 5)
assert result == [[1,2]], f"got {result}"
print("PASS")
'''], capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'failed: {r.stderr}'
assert 'PASS' in r.stdout, f'failed: {r.stdout} {r.stderr}'
"""),
        ],
    },

    # ── Task 12: add_feature.py — SWE-lite: add error handling to existing code ─
    # The architect reads the full source, identifies where errors can occur,
    # and produces a trace about what to add. The coder gets the trace + interfaces.
    {
        "id": "add_errorhandling",
        "task_type": "swe_lite",
        "wiring_file": "add_feature.py",
        "task_desc": (
            "The file calculator.py works but crashes on invalid input (division by zero, "
            "non-numeric values). Add error handling: on division by zero, return the string "
            "'Error: Division by zero'. On non-numeric input, return 'Error: Invalid input'. "
            "Do NOT change the existing function signatures. Write the complete file with the fix."
        ),
        "siblings": [
            {
                "filename": "calculator.py",
                "source": (
                    "def add(a, b):\n"
                    "    return a + b\n\n"
                    "def subtract(a, b):\n"
                    "    return a - b\n\n"
                    "def multiply(a, b):\n"
                    "    return a * b\n\n"
                    "def divide(a, b):\n"
                    "    return a / b  # BUG: crashes on b=0\n\n"
                    "def parse_and_calc(op, a_str, b_str):\n"
                    "    a = float(a_str)\n"
                    "    b = float(b_str)\n"
                    "    if op == 'add': return add(a, b)\n"
                    "    if op == 'subtract': return subtract(a, b)\n"
                    "    if op == 'multiply': return multiply(a, b)\n"
                    "    if op == 'divide': return divide(a, b)\n"
                    "    return 'Unknown operation'\n"
                ),
                "interfaces": "calculator.py: add(a,b), subtract(a,b), multiply(a,b), divide(a,b), parse_and_calc(op, a_str, b_str)  (crashes on invalid input)",
            },
        ],
        "tests": [
            ("division_by_zero", """
import subprocess, sys, tempfile, os
d = tempfile.mkdtemp()
r = subprocess.run([sys.executable, '-c', '''
import sys
sys.path.insert(0, ".")
from add_feature import divide
result = divide(10, 0)
assert result == "Error: Division by zero", f"got {result!r}"
print("PASS")
'''], capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'failed: {r.stderr}'
assert 'PASS' in r.stdout, f'failed: {r.stdout} {r.stderr}'
"""),
            ("invalid_input", """
import subprocess, sys, tempfile, os
d = tempfile.mkdtemp()
r = subprocess.run([sys.executable, '-c', '''
import sys
sys.path.insert(0, ".")
from add_feature import parse_and_calc
result = parse_and_calc("add", "abc", "5")
assert "Error" in str(result), f"expected error, got {result!r}"
print("PASS")
'''], capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'failed: {r.stderr}'
assert 'PASS' in r.stdout, f'failed: {r.stdout} {r.stderr}'
"""),
            ("still_works_normally", """
import subprocess, sys, tempfile, os
d = tempfile.mkdtemp()
r = subprocess.run([sys.executable, '-c', '''
import sys
sys.path.insert(0, ".")
from add_feature import add, subtract, multiply, divide, parse_and_calc
assert add(2, 3) == 5
assert subtract(5, 2) == 3
assert multiply(3, 4) == 12
assert divide(10, 2) == 5.0
assert parse_and_calc("add", "1", "2") == 3.0
print("PASS")
'''], capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'failed: {r.stderr}'
assert 'PASS' in r.stdout, f'failed: {r.stdout} {r.stderr}'
"""),
        ],
    },

    # ── Task 13: refactor_names.py — SWE-lite: refactor variable names ────────
    # The architect reads the full source, understands the logic, and produces
    # a trace describing the rename mapping. The coder gets the trace + interfaces.
    {
        "id": "refactor_rename",
        "task_type": "swe_lite",
        "wiring_file": "refactor_names.py",
        "task_desc": (
            "The file data_proc.py uses cryptic variable names (x, y, z, a, b). "
            "Refactor it to use descriptive names: x→items, y→threshold, z→result, "
            "a→current, b→is_valid. Do NOT change the logic or function behavior. "
            "Write the complete refactored file."
        ),
        "siblings": [
            {
                "filename": "data_proc.py",
                "source": (
                    "def process(x, y):\n"
                    "    z = []\n"
                    "    for a in x:\n"
                    "        b = a > y\n"
                    "        if b:\n"
                    "            z.append(a)\n"
                    "    return z\n\n"
                    "def count_above(x, y):\n"
                    "    z = 0\n"
                    "    for a in x:\n"
                    "        b = a > y\n"
                    "        if b:\n"
                    "            z = z + 1\n"
                    "    return z\n"
                ),
                "interfaces": "data_proc.py: process(x: list, y: number) -> list, count_above(x: list, y: number) -> int  (uses cryptic names, works correctly)",
            },
        ],
        "tests": [
            ("process_works", """
import subprocess, sys, tempfile, os
d = tempfile.mkdtemp()
r = subprocess.run([sys.executable, '-c', '''
import sys
sys.path.insert(0, ".")
from refactor_names import process
result = process([1, 5, 3, 8, 2], 4)
assert result == [5, 8], f"got {result}"
print("PASS")
'''], capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'failed: {r.stderr}'
assert 'PASS' in r.stdout, f'failed: {r.stdout} {r.stderr}'
"""),
            ("count_works", """
import subprocess, sys, tempfile, os
d = tempfile.mkdtemp()
r = subprocess.run([sys.executable, '-c', '''
import sys
sys.path.insert(0, ".")
from refactor_names import count_above
result = count_above([1, 5, 3, 8, 2], 4)
assert result == 2, f"got {result}"
print("PASS")
'''], capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'failed: {r.stderr}'
assert 'PASS' in r.stdout, f'failed: {r.stdout} {r.stderr}'
"""),
            ("uses_descriptive_names", """
import subprocess, sys, tempfile, os
d = tempfile.mkdtemp()
r = subprocess.run([sys.executable, '-c', '''
import sys, inspect
sys.path.insert(0, ".")
import refactor_names
src = inspect.getsource(refactor_names)
assert "items" in src or "threshold" in src, f"no descriptive names found in source"
assert "def process" in src, f"process function missing"
print("PASS")
'''], capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode == 0, f'failed: {r.stderr}'
assert 'PASS' in r.stdout, f'failed: {r.stdout} {r.stderr}'
"""),
        ],
    },

    # ── Task 14: wire_api.py — wire together an API client with retry logic ───
    # 3-module wiring task. The architect sees all 3 interfaces and produces
    # a trace about how to wire them together. The coder gets the trace.
    {
        "id": "api_client",
        "task_type": "wiring",
        "wiring_file": "wire_api.py",
        "task_desc": (
            "Write a CLI tool that simulates an API client. It makes requests using "
            "the http_sim module, retries failed requests up to 3 times with the retry "
            "module, and logs results. Accept args: --url <url>, --method <GET|POST>, "
            "--output <path>. Make the request, retry on failure, write the response "
            "to the output file. Print 'Success' or 'Failed after 3 retries' to stdout. "
            "Exit 0 on success, 1 on failure."
        ),
        "siblings": [
            {
                "filename": "http_sim.py",
                "source": (
                    "import random\n\n"
                    "_fail_rate = 0.3\n\n"
                    "def request(url, method='GET'):\n"
                    "    if random.random() < _fail_rate:\n"
                    "        return {'status': 500, 'body': 'Internal Error'}\n"
                    "    return {'status': 200, 'body': f'Response from {url} via {method}'}\n"
                ),
                "interfaces": "http_sim.py: request(url: str, method: str) -> dict  (returns {'status': int, 'body': str}, may fail with 500)",
            },
            {
                "filename": "retry.py",
                "source": (
                    "import time\n\n"
                    "def with_retry(func, max_retries=3, delay=0):\n"
                    "    last_error = None\n"
                    "    for attempt in range(max_retries):\n"
                    "        try:\n"
                    "            result = func()\n"
                    "            if isinstance(result, dict) and result.get('status', 200) < 400:\n"
                    "                return result\n"
                    "            last_error = result\n"
                    "        except Exception as e:\n"
                    "            last_error = str(e)\n"
                    "        if attempt < max_retries - 1 and delay > 0:\n"
                    "            time.sleep(delay)\n"
                    "    return last_error\n"
                ),
                "interfaces": "retry.py: with_retry(func: callable, max_retries: int, delay: float) -> dict  (retries on failure, returns last result)",
            },
            {
                "filename": "logger.py",
                "source": (
                    "def log_result(url, method, success, attempts, output_path):\n"
                    "    with open(output_path, 'w') as f:\n"
                    "        f.write(f'URL: {url}\\n')\n"
                    "        f.write(f'Method: {method}\\n')\n"
                    "        f.write(f'Success: {success}\\n')\n"
                    "        f.write(f'Attempts: {attempts}\\n')\n"
                ),
                "interfaces": "logger.py: log_result(url: str, method: str, success: bool, attempts: int, output_path: str) -> None",
            },
        ],
        "tests": [
            ("success_writes_output", """
import subprocess, tempfile, os
d = tempfile.mkdtemp()
out = os.path.join(d, 'response.txt')
r = subprocess.run([sys.executable, 'wire_api.py', '--url', 'http://example.com', '--method', 'GET', '--output', out],
    capture_output=True, text=True, timeout=15, cwd=d)
assert r.returncode == 0, f'exit {r.returncode}: {r.stderr}'
assert os.path.exists(out), 'output file not created'
content = open(out).read()
assert 'example.com' in content or 'Response' in content, f'expected response content, got {content!r}'
print('PASS')
"""),
            ("missing_args", """
import subprocess, tempfile, os
d = tempfile.mkdtemp()
r = subprocess.run([sys.executable, 'wire_api.py'],
    capture_output=True, text=True, timeout=10, cwd=d)
assert r.returncode != 0, f'expected nonzero exit for missing args, got {r.returncode}'
print('PASS')
"""),
            ("prints_status", """
import subprocess, tempfile, os
d = tempfile.mkdtemp()
out = os.path.join(d, 'response.txt')
r = subprocess.run([sys.executable, 'wire_api.py', '--url', 'http://test.com', '--method', 'GET', '--output', out],
    capture_output=True, text=True, timeout=15, cwd=d)
assert 'Success' in r.stdout or 'Failed' in r.stdout, f'expected status message, got stdout={r.stdout!r}'
print('PASS')
"""),
        ],
    },
]


# ─── Few-shot example for condition D ────────────────────────────────────────
# A different wiring task — teaches the pattern without giving away any answer.
FEWSHOT_EXAMPLE = (
    "```python\n"
    "# Example: a CLI tool that wires together two modules\n"
    "import argparse\n"
    "from log_reader import read_log\n"
    "from counter import count_levels\n\n"
    "def main():\n"
    "    parser = argparse.ArgumentParser()\n"
    "    parser.add_argument('--input', required=True)\n"
    "    parser.add_argument('--level', required=True)\n"
    "    args = parser.parse_args()\n"
    "    try:\n"
    "        lines = read_log(args.input)\n"
    "    except FileNotFoundError:\n"
    "        print(f'Error: {args.input} not found')\n"
    "        return 1\n"
    "    counts = count_levels(lines)\n"
    "    print(f'{args.level}: {counts.get(args.level, 0)}')\n"
    "    return 0\n\n"
    "if __name__ == '__main__':\n"
    "    exit(main())\n"
    "```\n"
)


# ─── Model loading & generation ──────────────────────────────────────────────

# Default sampling seed. A fixed seed makes a run reproducible, which is what
# you want for a shipped result -- but it also means re-running the same
# command replays the *same generations*, byte for byte. That is a trap: it
# looks like an independent second sample and is not. Change the seed to draw
# genuinely new samples from the same model and settings.
DEFAULT_SEED = 20260904


def load_model(path, fmt, seed=None):
    from llama_cpp import Llama
    kwargs = dict(model_path=path, n_ctx=4096, n_gpu_layers=-1, verbose=False,
                  n_threads=8, logits_all=False, flash_attn=True, type_k=8,
                  type_v=8, seed=DEFAULT_SEED if seed is None else int(seed))
    if fmt:
        kwargs["chat_format"] = fmt
    return Llama(**kwargs)


class EntropyCollector:
    def __init__(self):
        self.entropies = []
    def __call__(self, tokens, logits):
        import numpy as np
        top20 = np.sort(logits)[-20:]
        probs = np.exp(top20 - np.max(top20))
        probs = probs / probs.sum()
        ent = -np.sum(probs * np.log(probs + 1e-10))
        self.entropies.append(float(ent))
        return logits


def gen_coder(llm, user, preset):
    """Generate code from the coder model. Returns (code_text, entropy, elapsed)."""
    p = f"<|im_start|>system\n{CODER_SYS}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    stop_local = STOP + ["<|im_end|>"]
    collector = EntropyCollector()
    kwargs = {
        "max_tokens": 1200,
        "temperature": preset["temp"],
        "top_p": preset["top_p"],
        "top_k": preset["top_k"],
        "stop": stop_local,
        "echo": False,
        "logits_processor": [collector],
    }
    if preset.get("min_p", 0) > 0:
        kwargs["min_p"] = preset["min_p"]
    if preset.get("repeat_penalty", 1.0) != 1.0:
        kwargs["repeat_penalty"] = preset["repeat_penalty"]
    t0 = time.time()
    try:
        r = llm.create_completion(p, **kwargs)
    except Exception:
        kwargs.pop("min_p", None)
        kwargs.pop("repeat_penalty", None)
        r = llm.create_completion(p, **kwargs)
    elapsed = time.time() - t0
    text = r["choices"][0]["text"]
    ents = collector.entropies
    return text, (sum(ents)/len(ents) if ents else 0.0), elapsed


def _gen_architect_raw(llm, prompt_text, preset, max_tokens=2048):
    """Low-level architect generation. Returns (text, entropy, elapsed)."""
    # For architect: don't use "Here" as a stop token — it's too aggressive
    # and causes premature cutoff on models that start responses with "Here is..."
    stop_local = ["<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|end|>", "</s>"]
    collector = EntropyCollector()
    kwargs = {
        "max_tokens": max_tokens,
        "temperature": preset["temp"],
        "top_p": preset["top_p"],
        "top_k": preset["top_k"],
        "stop": stop_local,
        "echo": False,
        "logits_processor": [collector],
    }
    if preset.get("min_p", 0) > 0:
        kwargs["min_p"] = preset["min_p"]
    if preset.get("repeat_penalty", 1.0) != 1.0:
        kwargs["repeat_penalty"] = preset["repeat_penalty"]
    t0 = time.time()
    try:
        r = llm.create_completion(prompt_text, **kwargs)
    except Exception:
        kwargs.pop("min_p", None)
        kwargs.pop("repeat_penalty", None)
        r = llm.create_completion(prompt_text, **kwargs)
    elapsed = time.time() - t0
    text = r["choices"][0]["text"]
    ents = collector.entropies
    return text, (sum(ents)/len(ents) if ents else 0.0), elapsed


def _strip_thinking(text):
    """Strip the thinking portion, return (clean_text, had_thinking).

    Uses unicode escapes for tags to prevent tooling from stripping them.
    Qwen3.5 emits: <think>...thinking content...</think> then the answer.
    """
    _THINK_END = "\u003c\u002fthink\u003e"  # </think>
    _THINK_START = "\u003cthink\u003e"  # <think>
    thinking_end = text.find(_THINK_END)
    if thinking_end != -1:
        clean = text[thinking_end + len(_THINK_END):].strip()
        # Check if thinking content is empty (model skipped thinking)
        thinking_start = text.find(_THINK_START)
        if thinking_start != -1:
            thinking_content = text[thinking_start + len(_THINK_START):thinking_end].strip()
        else:
            thinking_content = text[:thinking_end].strip()
        had_thinking = len(thinking_content) > 10  # empty/near-empty = no real thinking
        return clean, had_thinking
    # No closing tag — either no thinking or truncated thinking
    # Check if it starts with <think> (truncated thinking, no close tag)
    if text.lstrip().startswith(_THINK_START):
        return text.strip(), True  # treat full text as thinking (truncated)
    return text.strip(), False


def _strip_thinking_with_trace(text):
    """Strip thinking, return (clean_text, thinking_content, had_thinking).

    Like _strip_thinking but also returns the thinking content so callers
    can use the thinking trace tail (the tail-vs-trace study found LFM
    benefits from the thinking trace tail, while Phi prefers the clean
    bounded prompt — no universal rule).
    """
    _THINK_END = "\u003c\u002fthink\u003e"
    _THINK_START = "\u003cthink\u003e"
    thinking_end = text.find(_THINK_END)
    if thinking_end != -1:
        clean = text[thinking_end + len(_THINK_END):].strip()
        thinking_start = text.find(_THINK_START)
        if thinking_start != -1:
            thinking_content = text[thinking_start + len(_THINK_START):thinking_end].strip()
        else:
            thinking_content = text[:thinking_end].strip()
        had_thinking = len(thinking_content) > 10
        return clean, thinking_content, had_thinking
    # No closing tag
    if text.lstrip().startswith(_THINK_START):
        return text.strip(), "", True
    return text.strip(), "", False


def gen_architect(llm, user, preset):
    """Generate a plan/trace from the architect model. Returns (text, entropy, elapsed).
    Detects degenerate outputs (empty after thinking) and retries with a forced continuation."""
    p = f"<|im_start|>system\n{ARCHITECT_SYS}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    text, ent, elapsed = _gen_architect_raw(llm, p, preset)

    # Check for degenerate output: if the model emitted thinking tokens
    # but produced nothing useful after them, retry with a forced continuation
    clean, had_thinking = _strip_thinking(text)
    if had_thinking and len(clean) < 50:
        # Retry: force the model to start its actual response
        p2 = p + "\n\n"
        text2, ent2, elapsed2 = _gen_architect_raw(llm, p2, preset)
        if len(text2.strip()) > len(clean):
            return text2, ent2, elapsed + elapsed2
        # If retry also failed, return original
    return text, ent, elapsed


def extract_code(text):
    """Extract Python code from a model response.

    Handles:
    - Thinking blocks: \u003cthink\u003e...\u003c/think\u003e (with or without closing tag)
    - Markdown code blocks: ```python ... ```
    - SEARCH/REPLACE blocks (Aider-style)
    - LFM agentic edit() calls: [edit(path=..., new_text='...')] or
      [edit(path=..., new_string='...')]
    - Raw function text (no code block)
    """
    # Strip thinking tokens if present.
    # Use unicode escapes for tags — tooling can strip raw tags from source.
    _THINK_END = "\u003c\u002fthink\u003e"   # closing tag
    _THINK_START = "\u003cthink\u003e"       # opening tag

    thinking_end = text.find(_THINK_END)
    if thinking_end != -1:
        # Has closing tag — strip everything up to and including it
        text = text[thinking_end + len(_THINK_END):]
    elif text.lstrip().startswith(_THINK_START):
        # Truncated thinking: opening tag but no closing tag. The model ran
        # out of tokens mid-reasoning. Reasoning traces routinely contain
        # lines that look like code ("def foo(...)" in prose), so the old
        # "keep it if any line starts with def/import" check graded a
        # truncated thinking trace as a syntax error instead of an empty
        # answer. Instead, salvage only from a clear answer boundary: the
        # first code fence, or the first blank line. If neither exists,
        # return empty so the failure classifies as empty_output.
        rest = text.lstrip()[len(_THINK_START):].lstrip()
        code_start = rest.find("```")
        if code_start != -1:
            text = rest[code_start:]
        else:
            blank = rest.find("\n\n")
            if blank != -1:
                text = rest[blank + 2:]
            else:
                return ""

    # Try markdown code block first (most common). Accept any language tag
    # (or none) after the fence -- models sometimes wrap Python in a
    # ```bash / ```sh block instead of ```python, and the old regex
    # (which only matched an optional literal "python") silently failed
    # to match those, falling through to the raw-text path and getting
    # compiled as-is -- an instant SyntaxError misclassified as a genuine
    # model coding mistake.
    m = re.search(r"```(?:\w+)?\s*\n(.*?)```", text, re.DOTALL)
    if m:
        code = m.group(1).strip()
        # Some models wrap the actual code in a shell heredoc inside that
        # fence instead of emitting plain Python, e.g.:
        #   ```bash
        #   cat > run_filter.py << 'EOF'
        #   #!/usr/bin/env python3
        #   ...
        #   EOF
        #   ```
        # Detect that and pull out the heredoc body instead of returning
        # the shell wrapper (which is not valid Python and would fail
        # with a misleading SyntaxError).
        heredoc = re.search(
            r"<<[-~]?\s*['\"]?(\w+)['\"]?\s*\n(.*?)\n\1\b",
            code, re.DOTALL,
        )
        if heredoc and any(
            line.strip().startswith(("def ", "class ", "import ", "from ", "#!"))
            for line in heredoc.group(2).splitlines()
        ):
            code = heredoc.group(2)
        return code.strip()

    # Try SEARCH/REPLACE block (Aider-style)
    # Aider format: <<<<<<< SEARCH\nold\n=======\nnew\n>>>>>>> REPLACE
    # Capture the REPLACEMENT (between ======= and >>>>>>> REPLACE), not the search.
    # Requires all three markers on their own lines — won't match normal code
    # that happens to contain '=======' in a comment or string.
    sr_match = re.search(r"\n=======\n(.*?)\n>>>>>>> REPLACE", text, re.DOTALL)
    if sr_match:
        return sr_match.group(1).strip()

    # Try LFM agentic edit() call format:
    # [edit(path='...', old_text='...', new_text='...')]
    # or [edit(path='...', old_string='...', new_string='...')]
    # Extract the new_text or new_string value — that's the corrected code.
    # GUARD: only try this if the text contains an [edit( call marker.
    # Without this guard, the regex would false-positive on normal Python code
    # that happens to have a keyword argument named new_text/new_string
    # (e.g. def foo(new_text='bar') or obj.update(new_text='hello')).
    if "[edit(" in text:
        edit_match = re.search(r"new_(?:text|string)\s*=\s*'(.*?)(?<!\\)'(?=\s*[\],)])",
                               text, re.DOTALL)
        if edit_match:
            code = edit_match.group(1)
            code = code.replace("\\n", "\n").replace("\\'", "'").replace('\\"', '"')
            return code.strip()
        # Also try double-quoted version
        edit_match = re.search(r'new_(?:text|string)\s*=\s*"(.*?)(?<!\\)"(?=\s*[\],)])',
                               text, re.DOTALL)
        if edit_match:
            code = edit_match.group(1)
            code = code.replace("\\n", "\n").replace("\\'", "'").replace('\\"', '"')
            return code.strip()

    # No code block found — return the stripped text as-is
    return text.strip()


# ─── Prompt builders ─────────────────────────────────────────────────────────

def build_interface_block(task):
    """Build the structured interface description from task siblings."""
    lines = ["Available modules:"]
    for sib in task["siblings"]:
        lines.append(f"  {sib['interfaces']}")
    return "\n".join(lines)


def build_source_block(task):
    """Build the full source code block for SWE-lite tasks (architect only).

    The architect needs to see the actual code to comprehend bugs, plan fixes,
    and identify refactoring targets. The coder never sees this — it gets the
    architect's trace + interfaces instead.

    Only returns source for swe_lite tasks. Wiring tasks have sibling source
    too (library modules the coder imports from), but the architect doesn't
    need to read those implementations — the interfaces are sufficient.
    """
    if task.get("task_type") != "swe_lite":
        return ""
    has_source = any(sib.get("source", "").strip() for sib in task["siblings"])
    if not has_source:
        return ""
    lines = ["Existing source code (read and analyze this):"]
    for sib in task["siblings"]:
        src = sib.get("source", "").strip()
        if src:
            lines.append(f"\n--- {sib['filename']} ---")
            lines.append(src)
    return "\n".join(lines)


def build_control_prompt(task):
    """Condition control: no sibling context."""
    return f"Task: {task['task_desc']}\n\nWrite {task['wiring_file']} now. Output only the code."


def build_bundle_prompt(task):
    """Condition B: structured tool bundle + task."""
    iface = build_interface_block(task)
    return (
        f"{iface}\n\n"
        f"Task: {task['task_desc']}\n\n"
        f"Write {task['wiring_file']} now. Import from the modules above. Output only the code."
    )


def build_architect_prompt_a(task):
    """Condition A: architect sees interfaces (+ source for SWE-lite), writes a prompt for the coder."""
    iface = build_interface_block(task)
    source = build_source_block(task)
    parts = [iface]
    if source:
        parts.append(source)
    parts.append(f"Task to implement: {task['task_desc']}")
    if source:
        parts.append(
            "Analyze the existing code above and write a clear, specific prompt for a "
            "novice Python coder that tells them exactly how to write the corrected "
            f"{task['wiring_file']}. Tell them what the bug is, what the fix is, and "
            "what the corrected code should do. Do not write the code yourself — "
            "just write the prompt the coder will receive."
        )
    else:
        parts.append(
            f"Write a clear, specific prompt for a novice Python coder that tells them exactly "
            f"how to write {task['wiring_file']}. Include which functions to import from which "
            f"modules, what order to call them in, and how to handle errors. "
            f"Do not write the code yourself — just write the prompt the coder will receive."
        )
    return "\n\n".join(parts)


def build_architect_prompt_c(task):
    """Condition C: architect sees interfaces (+ source for SWE-lite), writes a thinking trace."""
    iface = build_interface_block(task)
    source = build_source_block(task)
    parts = [iface]
    if source:
        parts.append(source)
    parts.append(f"Task to implement: {task['task_desc']}")
    if source:
        parts.append(
            "Analyze the existing code above. Identify the bug, missing feature, or "
            "refactoring target. Think through exactly what needs to change and why. "
            "Write your raw thinking process — what lines are wrong, what the fix is, "
            "what the corrected code should do. Think step by step. "
            "Do not write the implementation code — just your reasoning about the fix."
        )
    else:
        parts.append(
            "Think through how you would wire these modules together to build "
            f"{task['wiring_file']}. Write your raw thinking process — which function "
            "to call first, what arguments it needs, what to do with the result, how "
            "to handle errors. Think step by step. "
            "Do not write the implementation code — just your reasoning about the wiring."
        )
    return "\n\n".join(parts)


def build_fewshot_prompt(task):
    """Condition D: few-shot example + harvested interfaces."""
    iface = build_interface_block(task)
    return (
        f"{iface}\n\n"
        f"Here is an example of a wiring script that imports from two modules:\n"
        f"{FEWSHOT_EXAMPLE}\n"
        f"Task: {task['task_desc']}\n\n"
        f"Write {task['wiring_file']} following the same pattern. Output only the code."
    )


def build_skeleton_prompt(task):
    """Condition E call 1: write the skeleton (imports + argparse + empty main)."""
    iface = build_interface_block(task)
    return (
        f"{iface}\n\n"
        f"Task: {task['task_desc']}\n\n"
        f"Write ONLY the skeleton of {task['wiring_file']}: the imports from the modules above, "
        f"the argparse setup with the correct arguments, an empty main() function with 'pass', "
        f"and the if __name__ == '__main__' guard. Do not implement the logic yet. "
        f"Output only the code."
    )


def build_fill_prompt(task, skeleton):
    """Condition E call 2: fill in the skeleton's main() function."""
    iface = build_interface_block(task)
    return (
        f"{iface}\n\n"
        f"Task: {task['task_desc']}\n\n"
        f"Here is your skeleton for {task['wiring_file']}:\n"
        f"```python\n{skeleton}\n```\n\n"
        f"Now fill in the main() function with the actual logic. "
        f"Output the COMPLETE file with the filled-in main(). Output only the code."
    )


# ─── Testing ─────────────────────────────────────────────────────────────────

def test_wiring_file(code, task, tmpdir):
    """Write sibling files + generated code to tmpdir, run tests.
    Includes a syntax-check gate: if the code has a syntax error, score 0/N
    immediately without running subprocess tests. This prevents the
    'syntax error produces exit 1 → passes error-case tests' coincidence."""
    # Write sibling modules
    for sib in task["siblings"]:
        sib_path = os.path.join(tmpdir, sib["filename"])
        with open(sib_path, "w", encoding="utf-8") as f:
            f.write(sib["source"])
    # Write generated wiring file (sandbox prelude prepended)
    wiring_path = os.path.join(tmpdir, task["wiring_file"])
    _emit = code
    if _SANDBOX_AVAILABLE:
        _emit = _sandbox.get_prelude(tmpdir) + code
    with open(wiring_path, "w", encoding="utf-8") as f:
        f.write(_emit)
    # Syntax check gate — prevent fake passes from exit-code coincidence
    try:
        compile(code, wiring_path, 'exec')
    except SyntaxError as e:
        total = len(task["tests"])
        return 0, total, [f"SYNTAX ERROR: {e}"] * total
    # Run tests
    passed = 0
    total = len(task["tests"])
    failures = []
    per_test = []  # (name, passed, detail) for v2 tracking
    wiring_name = task["wiring_file"]
    for test_name, test_code in task["tests"]:
        test_file = os.path.join(tmpdir, f"_test_{test_name}.py")
        # Replace relative references to the wiring file with its full path
        # so subprocess can find it regardless of cwd
        test_code_resolved = test_code.replace(
            f"'{wiring_name}'", f"os.path.join(r'{tmpdir}', '{wiring_name}')"
        ).replace(
            f'"{wiring_name}"', f"os.path.join(r'{tmpdir}', '{wiring_name}')"
        )
        full_code = (
            f"import sys, os, json, csv, tempfile\n"
            f"sys.path.insert(0, r'{tmpdir}')\n"
            f"{test_code_resolved}\n"
        )
        with open(test_file, "w", encoding="utf-8") as f:
            f.write(full_code)
        try:
            r = subprocess.run(
                [sys.executable, test_file],
                capture_output=True, text=True, timeout=15, cwd=tmpdir
            )
            if "PASS" in r.stdout:
                passed += 1
                per_test.append((test_name, True, ""))
            else:
                detail = r.stdout.strip()[:100] + " " + r.stderr.strip()[:100]
                failures.append(f"{test_name}: {detail}")
                per_test.append((test_name, False, detail))
        except subprocess.TimeoutExpired:
            failures.append(f"{test_name}: TIMEOUT")
            per_test.append((test_name, False, "TIMEOUT"))
        except Exception as e:
            failures.append(f"{test_name}: {e}")
            per_test.append((test_name, False, str(e)))
    return passed, total, failures, per_test


# ─── Conditions ──────────────────────────────────────────────────────────────

def run_condition_control(coder_llm, coder_preset, task, repeat):
    """Control: coder one-shot, no sibling context."""
    prompt = build_control_prompt(task)
    text, ent, elapsed = gen_coder(coder_llm, prompt, coder_preset)
    code = extract_code(text)
    return code, ent, elapsed, {"prompt": prompt[:200], "raw": text[:500]}


def run_condition_b(coder_llm, coder_preset, task, repeat):
    """B: pipeline pre-harvests interfaces, coder gets structured tool bundle."""
    prompt = build_bundle_prompt(task)
    text, ent, elapsed = gen_coder(coder_llm, prompt, coder_preset)
    code = extract_code(text)
    return code, ent, elapsed, {"prompt": prompt[:200], "raw": text[:500]}


def run_condition_d(coder_llm, coder_preset, task, repeat):
    """D: few-shot wiring example + harvested interfaces."""
    prompt = build_fewshot_prompt(task)
    text, ent, elapsed = gen_coder(coder_llm, prompt, coder_preset)
    code = extract_code(text)
    return code, ent, elapsed, {"prompt": prompt[:200], "raw": text[:500]}


def run_condition_e(coder_llm, coder_preset, task, repeat):
    """E: two-call split — skeleton first, then fill."""
    # Call 1: skeleton
    skel_prompt = build_skeleton_prompt(task)
    skel_text, skel_ent, skel_elapsed = gen_coder(coder_llm, skel_prompt, coder_preset)
    skeleton = extract_code(skel_text)
    # Call 2: fill
    fill_prompt = build_fill_prompt(task, skeleton)
    fill_text, fill_ent, fill_elapsed = gen_coder(coder_llm, fill_prompt, coder_preset)
    code = extract_code(fill_text)
    total_ent = (skel_ent + fill_ent) / 2
    total_elapsed = skel_elapsed + fill_elapsed
    return code, total_ent, total_elapsed, {
        "skeleton": skeleton[:500],
        "fill_prompt": fill_prompt[:200],
        "raw": fill_text[:500],
    }


def run_condition_a(architect_llm, architect_preset, coder_llm, coder_preset, task, repeat):
    """A: architect writes natural-language prompt, coder gets that prompt."""
    arch_prompt = build_architect_prompt_a(task)
    arch_text, arch_ent, arch_elapsed = gen_architect(architect_llm, arch_prompt, architect_preset)
    # The architect's output becomes the coder's prompt
    coder_prompt = f"{arch_text.strip()}\n\nWrite {task['wiring_file']} now. Output only the code."
    text, ent, elapsed = gen_coder(coder_llm, coder_prompt, coder_preset)
    code = extract_code(text)
    return code, ent, elapsed + arch_elapsed, {
        "architect_output": arch_text[:1000],
        "architect_ent": arch_ent,
        "architect_elapsed": arch_elapsed,
        "raw": text[:500],
    }


def run_condition_c(architect_llm, architect_preset, coder_llm, coder_preset, task, repeat):
    """C: architect sends thinking trace + pipeline attaches structured interfaces."""
    arch_prompt = build_architect_prompt_c(task)
    arch_text, arch_ent, arch_elapsed = gen_architect(architect_llm, arch_prompt, architect_preset)
    # Coder gets: architect's trace + structured interface bundle
    iface = build_interface_block(task)
    coder_prompt = (
        f"Architect's reasoning:\n{arch_text.strip()}\n\n"
        f"{iface}\n\n"
        f"Write {task['wiring_file']} based on the architect's reasoning. Output only the code."
    )
    text, ent, elapsed = gen_coder(coder_llm, coder_prompt, coder_preset)
    code = extract_code(text)
    return code, ent, elapsed + arch_elapsed, {
        "architect_output": arch_text[:1000],
        "architect_ent": arch_ent,
        "architect_elapsed": arch_elapsed,
        "raw": text[:500],
    }


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70, flush=True)
    print("MULTI-FILE ASSEMBLY BENCHMARK", flush=True)
    print(f"6 conditions x {len(TASKS)} tasks x {N_REPEATS} repeats", flush=True)
    print(f"Coder: {CODER['label']} | Architects: {', '.join(a['label'] for a in ARCHITECTS)}", flush=True)
    print("=" * 70, flush=True)

    # Load existing results to allow resuming
    existing = []
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as f:
            for line in f:
                try:
                    existing.append(json.loads(line))
                except:
                    pass

    all_results = list(existing)
    done_keys = {(r["condition"], r["architect"], r["task"], r["repeat"]) for r in existing}

    # ── Conditions that don't need an architect ──────────────────────────────
    no_arch_conditions = [
        ("control", run_condition_control),
        ("B", run_condition_b),
        ("D", run_condition_d),
        ("E", run_condition_e),
    ]

    # ── Conditions that need an architect ────────────────────────────────────
    arch_conditions = [
        ("A", run_condition_a),
        ("C", run_condition_c),
    ]

    # ── Phase 1: Run no-architect conditions (load coder once) ────────────────
    coder_path = os.path.join(DOWNLOADS, CODER["file"])
    if not os.path.exists(coder_path):
        print(f"  SKIP: {CODER['file']} not found at {coder_path}", flush=True)
        return

    print(f"\n  Loading coder: {CODER['label']}...", flush=True)
    t0 = time.time()
    coder_llm = load_model(coder_path, CODER["fmt"])
    print(f"  Loaded in {time.time()-t0:.1f}s", flush=True)

    for cond_name, cond_fn in no_arch_conditions:
        print(f"\n  --- Condition {cond_name} (no architect) ---", flush=True)
        for task in TASKS:
            for rep in range(N_REPEATS):
                key = (cond_name, "none", task["id"], rep)
                if key in done_keys:
                    print(f"    {task['id']} r{rep}: SKIP (done)", flush=True)
                    continue
                try:
                    code, ent, elapsed, meta = cond_fn(coder_llm, CODER["preset"], task, rep)
                except Exception as e:
                    print(f"    {task['id']} r{rep}: GEN ERROR {e}", flush=True)
                    record = {"condition": cond_name, "architect": "none",
                              "task": task["id"], "repeat": rep,
                              "passed": 0, "total": len(task["tests"]), "ok": False,
                              "entropy": 0.0, "elapsed": 0.0, "error": str(e)[:200]}
                    all_results.append(record)
                    with open(OUT, "a", encoding="utf-8") as f:
                        f.write(json.dumps(record) + "\n")
                    continue
                with tempfile.TemporaryDirectory() as td:
                    passed, total, failures = test_wiring_file(code, task, td)
                ok = passed == total
                status = "PASS" if ok else f"{passed}/{total}"
                print(f"    {task['id']} r{rep}: {status}  ent={ent:.4f}  {elapsed:.1f}s", flush=True)
                if not ok and failures:
                    for fail in failures[:2]:
                        print(f"      FAIL: {fail}", flush=True)
                record = {
                    "condition": cond_name, "architect": "none",
                    "task": task["id"], "repeat": rep,
                    "passed": passed, "total": total, "ok": ok,
                    "entropy": ent, "elapsed": elapsed,
                    "code": code[:2000], "meta": meta,
                }
                all_results.append(record)
                with open(OUT, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")

    # ── Phase 2: Run architect conditions (load each architect, then coder) ──
    # For these, we load architect, generate all prompts, unload, then load coder.
    # This avoids having both in VRAM at once.

    del coder_llm
    gc.collect()
    time.sleep(2)

    for arch in ARCHITECTS:
        arch_path = os.path.join(DOWNLOADS, arch["file"])
        if not os.path.exists(arch_path):
            print(f"\n  SKIP architect {arch['label']}: {arch['file']} not found", flush=True)
            continue

        print(f"\n  Loading architect: {arch['label']}...", flush=True)
        t0 = time.time()
        arch_llm = load_model(arch_path, arch["fmt"])
        print(f"  Loaded in {time.time()-t0:.1f}s", flush=True)

        # Generate all architect outputs first (while architect is loaded)
        arch_outputs = {}  # (cond, task, rep) -> (text, ent, elapsed)
        for cond_name, cond_fn in arch_conditions:
            print(f"\n  --- Condition {cond_name} (architect: {arch['label']}) ---", flush=True)
            for task in TASKS:
                for rep in range(N_REPEATS):
                    key = (cond_name, arch["label"], task["id"], rep)
                    if key in done_keys:
                        print(f"    {task['id']} r{rep}: SKIP (done)", flush=True)
                        continue
                    # Generate architect output
                    if cond_name == "A":
                        arch_prompt = build_architect_prompt_a(task)
                    else:
                        arch_prompt = build_architect_prompt_c(task)
                    try:
                        arch_text, arch_ent, arch_elapsed = gen_architect(arch_llm, arch_prompt, arch["preset"])
                    except Exception as e:
                        print(f"    {task['id']} r{rep}: ARCH ERROR {e}", flush=True)
                        record = {"condition": cond_name, "architect": arch["label"],
                                  "task": task["id"], "repeat": rep,
                                  "passed": 0, "total": len(task["tests"]), "ok": False,
                                  "entropy": 0.0, "elapsed": 0.0, "error": f"arch: {str(e)[:200]}"}
                        all_results.append(record)
                        with open(OUT, "a", encoding="utf-8") as f:
                            f.write(json.dumps(record) + "\n")
                        continue
                    arch_outputs[(cond_name, task["id"], rep)] = (arch_text, arch_ent, arch_elapsed)
                    print(f"    {task['id']} r{rep}: arch done ({len(arch_text)} chars, {arch_elapsed:.1f}s)", flush=True)

        # Unload architect
        del arch_llm
        gc.collect()
        time.sleep(2)

        # Load coder
        print(f"\n  Loading coder: {CODER['label']}...", flush=True)
        t0 = time.time()
        coder_llm = load_model(coder_path, CODER["fmt"])
        print(f"  Loaded in {time.time()-t0:.1f}s", flush=True)

        # Run coder with the cached architect outputs
        for cond_name, cond_fn in arch_conditions:
            for task in TASKS:
                for rep in range(N_REPEATS):
                    key = (cond_name, arch["label"], task["id"], rep)
                    if key in done_keys:
                        continue
                    if (cond_name, task["id"], rep) not in arch_outputs:
                        continue  # architect generation failed
                    arch_text, arch_ent, arch_elapsed = arch_outputs[(cond_name, task["id"], rep)]
                    # Build coder prompt from architect output
                    if cond_name == "A":
                        coder_prompt = f"{arch_text.strip()}\n\nWrite {task['wiring_file']} now. Output only the code."
                    else:  # C
                        iface = build_interface_block(task)
                        coder_prompt = (
                            f"Architect's reasoning:\n{arch_text.strip()}\n\n"
                            f"{iface}\n\n"
                            f"Write {task['wiring_file']} based on the architect's reasoning. Output only the code."
                        )
                    try:
                        text, ent, elapsed = gen_coder(coder_llm, coder_prompt, CODER["preset"])
                    except Exception as e:
                        print(f"    {cond_name} {task['id']} r{rep}: CODER ERROR {e}", flush=True)
                        record = {"condition": cond_name, "architect": arch["label"],
                                  "task": task["id"], "repeat": rep,
                                  "passed": 0, "total": len(task["tests"]), "ok": False,
                                  "entropy": 0.0, "elapsed": 0.0, "error": f"coder: {str(e)[:200]}"}
                        all_results.append(record)
                        with open(OUT, "a", encoding="utf-8") as f:
                            f.write(json.dumps(record) + "\n")
                        continue
                    code = extract_code(text)
                    with tempfile.TemporaryDirectory() as td:
                        passed, total, failures = test_wiring_file(code, task, td)
                    ok = passed == total
                    total_elapsed = elapsed + arch_elapsed
                    status = "PASS" if ok else f"{passed}/{total}"
                    print(f"    {cond_name} {task['id']} r{rep}: {status}  ent={ent:.4f}  {total_elapsed:.1f}s", flush=True)
                    if not ok and failures:
                        for fail in failures[:2]:
                            print(f"      FAIL: {fail}", flush=True)
                    record = {
                        "condition": cond_name, "architect": arch["label"],
                        "task": task["id"], "repeat": rep,
                        "passed": passed, "total": total, "ok": ok,
                        "entropy": ent, "elapsed": total_elapsed,
                        "architect_entropy": arch_ent, "architect_elapsed": arch_elapsed,
                        "architect_output": arch_text[:2000],
                        "code": code[:2000], "raw": text[:500],
                    }
                    all_results.append(record)
                    with open(OUT, "a", encoding="utf-8") as f:
                        f.write(json.dumps(record) + "\n")

        # Unload coder before next architect
        del coder_llm
        gc.collect()
        time.sleep(2)

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n{'='*70}", flush=True)
    print("SUMMARY", flush=True)
    print(f"{'='*70}", flush=True)

    conditions_order = ["control", "A", "B", "C", "D", "E"]
    task_ids = [t["id"] for t in TASKS]

    # Per-condition summary (aggregate across architects)
    header = f"  {'Condition':<22} " + " ".join(f"{t:>8}" for t in task_ids) + f" {'Total':>8}"
    print(header, flush=True)
    print(f"  {'-'*22} " + " ".join(f"{'-'*8}" for _ in task_ids) + f" {'-'*8}", flush=True)

    for cond in conditions_order:
        cells = []
        total_pass = 0
        total_total = 0
        for tid in task_ids:
            recs = [r for r in all_results if r["condition"] == cond and r["task"] == tid]
            p = sum(r["passed"] for r in recs)
            t = sum(r["total"] for r in recs)
            total_pass += p
            total_total += t
            cells.append(f"{p}/{t}" if t > 0 else "—")
        total_str = f"{total_pass}/{total_total}" if total_total > 0 else "—"
        print(f"  {cond:<22} " + " ".join(f"{c:>8}" for c in cells) + f" {total_str:>8}", flush=True)

    # Per-architect breakdown for A and C
    print(f"\n  Per-architect breakdown (conditions A and C):", flush=True)
    for cond in ["A", "C"]:
        for arch in ARCHITECTS:
            al = arch["label"]
            recs = [r for r in all_results if r["condition"] == cond and r.get("architect") == al]
            if not recs:
                continue
            p = sum(r["passed"] for r in recs)
            t = sum(r["total"] for r in recs)
            ok = sum(1 for r in recs if r["ok"])
            print(f"    {cond} / {al:<20}: {p}/{t} tests, {ok}/{len(recs)} tasks fully passed", flush=True)

    print(f"\n  Results saved to {OUT}", flush=True)


if __name__ == "__main__":
    main()
