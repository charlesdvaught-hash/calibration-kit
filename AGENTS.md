# AGENTS.md — Calibration Kit

Local working copy: `C:\Users\charl\OneDrive\Documents\calibration-kit`
Release staging (pushes to GitHub): `C:\Users\charl\calibration-kit-release`
Public evidence repo: `C:\Users\charl\calibration-kit-public`
Private repo: `github.com/LocalLLMLab/calibration-kit` (v1.0 tagged at commit 14593ea)
Public repo: `github.com/charlesdvaught-hash/calibration-kit-public`

## What this project is

A Python CLI that calibrates local GGUF models' coding behavior. One run
captures ~170 candidate statistics in a single generation pass, corrects
for multiple comparisons, validates on both record-level and task-level
holdouts, and produces an agent-readable playbook. Sold through Polar at
$59.99 one-time; buyers get read access to the private repo.

## Key commands

- `python calibrate.py run --model X.gguf` — full calibration
- `python calibrate.py reanalyze --raw _calibration_X_raw.jsonl` — recompute analysis from saved raws, no GPU
- `python calibrate.py validate-tasks --tasks FILE.json` — prove custom task references against their own tests
- `python calibrate.py report --profile X.json --data X.jsonl --output X.html` — HTML report
- `python calibrate.py export --profile X.json --output AgentAnalysis.md` — agent playbook
- `python calibrate.py proxy --upstream http://127.0.0.1:8080 --profile X.json` — run the OpenAI-compatible calibration proxy
- `python _task_bank.py` — verify every function task's expected values

## Verification

- `python -c "import ast,glob; [ast.parse(open(f,encoding='utf-8').read()) for f in glob.glob('*.py') + glob.glob('calibration_proxy/*.py')]"` — syntax check all Python
- `python calibrate.py models` — verify model loading works
- Network-free check: `python -c "print(all(w not in open('federation.py',encoding='utf-8').read() for w in ('urllib','socket','urlopen','requests')))"`

## Architecture notes

- Signal capture is one-pass: ~170 candidates computed from logits in a
  single generation, persisted as 32-point downsampled series for
  GPU-free reanalysis. No separate calibration arms.
- Two holdout levels reported in every profile:
  - `holdout_validation` (record-level): does the signal separate new generations?
  - `task_holdout_validation` (task-level): does it generalize to tasks it never saw?
  - `transfer_estimate`: 300 random task splits, the usable number at small bank sizes
- Direction is model-specific: high entropy can mean wrong OR right. The
  pipeline discovers direction, never assumes it.
- `none` is a valid result. A statistically supported `none` with power
  analysis is the honest answer for models with no signal.
- No network code anywhere. `federation.py` writes a local file only.
- Thinking tags in Python source use unicode escapes
  (`\u003c\u002fthink\u003e`) — never raw tags, they get stripped by tooling.
- EAT thinking-boundary detection requires single-token `</think>` marker;
  multi-token markers are rejected to avoid false positives.

## Session log — 2026-09-05

### Task-level holdout + transfer estimate
- Added `task_holdout_validate()` to `_calibrate_pipeline.py` — splits by
  task, not record. Whole tasks excluded from selection and fitting.
- Added `transfer_estimate` — takes the run's selected signal, re-scores
  on held-out tasks across 300 random task splits.
- Results on existing raws (via `reanalyze`, no GPU):
  - Qwen: signal transfers (0.73 mean balanced accuracy, 92% of splits
    above chance)
  - Granite: task-selected signal went below chance (0.87 train → 0.47
    test) — the failure mode the check exists to catch
- Updated report rendering to show both holdouts side by side.
- Updated METHODOLOGY.md, README.md, SKILL.md, OUTCOME_005, CHANGELOG.

### Benchmark audit
- Audited every failure in both 60-task raws for harness-level mislabeling.
- Found zero false failures — every TRACEBACK was the model's own code.
- Found 3 assembly tests penalizing behavior the spec never stated:
  - `filter`/missing_column: spec only mentioned missing file, not missing column
  - `validator`/valid_data: spec ambiguous on whether output file written when valid
  - `report`/empty_input: spec didn't specify output shape (model wrapped in metadata)
- Clarified all 3 specs in `_multifile_assembly.py`.
- No test was impossible (every test passed in at least one generation).
- Published 60-task numbers were measured pre-clarification — future runs
  may show slightly fewer unfair failures.

### Release
- `v1.0` tagged on `LocalLLMLab/calibration-kit` (commit 14593ea, verified
  via `git ls-remote --tags origin`).
- Polar product live at $59.99 with early-bird code `thanksforyourtesting`.
- Checkout link wired into README on both repos.
- Public evidence repo synced: `charlesdvaught-hash/calibration-kit-public`
  (commit d57d650) — README rewritten, examples replaced with 60-task
  analyses, stale mini-coder example removed.

### Files touched this session
- `_calibrate_pipeline.py` — `task_holdout_validate()`, `transfer_estimate`, report rendering
- `_multifile_assembly.py` — 3 spec clarifications (filter, validator, report)
- `README.md` — both repos
- `SKILL.md` — transfer result added
- `METHODOLOGY.md` — two-holdouts section
- `CHANGELOG.md` — new top entry
- `STATUS.txt` — full rewrite (local only, gitignored)
- `research/OUTCOME_005_qwen_60task_expanded.md` — Part D + fixed contradiction
- `examples/qwen60_*`, `examples/granite60_*` — regenerated with task-level data

## Session log - 2026-09-06

### Signal-based failure routing (pre-test)
- Added _signal_failure_routing() to _calibrate_pipeline.py (Phase 3,
  step 3i): splits the run's failures on whichever captured signal best
  separates their error-type distributions, then reports each cluster's
  dominant error types and per-intervention recovery rates.
- Produces pre-test routing rules ("if signal reads this way, expect these
  failure modes - try X first"), usable before tests execute. Distinct
  from error_type_effectiveness, which needs test results first.
- All candidate signals tested neutrally - no preference for the pass/fail
  calibrated signal. On Qwen3-8B, 
_tokens won (sep 1.93) over
  	hink_frac (1.67); on another model it may differ.
- Rendered in text report (phase4), HTML report (
eport_html.py), and
  exported playbook (export_playbook.py 
ender_signal_routing).

### Qwen3-8B Q5_K_M thinking-mode calibration (224-task bank)
- Built _humaneval_convert.py: converts OpenAI HumanEval (MIT) to kit
  task format, proves every task against its canonical solution.
  _humaneval_tasks.json = 164 tasks; combined bank = 224.
- First probe attempt crashed on max_tokens=None vs max(4096) -
  fixed in gen_calibrated() (normalize None before lower bound).
- Non-thinking probe DISCARDED: contaminated - 27/34 failures had
  think_boundary=0 at n_tokens=3072 (spontaneous reasoning + truncation
  artifact), think_frac was measuring mode-entry not correctness.
- Full thinking-mode run: temp=0.6/top_p=0.95/top_k=20, 224 probes,
  37 failures, 111 intervention runs, 17 recoverable.
- Signal: 	hink_frac high=good, d=+2.072, p=0.000. Record holdout
  0.971->0.809, task holdout 0.949->0.773, transfer 0.838 mean (100% of
  300 splits above chance).
- Failure split: think_frac>0.5 = "thought but wrong" (assertion/logic/
  name_error/type_error, 42% test_retry recovery); <=0.5 = "didn't engage"
  (syntax/empty_output, 32%). name_error + type_error unrecoverable by any
  intervention.

### Housekeeping
- Deleted stray _moltbook_*.py scratch scripts (contained a hardcoded
  API key - never committed, now gone from the folder entirely).
- _humaneval_data/ is a HF cache dir - never commit; gitignored.

### Files touched this session
- _calibrate_pipeline.py - _signal_failure_routing() + report section
- 
eport_html.py - pre-test routing section in HTML report
- export_playbook.py - 
ender_signal_routing() section
- README.md, METHODOLOGY.md, SKILL.md, CHANGELOG.md,
  CUSTOM_TASKS.md - feature docs + stale "no signal" wording fixed
- examples/qwen3-8b_* - new example set (profile/report/agents/raw/txt)
