# Local Model Calibration Kit

Calibrate your local GGUF model's coding behavior. Get a model-specific
analysis file any AI coding agent reads as standing instructions.

## What you get

After one calibration run:

- **An entropy signal** (or explicit proof none works) for your specific
  model, with direction, threshold, and separation score
- **An intervention order** — which repair strategies work, ranked by
  coverage, with per-error-type routing
- **A cost ceiling** — max recovery stages, bail conditions, when to stop
  trying
- **Negative results** — what doesn't work for your model, so you don't
  waste time on it
- **An `AgentAnalysis.md` file** — drop it into any project and Devin,
  Claude Code, Cursor, or 20+ other agents read it as standing instructions

If you provide an architect/planner model, you also get:

- **Planner->coder channel sweep** — trace vs prompt vs decompose, short
  vs long, with coverage numbers per channel
- **Architect entropy signals** — plateau and first-spike trajectory that
  predict whether the architect's output will be useful to the coder
- **Cross-signal** — does the architect's entropy spike location predict
  whether the coder will recover from failure?

Every finding includes the data behind it. No hand-written rules, no
guesses — just what your model actually did on calibration tasks.

## Built to keep improving

The kit doesn't just hand you fixed settings — it walks your agent through
finding its own, reasoning over its own model's calibration data. The
reflective step (`core_sweep.py`) pushes past the 9 built-in entropy
signals and 7 interventions toward whatever pattern your specific model
actually responds to. If your agent finds something the kit doesn't
already know, that's the interesting result, not a dead end: a human-gated
submission flow (`federation.py`) sends it back — benchmarked, sanitized,
nothing leaves your machine without you pressing y — and verified
improvements get folded into future releases. Buy once, keep getting
updates by pulling from the private repo you're invited to when you run
`register.py` (see Quickstart step 2).

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Register for repo updates (run once — invites you to the private repo)
python register.py --license-key bak_YOUR_KEY --github-user YOUR_USERNAME

# 3. Calibrate your model
python _calibrate_pipeline.py --model your-model.gguf

# 4. Export the analysis
python export_playbook.py --profile _calibration_profile_<label>.json --output AgentAnalysis.md

# 5. Drop AgentAnalysis.md into your project root
#    Your agent reads it automatically.
```

With an architect/planner model:

```bash
python _calibrate_pipeline.py --model coder.gguf --architect architect.gguf
python export_playbook.py \
    --profile _calibration_profile_<coder>.json \
    --architect _calibration_profile_<architect>.json \
    --output AgentAnalysis.md
```

Adaptive (minimum-compute) calibration — stops early when it has enough data:

```bash
python _calibrate_adaptive.py --model your-model.gguf
```

## Requirements

- Python 3.10+
- `llama-cpp-python` and `numpy` (see `requirements.txt`)
- A GGUF model (3-8B recommended, but any size works)
- A GPU is recommended but not required. Works on NVIDIA CUDA, AMD ROCm,
  Apple Metal, or CPU-only. CUDA is fastest; CPU works but takes longer.
- The kit auto-detects available VRAM and system RAM. If your model fits
  in your available memory, calibration will run.

## Before you calibrate

Check your model's config. The calibration sweeps sampling parameters
around the model's recommended values — wrong starting values produce
garbage data. Check `CORE_MODEL_CONFIGS.md` for verified configs, or check
the model's HuggingFace card.

The sweep discovers values — it does not hardcode them. It uses the
card-recommended values as a starting point and explores around them.
You don't tell it what to try; it tells you what worked.

Common gotchas:
- **Thinking models** need higher `max_tokens` (4096+) or they produce no
  output — thinking tokens consume the budget silently
- **Some models** require `presence_penalty` in instruct mode or outputs
  degenerate — check the card
- **Some models** are designed for greedy decoding (`temp=0.0`) — check
  the card
- **Some models** disable `top_k` — check the card

See `METHODOLOGY.md` for the full knob reference and `CORE_MODEL_CONFIGS.md`
for verified configs.

## Execution sandbox

The calibrator includes a Python-level sandbox (`_sandbox.py`) that is
auto-injected into every piece of model-generated code before it runs.
The sandbox blocks:

- Network access (`socket`, `create_connection`)
- Process spawning (`subprocess`, `os.system/popen`)
- `ctypes` (direct C function calls)
- Dangerous os functions (`exec*`, `spawn*`, `fork`, `kill`, `chmod`,
  `chown`, `symlink`, `link`)
- File writes outside the task's temp directory
- Blocked imports (`ctypes`, `multiprocessing`, `signal`, `pickle`,
  `marshal`)

The model's code only needs to read input files, process data, write
output files, and import sibling modules — all within the temp dir. The
sandbox blocks exactly the things the model's code should never do.

**What the sandbox does NOT block:** escape via `__subclasses__`
introspection, C extensions that bypass Python, memory exhaustion, CPU
beyond the 15-second timeout. Threat model is accidental damage from
model output, not a determined adversary. For hard sandboxing, run the
calibrator inside a container, VM, or firejail — it works fine inside
any of those.

## Reflect and experiment

After calibration, run `core_sweep.py` to analyze the results:

```bash
python core_sweep.py --profile _calibration_profile_<label>.json
```

This injects reflective prompts into your workspace:
1. Investigate the raw data by hand — patterns the automated analysis
   might have missed
2. What trends do you see?
3. What is yet untested?
4. How would you test it?
5. Now run the experiments
6. Reflect on the process

The pipeline analysis runs automatically — `export_playbook.py` renders
all findings from the profile JSON. But the pipeline can only report what
it measured. Investigating the raw data yourself is strongly recommended.

## Contribute improvements back

If your experiments produce a verified improvement over the stock
baseline, run `federation.py`:

```bash
python federation.py --profile _calibration_profile_<label>.json
```

This runs the federation gate:
1. Benchmarks your experimental branch against the stock baseline
2. Sanitizes all data (scrubs PII, company names, private code)
3. Shows a human y/n prompt with the diff and metrics
4. **Track A (yes):** submits the diff + metrics to the developer
5. **Track B (no):** submits a 4-sentence anonymized summary instead

No telemetry is sent until a human explicitly approves it. See
`LICENSE.md` for the grant-back terms.

## Examples

The `examples/` directory shows two pre-rendered analyses:

- **`granite_agents.md`** — Granite 4.1 3B. Entropy signal works
  (head_entropy, separation 0.91). Two recovery stages have real
  coverage (errors_nudge 33%, bounce 25%).
- **`qwen_agents.md`** — Qwen3-4B-Instruct. Entropy signal doesn't work
  (separation 0.00). No recovery stage recovered anything.

Same calibrator, opposite conclusions. There is no universal config.
Your model needs its own calibration.

## File manifest

| File | What it does |
|---|---|
| `SKILL.md` | Agent entry point — read this first. Full instructions for autonomous agents. |
| `LICENSE.md` | Custom EULA with grant-back clause. Read before using. |
| `METHODOLOGY.md` | Every knob, every phase, every signal. Read to understand what calibration does. |
| `CORE_MODEL_CONFIGS.md` | Verified sampling configs for common GGUF models. Check before calibrating. |
| `requirements.txt` | Python dependencies. |
| `_calibrate_pipeline.py` | Full 4-phase calibration runner (probe -> sweep -> analyze -> recommend). |
| `_calibrate_adaptive.py` | Minimum-compute adaptive calibration (stops early when enough data). |
| `_calibration_signals.py` | Signal analysis, early-exit logic, bail thresholds. |
| `_multifile_assembly.py` | Model loading, task definitions, prompts, code extraction, thinking stripping. |
| `_solve_pipeline.py` | Entropy capture, generation with trajectories, architect generation, test execution. |
| `_final_combined_test_v2.py` | Dynamic calibration and adaptive prompt functions. |
| `_arch_skel_hard.py` | Hard coding tasks and tests (the calibration task suite). |
| `_test_harness.py` | Test harness used by the solving pipeline. |
| `_sandbox.py` | Python-level execution sandbox for model-generated code. |
| `export_playbook.py` | Profile JSON -> AgentAnalysis.md exporter. |
| `core_sweep.py` | Reflective prompt injection — analyze trends and propose experiments. |
| `federation.py` | Local verification gate — benchmarks, sanitizes, human y/n, Track A/B submission. Submits to a webhook the developer operates separately. |
| `examples/` | Pre-rendered analyses from two models showing opposite conclusions. |

## How it works

1. **Probe:** Run your model on calibration tasks. Capture entropy
   trajectory, pass/fail, error type, time.
2. **Intervention sweep:** For each failure, try all recovery
   interventions in isolation (error feedback, temp retry, skeleton-fill,
   architect prompt, architect trace short/long, decompose).
3. **Analysis:** Rank entropy signals by separation. Compute coverage
   matrix. Greedy set cover for intervention order. Per-error-type
   effectiveness.
4. **Export:** Render findings into `AgentAnalysis.md` with specific
   numbers, negative results, and compute savings estimates.

See `METHODOLOGY.md` for the full explanation.

## Scope

The pipeline can sweep large candidate spaces — it may generate 200+
candidates to find the one that fixes an obscure bug. What calibration
changes is **how efficiently** it searches. A calibrated entropy signal
lets you test the most-likely-wrong candidates first and bail early,
cutting a 200-candidate sweep to ~60. Without a signal (or if the signal
doesn't work for this model), you test all 200.

What calibration does NOT do:
- Give the model context it doesn't have
- Improve multi-turn reasoning over thousands of lines (context/RAG problem)
- Calibrate tool use, agentic loops, or long-horizon planning
- Handle tasks with no deterministic pass/fail signal

## Security and privacy

- **No telemetry during execution.** Calibration runs entirely locally.
- **Phone-home is gated.** `federation.py` blocks until benchmarking
  completes AND a human presses y at a visible CLI prompt.
- **Data sanitization.** All submitted data is scrubbed: PII, company
  names, API keys, private variable names stripped before transmission.
- **Boundary isolation.** `federation.py` only diffs files within the
  `calibration-kit/` directory. It cannot read parent directories or
  private source code.
- **Track B fallback.** If you say no, only a 4-sentence anonymized
  summary is sent — no code, no diffs, no identifiers.

## Pricing

$4.99 USDC via AgentMart. Seller keeps 97% (3% platform fee).

## License

Custom source-available EULA with a grant-back clause. See `LICENSE.md`
for full terms.
