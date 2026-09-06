# Local Model Calibration Kit

Calibrate your local GGUF model's coding behavior. Get a model-specific
analysis file any AI coding agent reads as standing instructions.

## Scope

This is not a "know if your model is right about anything" tool. It
calibrates against **benchmark-verifiable pass/fail tasks** — code with
automated tests. Every entropy signal, threshold, and intervention rank in
this kit comes from one question: did the generated code pass its tests,
yes or no. It has not been tested on open-ended or subjective output
(freeform Q&A, creative writing, anything without an automated correctness
check) — the entropy signal there is unproven, not assumed to transfer.
If your use case doesn't reduce to pass/fail, this isn't calibrated for it.

## What you get

After one calibration run:

- **A signal matched to what *your* model's own right and wrong look like**
  — or an explicit `none`. The kit searches ~170 candidate statistics over
  your model's own generations, corrects for having searched them all, and
  validates the winner two ways: on held-out records (does it separate
  new generations?) and on held-out *tasks* (does it separate generations
  of tasks it never saw?). Direction is discovered, never assumed: high can
  mean wrong, high can mean right, and which one it is differs by model.
  So far two of four models have a usable signal, and both transfer to
  unseen tasks — the other two got an honest `none`. Nothing here
  transfers between models, which is exactly why it has to be run against
  yours.
- **The statistical power behind that verdict**, so `none` is
  interpretable. "This model has no entropy signal" and "this run was too
  small to see one" are different answers, and the report tells you which,
  with the observed effect size, the smallest effect the run could have
  detected, and the `--repeats` setting that would settle it.
- **An intervention order** — which repair strategies work, ranked by
  coverage, with per-error-type routing
- **Pre-test failure routing** — when a generation is going to fail, the
  signal often predicts *which kind* of failure it will be (e.g.
  disengaged/empty output vs a real logic bug) before the tests run, and
  which intervention to reach for first in each case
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
reflective step (`core_sweep.py`) pushes past the ~170 candidate
statistics already captured in a single generation pass and the 7
interventions toward whatever pattern your specific model actually
responds to. If your agent finds something the kit doesn't
already know, that's the interesting result, not a dead end: a human-gated
submission flow (`federation.py`) sends it back — benchmarked, sanitized,
nothing leaves your machine at all — and verified improvements get folded
into future releases. Buy once, keep getting updates: your purchase invites
you to the private repository as a collaborator, so `git pull` is the
update channel.

## Quickstart

Everything runs through one command, `calibrate.py`.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Tell the kit where your GGUF files live
#    (Windows PowerShell:  $env:CALIBRATION_KIT_MODEL_DIR="$env:USERPROFILE\Downloads")
export CALIBRATION_KIT_MODEL_DIR=/path/to/your/models

# 3. See what the kit can find, and which models have a preset on file
python calibrate.py models

# 4. Find out how long this will take on your machine, before you start
python calibrate.py estimate --model your-model.gguf

# 5. Calibrate
python calibrate.py run --model your-model.gguf

# 6. Export the analysis your agent reads
python calibrate.py export --profile _calibration_<label>.json --output AgentAnalysis.md

# 7. Render the same findings as a page you can look at
python calibrate.py report --profile _calibration_<label>.json

# 8. Drop AgentAnalysis.md into your project root.
#    Your agent reads it automatically.
```

Two outputs, same data. `export` writes `AgentAnalysis.md` for an agent to
read as standing instructions. `report` writes a self-contained HTML page for
a person to look at: the rule, the distributions behind it, every candidate
signal against what the run could actually detect, what repaired failures, and
what is worth a follow-up run. No dependencies, no build step, no network —
open the file or drop it on a static host.

If the analysis later improves, you do not re-run the model:

```bash
python calibrate.py reanalyze --raw _calibration_<label>_raw.jsonl
```

That rebuilds the profile and report from the generations already stored, so
old runs stay comparable with new ones.

### One model is enough

**You do not need two models.** The architect is optional and always was, and
measured against the 18-task runs in `examples/` it is worth about three
percent:

| model | recoverable, all 7 strategies | recoverable, coder-only 3 | needs the architect |
|---|---|---|---|
| qwen3-4b-instruct | 30/33 (91%) | 29/33 (88%) | 1 failure (3%) |
| granite-4.1-3b | 18/29 (62%) | 17/29 (59%) | 1 failure (3%) |

Running coder-only keeps **97%** and **94%** of every recovery those runs
could achieve, on one GPU with one download. The three coder-only strategies
(`test_retry`, `temp_retry`, `skeleton_fill`) do nearly all the work; the
four architect-driven ones between them uniquely rescued exactly one failure
per model.

Add an architect if you already have a second model loaded and want the
planner→coder channel sweep and the cross-signal. Don't download one just for
this.

With an architect/planner model:

```bash
python calibrate.py run --model coder.gguf --architect architect.gguf
python calibrate.py export \
    --profile _calibration_<coder>.json \
    --architect _calibration_<architect>.json \
    --output AgentAnalysis.md
```

Adaptive (minimum-compute) calibration — stops early when it has enough data:

```bash
python calibrate.py adaptive --model your-model.gguf
```

### Bring your own tasks

The built-in bank targets the cusp-of-failure region for small coding
models, but the most informative tasks are the ones your deployment actually
runs. You can calibrate on your own pass/fail function tasks:

```bash
python calibrate.py validate-tasks my_tasks.json   # prove the answers first
python calibrate.py run --model your-model.gguf --tasks my_tasks.json
```

Every custom task ships a reference implementation, and the kit proves each
expected value against it before any GPU time is spent — a wrong
ground-truth answer is refused, not warned about. Runs record the task
file's hash so results from different task sets are never silently mixed.
Schema and rules: `CUSTOM_TASKS.md`.

A HumanEval-derived bank also ships (`_humaneval_tasks.json`, built by
`_humaneval_convert.py` from the OpenAI HumanEval dataset, MIT-licensed).
Provenance and the contamination caveat are documented in
`CUSTOM_TASKS.md` — short version: HumanEval is public and has been in
training data since 2021, so treat pass rates on it as a floor and lean on
the task-level holdout for the signal claims.

The older scripts (`_calibrate_pipeline.py`, `_calibrate_adaptive.py`,
`export_playbook.py`) still work if you call them directly. You shouldn't
need to.

## Reproducibility, and how to actually re-test

Runs are **reproducible by default**: a fixed sampling seed means the same
command produces the same generations. That is deliberate — a published
result should be reproducible.

It also means **re-running the same command is not a second sample.** It
replays the identical generations, byte for byte. If you re-run to check
whether your signal is stable and get a perfect match, you have not validated
anything; you have re-read the same data.

To draw a genuinely independent sample from the same model and settings,
change the seed:

```bash
python calibrate.py run --model your-model.gguf --repeats 10            # run 1
python calibrate.py run --model your-model.gguf --repeats 10 --seed 77  # independent run 2
```

The seed is recorded in the profile and forms part of the checkpoint
signature, so two seeds can never share a checkpoint or be silently mixed.

`--probe-only` skips the repair sweep and answers the signal question alone,
which makes a second sample cheap — usually minutes rather than hours.

## Interrupted runs resume themselves

Every probe generation and every intervention attempt is written to a
checkpoint file the moment it finishes. If a run is interrupted — a crash,
a reboot, a closed terminal, a machine that went to sleep — run the exact
same command again and it picks up where it stopped. Completed work is
reloaded, not regenerated.

```bash
python calibrate.py run --model your-model.gguf     # interrupted at 40%
python calibrate.py run --model your-model.gguf     # resumes at 40%
```

Resume is deliberately strict. The checkpoint is reused only if the model,
the full sampling preset, the repeat count, the thinking flag, the
architect, the task list, and the pipeline version are all identical to the
interrupted attempt. Change any of them and the old checkpoint is set aside
as a `.stale` file and the run starts clean — half a run at one temperature
and half at another is worse than no run at all.

`--no-resume` forces a clean start. Checkpoint files are deleted
automatically once a run completes.

## Will my settings actually be used?

Yes, and the run proves it rather than asking you to trust it. Every run
opens with a table of the sampling values it is about to use and where each
one came from:

```
  Sampling settings actually in use this run:
    temp             = 0.0      [registry (card-verified)]
    top_k            = 20       [registry (card-verified)]
    top_p            = 0.8      [CLI override]
    thinking         = False    [registry (card-verified)]
```

Three sources are possible:

- **registry (card-verified)** — a preset shipped with the kit, taken from
  the model's own card.
- **CLI override** — a value you passed with `--temp` / `--top-p` /
  `--top-k` / `--min-p` / `--repeat-penalty` / `--presence-penalty` /
  `--thinking`.
- **GENERIC DEFAULT (unverified)** — the kit has no preset for this model
  and is falling back to neutral values it has not verified against
  anything. This is flagged inline with `<-- UNVERIFIED`.

The same information is written into the profile JSON as
`config_provenance`, along with `pipeline_version` and an
`unverified_preset` boolean. A result can always be traced back to the
settings that produced it, and a run on unverified defaults says so in its
own output file.

**A generic default produces data, not an error.** The data is not
trustworthy. If `calibrate.py models` says a model has no preset on file,
look up its card and pass the values.

## Requirements

- Python 3.10+
- `llama-cpp-python` and `numpy` (see `requirements.txt`)
- A GGUF model (3-8B recommended, but any size works)
- A GPU is recommended but not required. Works on NVIDIA CUDA, AMD ROCm,
  Apple Metal, or CPU-only. CUDA is fastest; CPU works but takes longer.
- The kit auto-detects available VRAM and system RAM. If your model fits
  in your available memory, calibration will run.

## How long does a run take?

It depends on your hardware, the model, and — for Phase 2 — how often your
model fails, which nobody knows until Phase 1 finishes. So measure it
instead of guessing:

```bash
python calibrate.py estimate --model your-model.gguf
```

This loads the model, times a real generation, and prints a phase-by-phase
estimate and a range. For reference, a 3B model at ~140 tokens/sec with no
architect lands around 15 minutes; adding an architect roughly doubles
Phase 2, and a larger model scales with its token rate.

## Running long calibrations in the background (Windows)

```powershell
Start-Process cmd.exe -ArgumentList '/c','python calibrate.py run --model "your-model.gguf" > calib_run.log 2> calib_run.err.log' -NoNewWindow -PassThru
```

`Start-Process -RedirectStandardOutput/-RedirectStandardError` also works.
It used to crash on line 1 in some configurations, because a background
process with no attached console gets `sys.stdout = None` and the scripts
called `sys.stdout.reconfigure(...)` unguarded. That call is now guarded
everywhere, so neither launch style fails this way.

Don't let the machine sleep mid-run, and don't assume a run is alive just
because a log file exists and a PID came back. Check that the process is
still running, that GPU utilization is non-zero (`nvidia-smi`), and that
the log file is still growing. If it did die, just re-run the same command
— it resumes.

## Known limitations

- **The `__subclasses__` sandbox escape is open.** See the Execution
  sandbox section. The threat model is accidental damage from model
  output, not a determined adversary.
- **Scope is benchmark-verifiable pass/fail code tasks.** See Scope. The
  entropy signal is not tested on open-ended or subjective output.
- **Signals are distribution-level only.** Everything the kit measures
  comes from the output logit distribution — entropy, surprisal, KL
  divergence, commitment mass, trajectory shape. Techniques that need
  intermediate-layer hidden states (logit lens, linear probes) are not
  available on the GGUF/llama.cpp backend and are not claimed.
- **The evidence base is small.** See Examples for exactly which models
  have been calibrated and under which pipeline version.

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
4. **Track A (yes):** writes the diff + metrics to `contribution_track_A.json`
5. **Track B (no):** writes a 4-sentence anonymized summary instead

Nothing is transmitted — there is no server on the other end. The gate
writes a file you can read in full, and you send it by opening a pull
request or an issue on the repository you already have access to. See
`LICENSE.md` for the grant-back terms.

## Examples

`examples/` holds every calibration run, with raw records. **Read these before
buying.** They disagree with each other, and that is the point.

### The signal exists. It is per-model, and it is not where the field looked.

For `Qwen_Qwen3-4B-Instruct-2507-Q5_K_L.gguf`, the **first ten tokens** of a
generation predict whether the finished code passes its tests. Confirmed on
**three independent samples**, pre-registered before the confirming data
existed:

| signal | direction | run 2 | run 3 | p |
|---|---|---|---|---|
| `first10_max` | high=good | +0.784 | **+0.765** | <0.0001 |
| `first10_std` | high=good | +0.707 | **+0.670** | 0.0005 |
| `phi_first10_mean` | high=bad | −0.594 | **−0.624** | 0.0014 |
| `q_argmax` | high=good | +0.634 | **+0.821** | 0.00005 |
| `q1_over_mean` | high=bad | −0.665 | **−0.630** | 0.0010 |

Effect sizes held to within 0.04 across independent samples.

**Update, 2026-09-05 — scoped to the task set.** On the 60-task bank (two
independent samples), those directions held but significance did not
replicate; the signal that survived was different (`max_entropy` /
`plateau_start_quartile`, high=bad, d≈−1.0). The signature turned out to
be a property of the model *and the task distribution*, not the model
file alone — which is the kit's own premise operating on its own history.
Full record: `research/OUTCOME_005_qwen_60task_expanded.md`.

**What it means:** on the original task bank, a correct generation opens
with a brief sharp burst of genuine uncertainty — the model weighing
alternatives — then settles. An incorrect one opens flat and uniformly
committed. Early confidence predicted *wrongness* — there.

**On the exact same data**, the statistics everyone reports find nothing:
`max_entropy` d=+0.17 (p=0.39), `mean_entropy` d=+0.15 (p=0.46). A short
opening spike followed by a long calm tail averages to the same number as a
flat middling trajectory. Averaging over a whole generation destroys this
signal by construction — and then pooling that across models cancels whatever
survives.

### What you should expect

| model | bank | probes (unique) | failures | usable signal | recoverable |
|---|---|---|---|---|---|
| Qwen3-8B (Q5_K_M, thinking mode) | 224-task (164 HumanEval + 60 built-in) | 224 | 37 | yes — `think_frac`, high=good; **transfers to unseen tasks** (0.838 mean, above chance in 100% of 300 splits) | 17/37 |
| Qwen3-4B-Instruct-2507 (Q5_K_L) | 60-task | 108 | 20 | yes — `max_entropy`/plateau, high=bad; **transfers to unseen tasks** (0.73, above chance in 92% of splits) | 11/20 |
| granite-4.1-3b (Q5_K_M) | 60-task | 60 | 8 | none — underpowered (MDE d≥1.06); task-level check: below chance | 4/8 |
| Qwen3-4B-Instruct-2507 (Q5_K_L) | 18-task (superseded) | 180 ×3 | 32–33 | yes — early-window, replicated *on that bank only* | 30/33 |
| granite-4.1-3b (Q5_K_M) | 18-task (superseded) | 108 | 29 | none, at MDE d≥0.61 | 18/29 |
| mini-coder-4b (Q8_0) | 18-task (superseded) | 36 | 11 | none | 4/11 |

Across the current banks: two models have usable signals that transfer to
unseen tasks, two do not. **That is the honest number,
and it is why you run this rather than copy someone's config.** A model with
no signal is a real answer — it tells you not to spend compute on a gate that
buys nothing, and you still get the repair routing, which works on all of them.

### Scope: the file, not the family

Every result above is scoped to one model, at one size, **at one
quantization**. Entropy is a property of the logit distribution and
quantization changes that distribution, so a Q4 of the same weights is a
different subject and needs its own run. Profiles record the exact filename,
the detected quantization tag and a file fingerprint; a run from a different
file will not overwrite an existing profile.

### What keeps per-model honest

If every model gets its own story, no story can be wrong. Four checks run
inside each single run:

- a **permutation test**, so a direction is never read off the sign of a noisy
  mean difference;
- **Benjamini-Hochberg correction** across all ~170 candidate statistics, so
  scanning cannot manufacture a winner;
- a **held-out split** — signal chosen and threshold fitted on training
  records, scored on records neither decision touched (qwen: train 0.631 →
  test 0.707);
- **`--seed`**, because re-running with the same seed replays identical
  generations; a real second sample needs a different one, and the kit says so.

Findings that survived those got pre-registered and re-tested on fresh data
anyway. The full chain, including a withdrawn claim and a test that was
designed wrong, is in `research/`.

### The examples themselves

**Current:**

- **`qwen3-8b_*`** — the 224-task bank (164 HumanEval + 60 built-in harder
  tasks), Qwen3-8B in thinking mode at recommended sampling settings.
  `think_frac` (fraction of the generation spent in reasoning tokens),
  high=good, survives correction and transfers to unseen tasks (0.838 mean
  balanced accuracy, above chance in 100% of 300 task splits). Also the
  first run with pre-test failure routing: a generation-length signal
  separates "didn't engage" failures (syntax/empty output) from
  "thought but got it wrong" failures (assertion/logic).
- **`qwen60_*`** — profile, report, AgentAnalysis, and a seed-77 replication
  (`qwen60_seed77_*`). The model with a signal on the 60-task bank:
  `max_entropy`/plateau, high=bad — and a clear demonstration that a
  signature is per-model *and per-task-set*: the 18-task early-window
  result did not replicate here.
- **`granite60_*`** — no usable signal, underpowered at 8 failures
  (MDE d≥1.06), with a working coder-side repair order. The `none` case,
  delivered honestly.

**Superseded (18-task bank — kept as the receipt trail):**

- **`qwen_agents.md` / `qwen_report.html`** — the early-window signal that
  replicated three times *on that bank*. Also the sharpest repair result:
  `test_retry` recovers **18/20 logic errors (90%)** and **0/13 assertion
  errors**.
- **`granite_agents.md` / `granite_report.html`** — no usable signal. Repair
  routing is the output.
- **`mini-coder-4b_agents.md` / `mini-coder-4b_report.html`** — no signal, and
  too few failures to run a held-out check. Says so rather than quoting a
  number it cannot support.

Every entry keeps its `_raw.jsonl`. `calibrate.py reanalyze` recomputes any
past result from those records when the analysis improves, so old and new runs
stay comparable without re-running a model.

## File manifest

| File | What it does |
|---|---|
| `SKILL.md` | Agent entry point — read this first. Full instructions for autonomous agents. |
| `LICENSE.md` | Custom EULA with grant-back clause. Read before using. |
| `SUPPORT.md` | How to get help, what support covers, and what it does not. |
| `REFUND_POLICY.md` | The guarantee, and how to claim it. |
| `METHODOLOGY.md` | Every knob, every phase, every signal. Read to understand what calibration does. |
| `CORE_MODEL_CONFIGS.md` | Verified sampling configs for common GGUF models. Check before calibrating. |
| `requirements.txt` | Python dependencies. |
| `_calibrate_pipeline.py` | Full 4-phase calibration runner (probe -> sweep -> analyze -> recommend). |
| `_calibrate_adaptive.py` | Minimum-compute adaptive calibration (stops early when enough data). |
| `_calibration_signals.py` | Signal analysis, early-exit logic, bail thresholds. |
| `_multifile_assembly.py` | Model loading, task definitions, prompts, code extraction, thinking stripping. |
| `_solve_pipeline.py` | Entropy capture, generation with trajectories, architect generation, test execution. |
| `_final_combined_test_v2.py` | Dynamic calibration and adaptive prompt functions. |
| `_arch_skel_hard.py` | The original four single-function tasks, the eval-based test runner, and the architect skeleton prompts. |
| `_task_bank.py` | The rest of the single-function task bank (42 tasks), each with a reference implementation. Run `python _task_bank.py` to verify every expected value. |
| `_test_harness.py` | Test harness used by the solving pipeline. |
| `_sandbox.py` | Python-level execution sandbox for model-generated code. |
| `export_playbook.py` | Profile JSON -> AgentAnalysis.md exporter. |
| `core_sweep.py` | Reflective prompt injection — analyze trends and propose experiments. |
| `federation.py` | Local verification gate — benchmarks, sanitizes, human y/n, then writes a Track A/B contribution file. Sends nothing. |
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
changes is **how efficiently** it searches.

Where a calibrated signal exists it lets you order candidates and bail
early — two of the four models calibrated so far have one that survives
correction and transfers to unseen tasks; the other two got an honest
`none` and you run the full sweep. Either way, calibration reliably buys
the **repair order and the failure routing** — which strategy to reach for
when a generation fails (both pre-test, from the signal, and per error
type, once tests run), and when to stop retrying.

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
  summary is written out — no code, no diffs, no identifiers.
- **No network calls at all.** The gate writes a local file. Submitting it
  is something you do by hand, on a repository you can see.

## Pricing

**$59.99, one time** — with launch pricing for early buyers (see the store
page for the current early-bird discount). That buys the kit and
collaborator access to the private repository, so updates arrive with
`git pull`. No subscription, no seats, no usage metering.

**[Buy it here →](https://buy.polar.sh/polar_cl_oPEsqZL29Nvuo6oX0GRF1DHDXgE75NOFAmy7V3oAjcU)**

Sold through [Polar](https://polar.sh), which is the merchant of record —
they handle payment and sales tax, and your purchase triggers the GitHub
invite automatically.

### What is guaranteed

The kit runs on your model and returns a **definite, statistically-backed
verdict**: either a signal with a threshold you can implement, or an
explicit `none` with the effect size observed, the smallest effect the run
could have detected, and the `--repeats` setting that would settle it.

If a completed run gives you neither a usable signal **nor** a repair
order that beats doing nothing — that is, nothing you can act on — email
and you get a full refund. A `none` verdict backed by a power analysis is
a result, not a refund: knowing your model has no usable entropy signal
saves you the weeks of building a gate that would not have worked.

See `REFUND_POLICY.md` and `SUPPORT.md` for the full terms.

## License

Custom source-available EULA with a grant-back clause. See `LICENSE.md`
for full terms.
