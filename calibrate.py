# -*- coding: utf-8 -*-
import json
"""Calibration Kit — single entry point.

Everything the kit does runs through this one command. The underlying
scripts (`_calibrate_pipeline.py`, `_calibrate_adaptive.py`,
`export_playbook.py`) still work directly, but you shouldn't need them.

    python calibrate.py models
        List the GGUF files the kit can see, and where it's looking.

    python calibrate.py estimate --model coder.gguf
        Load the model, measure its actual generation speed, and print how
        long a full calibration will take on this machine — before you
        commit to it.

    python calibrate.py run --model coder.gguf [--architect arch.gguf]
        The main event: probe, intervention sweep, analysis,
        recommendation. Resumes automatically if a previous attempt was
        interrupted. Add --no-resume to force a clean start.

    python calibrate.py adaptive --model coder.gguf
        The adaptive variant of the sweep.

    python calibrate.py reanalyze --raw _calibration_<label>_raw.jsonl
        Recompute the analysis from a past run's saved generations, without
        spending any GPU time. Use after the kit's analysis improves.

    python calibrate.py export --profile _calibration_<label>.json
        Turn a finished profile into the AgentAnalysis.md playbook.

    python calibrate.py report --profile _calibration_<label>.json
        Render the same findings as a self-contained HTML page with charts:
        the rule, the evidence behind it, what shows promise, and the raw
        tables. No dependencies, no build step.

    python calibrate.py converge CODER_PROFILE ARCH_PROFILE
        Merge a coder profile and an architect profile into a roster config.

MODEL DIRECTORY
    Set CALIBRATION_KIT_MODEL_DIR to the folder holding your .gguf files.
    If unset, the kit looks in the current working directory. Absolute
    paths passed to --model always work regardless.
"""

import os
import sys
import argparse
import time
from pathlib import Path

BENCH = os.path.dirname(os.path.abspath(__file__))
if BENCH not in sys.path:
    sys.path.insert(0, BENCH)

MODEL_DIR = os.environ.get("CALIBRATION_KIT_MODEL_DIR", os.getcwd())

# Sampling flags are defined once here and forwarded verbatim to whichever
# underlying script handles the subcommand, so `run` and `adaptive` can never
# drift apart on what they accept.
PRESET_FLAGS = [
    ("--temp", float, "Sampling temperature (check the model's card first)"),
    ("--top-p", float, "top_p"),
    ("--top-k", int, "top_k"),
    ("--min-p", float, "min_p"),
    ("--repeat-penalty", float, "repeat_penalty"),
    ("--presence-penalty", float, "presence_penalty"),
]


def _add_preset_flags(p):
    for flag, typ, helptext in PRESET_FLAGS:
        p.add_argument(flag, type=typ, default=None, help=helptext)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--thinking", dest="thinking", action="store_true",
                   default=None,
                   help="Force thinking-mode handling (bumps max_tokens, "
                        "expects <think> blocks)")
    g.add_argument("--no-thinking", dest="thinking", action="store_false",
                   help="Force non-thinking-mode handling")
    p.add_argument("--no-think", dest="no_think", action="store_true",
                   help="Append /no_think to every prompt (Qwen3 dual-mode "
                        "soft switch — suppresses spontaneous reasoning; other "
                        "families ignore the token)")
    p.add_argument("--gen-timeout", type=float, default=None,
                   help="Wall-clock budget in seconds for a single generation. "
                        "A generation that exceeds it is aborted and scored as "
                        "a failure, so one hung generation cannot stall an "
                        "unattended sweep. Default: no limit.")
    p.add_argument("--max-tokens", type=int, default=None, metavar="N",
                   help="Override the per-generation max_tokens budget. "
                        "The default is 1200 for non-thinking, 4096 for "
                        "thinking. Some models (e.g. Qwen3 in non-thinking "
                        "mode) produce verbose reasoning before the code "
                        "block and need a higher budget (e.g. 3072) to "
                        "avoid truncation. Check the model's card.")


def _add_task_flags(p):
    p.add_argument("--tasks", default=None, metavar="PATH.json",
                   help="Calibrate on your own task file instead of the "
                        "built-in bank. Tasks are validated and their "
                        "reference implementations proven before any GPU "
                        "time is spent. See CUSTOM_TASKS.md.")
    p.add_argument("--tasks-mode", choices=("replace", "extend"),
                   default="replace",
                   help="replace: run only your tasks (default). "
                        "extend: run yours in addition to the built-in bank.")


def _forward_task_flags(args):
    out = []
    if getattr(args, "tasks", None):
        out += ["--tasks", args.tasks, "--tasks-mode",
                getattr(args, "tasks_mode", "replace") or "replace"]
    return out


def _forward_preset_flags(args):
    out = []
    for flag, _typ, _h in PRESET_FLAGS:
        val = getattr(args, flag.lstrip("-").replace("-", "_"))
        if val is not None:
            out += [flag, str(val)]
    if getattr(args, "gen_timeout", None):
        out += ["--gen-timeout", str(args.gen_timeout)]
    if args.thinking is True:
        out.append("--thinking")
    elif args.thinking is False:
        out.append("--no-thinking")
    if getattr(args, "no_think", False):
        out.append("--no-think")
    if getattr(args, "max_tokens", None) is not None:
        out += ["--max-tokens", str(args.max_tokens)]
    return out


def _dispatch(module_name, argv):
    """Run an underlying script's main() with a synthetic argv."""
    import importlib
    mod = importlib.import_module(module_name)
    old = sys.argv
    sys.argv = [module_name + ".py"] + argv
    try:
        return mod.main()
    finally:
        sys.argv = old


def _resolve_model(mp):
    if os.path.isabs(mp) and os.path.exists(mp):
        return mp
    cand = os.path.join(MODEL_DIR, mp)
    if os.path.exists(cand):
        return cand
    if os.path.exists(mp):
        return os.path.abspath(mp)
    return None


# ── models ──────────────────────────────────────────────────────────────
def cmd_models(args):
    print(f"Model directory: {MODEL_DIR}")
    if not os.environ.get("CALIBRATION_KIT_MODEL_DIR"):
        print("  (CALIBRATION_KIT_MODEL_DIR is not set — using the current "
              "working directory. Set it to your GGUF folder.)")
    if not os.path.isdir(MODEL_DIR):
        print("  Directory does not exist.")
        return 1
    import _calibrate_pipeline as cp
    found = sorted(f for f in os.listdir(MODEL_DIR) if f.lower().endswith(".gguf"))
    if not found:
        print("  No .gguf files found here.")
        return 1
    print(f"\n{len(found)} model(s):\n")
    for f in found:
        known = f.lower() in cp.KNOWN_CONFIGS
        size = os.path.getsize(os.path.join(MODEL_DIR, f)) / (1024 ** 3)
        tag = "card-verified preset" if known else "NO preset on file — pass --temp/--top-p/etc"
        print(f"  {f:<52} {size:5.2f} GB   [{tag}]")
    print("\nModels without a preset on file will run on a generic default. "
          "That produces data, not an error — and the data is not "
          "trustworthy. Check the model's card and pass the values.")
    return 0


# ── estimate ────────────────────────────────────────────────────────────
# Measured from completed runs in examples/: a probe generation averages
# ~1100 tokens, roughly 40% of probes fail, and an intervention averages
# ~1.6 generation calls of similar length.
_AVG_PROBE_TOKENS = 1100
_FAILURE_RATE = 0.40
_CALLS_PER_INTERVENTION = 1.6


def cmd_estimate(args):
    path = _resolve_model(args.model)
    if not path:
        print(f"ERROR: model not found: {args.model}")
        return 1
    import _calibrate_pipeline as cp
    import _multifile_assembly as m
    from _checkpoint import fmt_duration

    if getattr(args, "tasks", None):
        import _custom_tasks
        try:
            cp.set_task_source(args.tasks,
                               extend=(args.tasks_mode == "extend"))
        except _custom_tasks.TaskFileError as e:
            print(f"ERROR: task file refused: {e}")
            return 1

    config = cp.find_config(path)
    print(f"\nModel: {os.path.basename(path)}")
    print(cp.describe_config(config))

    n_tasks = len(cp.unified_tasks())
    n_interventions = len(cp.INTERVENTIONS)

    print(f"\n  Loading model to measure real generation speed...", flush=True)
    t0 = time.time()
    llm = m.load_model(path, config["fmt"])   # estimate only; seed irrelevant
    load_s = time.time() - t0
    print(f"  Loaded in {load_s:.1f}s", flush=True)

    print("  Timing a sample generation...", flush=True)
    t0 = time.time()
    out = llm.create_chat_completion(
        messages=[{"role": "user",
                   "content": "Write a Python function that merges two "
                              "sorted lists. Explain your approach first."}],
        max_tokens=256, temperature=config["preset"].get("temp", 0.0))
    gen_s = time.time() - t0
    n_tok = out["usage"]["completion_tokens"] or 256
    tps = n_tok / gen_s if gen_s > 0 else 0
    print(f"  {tps:.1f} tokens/sec measured\n")

    probe_units = n_tasks * args.repeats
    per_probe = _AVG_PROBE_TOKENS / tps if tps else 0
    probe_s = probe_units * per_probe

    n_fail = probe_units * _FAILURE_RATE
    iv_units = n_fail * n_interventions
    iv_s = iv_units * per_probe * _CALLS_PER_INTERVENTION
    if not args.architect:
        # architect-dependent interventions are skipped without one
        iv_s *= (n_interventions - 4) / n_interventions

    total = load_s + probe_s + iv_s
    print(f"  Phase 1 probe:        {probe_units:>5.0f} generations   "
          f"~{fmt_duration(probe_s)}")
    print(f"  Phase 2 interventions: ~{iv_units:>4.0f} attempts      "
          f"~{fmt_duration(iv_s)}"
          f"{'' if args.architect else '  (no architect — 3 of 7 run)'}")
    print(f"  {'-'*54}")
    print(f"  Estimated total:                       ~{fmt_duration(total)}")
    print(f"  Realistic range:  {fmt_duration(total*0.6)} – {fmt_duration(total*1.8)}\n")
    print("  This is extrapolated from one short generation and the failure "
          "rate of past runs. Your model's real failure rate drives Phase 2 "
          "and is unknown until Phase 1 finishes, so treat the range as the "
          "answer, not the midpoint.")
    print("  The run checkpoints after every generation — you can stop it "
          "and restart with the same command to pick up where it left off.\n")
    del llm
    return 0


# ── run / adaptive / export / converge ──────────────────────────────────
def cmd_run(args):
    argv = ["--model", args.model, "--repeats", str(args.repeats)]
    if args.architect:
        argv += ["--architect", args.architect]
    if not args.resume:
        argv.append("--no-resume")
    if getattr(args, "probe_only", False):
        argv.append("--probe-only")
    if getattr(args, "seed", None) is not None:
        argv += ["--seed", str(args.seed)]
    argv += _forward_preset_flags(args) + _forward_task_flags(args)
    return _dispatch("_calibrate_pipeline", argv)


def cmd_adaptive(args):
    argv = ["--model", args.model]
    if args.architect:
        argv += ["--architect", args.architect]
    argv += _forward_preset_flags(args)
    if getattr(args, "tasks", None):
        # The adaptive script predates the task-file flag; route through the
        # main pipeline's probe path instead of silently ignoring it.
        print("NOTE: --tasks is not supported by 'adaptive'; use 'run'.")
        return 1
    return _dispatch("_calibrate_adaptive", argv)


def cmd_validate_tasks(args):
    """Prove a custom task file before any GPU time is spent."""
    import _custom_tasks
    try:
        tasks = _custom_tasks.load_task_file(args.tasks, prove=True)
    except _custom_tasks.TaskFileError as e:
        print(f"INVALID: {e}")
        return 1
    print(f"\n{len(tasks)} task(s) valid — every reference implementation "
          f"passed all of its own tests.")
    print("Use with: python calibrate.py run --model <model.gguf> "
          f"--tasks {args.tasks}")
    return 0


def cmd_reanalyze(args):
    """Recompute analysis from a saved raw run — no GPU time.

    The expensive part of a calibration is generation, and every generation is
    already stored in `_calibration_<label>_raw.jsonl`. When the analysis
    changes (a new significance gate, a corrected metric), past runs should not
    have to be re-run on the GPU to benefit — they should be re-derived. This
    also means an analysis change can be applied to every historical run at
    once, so old and new results stay comparable."""
    import json
    import _calibrate_pipeline as cp

    raw_path = args.raw
    if not os.path.exists(raw_path):
        raw_path = os.path.join(BENCH, args.raw)
    if not os.path.exists(raw_path):
        print(f"ERROR: raw file not found: {args.raw}")
        return 1

    probe, interventions = [], []
    with open(raw_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            (probe if rec.get("phase") == "probe" else interventions).append(rec)
    if not probe:
        print("ERROR: no probe records in that file.")
        return 1

    label = args.label
    if not label:
        base = os.path.basename(raw_path)
        label = base.replace("_calibration_", "").replace("_raw.jsonl", "")

    print(f"Re-analyzing {len(probe)} probe records and "
          f"{len(interventions)} intervention records for '{label}'.")
    print("No generations are being run — this is analysis only.\n")

    profile = cp.phase3_analyze(probe, interventions, label)
    profile["pipeline_version"] = cp.ckpt_mod.PIPELINE_VERSION
    profile["reanalyzed_from"] = os.path.basename(raw_path)

    # Carry forward the settings the original run recorded, if we still have
    # its profile — a re-analysis must not lose provenance.
    old_profile_path = os.path.join(BENCH, f"_calibration_{label}.json")
    if os.path.exists(old_profile_path):
        try:
            with open(old_profile_path, encoding="utf-8") as f:
                old = json.load(f)
            for k in ("config", "config_provenance", "model_file",
                      "unverified_preset"):
                if k in old:
                    profile[k] = old[k]
        except (OSError, ValueError):
            print("  (Could not read the previous profile for provenance.)")

    report = cp.phase4_recommend(profile, label)
    print(report)

    out_profile = args.output or old_profile_path
    with open(out_profile, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2, default=str)
    out_report = out_profile.replace(".json", "_report.txt")
    with open(out_report, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n  Profile written: {out_profile}")
    print(f"  Report written:  {out_report}")
    return 0


def cmd_export(args):
    argv = ["--profile", args.profile, "--output", args.output]
    if args.architect:
        argv += ["--architect", args.architect]
    if args.data:
        argv += ["--data", args.data]
    return _dispatch("export_playbook", argv)


def cmd_report(args):
    argv = ["--profile", args.profile]
    if args.data:
        argv += ["--data", args.data]
    if args.output:
        argv += ["--output", args.output]
    return _dispatch("report_html", argv)


def cmd_converge(args):
    return _dispatch("_calibrate_pipeline",
                     ["--converge", args.coder_profile, args.arch_profile])


def cmd_proxy(args):
    """Run the OpenAI-compatible calibration proxy."""
    from calibration_proxy.config import ProxyConfig
    from calibration_proxy.proxy import ProxyApp
    from calibration_proxy.settings import (load_settings,
                                            settings_to_proxy_config)
    settings = load_settings(args.config)
    if not settings:
        settings = {}
    # CLI flags override the settings file.
    cli = {
        "upstream_url": args.upstream,
        "listen_host": args.host,
        "listen_port": args.port,
        "profile_path": args.profile,
        "profiles_dir": args.profiles_dir,
        "log_path": args.log,
        "log_dir": args.log_dir,
        "mode": args.mode,
        "top_logprobs": args.top_logprobs,
        "max_regenerations": args.max_regenerations,
        "regen_temp_bump": args.regen_temp_bump,
        "inject_notes": args.inject_notes,
        "dashboard_enabled": not args.no_dashboard,
        "window_tasks": args.window_tasks,
        "window_hours": args.window_hours,
        "reanalyze_at": args.reanalyze_at,
    }
    for k, v in cli.items():
        if v not in (None, ""):
            settings[k] = v
    cfg = settings_to_proxy_config(settings)
    ProxyApp(cfg).run()


def cmd_learn(args):
    """Re-analyze a proxy JSONL log into a profile."""
    from calibration_proxy.learn import analyze_log
    out = args.output or f"_calibration_{Path(args.log).stem}_learned.json"
    try:
        paths = analyze_log(args.log, out)
        if isinstance(paths, str):  # single-mode logs return one path
            paths = [paths]
        for p in paths:
            print(f"Learned profile written: {p}")
        if len(paths) > 1:
            print("Mixed-mode log split into per-mode profiles — thinking and "
                  "non-thinking fingerprints are never pooled.")
        return 0
    except Exception as e:
        print(f"ERROR: {e}")
        return 1


def cmd_config(args):
    """Initialize or edit the proxy settings file."""
    from calibration_proxy.settings import (init_settings, load_settings,
                                            save_settings)
    if args.init:
        path = init_settings(args.file)
        print(f"Created default settings at: {path}")
        return 0
    if args.set:
        settings = load_settings(args.file)
        for pair in args.set:
            if "=" not in pair:
                print(f"ERROR: --set requires KEY=VALUE, got: {pair}")
                return 1
            k, v = pair.split("=", 1)
            # Try to preserve numbers/booleans.
            try:
                v = json.loads(v)
            except Exception:
                pass
            settings[k] = v
        path = save_settings(settings, args.file)
        print(f"Updated settings at: {path}")
        return 0
    settings = load_settings(args.file)
    path = save_settings(settings, args.file)
    print(f"Settings file: {path}")
    print(json.dumps(settings, indent=2, sort_keys=True))
    return 0


def cmd_setup(args):
    """Interactive one-time setup: detect backend, model, profile, and
    produce harness config snippets."""
    import asyncio
    import aiohttp
    from calibration_proxy.backend_probe import BackendProbe
    from calibration_proxy.profile_manager import find_profile_for_model
    from calibration_proxy.settings import (init_settings, load_settings,
                                            save_settings)

    async def _probe():
        probe = BackendProbe(args.upstream or "http://127.0.0.1:8080")
        async with aiohttp.ClientSession() as session:
            return await probe.probe(session)

    info = asyncio.run(_probe())
    if not info.get("reachable"):
        print("No local OpenAI-compatible backend found on common ports.")
        print("Start llama-server, LM Studio, Ollama, or vLLM first.")
        return 1

    url = info.get("url")
    model = info.get("selected_model", "unknown")
    profiles_dir = args.profiles_dir or "examples"
    profile_path = find_profile_for_model(model, profiles_dir)
    harness_model = model
    if profile_path:
        with open(profile_path, encoding="utf-8") as f:
            profile = json.load(f)
        harness_model = (profile.get("model_label") or
                         Path(model).stem or
                         model)

    cfg_path = init_settings(args.config)
    settings = load_settings(args.config) or {}
    settings["upstream_url"] = url
    if profile_path:
        settings["profiles_dir"] = str(Path(profiles_dir).resolve())
    else:
        settings["profiles_dir"] = None
        print(f"No matching profile found in {profiles_dir}; proxy will run in observe/no_signal mode.")
    settings["mode"] = args.mode or settings.get("mode", "observe")
    settings["listen_port"] = args.port or settings.get("listen_port", 9090)
    if args.reanalyze_at:
        settings["reanalyze_at"] = args.reanalyze_at
    settings["window_tasks"] = args.window_tasks if args.window_tasks is not None else 200
    settings["window_hours"] = args.window_hours if args.window_hours is not None else 0
    save_path = save_settings(settings, args.config)

    proxy_port = settings["listen_port"]

    print(f"\nDetected backend: {url}")
    print(f"Model:            {model}")
    print(f"Profile match:    {profile_path or 'none (observe-only)'}")
    print(f"Settings written: {save_path}")
    print(f"Proxy will run:   calibrate proxy --config \"{save_path}\"")

    print(f"\nPoint your harness at http://127.0.0.1:{proxy_port}/v1")

    if args.harness in (None, "aider"):
        print(f"\nAider:")
        print(f"  aider --model \"openai/{harness_model}\" --openai-api-base http://127.0.0.1:{proxy_port}/v1 --openai-api-key unused --message \"<your instruction>\" <files>")
    if args.harness in (None, "continue"):
        print(f"\nContinue (add to ~/.continue/config.json models array):")
        print(json.dumps({
            "title": "Calibration Proxy",
            "provider": "openai",
            "apiBase": f"http://127.0.0.1:{proxy_port}/v1",
            "apiKey": "unused",
            "model": harness_model,
        }, indent=2))
    if args.harness in (None, "cline"):
        print(f"\nCline (VS Code settings):")
        print(f'  OpenAI-compatible base URL: http://127.0.0.1:{proxy_port}/v1')
        print(f'  API key: unused')
        print(f'  Model: {harness_model}')

    if args.harness == "all" or args.harness is None:
        print(f"\nStart the proxy with:")
        print(f"  calibrate proxy --config \"{save_path}\"")
    return 0


def build_parser():
    p = argparse.ArgumentParser(
        prog="calibrate",
        description="Calibration Kit — profile a local GGUF model's coding "
                    "behavior and export an agent playbook.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    sp_models = sub.add_parser("models", help="List visible GGUF files")
    sp_models.set_defaults(func=cmd_models)

    sp_learn = sub.add_parser("learn",
                              help="Re-analyze a proxy JSONL log into a profile")
    sp_learn.add_argument("--log", required=True,
                          help="Proxy JSONL log to re-analyze")
    sp_learn.add_argument("--output", default=None,
                          help="Output profile path")
    sp_learn.set_defaults(func=cmd_learn)

    sp_cfg = sub.add_parser("config",
                            help="Initialize or edit proxy settings JSON")
    sp_cfg.add_argument("--file", default=None,
                        help="Settings file path (default: ~/.config/calibration-kit/settings.json)")
    sp_cfg.add_argument("--init", action="store_true",
                        help="Write a default settings file if missing")
    sp_cfg.add_argument("--set", action="append", default=[],
                        help="Set a key=value (can be used multiple times)")
    sp_cfg.set_defaults(func=cmd_config)

    sp_est = sub.add_parser("estimate",
                            help="Measure this machine's speed and estimate "
                                 "a full run's wall-clock time")
    sp_est.add_argument("--model", required=True)
    sp_est.add_argument("--architect", default=None)
    sp_est.add_argument("--repeats", type=int, default=2)
    _add_task_flags(sp_est)
    sp_est.set_defaults(func=cmd_estimate)

    sp_run = sub.add_parser("run", help="Full calibration (resumable)")
    sp_run.add_argument("--model", required=True)
    sp_run.add_argument("--architect", default=None)
    sp_run.add_argument("--repeats", type=int, default=2)
    sp_run.add_argument("--seed", type=int, default=None,
                        help="Sampling seed. Change it to draw an independent "
                             "second sample -- re-running with the same seed "
                             "replays identical generations.")
    sp_run.add_argument("--probe-only", action="store_true",
                        help="Phase 1 only -- answers the signal question "
                             "without the repair sweep")
    sp_run.add_argument("--no-resume", dest="resume", action="store_false",
                        default=True,
                        help="Ignore any checkpoint and start clean")
    _add_preset_flags(sp_run)
    _add_task_flags(sp_run)
    sp_run.set_defaults(func=cmd_run)

    sp_ad = sub.add_parser("adaptive", help="Adaptive calibration variant")
    sp_ad.add_argument("--model", required=True)
    sp_ad.add_argument("--architect", default=None)
    _add_preset_flags(sp_ad)
    _add_task_flags(sp_ad)
    sp_ad.set_defaults(func=cmd_adaptive)

    sp_vt = sub.add_parser("validate-tasks",
                         help="Prove a custom task file's expected values "
                              "against its own reference implementations — "
                              "before any GPU time is spent")
    sp_vt.add_argument("tasks", metavar="PATH.json")
    sp_vt.set_defaults(func=cmd_validate_tasks)

    sp_re = sub.add_parser("reanalyze",
                           help="Recompute analysis from a saved raw run "
                                "(no GPU time)")
    sp_re.add_argument("--raw", required=True,
                       help="_calibration_<label>_raw.jsonl from a past run")
    sp_re.add_argument("--label", default=None)
    sp_re.add_argument("--output", default=None,
                       help="Profile JSON to write (default: overwrite the "
                            "run's existing profile)")
    sp_re.set_defaults(func=cmd_reanalyze)

    sp_ex = sub.add_parser("export", help="Profile -> AgentAnalysis.md")
    sp_ex.add_argument("--profile", required=True)
    sp_ex.add_argument("--architect", default=None)
    sp_ex.add_argument("--data", default=None)
    sp_ex.add_argument("--output", default="AgentAnalysis.md")
    sp_ex.set_defaults(func=cmd_export)

    sp_rp = sub.add_parser("report",
                           help="Profile -> self-contained HTML report with charts")
    sp_rp.add_argument("--profile", required=True)
    sp_rp.add_argument("--raw", "--data", dest="data", default=None,
                       help="the run's _raw.jsonl (INPUT; defaults to the matching file)")
    sp_rp.add_argument("--output", default=None)
    sp_rp.set_defaults(func=cmd_report)

    sp_cv = sub.add_parser("converge", help="Merge two profiles into a roster")
    sp_cv.add_argument("coder_profile")
    sp_cv.add_argument("arch_profile")
    sp_cv.set_defaults(func=cmd_converge)

    sp_setup = sub.add_parser("setup",
                              help="One-time setup: detect backend and print harness config")
    sp_setup.add_argument("--config", default=None,
                          help="Settings file to write (default: user config dir)")
    sp_setup.add_argument("--upstream", default=None,
                          help="Primary backend URL to try first")
    sp_setup.add_argument("--profiles-dir", default=None,
                          help="Directory to search for matching profiles")
    sp_setup.add_argument("--mode", choices=("observe", "gate"), default="observe")
    sp_setup.add_argument("--port", type=int, default=None,
                          help="Proxy port to use in generated config")
    sp_setup.add_argument("--reanalyze-at", default="02:00",
                          help="Nightly reanalysis time (HH:MM)")
    sp_setup.add_argument("--window-tasks", type=int, default=None)
    sp_setup.add_argument("--window-hours", type=int, default=None)
    sp_setup.add_argument("--harness", choices=("aider", "continue", "cline", "all"),
                          default=None,
                          help="Only show config for one harness")
    sp_setup.set_defaults(func=cmd_setup)

    sp_px = sub.add_parser("proxy",
                           help="Run the OpenAI-compatible calibration proxy")
    sp_px.add_argument("--config", default=None,
                       help="Settings JSON file (overrides env, overridden by flags)")
    sp_px.add_argument("--upstream", default=None,
                       help="Upstream OpenAI-compatible server URL")
    sp_px.add_argument("--host", default=None,
                       help="Host to listen on")
    sp_px.add_argument("--port", type=int, default=None,
                       help="Port to listen on")
    sp_px.add_argument("--profile", default=None,
                       help="Profile JSON to score responses with")
    sp_px.add_argument("--profiles-dir", default=None,
                       help="Directory of profiles; auto-selected by model")
    sp_px.add_argument("--log", default=None,
                       help="Path to append-only request log")
    sp_px.add_argument("--log-dir", default=None,
                       help="Directory for dated proxy logs")
    sp_px.add_argument("--mode", choices=("observe", "gate"), default=None)
    sp_px.add_argument("--top-logprobs", type=int, default=None)
    sp_px.add_argument("--max-regenerations", type=int, default=None)
    sp_px.add_argument("--regen-temp-bump", type=float, default=None)
    sp_px.add_argument("--inject-notes", action="store_true",
                       help="Append a short calibration note to assistant content (opt-in)")
    sp_px.add_argument("--no-dashboard", action="store_true",
                       help="Disable the local dashboard/status page")
    sp_px.add_argument("--window-tasks", type=int, default=None,
                       help="Rolling window size in unique tasks for reanalysis (0 = all)")
    sp_px.add_argument("--window-hours", type=int, default=None,
                       help="Rolling window age in hours for reanalysis (0 = all)")
    sp_px.add_argument("--reanalyze-at", default=None,
                       help="Nightly reanalysis time as HH:MM (e.g. 02:00). Disabled if not set.")
    sp_px.set_defaults(func=cmd_proxy)

    return p


def main():
    args = build_parser().parse_args()
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())
