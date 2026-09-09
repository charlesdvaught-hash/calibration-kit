import json, sys
from collections import defaultdict
for _stream in (sys.stdout, sys.stderr):
    # Guarded: when a process is launched with no attached console (pythonw,
    # some Windows background-launch styles), these are None and an
    # unguarded .reconfigure() kills the run on line 1 with a bare
    # AttributeError in a log the user may never look at.
    try:
        _stream.reconfigure(encoding='utf-8', errors='replace')
    except (AttributeError, ValueError, OSError):
        pass
recs = [json.loads(l) for l in open('_final_combined_v3_results.jsonl',encoding='utf-8') if l.strip()]

print("=== CALIBRATION SIGNALS FROM THE DATA ===\n")

# 1. Early exit signal: if S0 gets 0/N, what's the probability any stage solves?
print("1. S0 score as early exit signal\n")
s0_zero = 0; s0_zero_solved = 0
s0_partial = 0; s0_partial_solved = 0
s0_full = 0; s0_full_solved = 0
for r in recs:
    s0 = next((s for s in r.get('stages',[]) if s['stage']=='S0_initial'), None)
    if not s0: continue
    if s0['passed'] == 0:
        s0_zero += 1
        if r['ok']: s0_zero_solved += 1
    elif s0['passed'] == s0['total']:
        s0_full += 1
        if r['ok']: s0_full_solved += 1
    else:
        s0_partial += 1
        if r['ok']: s0_partial_solved += 1

print(f"  S0=0/N:  {s0_zero_solved}/{s0_zero} solved ({100*s0_zero_solved/max(s0_zero,1):.0f}%)")
print(f"  S0=partial: {s0_partial_solved}/{s0_partial} solved ({100*s0_partial_solved/max(s0_partial,1):.0f}%)")
print(f"  S0=full: {s0_full_solved}/{s0_full} solved ({100*s0_full_solved/max(s0_full,1):.0f}%)")

# 2. Best trace stage score as SR skip signal
print("\n2. Best trace score → should we run SR loop?\n")
trace_scores = defaultdict(lambda: [0,0])  # (best_trace, total) -> [solved, count]
for r in recs:
    trace_stages = [s for s in r.get('stages',[]) 
                    if s['stage'] in ('S4_trace_baseline','S5_trace_nudge','S6_bounce','S7_reanalyze')]
    if not trace_stages: continue
    best_trace = max(s['passed'] for s in trace_stages)
    total = r['total']
    gap = total - best_trace
    trace_scores[gap][1] += 1
    if r['ok']: trace_scores[gap][0] += 1

print(f"  {'Gap (tests away)':>20} {'Solved':>8} {'Total':>8} {'Rate':>8}")
for gap in sorted(trace_scores.keys()):
    s, t = trace_scores[gap]
    print(f"  {gap:>20} {s:>8} {t:>8} {100*s/max(t,1):>7.0f}%")

# 3. Per-task difficulty (calibration target)
print("\n3. Per-task difficulty (which tasks are worth retrying?)\n")
task_stats = defaultdict(lambda: [0,0,0,0])  # task -> [solved, total, avg_calls, avg_time]
for r in recs:
    task_stats[r['task']][1] += 1
    task_stats[r['task']][2] += r.get('calls',0)
    task_stats[r['task']][3] += r.get('elapsed',0)
    if r['ok']: task_stats[r['task']][0] += 1

print(f"  {'Task':>12} {'Solve rate':>12} {'Avg calls':>10} {'Avg time':>10}")
for task in sorted(task_stats.keys()):
    s, t, c, tm = task_stats[task]
    print(f"  {task:>12} {s}/{t} ({100*s/t:.0f}%)   {c/t:.1f}      {tm/t:.0f}s")

# 4. Which stage is most cost-effective per coder?
print("\n4. Stage cost-effectiveness (solves / time)\n")
stage_stats = defaultdict(lambda: [0, 0, 0])  # stage -> [solves, records_reached, total_time]
for r in recs:
    for s in r.get('stages',[]):
        stage_stats[s['stage']][1] += 1
        if r['final_stage'] == s['stage'] and r['ok']:
            stage_stats[s['stage']][0] += 1
    # Approximate time per stage: total_time / n_stages
    n_stages = len(r.get('stages',[]))
    if n_stages > 0:
        per_stage_time = r.get('elapsed',0) / n_stages
        for s in r.get('stages',[]):
            stage_stats[s['stage']][2] += per_stage_time

print(f"  {'Stage':<25} {'Solves':>7} {'Reached':>8} {'Est time':>10} {'Solves/min':>11}")
for stage in sorted(stage_stats.keys(), key=lambda s: -stage_stats[s][0]):
    solves, reached, time = stage_stats[stage]
    spm = solves / (time/60) if time > 0 else 0
    print(f"  {stage:<25} {solves:>7} {reached:>8} {time/60:>9.1f}m {spm:>10.2f}")

# 5. Entropy signals that predict "will never solve" (early bail)
print("\n5. Can entropy predict 'will never solve' (bail early)?\n")
for coder in ['granite', 'qwen3-4b-instruct']:
    coder_recs = [r for r in recs if r['coder']==coder]
    solved_ents = []
    failed_ents = []
    for r in coder_recs:
        s0 = next((s for s in r.get('stages',[]) if s['stage']=='S0_initial'), None)
        if not s0 or not s0.get('entropy'): continue
        ent = s0['entropy']
        if r['ok']:
            solved_ents.append(ent)
        else:
            failed_ents.append(ent)
    if len(solved_ents) < 3 or len(failed_ents) < 3: continue
    print(f"  {coder} ({len(solved_ents)} solved, {len(failed_ents)} failed):")
    for sig in ['n_tokens', 'spike_position', 'mean_entropy', 'max_entropy', 'plateau_start']:
        s_vals = [e.get(sig,0) for e in solved_ents]
        f_vals = [e.get(sig,0) for e in failed_ents]
        s_avg = sum(s_vals)/len(s_vals)
        f_avg = sum(f_vals)/len(f_vals)
        # Can we predict "never solves" with high confidence?
        # If failed values cluster tightly, we can bail
        f_min, f_max = min(f_vals), max(f_vals)
        s_min, s_max = min(s_vals), max(s_vals)
        # How many failed are outside solved range?
        if f_avg > s_avg:
            bail_threshold = s_max  # if above this, likely failed
            would_bail_failed = sum(1 for v in f_vals if v > bail_threshold)
            would_bail_solved = sum(1 for v in s_vals if v > bail_threshold)
        else:
            bail_threshold = s_min
            would_bail_failed = sum(1 for v in f_vals if v < bail_threshold)
            would_bail_solved = sum(1 for v in s_vals if v < bail_threshold)
        print(f"    {sig}: solved_avg={s_avg:.2f} failed_avg={f_avg:.2f} "
              f"bail@{bail_threshold:.2f} → bail {would_bail_failed}/{len(f_vals)} failed, "
              f"incorrectly bail {would_bail_solved}/{len(s_vals)} solved")
    print()
