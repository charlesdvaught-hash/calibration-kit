# -*- coding: utf-8 -*-
"""Label-shuffle null test for the signal-combination procedure.

The question this answers: does `coverage_analysis` report a good score
because the model has a real pattern, or because greedy selection over many
candidates finds structure in anything? Shuffling the pass/fail labels
destroys any real signal while leaving every other property of the data
intact. If shuffled labels score as well as real ones, the procedure is
measuring its own flexibility, not the model.
"""
import sys, json, io, random
sys.argv = ["null_check"]
import _calibrate_pipeline as cp


def load(p):
    out = []
    for line in io.open(p, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if (isinstance(r, dict) and r.get("phase") == "probe"
                and (r.get("entropy") or {}).get("n_semantic", 0) > 5):
            out.append(r)
    return out


TARGETS = [
    ("granite-4.1-3b", "examples/granite_raw.jsonl"),
    ("qwen seed1312", "examples/qwen_seed1312_probe_raw.jsonl"),
]
N_SHUFFLES = 40

for name, path in TARGETS:
    recs = load(path)
    rows, _best, _structural = cp.scan_signals(recs)
    cands = [r["signal"] for r in rows if abs(r.get("cohens_d", 0)) >= 0.2][:15]
    real = cp.coverage_analysis(recs, cands)
    rb = real.get("cv_balanced_accuracy") or 0.0
    print("=== %s ===" % name)
    print("  n = %d ok / %d fail   candidates fed in: %d"
          % (sum(1 for r in recs if r["ok"]),
             sum(1 for r in recs if not r["ok"]), len(cands)))
    print("  REAL labels : bal_acc %.3f  recall %.3f  fp %.3f  size %.1f"
          % (rb, real.get("cv_recall", 0), real.get("cv_fp_rate", 0),
             real.get("mean_combo_size", 0)))
    nulls = []
    for t in range(N_SHUFFLES):
        rng = random.Random(1000 + t)
        labs = [r["ok"] for r in recs]
        rng.shuffle(labs)
        sh = [dict(r, ok=l) for r, l in zip(recs, labs)]
        n = cp.coverage_analysis(sh, cands)
        if n.get("ran"):
            nulls.append(n["cv_balanced_accuracy"])
    if nulls:
        nulls.sort()
        beat = sum(1 for x in nulls if x >= rb)
        print("  SHUFFLED    : median %.3f   max %.3f   (n=%d)"
              % (nulls[len(nulls) // 2], nulls[-1], len(nulls)))
        print("  => real beats %d/%d shuffles, empirical p ~ %.3f"
              % (len(nulls) - beat, len(nulls), (beat + 1) / (len(nulls) + 1)))
    else:
        print("  SHUFFLED    : no shuffle produced a combination at all")
    print("  stability   : " + ", ".join(
        "%s %d/%d" % (e["signal"], e["chosen_in_folds"], e["of"])
        for e in real.get("signal_stability", [])[:6]))
    print("  combination : " + " OR ".join(
        "%s %s %.4f" % (c["signal"], c["flag_when"], c["threshold"])
        for c in real.get("final_combination", [])))
    print()
