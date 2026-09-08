# -*- coding: utf-8 -*-
"""Render a calibration profile as a self-contained HTML report.

The playbook (AgentAnalysis.md) is written for an agent to read. This is the
same findings written for a person to look at: what the run measured, what it
could and could not have detected, the one rule that follows from it, and
where the remaining leads are.

Self-contained by design — inline CSS and inline SVG, no scripts fetched, no
fonts fetched, no build step. Open the file, or drop it on a static host.

    python calibrate.py report --profile _calibration_<label>.json \\
        --data _calibration_<label>_raw.jsonl --output report.html
"""

import os
import sys
import json
import math
import html
import argparse

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding='utf-8', errors='replace')
    except (AttributeError, ValueError, OSError):
        pass

# ── Palette ─────────────────────────────────────────────────────────────────
# Validated categorical slots 1 and 2 (blue / orange) in both modes: adjacent
# CVD dE 24.7 light / 26.8 dark, normal-vision 33.6 / 31.8, all >= 3:1 on
# their surfaces. Do not substitute hues without re-validating as a set.
LIGHT = {
    "surface": "#fcfcfb", "plane": "#f9f9f7",
    "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
    "grid": "#e1e0d9", "axis": "#c3c2b7", "border": "rgba(11,11,11,0.10)",
    "s1": "#2a78d6", "s2": "#eb6834",
    "good": "#0ca30c", "warning": "#fab219", "critical": "#d03b3b",
    "band": "rgba(137,135,129,0.13)",
}
DARK = {
    "surface": "#1a1a19", "plane": "#0d0d0d",
    "ink": "#ffffff", "ink2": "#c3c2b7", "muted": "#898781",
    "grid": "#2c2c2a", "axis": "#383835", "border": "rgba(255,255,255,0.10)",
    "s1": "#3987e5", "s2": "#d95926",
    "good": "#0ca30c", "warning": "#fab219", "critical": "#d03b3b",
    "band": "rgba(137,135,129,0.16)",
}

E = html.escape


def _fmt(x, nd=3):
    if x is None:
        return "n/a"
    if isinstance(x, str):
        return x
    return f"{x:.{nd}f}"


# ── Data loading ────────────────────────────────────────────────────────────
def load_raw(path):
    probes = []
    if not path or not os.path.exists(path):
        return probes
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            # Raw files can carry non-record lines (headers, stringified rows
            # from older writers). Skip anything that isn't a record.
            if not isinstance(r, dict):
                continue
            ent = r.get("entropy")
            if not isinstance(ent, dict):
                continue
            if r.get("phase") == "probe" and ent.get("n_semantic", 0) > 5:
                probes.append(r)
    return probes


# ── SVG primitives ──────────────────────────────────────────────────────────
def svg_open(w, h, label):
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{E(label)}" '
            f'preserveAspectRatio="xMidYMid meet">')


def axis_line(x1, y1, x2, y2, cls="axis"):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="{cls}"/>'


def text(x, y, s, cls="lbl", anchor="start", extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
            f'class="{cls}"{extra}>{E(str(s))}</text>')


def nice_ticks(lo, hi, n=5):
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw)) if raw > 0 else 1
    for m in (1, 2, 2.5, 5, 10):
        if raw / mag <= m:
            step = m * mag
            break
    else:
        step = 10 * mag
    start = math.floor(lo / step) * step
    ticks, v = [], start
    while v <= hi + step * 0.5:
        if v >= lo - step * 0.001:
            ticks.append(round(v, 10))
        v += step
    return ticks


# ── Chart 1: entropy distributions, correct vs incorrect ────────────────────
def _shape_features(ent):
    """Mirror of the pipeline's derived trajectory-shape features, so the
    report can plot a winning shape signal that isn't stored per-record."""
    q = ent.get("quartile_entropies") or []
    if len(q) < 4:
        return {}
    q = list(q[:4])
    m = ent.get("mean_entropy") or 0.0
    out = {
        "q1": q[0], "q2": q[1], "q3": q[2], "q4": q[3],
        "q_slope": q[3] - q[0],
        "q_early_drop": q[0] - q[1],
        "q_curvature": (q[0] + q[3]) - (q[1] + q[2]),
        "q_argmax": float(max(range(4), key=lambda i: q[i])),
        "q_range": max(q) - min(q),
        "q_monotone_down": float(sum(1 for i in range(3) if q[i + 1] <= q[i])),
    }
    if m:
        out["q1_over_mean"] = q[0] / m
        out["q4_over_mean"] = q[3] / m
    # Prefer the pipeline's full version when importable — it adds trajectory
    # features and the structural×entropy composites the scan can select,
    # which this minimal mirror does not compute (a composite gate like
    # think_frac_x_kl_uniform_mean would otherwise leave the chart blank).
    try:
        import _calibrate_pipeline as _cp
        return _cp.shape_features(ent) or out
    except Exception:
        return out


def _value(p, signal):
    e = p.get("entropy") or {}
    if signal in e:
        return e[signal]
    return _shape_features(e).get(signal)


def chart_distributions(probes, signal="max_entropy"):
    ok = [v for v in (_value(p, signal) for p in probes if p["ok"]) if v is not None]
    bad = [v for v in (_value(p, signal) for p in probes if not p["ok"]) if v is not None]
    if len(ok) < 3 or len(bad) < 3:
        return "", None

    W, H = 720, 250
    ml, mr, mt, mb = 96, 24, 18, 44
    pw = W - ml - mr
    lo, hi = min(ok + bad), max(ok + bad)
    pad = (hi - lo) * 0.06 or 0.1
    lo, hi = lo - pad, hi + pad

    def sx(v):
        return ml + (v - lo) / (hi - lo) * pw

    rows = [("Correct", ok, "s1", mt + 46), ("Incorrect", bad, "s2", mt + 128)]
    out = [svg_open(W, H, f"{signal} for correct vs incorrect generations")]

    for t in nice_ticks(lo, hi):
        if t < lo or t > hi:
            continue
        out.append(axis_line(sx(t), mt, sx(t), H - mb, "grid"))
        out.append(text(sx(t), H - mb + 20, f"{t:g}", "tick", "middle"))
    out.append(text(ml + pw / 2, H - 8, signal, "axtitle", "middle"))

    # Deterministic jitter — same data always draws the same picture.
    def jitter(i, n):
        return ((i * 2654435761 % 1000) / 1000.0 - 0.5) * min(30, 4 + 220.0 / max(n, 1))

    for name, vals, slot, cy in rows:
        mean = sum(vals) / len(vals)
        out.append(text(ml - 12, cy + 4, name, "rowlbl", "end"))
        out.append(text(ml - 12, cy + 20, f"n={len(vals)}", "rowsub", "end"))
        for i, v in enumerate(sorted(vals)):
            out.append(
                f'<circle cx="{sx(v):.1f}" cy="{cy + jitter(i, len(vals)):.1f}" r="4" '
                f'class="dot {slot}"><title>{signal} = {v:.4f} ({name.lower()})</title></circle>')
        out.append(f'<line x1="{sx(mean):.1f}" y1="{cy - 30:.1f}" '
                   f'x2="{sx(mean):.1f}" y2="{cy + 30:.1f}" class="meanmark {slot}"/>')
        out.append(text(sx(mean), cy - 36, f"mean {mean:.3f}", f"meanlbl {slot}t", "middle"))

    out.append("</svg>")
    return "\n".join(out), (sum(ok) / len(ok), sum(bad) / len(bad))


# ── Chart 2: effect size per signal, against what the run could detect ──────
def chart_effects(scan, mde):
    rows = list(scan.get("signals") or [])
    if not rows:
        return ""
    rows.sort(key=lambda r: abs(r["cohens_d"]), reverse=True)

    rh = 26
    W = 720
    ml, mr, mt = 176, 76, 34
    mb = 46
    H = mt + rh * len(rows) + mb
    pw = W - ml - mr

    lim = max([abs(r["cohens_d"]) for r in rows] + [(mde or 0)]) * 1.18
    lim = max(lim, 0.5)

    def sx(v):
        return ml + (v + lim) / (2 * lim) * pw

    out = [svg_open(W, H, "Effect size per candidate signal against the run's detection limit")]

    if mde:
        x0, x1 = sx(-min(mde, lim)), sx(min(mde, lim))
        out.append(f'<rect x="{x0:.1f}" y="{mt - 12:.1f}" width="{x1 - x0:.1f}" '
                   f'height="{rh * len(rows) + 14:.1f}" class="band"/>')
        out.append(text((x0 + x1) / 2, mt - 18,
                        f"too small for this run to detect  (|d| < {mde:.2f})",
                        "bandlbl", "middle"))

    for t in nice_ticks(-lim, lim, 6):
        if abs(t) > lim:
            continue
        out.append(axis_line(sx(t), mt - 12, sx(t), H - mb + 4, "grid"))
        out.append(text(sx(t), H - mb + 22, f"{t:g}", "tick", "middle"))
    out.append(axis_line(sx(0), mt - 12, sx(0), H - mb + 4, "zero"))
    # Three anchored labels rather than one padded string: consecutive spaces
    # collapse in SVG text, so a single centred string loses its separation.
    out.append(text(ml, H - 10, "← higher on incorrect", "axtitle", "start"))
    out.append(text(ml + pw / 2, H - 10, "Cohen's d", "axtitle", "middle"))
    out.append(text(ml + pw, H - 10, "higher on correct →", "axtitle", "end"))

    for i, r in enumerate(rows):
        cy = mt + i * rh + rh / 2
        d = r["cohens_d"]
        usable = r.get("survives_correction")
        cls = "eff usable" if usable else "eff"
        out.append(text(ml - 14, cy + 4, r["signal"], "rowlbl mono", "end"))
        out.append(f'<line x1="{sx(0):.1f}" y1="{cy:.1f}" x2="{sx(d):.1f}" y2="{cy:.1f}" '
                   f'class="stem"/>')
        out.append(
            f'<circle cx="{sx(d):.1f}" cy="{cy:.1f}" r="{6 if usable else 5}" class="{cls}">'
            f'<title>{r["signal"]}: d={d:+.3f}, p={r["p_raw"]:.4f}, '
            f'adjusted p={r["p_adjusted"]:.4f} — '
            f'{"usable" if usable else "not usable"}</title></circle>')
        lx = sx(d) + (12 if d >= 0 else -12)
        anchor = "start" if d >= 0 else "end"
        lab = f"{d:+.2f}" + ("  usable" if usable else "")
        out.append(text(lx, cy + 4, lab, "vallbl" + (" usablelbl" if usable else ""), anchor))

    out.append("</svg>")
    return "\n".join(out)


# ── Chart 3: which repair strategies recovered failures ─────────────────────
def chart_interventions(cov, total_failures, ete=None):
    # Every strategy that was actually tried belongs on this chart, including
    # the ones that recovered nothing. "This did not work" is half the output.
    tried = set((cov or {}).keys())
    for table in (ete or {}).values():
        tried |= set(table.keys())
    rows = [(k, (cov or {}).get(k, {}).get("recovered", 0),
             (cov or {}).get(k, {}).get("unique_recovered", 0))
            for k in tried]
    if not rows:
        return ""
    rows.sort(key=lambda r: (-r[1], r[0]))
    top = max([r[1] for r in rows] + [1])

    rh = 30
    W = 720
    ml, mr, mt, mb = 176, 132, 16, 40
    H = mt + rh * len(rows) + mb
    pw = W - ml - mr

    def sx(v):
        return ml + v / max(top, 1) * pw

    out = [svg_open(W, H, "Failures recovered by each repair strategy")]
    for t in range(0, top + 1, max(1, top // 5)):
        out.append(axis_line(sx(t), mt, sx(t), H - mb + 2, "grid"))
        out.append(text(sx(t), H - mb + 20, t, "tick", "middle"))
    out.append(text(ml + pw / 2, H - 6,
                    f"failures recovered (of {total_failures})", "axtitle", "middle"))

    for i, (name, rec, uniq) in enumerate(rows):
        y = mt + i * rh + 5
        bh = rh - 12
        out.append(text(ml - 14, y + bh / 2 + 4, name, "rowlbl mono", "end"))
        if rec > 0:
            out.append(
                f'<rect x="{ml:.1f}" y="{y:.1f}" width="{max(sx(rec) - ml, 2):.1f}" '
                f'height="{bh}" rx="4" class="bar"><title>{name}: recovered {rec} of '
                f'{total_failures} failures, {uniq} of them recovered by nothing else'
                f'</title></rect>')
        pct = (100.0 * rec / total_failures) if total_failures else 0
        lab = f"{rec} ({pct:.0f}%)" + (f" · {uniq} only here" if uniq else "")
        # Place the label outside the bar end when the gutter fits it, and
        # inside the bar end when it doesn't. Never let it run off the edge.
        est = len(lab) * 6.6
        if sx(rec) + 10 + est <= W - 4:
            out.append(text(sx(rec) + 10, y + bh / 2 + 4, lab, "vallbl", "start"))
        else:
            out.append(text(sx(rec) - 10, y + bh / 2 + 4, lab, "vallbl inbar", "end"))
    out.append("</svg>")
    return "\n".join(out)


# ── Chart 4: routing by error type (small multiples) ────────────────────────
def chart_error_types(ete):
    if not ete:
        return ""
    blocks = []
    for etype, table in ete.items():
        rows = [(k, v.get("rate", 0), v.get("recovered", 0), v.get("attempted", 0))
                for k, v in table.items()]
        rows.sort(key=lambda r: (-r[1], r[0]))
        rh = 24
        W, ml, mr, mt, mb = 720, 176, 76, 12, 26
        H = mt + rh * len(rows) + mb
        pw = W - ml - mr
        out = [svg_open(W, H, f"Recovery rate by strategy for {etype} errors")]
        for frac in (0.25, 0.5, 0.75, 1.0):
            x = ml + frac * pw
            out.append(axis_line(x, mt, x, H - mb + 2, "grid"))
            out.append(text(x, H - mb + 18, f"{int(frac * 100)}%", "tick", "middle"))
        best = rows[0][1] if rows else 0
        for i, (name, rate, rec, att) in enumerate(rows):
            y = mt + i * rh + 4
            bh = rh - 10
            out.append(text(ml - 14, y + bh / 2 + 4, name, "rowlbl mono", "end"))
            if rate > 0:
                cls = "bar best" if (rate == best and rate > 0) else "bar"
                out.append(
                    f'<rect x="{ml:.1f}" y="{y:.1f}" width="{max(rate * pw, 2):.1f}" '
                    f'height="{bh}" rx="4" class="{cls}"><title>{name} on {etype} '
                    f'errors: {rec}/{att} recovered ({rate * 100:.0f}%)</title></rect>')
            out.append(text(ml + rate * pw + 10, y + bh / 2 + 4,
                            f"{rec}/{att}", "vallbl", "start"))
        out.append("</svg>")
        blocks.append(f'<figure class="sm"><figcaption>{E(etype)} errors</figcaption>'
                      f'<div class="plot">{"".join(out)}</div></figure>')
    return "".join(blocks)


def chart_stability(entries, folds):
    """How often each signal survived across CV folds.

    One series, one colour: the bar length already encodes the value, so a
    value-ramp would burn the colour channel on information the chart shows."""
    rows = [e for e in entries if e.get("chosen_in_folds")]
    if not rows:
        return ""
    rows = rows[:8]
    rh = 28
    W, ml, mr, mt, mb = 720, 200, 110, 14, 38
    H = mt + rh * len(rows) + mb
    pw = W - ml - mr
    out = [svg_open(W, H, "How often each signal was selected across folds")]
    for t in range(0, folds + 1):
        x = ml + (t / folds) * pw
        out.append(axis_line(x, mt, x, H - mb + 2, "grid"))
        out.append(text(x, H - mb + 20, t, "tick", "middle"))
    out.append(text(ml + pw / 2, H - 6,
                    f"folds selected in (of {folds})", "axtitle", "middle"))
    for i, e in enumerate(rows):
        y = mt + i * rh + 5
        bh = rh - 12
        n = e["chosen_in_folds"]
        w = max((n / folds) * pw, 2)
        out.append(text(ml - 14, y + bh / 2 + 4, e["signal"], "rowlbl mono", "end"))
        out.append(f'<rect x="{ml:.1f}" y="{y:.1f}" width="{w:.1f}" '
                   f'height="{bh}" rx="4" class="bar"><title>{e["signal"]}: '
                   f'selected in {n} of {folds} folds</title></rect>')
        tag = "stable" if n >= folds * 0.6 else ("borderline" if n >= folds * 0.4
                                                 else "artefact")
        out.append(text(ml + w + 10, y + bh / 2 + 4, f"{n}/{folds} · {tag}",
                        "vallbl", "start"))
    out.append("</svg>")
    return "\n".join(out)


# ── The rule ────────────────────────────────────────────────────────────────

def _antirecommend(etype, table, ete):
    """Name a strategy that is strong elsewhere and useless here.

    The sharpest thing a per-model calibration can tell you is that the
    strategy you would reach for by default is the wrong one for this
    particular error type. That only shows up by comparing across types, so
    compute it explicitly rather than leaving it for the reader to spot."""
    best_elsewhere = None
    for other, otable in (ete or {}).items():
        if other == etype:
            continue
        for name, v in otable.items():
            r = v.get("rate", 0)
            if r >= 0.6 and (best_elsewhere is None or r > best_elsewhere[2]):
                best_elsewhere = (name, other, r)
    if not best_elsewhere:
        return None
    name, other, r_other = best_elsewhere
    here = table.get(name)
    if not here or here.get("rate", 1) > 0.1:
        return None
    return (name, other, r_other, here.get("recovered", 0),
            here.get("attempted", 0))


def build_rule(profile):
    """One implementable rule, stated only from what the run actually tested."""
    ed = profile.get("entropy_direction", {}) or {}
    st = profile.get("spike_threshold_calibrated", {}) or {}
    order = profile.get("recommended_intervention_order") or []
    ete = profile.get("error_type_effectiveness") or {}
    total = profile.get("total_failures", 0)
    recoverable = profile.get("total_recoverable", 0)

    lines = []
    cov = profile.get("signal_coverage") or {}
    combo = cov.get("final_combination") if cov.get("ran") else None
    nt = (cov.get("null_test") or {}) if cov.get("ran") else {}
    if combo and nt.get("usable"):
        conds = " <strong>OR</strong> ".join(
            f"<code>{c['signal']} {'&gt;' if c['flag_when'] == 'above' else '&lt;'} "
            f"{c['threshold']}</code>" for c in combo)
        lines.append(
            f"<strong>Discard and regenerate if {conds}.</strong> "
            f"This combination catches {cov['cv_recall'] * 100:.0f}% of failing "
            f"generations at the cost of flagging {cov['cv_fp_rate'] * 100:.0f}% "
            f"of correct ones — balanced accuracy {cov['cv_balanced_accuracy']} "
            f"against a chance of 0.50. Measured by rebuilding the whole "
            f"combination inside {cov['folds']} cross-validation folds and "
            f"scoring it on records each fold never saw, then checking it beats "
            f"{nt['beats_n_shuffles']}/{nt['shuffles']} label-shuffled runs "
            f"(p={nt['empirical_p']}).")
    elif st.get("usable") and st.get("threshold") is not None:
        sig = st.get("signal", "max_entropy")
        cmp_ = "&gt;" if st.get("direction") == "high=bad" else "&lt;"
        lines.append(
            f"<strong>Gate generation on <code>{sig}</code>.</strong> If "
            f"<code>{sig} {cmp_} {st['threshold']:.4f}</code>, discard and "
            f"regenerate. Balanced accuracy {st.get('balanced_accuracy')} against "
            f"a chance of 0.50 (d={st.get('cohens_d', 0):+.2f}, adjusted "
            f"p={st.get('p_adjusted', 'n/a')}). This is <em>not</em> "
            f"<code>max_entropy</code> — the overall entropy level does not "
            f"separate correct from incorrect output for this model. The shape "
            f"of the trajectory does.")
    else:
        lines.append(
            "<strong>Do not gate generation on entropy.</strong> No entropy "
            "statistic separates this model's correct from incorrect output well "
            "enough to act on, so an entropy gate costs compute and buys nothing.")

    if profile.get("probe_only"):
        lines.append(
            "<strong>No repair guidance in this profile.</strong> It was "
            "produced with <code>--probe-only</code>, which answers the signal "
            "question and skips the repair sweep. Run without that flag for "
            "the repair order and per-error-type routing.")
        return lines

    if order:
        first = order[0]["intervention"]
        chain = " → ".join(o["intervention"] for o in order)
        lines.append(
            f"On a failed generation, repair in this order: <code>{chain}</code>. "
            f"This ordering is greedy set cover over what actually recovered "
            f"failures in this run, not a preference — <code>{first}</code> "
            f"alone recovered {order[0]['new_coverage']} of {total}.")

    for etype, table in ete.items():
        ranked = sorted(table.items(), key=lambda kv: -kv[1].get("rate", 0))
        if not ranked:
            continue
        best, bv = ranked[0]
        rate = bv.get("rate", 0)
        art = "an" if str(etype)[:1].lower() in "aeiou" else "a"
        if rate <= 0:
            lines.append(
                f"When the failure is {art} <strong>{E(etype)}</strong> error, "
                f"nothing recovered it. All {len(ranked)} strategies scored 0 of "
                f"{bv.get('attempted', 0)}. Don't spend retries here — escalate "
                f"or drop the task.")
            continue
        if rate < 0.25:
            lines.append(
                f"When the failure is {art} <strong>{E(etype)}</strong> error, "
                f"expect little. The best strategy tested, <code>{best}</code>, "
                f"recovered only {bv['recovered']} of {bv['attempted']} "
                f"({rate * 100:.0f}%). Try it once, then escalate rather than "
                f"working through the rest.")
            continue
        rest = [f"{k} {v['rate'] * 100:.0f}%" for k, v in ranked[1:3]]
        anti = _antirecommend(etype, table, ete)
        warn = ""
        if anti:
            nm, other, r_other, rec_here, att_here = anti
            warn = (f" <strong>Do not reach for <code>{nm}</code> here</strong> — "
                    f"it is the strongest strategy on {E(other)} errors "
                    f"({r_other * 100:.0f}%) and recovered {rec_here}/"
                    f"{att_here} of these.")
        lines.append(
            f"When the failure is {art} <strong>{E(etype)}</strong> error, route to "
            f"<code>{best}</code> first ({bv['recovered']}/{bv['attempted']}, "
            f"{rate * 100:.0f}%)"
            + (f", ahead of {', '.join(rest)}." if rest else ".")
            + warn)

    if total:
        lines.append(
            f"Stop after the ordered chain. {recoverable} of {total} failures were "
            f"recoverable by <em>any</em> strategy tested; the remaining "
            f"{total - recoverable} were not recovered by any of them, so further "
            f"retries on those are spend without evidence behind it.")
    return lines


def _op_signal_note(block):
    """Fold-stability and availability line shared by the three operating points."""
    bits = []
    if block.get("signal_chosen_in_folds") is not None and block.get("of_folds"):
        bits.append(f'Chosen in {block["signal_chosen_in_folds"]} of '
                    f'{block["of_folds"]} folds')
    av = block.get("availability")
    if av == "early":
        bits.append("readable early in the generation, so a flagged run can be "
                    "aborted before it finishes")
    elif av == "final":
        bits.append("only readable once the generation is complete, so the "
                    "tokens are already spent when it fires")
    return "; ".join(bits) if bits else ""


def build_operating_points(rr):
    """The three ways to cut one signal, and what each costs.

    Mirrors the HOW TO USE THIS MODEL'S SIGNAL block in the text report. Every
    number is the cross-validated one: what the rule does on generations the
    fold that fitted it never saw.
    """
    h = []
    if not rr:
        # Profile predates the operating-point analysis; nothing to report.
        return h
    h.append('<h2>Where to cut, and what it costs</h2>')
    if not rr.get("ran"):
        h.append(f'<p>Not available: {E(str(rr.get("reason", "not run")))}</p>')
        return h
    h.append(f'<p>One signal, one curve. What changes is where you cut it and '
             f'what you do with each side. Fitted and scored across '
             f'cross-validation folds on {rr["n_unique_generations"]} unique '
             f'generations ({rr["n_failures"]} failures) — each number is what '
             f'the rule did on records its own fold never saw. Pick one row; '
             f'they are three settings of the same dial, not three rules to '
             f'stack.</p>')

    b = rr.get("bail") or {}
    if b.get("available"):
        r, cv = b["rule"], b["cross_validated"]
        cmp_ = "&le;" if r["flag_when"] == "below" else "&gt;"
        econ = (b.get("economics") or {}).get("bail") or {}
        h.append('<div class="card"><strong>Catch wrong</strong> — regenerate '
                 f'when <code>{E(r["signal"])} {cmp_} {r["threshold"]}</code>. '
                 f'{_op_signal_note(b)}.')
        h.append('<div class="tiles">')
        h.append(f'<div class="tile"><div class="k">Failures caught</div>'
                 f'<div class="v">{cv["recall"] * 100:.0f}%</div>'
                 f'<div class="n">of all failing generations</div></div>')
        h.append(f'<div class="tile"><div class="k">Correct work lost</div>'
                 f'<div class="v">{cv["fp_rate"] * 100:.0f}%</div>'
                 f'<div class="n">regenerated needlessly</div></div>')
        if econ:
            h.append(f'<div class="tile"><div class="k">Net tokens</div>'
                     f'<div class="v">{econ["net_tokens_per_1000"]:+,}</div>'
                     f'<div class="n">per 1000 generations '
                     f'({econ["net_pct_of_baseline"]:+.1f}%)</div></div>')
        h.append('</div>')
        if econ:
            h.append(f'<p style="margin:10px 0 0;font-size:13px">Per 1000 '
                     f'generations: {econ["failures_aborted_per_1000"]} doomed '
                     f'runs aborted early, '
                     f'{econ["correct_wrongly_aborted_per_1000"]} correct ones '
                     f'thrown away and regenerated. Token counts are this '
                     f"run's own.</p>")
        h.append('</div>')
    else:
        h.append(f'<div class="card"><strong>Catch wrong</strong> — not '
                 f'available: {E(str(b.get("reason", "n/a")))}</div>')

    t = rr.get("trust") or {}
    if t.get("available"):
        r, cv = t["rule"], t["cross_validated"]
        cmp_ = "&le;" if r["trust_when"] == "below" else "&gt;"
        econ = (t.get("economics") or {}).get("trust") or {}
        h.append('<div class="card"><strong>Trust right</strong> — ship '
                 f'untested when <code>{E(r["signal"])} {cmp_} '
                 f'{r["threshold"]}</code>. {_op_signal_note(t)}.')
        h.append('<div class="tiles">')
        h.append(f'<div class="tile"><div class="k">Output covered</div>'
                 f'<div class="v">{cv["coverage"] * 100:.0f}%</div>'
                 f'<div class="n">shipped without testing</div></div>')
        h.append(f'<div class="tile"><div class="k">Purity</div>'
                 f'<div class="v">{cv["purity"] * 100:.1f}%</div>'
                 f'<div class="n">of what ships is correct</div></div>')
        if econ:
            h.append(f'<div class="tile"><div class="k">Defects shipped</div>'
                     f'<div class="v">{econ["defects_shipped_per_1000"]}</div>'
                     f'<div class="n">per 1000 generations</div></div>')
        h.append('</div>')
        h.append('<p style="margin:10px 0 0;font-size:13px">This saves test '
                 'execution, not generation tokens — the generation is already '
                 'paid for by the time any signal can be read. Worth it when '
                 'the test suite is expensive or latency matters more than '
                 'compute. The defect count is the price.</p>')
        h.append('</div>')
    else:
        h.append(f'<div class="card"><strong>Trust right</strong> — not '
                 f'available: {E(str(t.get("reason", "n/a")))}</div>')

    ts = rr.get("two_sided") or {}
    if ts.get("available"):
        r, c = ts["rule"], ts["cross_validated"]
        sig = E(str(r["signal"]))
        if r["good_is_high"]:
            trust_s = f'{sig} &gt; {r["trust_threshold"]}'
            bail_s = f'{sig} &le; {r["bail_threshold"]}'
        else:
            trust_s = f'{sig} &le; {r["bail_threshold"]}'
            bail_s = f'{sig} &gt; {r["trust_threshold"]}'
        econ = (ts.get("economics") or {}).get("bail") or {}
        degenerate = (r["trust_threshold"] == r["bail_threshold"]
                      or not c.get("band_share"))
        h.append(f'<div class="card"><strong>Both</strong> — '
                 + ("one cut point, not two, on "
                    if degenerate else "two cut points on ")
                 + f'<code>{E(str(r["signal"]))}</code>. {_op_signal_note(ts)}.')
        if degenerate:
            h.append('<p style="margin:8px 0 0">The fit put both cut points at '
                     'the same value, so there is no undecided band: every '
                     'generation lands in trust or in bail. That makes this row '
                     'the same single threshold as the two above, read from '
                     'both sides — not a third, richer rule.</p>')
        h.append('<table><thead><tr><th>Zone</th><th>Condition</th>'
                 '<th>What to do</th><th class="num">Share of output</th>'
                 '</tr></thead><tbody>')
        h.append(f'<tr><td>Trust</td><td><code>{trust_s}</code></td>'
                 f'<td>ship untested — {c["trust_purity"] * 100:.1f}% correct</td>'
                 f'<td class="num">{c["trust_coverage"] * 100:.0f}%</td></tr>')
        h.append(f'<tr><td>Band</td><td>between the two</td>'
                 f'<td>test it — the signal cannot decide</td>'
                 f'<td class="num">{c["band_share"] * 100:.0f}%</td></tr>')
        h.append(f'<tr><td>Bail</td><td><code>{bail_s}</code></td>'
                 f'<td>regenerate — catches {c["bail_recall"] * 100:.0f}% of '
                 f'all failures</td>'
                 f'<td class="num">'
                 f'{max(0.0, 100 - c["trust_coverage"] * 100 - c["band_share"] * 100):.0f}%'
                 f'</td></tr>')
        h.append('</tbody></table>')
        if econ:
            h.append(f'<p style="margin:6px 0 0;font-size:13px">Net '
                     f'{econ["net_tokens_per_1000"]:+,} tokens per 1000 '
                     f'generations from the bail zone '
                     f'({econ["net_pct_of_baseline"]:+.1f}% of baseline).</p>')
        h.append(f'<p style="margin:8px 0 0;font-size:13px">'
                 f'{E(str(ts.get("note", ""))).replace(" -- ", " — ")}</p>')
        h.append('</div>')
    elif ts.get("reason"):
        h.append(f'<div class="card"><strong>Both</strong> — not available: '
                 f'{E(str(ts["reason"]))}</div>')

    # Best net token balance -- but only worth recommending if it is positive.
    best = rr.get("best_for_compute")
    best_net = None
    if best:
        best_net = (((rr.get(best) or {}).get("economics") or {})
                    .get("bail") or {}).get("net_tokens_per_1000")
    if best and best_net is not None and best_net > 0:
        h.append(f'<div class="card verdict ok"><strong>For raw compute, use '
                 f'the {E(str(best))} rule.</strong> Best net token balance on '
                 f'this run: {best_net:+,} tokens per 1000 generations. The '
                 f'others buy something else (fewer defects shipped, less '
                 f'correct work discarded) and may still be the right trade for '
                 f'your workload.</div>')
    elif best_net is not None:
        h.append(f'<div class="card verdict"><strong>No operating point here '
                 f'pays for itself in tokens.</strong> The best of them still '
                 f'nets {best_net:+,} tokens per 1000 generations. That is not '
                 f'a flaw in the rule — this run\'s winning signal is only '
                 f'readable once a generation is complete, so aborting saves '
                 f'nothing that was not already spent, while every wrongly '
                 f'flagged generation pays for a full replacement. Use these '
                 f'rules to spend less on <em>testing</em>, or to decide what '
                 f'to ship, not to spend fewer tokens.</div>')
    return h


def build_promise(profile):
    """Leads worth a follow-up run, each with the run that would settle it."""
    ed = profile.get("entropy_direction", {}) or {}
    scan = profile.get("signal_scan", {}) or {}
    out = []
    nominal = scan.get("nominally_significant_but_not_surviving") or []
    by_name = {r["signal"]: r for r in (scan.get("signals") or [])}
    for name in nominal:
        r = by_name.get(name, {})
        out.append({
            "title": name,
            "body": (f"d={r.get('cohens_d', 0):+.3f}, raw p={r.get('p_raw', 1):.4f}, "
                     f"adjusted p={r.get('p_adjusted', 1):.4f}. Clears p&lt;0.05 on "
                     f"its own but not after correcting for the "
                     f"{scan.get('n_signals_tested', '?')} statistics tested against "
                     f"the same outcome. With that many tests, one or two hits at "
                     f"p&lt;0.05 is what noise looks like."),
            "next": ("Pre-register it: decide in advance to test this one statistic "
                     "on a fresh run and report that result whichever way it goes. "
                     "Re-scanning and picking the new winner is how the original "
                     "mistake happened."),
        })
    reps = ed.get("repeats_for_80pct_power")
    used = ed.get("repeats_used")
    if ed.get("power_verdict") == "underpowered" and reps and used and reps <= 40:
        out.append({
            "title": "More failures would settle the entropy question",
            "body": (f"This run saw d={ed.get('observed_effect_cohens_d', 0):+.2f} and "
                     f"could only reliably detect d≥"
                     f"{_fmt(ed.get('min_detectable_effect_d'), 2)}. That gap is why "
                     f"the verdict is 'none' rather than 'no'."),
            "next": (f"Re-run with <code>--repeats {reps}</code> (this run used "
                     f"{used}). The run checkpoints after every generation, so it "
                     f"can be stopped and resumed."),
        })
    return out


def build_trends(profile, means, signal_name=None):
    ed = profile.get("entropy_direction", {}) or {}
    scan = profile.get("signal_scan", {}) or {}
    t = []
    if means:
        ok_m, bad_m = means
        sig = signal_name or "max_entropy"
        sep = abs(ok_m - bad_m) / max(abs(ok_m), abs(bad_m), 1e-9)
        if sep < 0.15:
            t.append(
                f"Correct generations averaged {sig} {ok_m:.3f}; incorrect ones "
                f"{bad_m:.3f}. The distributions overlap almost completely — "
                f"that overlap, not the gap between the means, is the finding.")
        else:
            t.append(
                f"Correct generations averaged {sig} {ok_m:.3f}; incorrect ones "
                f"{bad_m:.3f}. The groups are shifted, not merely overlapping — "
                f"this is the separation the rule above is built on.")
    if ed.get("permutation_p") is not None:
        t.append(
            f"A permutation test puts that difference at p={ed['permutation_p']}, "
            f"against an alpha of 0.05. Reshuffling which generations were labelled "
            f"correct reproduces a gap this large routinely.")
    rows = scan.get("signals") or []
    if rows:
        strongest = max(rows, key=lambda r: abs(r["cohens_d"]))
        t.append(
            f"Across {len(rows)} candidate statistics the largest effect was "
            f"<code>{strongest['signal']}</code> at d={strongest['cohens_d']:+.3f} "
            f"({strongest['direction']}), and "
            + ("it survives correction." if strongest.get("survives_correction")
               else "it does not survive correction for the number tested."))
    if profile.get("total_failures"):
        t.append(
            f"{profile.get('total_recoverable', 0)} of "
            f"{profile['total_failures']} failures were recoverable by at least one "
            f"repair strategy. Recovery is measured directly — break it, repair "
            f"it, re-run the tests — so these counts do not depend on any of the "
            f"statistical argument above.")
    return t


# ── Page ────────────────────────────────────────────────────────────────────
def css():
    def vars_(p, scheme):
        return ("color-scheme:" + scheme + ";"
                + ";".join(f"--{k}:{v}" for k, v in p.items()))

    light = vars_(LIGHT, "light")
    dark = vars_(DARK, "dark")
    # Light is the bare definition; dark is redeclared under BOTH the OS media
    # query and the explicit theme stamp, on the same .rp scope, so a toggle
    # wins in either direction and no token is ever defined only in one branch.
    theming = (
        ".rp{" + light + "}\n"
        '@media (prefers-color-scheme:dark){:root:not([data-theme="light"]) .rp{'
        + dark + "}}\n"
        ':root[data-theme="dark"] .rp{' + dark + "}\n"
    )
    return theming + """
*{box-sizing:border-box}
.rp{background:var(--plane);color:var(--ink);
 font:15px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif;
 margin:0;padding:32px 20px 72px}
.wrap{max-width:820px;margin:0 auto}
h1{font-size:26px;line-height:1.25;margin:0 0 6px;letter-spacing:-.01em}
h2{font-size:18px;margin:44px 0 10px;letter-spacing:-.005em}
h3{font-size:15px;margin:22px 0 6px}
p{margin:0 0 12px;color:var(--ink2)}
.sub{color:var(--muted);font-size:13px;margin-bottom:26px}
code{font:13px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;
 background:var(--surface);border:1px solid var(--border);border-radius:4px;padding:1px 5px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:12px;
 padding:20px 22px;margin:16px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(148px,1fr));gap:12px;margin:22px 0 6px}
.tile{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:14px 16px}
.tile .k{font-size:11px;text-transform:uppercase;letter-spacing:.07em;color:var(--muted)}
.tile .v{font-size:25px;line-height:1.15;margin-top:5px;color:var(--ink)}
.tile .n{font-size:12px;color:var(--muted);margin-top:3px}
.verdict{border-left:3px solid var(--critical);padding-left:14px}
.verdict.ok{border-left-color:var(--good)}
.rule{background:var(--surface);border:1px solid var(--border);border-left:3px solid var(--s1);
 border-radius:12px;padding:6px 22px 6px 20px;margin:16px 0}
.rule ol{margin:14px 0;padding-left:20px}
.rule li{margin:0 0 11px;color:var(--ink2)}
.lead{border:1px solid var(--border);border-radius:12px;background:var(--surface);
 padding:16px 18px;margin:12px 0}
.lead .t{font-weight:600;color:var(--ink);font-family:ui-monospace,Menlo,monospace;font-size:14px}
.lead .nx{margin-top:9px;padding-top:9px;border-top:1px solid var(--border);
 font-size:13.5px;color:var(--ink2)}
figure{margin:18px 0 6px}
figcaption{font-size:13px;color:var(--muted);margin-bottom:8px}
.plot{overflow-x:auto}
svg{width:100%;height:auto;display:block;min-width:520px}
.grid{stroke:var(--grid);stroke-width:1}
.axis,.zero{stroke:var(--axis);stroke-width:1}
.zero{stroke-width:1.5}
.tick{font-size:11px;fill:var(--muted)}
.axtitle{font-size:12px;fill:var(--muted)}
.rowlbl{font-size:12.5px;fill:var(--ink2)}
.rowsub{font-size:11px;fill:var(--muted)}
.mono{font-family:ui-monospace,Menlo,monospace;font-size:12px}
.vallbl{font-size:12px;fill:var(--ink2)}
.inbar{fill:var(--surface)}
.usablelbl{fill:var(--good)}
.bandlbl{font-size:11px;fill:var(--muted)}
.band{fill:var(--band)}
.dot{opacity:.8}.dot:hover{opacity:1}
.dot.s1{fill:var(--s1)}.dot.s2{fill:var(--s2)}
.meanmark{stroke-width:2}
.meanmark.s1{stroke:var(--s1)}.meanmark.s2{stroke:var(--s2)}
.meanlbl{font-size:11.5px}
.s1t{fill:var(--s1)}.s2t{fill:var(--s2)}
.stem{stroke:var(--axis);stroke-width:2}
.eff{fill:var(--s1);stroke:var(--surface);stroke-width:2}
.eff.usable{fill:var(--good)}
.bar{fill:var(--s1)}
.bar.best{fill:var(--s1)}
.sm{margin:14px 0}
table{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--border);color:var(--ink2)}
th{color:var(--muted);font-weight:600;font-size:11.5px;text-transform:uppercase;letter-spacing:.05em}
td.num{text-align:right;font-variant-numeric:tabular-nums}
details{margin:14px 0}
summary{cursor:pointer;color:var(--ink2);font-size:13.5px}
.legend{display:flex;gap:18px;font-size:12.5px;color:var(--ink2);margin:2px 0 4px}
.legend span{display:flex;align-items:center;gap:7px}
.sw{width:11px;height:11px;border-radius:3px;display:inline-block}
.foot{margin-top:52px;padding-top:18px;border-top:1px solid var(--border);
 font-size:12.5px;color:var(--muted)}
"""


def render(profile, probes, label):
    ed = profile.get("entropy_direction", {}) or {}
    st = profile.get("spike_threshold_calibrated", {}) or {}
    scan = profile.get("signal_scan", {}) or {}
    cfg = profile.get("config", {}) or {}
    prov = profile.get("config_provenance", {}) or {}

    plot_signal = (st.get("signal") if st.get("usable") else None) or "max_entropy"
    dist_svg, means = chart_distributions(probes, plot_signal)
    eff_svg = chart_effects(scan, ed.get("min_detectable_effect_d"))
    iv_svg = chart_interventions(profile.get("coverage_matrix"),
                                 profile.get("total_failures", 0),
                                 profile.get("error_type_effectiveness"))
    et_svg = chart_error_types(profile.get("error_type_effectiveness"))

    usable = bool(st.get("usable"))
    n_ok = ed.get("n_ok_samples", 0)
    n_fail = ed.get("n_fail_samples", 0)

    fp = profile.get("model_fingerprint") or {}
    h = [f'<h1>{E(label)} — calibration report</h1>',
         f'<p class="sub">{E(profile.get("calibration_date", ""))} '
         f'· pipeline {E(str(profile.get("pipeline_version", "?")))} '
         f'· seed {E(str(profile.get("seed", "?")))} '
         f'· {profile.get("n_probe_runs", 0)} probe generations '
         f'· {profile.get("n_intervention_runs", 0)} repair attempts</p>']
    if profile.get("model_file"):
        h.append(
            f'<div class="card"><strong>Scope: this file.</strong> '
            f'<code>{E(profile["model_file"])}</code>'
            + (f' · quantization <strong>{E(str(profile.get("quantization")))}</strong>'
               if profile.get("quantization") else '')
            + (f' · id {E(str(fp.get("sha256_head_tail")))}' if fp.get("sha256_head_tail") else '')
            + '<p style="margin:8px 0 0">Everything below was measured on this '
              'model, at this size, at this quantization. Quantization changes '
              'the logit distribution and every signal here is a property of '
              'that distribution — a different quant of the same weights is a '
              'different organism and needs its own run. None of it is claimed '
              'to transfer to another model.</p></div>')

    # Stat tiles
    h.append('<div class="tiles">')
    h.append(f'<div class="tile"><div class="k">Entropy signal</div>'
             f'<div class="v">{"usable" if usable else "none"}</div>'
             f'<div class="n">p={_fmt(ed.get("permutation_p"), 3)}</div></div>')
    h.append(f'<div class="tile"><div class="k">Effect seen</div>'
             f'<div class="v">d={_fmt(ed.get("observed_effect_cohens_d"), 2)}</div>'
             f'<div class="n">detectable: d≥'
             f'{_fmt(ed.get("min_detectable_effect_d"), 2)}</div></div>')
    h.append(f'<div class="tile"><div class="k">Failures</div>'
             f'<div class="v">{profile.get("total_failures", n_fail)}</div>'
             f'<div class="n">of {profile.get("n_probe_runs", 0)} generations</div></div>')
    h.append(f'<div class="tile"><div class="k">Recoverable</div>'
             f'<div class="v">{profile.get("total_recoverable", 0)}'
             f'<span style="font-size:15px;color:var(--muted)"> / '
             f'{profile.get("total_failures", 0)}</span></div>'
             f'<div class="n">by any strategy tested</div></div>')
    h.append('</div>')

    # Rule
    h.append('<h2>The rule</h2>')
    h.append('<p>Implementable as written. Every number below was measured on this '
             'model, on this run.</p>')
    h.append('<div class="rule"><ol>')
    for ln in build_rule(profile):
        h.append(f'<li>{ln}</li>')
    h.append('</ol></div>')

    # Operating points: where to cut the signal, and what each cut costs.
    for ln in build_operating_points(profile.get("rule_recommendation") or {}):
        h.append(ln)

    # Evidence
    if st.get("usable"):
        h.append(f'<h2>What separates correct from incorrect: '
                 f'<code>{E(plot_signal)}</code></h2>')
    else:
        h.append('<h2>Does entropy predict correctness here?</h2>')
    if dist_svg:
        h.append('<div class="legend">'
                 '<span><i class="sw" style="background:var(--s1)"></i>Correct</span>'
                 '<span><i class="sw" style="background:var(--s2)"></i>Incorrect</span>'
                 '</div>')
        h.append(f'<figure><figcaption>Every probe generation, placed by its '
                 f'{E(plot_signal)}. Vertical marks are group means.</figcaption>'
                 f'<div class="plot">{dist_svg}</div></figure>')
    for t in build_trends(profile, means, plot_signal):
        h.append(f'<p>{t}</p>')
    if ed.get("power_note"):
        cls = "verdict" if not usable else "verdict ok"
        h.append(f'<div class="card {cls}"><strong>Power: '
                 f'{E(str(ed.get("power_verdict", "")))}.</strong> '
                 f'{E(ed["power_note"])}</div>')

    if eff_svg:
        h.append('<h2>Every candidate signal, corrected</h2>')
        h.append(f'<p>All {scan.get("n_signals_tested", "?")} numeric statistics '
                 f'were tested against the same pass/fail outcome, so raw p-values '
                 f'are corrected with {E(str(scan.get("correction", "FDR")))}. '
                 f'A statistic is called usable only if its adjusted p clears '
                 f'{scan.get("alpha", 0.05)} <em>and</em> |d| ≥ 0.2. The shaded '
                 f'band is what this run was too small to detect at all.</p>')
        h.append(f'<figure><div class="plot">{eff_svg}</div></figure>')
        h.append('<details><summary>Table view — all signals</summary>'
                 '<table><thead><tr><th>Signal</th><th>Direction</th>'
                 '<th class="num">d</th><th class="num">p</th>'
                 '<th class="num">p adjusted</th><th>Usable</th></tr></thead><tbody>')
        for r in scan.get("signals", []):
            h.append(f'<tr><td><code>{E(r["signal"])}</code></td>'
                     f'<td>{E(r["direction"])}</td>'
                     f'<td class="num">{r["cohens_d"]:+.3f}</td>'
                     f'<td class="num">{r["p_raw"]:.4f}</td>'
                     f'<td class="num">{r["p_adjusted"]:.4f}</td>'
                     f'<td>{"yes" if r["survives_correction"] else "no"}</td></tr>')
        h.append('</tbody></table></details>')
        sb = scan.get("structural_best")
        if sb:
            h.append(
                f'<div class="card"><strong>Structural signal, not a gate: '
                f'<code>{E(sb["signal"])}</code> ({E(sb["direction"])}, '
                f'd={sb["cohens_d"]:+.3f}, p_adj={_fmt(sb["p_adjusted"], 4)}).'
                f'</strong> A length or thinking-budget statistic separated '
                f'pass from fail, but such signals can reflect task shape or '
                f'pipeline artifacts rather than wrongness — reported for '
                f'transparency, never shipped as the sole gate.</div>')

    # Signal combination
    cov = profile.get("signal_coverage") or {}
    if cov.get("ran"):
        nt = cov.get("null_test") or {}
        h.append('<h2>Which set of signals covers the most failures</h2>')
        h.append('<p>The best single statistic is rarely the whole story — '
                 'different failures can carry different signatures. This is a '
                 'greedy set cover over detection rules: each step adds the '
                 'signal catching the most failures not already caught, and is '
                 'refused if it only buys recall by flagging correct work.</p>')
        h.append('<div class="tiles">')
        h.append(f'<div class="tile"><div class="k">Failures caught</div>'
                 f'<div class="v">{cov["cv_recall"] * 100:.0f}%</div>'
                 f'<div class="n">cross-validated</div></div>')
        h.append(f'<div class="tile"><div class="k">Correct flagged</div>'
                 f'<div class="v">{cov["cv_fp_rate"] * 100:.0f}%</div>'
                 f'<div class="n">the cost of the gate</div></div>')
        h.append(f'<div class="tile"><div class="k">Balanced accuracy</div>'
                 f'<div class="v">{cov["cv_balanced_accuracy"]}</div>'
                 f'<div class="n">chance = 0.50</div></div>')
        h.append(f'<div class="tile"><div class="k">Signals used</div>'
                 f'<div class="v">{cov["mean_combo_size"]}</div>'
                 f'<div class="n">typical, across folds</div></div>')
        h.append('</div>')
        if nt:
            cls = "verdict ok" if nt.get("usable") else "verdict"
            h.append(
                f'<div class="card {cls}"><strong>Label-shuffle null: beats '
                f'{nt["beats_n_shuffles"]} of {nt["shuffles"]} shuffles '
                f'(p={nt["empirical_p"]}).</strong> The entire selection '
                f'procedure was re-run on {nt["shuffles"]} sets of shuffled '
                f'pass/fail labels, which land at '
                f'{nt["null_median_balanced_accuracy"]} — chance. '
                f'Cross-validation shows the procedure generalises; only this '
                f'shows there was a pattern to find. '
                + ("" if nt.get("usable") else
                   "<strong>This result did not clear the null, so no gate is "
                   "shipped.</strong>")
                + f'<p style="margin:8px 0 0;font-size:13px">p cannot go below '
                  f'{1 / (nt["shuffles"] + 1):.3f} with '
                  f'{nt["shuffles"]} shuffles.</p></div>')
        stab_rows = cov.get("signal_stability") or []
        stab = chart_stability(stab_rows, cov["folds"])
        if stab:
            h.append('<h3>Which signals held up</h3>')
            h.append('<p>A signal picked in one or two folds is a fitting '
                     'artefact, not part of this model\'s pattern.</p>')
            h.append(f'<figure><div class="plot">{stab}</div></figure>')
            best_stab = max((e.get("chosen_in_folds", 0) for e in stab_rows),
                            default=0)
            if stab_rows and best_stab * 2 <= cov["folds"]:
                h.append(
                    f'<div class="card verdict"><strong>No signal in this '
                    f'combination was picked in more than {best_stab} of '
                    f'{cov["folds"]} folds.</strong> The headline recall above '
                    f'is real — the procedure was scored on held-out records '
                    f'and it beat the shuffled null — but <em>which</em> '
                    f'signals it reaches for changes from fold to fold, so the '
                    f'specific combination below is not the stable part. Where '
                    f'the two disagree, prefer the single-signal operating '
                    f'points above: they name one signal and report how often '
                    f'the folds agreed on it.</div>')
        if cov.get("final_combination"):
            h.append('<details><summary>The combination, as shipped</summary>'
                     '<table><thead><tr><th>Signal</th><th>Flag when</th>'
                     '<th class="num">Threshold</th></tr></thead><tbody>')
            for c in cov["final_combination"]:
                h.append(f'<tr><td><code>{E(c["signal"])}</code></td>'
                         f'<td>{E(c["flag_when"])}</td>'
                         f'<td class="num">{c["threshold"]}</td></tr>')
            h.append('</tbody></table>'
                     '<p style="font-size:13px">Fires if <em>any</em> row '
                     'matches. Fitted on all records, so its raw score is '
                     'optimistic — the cross-validated numbers above are the '
                     'ones to trust.</p></details>')
    elif cov.get("reason"):
        h.append('<h2>Which set of signals covers the most failures</h2>')
        h.append(f'<p>Not run: {E(cov["reason"])}</p>')

    # Interventions
    if iv_svg:
        h.append('<h2>What repairs failures</h2>')
        h.append('<p>Direct measurement, not correlation: each failed generation was '
                 're-attempted with every strategy and re-tested. Nothing in this '
                 'section depends on the entropy question above.</p>')
        h.append(f'<figure><div class="plot">{iv_svg}</div></figure>')
    if et_svg:
        h.append('<h3>Routing by error type</h3>')
        h.append(et_svg)

    # Signal-based failure routing (pre-test)
    sfr = profile.get("signal_failure_routing") or {}
    if sfr.get("ran"):
        h.append('<h3>Signal-based failure routing (pre-test)</h3>')
        h.append('<p>Which repair to try first, predicted from the generation '
                 'signal <strong>before</strong> you run tests. The signal '
                 'tells you what kind of failure to expect, which tells you '
                 'which intervention to reach for.</p>')
        split_sig = sfr.get("split_signal", "?")
        threshold = sfr.get("split_threshold", 0)
        sep = sfr.get("separation_score", 0)
        stable = sfr.get("stable", False)
        h.append(f'<p>Failures split on <code>{E(split_sig)}</code> at '
                 f'{threshold} (separation {sep:.2f}, '
                 f'{"stable" if stable else "provisional"}).</p>')
        rules = sfr.get("routing_rules", [])
        if rules:
            h.append('<table><thead><tr><th>Signal condition</th>'
                     '<th>Predicted failures</th><th>Try first</th>'
                     '<th>Recovery</th></tr></thead><tbody>')
            for rule in rules:
                types = ", ".join(rule.get("predicted_error_types", [])) or "various"
                h.append(f'<tr><td><code>{E(rule["when"])}</code></td>'
                         f'<td>{E(types)}</td>'
                         f'<td><code>{E(rule["recommended_first"])}</code></td>'
                         f'<td class="num">{rule["recovery_rate"]:.0%} '
                         f'({rule["recovered"]}/{rule["attempted"]})</td></tr>')
            h.append('</tbody></table>')
        for cluster in sfr.get("clusters", []):
            label = cluster["label"]
            count = cluster["count"]
            sig_range = cluster.get("signal_range", [0, 0])
            sig_mean = cluster.get("signal_mean", 0)
            dom = ", ".join(f'{t["type"]}({t["count"]})'
                           for t in cluster.get("dominant_error_types", []))
            rec_rate = cluster.get("recovery_rate", 0)
            h.append(f'<details><summary>Cluster: {E(label)} — '
                     f'{count} failures, {rec_rate:.0%} recovery</summary>'
                     f'<p>Signal range: {sig_range[0]}–{sig_range[1]} '
                     f'(mean {sig_mean})<br>'
                     f'Dominant errors: {E(dom)}</p>'
                     '<table><thead><tr><th>Intervention</th>'
                     '<th class="num">Recovered</th><th class="num">Attempted</th>'
                     '<th class="num">Rate</th></tr></thead><tbody>')
            for ir in cluster.get("intervention_ranking", []):
                h.append(f'<tr><td><code>{E(ir["intervention"])}</code></td>'
                         f'<td class="num">{ir["recovered"]}</td>'
                         f'<td class="num">{ir["attempted"]}</td>'
                         f'<td class="num">{ir["rate"]:.0%}</td></tr>')
            h.append('</tbody></table></details>')
        note = sfr.get("note", "")
        if note:
            h.append(f'<p style="font-size:13px;color:var(--muted)">{E(note)}</p>')
    elif sfr.get("reason"):
        h.append('<h3>Signal-based failure routing (pre-test)</h3>')
        h.append(f'<p>Not available: {E(sfr["reason"])}</p>')

    # Promise
    leads = build_promise(profile)
    h.append('<h2>What shows promise</h2>')
    if leads:
        h.append('<p>Leads, not findings. Each one names the run that would settle '
                 'it.</p>')
        for l in leads:
            h.append(f'<div class="lead"><div class="t">{E(l["title"])}</div>'
                     f'<p style="margin:7px 0 0">{l["body"]}</p>'
                     f'<div class="nx"><strong>To settle it:</strong> '
                     f'{l["next"]}</div></div>')
    else:
        h.append('<p>Nothing in this run clears the bar for a follow-up. No candidate '
                 'statistic came close enough to correction to be worth the GPU '
                 'time.</p>')

    # Settings
    h.append('<h2>Settings this run used</h2>')
    h.append('<table><thead><tr><th>Parameter</th><th class="num">Value</th>'
             '<th>Source</th></tr></thead><tbody>')
    NOT_RECORDED = "not recorded"

    def src(k):
        return str(prov.get(k) or NOT_RECORDED)

    for k in sorted(cfg.get("preset", {})):
        h.append(f'<tr><td><code>{E(k)}</code></td>'
                 f'<td class="num">{E(str(cfg["preset"][k]))}</td>'
                 f'<td>{E(src(k))}</td></tr>')
    h.append(f'<tr><td><code>thinking</code></td>'
             f'<td class="num">{E(str(cfg.get("thinking", False)))}</td>'
             f'<td>{E(src("thinking"))}</td></tr>')
    h.append('</tbody></table>')
    if not prov:
        h.append('<p style="font-size:13px">Source is blank because this run '
                 'predates provenance tracking — the values above are what the '
                 'profile recorded, but where each one came from was not saved '
                 'at the time. Runs from this version onward record it.</p>')
    if profile.get("unverified_preset"):
        h.append('<div class="card verdict"><strong>This run used at least one '
                 'unverified default.</strong> The kit had no preset on file for '
                 'this model and fell back to neutral values it has not checked '
                 'against the model’s card. The results above are only as good '
                 'as those settings.</div>')

    h.append(f'<p class="foot">Generated by the Local Model Calibration Kit. '
             f'Raw records for every generation and repair attempt are in the '
             f'run’s <code>_raw.jsonl</code>; '
             f'<code>calibrate.py reanalyze</code> rebuilds this report from them '
             f'without re-running the model.</p>')
    return "\n".join(h)


def build_html(profile, probes, label):
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{E(label)} — calibration report</title>'
            f'<style>{css()}</style></head>'
            f'<body class="rp"><div class="wrap">{render(profile, probes, label)}'
            f'</div></body></html>')


def main():
    ap = argparse.ArgumentParser(description="Render a calibration profile as HTML")
    ap.add_argument("--profile", required=True)
    ap.add_argument("--raw", "--data", dest="data", default=None,
                    help="the run's _raw.jsonl (INPUT, read only)")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    with open(args.profile, encoding="utf-8") as f:
        profile = json.load(f)
    label = profile.get("model_label", os.path.basename(args.profile))

    data = args.data
    if not data:
        guess = args.profile.replace(".json", "_raw.jsonl")
        data = guess if os.path.exists(guess) else None
    probes = load_raw(data)

    out = args.output or args.profile.replace(".json", "_report.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(build_html(profile, probes, label))
    print(f"HTML report written: {out}")
    if not probes:
        print("  (no raw data found — distribution chart omitted; pass --data)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
