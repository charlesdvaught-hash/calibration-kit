# -*- coding: utf-8 -*-
"""Calibration pipeline — runs once per model when the user clicks "calibrate".

Produces a per-model profile that captures:
  1. How this model reacts to incorrectness and doubt (entropy direction, spike location)
  2. Which creation/repair/decompose interventions recover this model's failures
  3. A recommended intervention order (greedy set cover for max coverage)

When both architect and coder profiles exist, run --converge to merge them
into a roster config that picks the best combo for each failure type.

Usage:
    # Calibrate one model (the normal case — user clicks calibrate on one model)
    python _calibrate_pipeline.py --model "C:\\Users\\charl\\Downloads\\granite-4.1-3b-Q5_K_M.gguf"

    # Calibrate with a specific architect (for intervention sweep that needs architect calls)
    python _calibrate_pipeline.py --model <coder.gguf> --architect <architect.gguf>

    # Calibrate multiple models back-to-back (for benchmark runs)
    python _calibrate_pipeline.py --model <a.gguf> --model <b.gguf> --architect <arch.gguf>

    # Converge two profiles into a roster config
    python _calibrate_pipeline.py --converge coder_profile.json architect_profile.json

Output:
    benchmarks/_calibration_<model_label>.json  — per-model profile
    benchmarks/_calibration_<model_label>_report.txt — human-readable report
"""
import sys, os, json, tempfile, subprocess, ast, re, gc, time, math, argparse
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

BENCH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BENCH)
# Fallback directory used only when --model/--architect is given as a bare
# filename instead of a path. Override with CALIBRATION_KIT_MODEL_DIR if your
# GGUFs live somewhere else; defaults to the current working directory so this
# works on any machine. (Previously hardcoded to the developer's own
# C:\Users\...\Downloads path — that never resolved on anyone else's machine.)
DOWNLOADS = os.environ.get("CALIBRATION_KIT_MODEL_DIR", os.getcwd())

import _multifile_assembly as m
import _arch_skel_hard as h
import _solve_pipeline as sp
import _checkpoint as ckpt_mod

# ─── Model registry: load configs from CORE_MODEL_CONFIGS.md ─────────────────
# We import the CODERS/ARCHITECT dicts from _solve_pipeline as a starting point,
# but this script accepts ANY model file path and tries to find a config.

KNOWN_CONFIGS = {}
for c in sp.CODERS:
    KNOWN_CONFIGS[c["file"].lower()] = c
KNOWN_CONFIGS[sp.ARCHITECT["file"].lower()] = sp.ARCHITECT

# Where a sampling value came from. A run is only as trustworthy as its
# preset, so every value is tagged and the tags are printed at run start and
# stored in the profile — a result can always be traced back to the settings
# that produced it.
PROV_REGISTRY = "registry (card-verified)"
PROV_DEFAULT = "GENERIC DEFAULT (unverified)"
PROV_CLI = "CLI override"


def find_config(gguf_path):
    """Find a known config for this GGUF, or build a conservative default.

    The returned config carries `_provenance`: a per-key record of where each
    sampling value came from, so a run can never silently claim a
    card-verified preset it didn't actually use."""
    fname = os.path.basename(gguf_path).lower()
    if fname in KNOWN_CONFIGS:
        cfg = dict(KNOWN_CONFIGS[fname])
        cfg["_provenance"] = {k: PROV_REGISTRY for k in cfg.get("preset", {})}
        cfg["_provenance"]["thinking"] = PROV_REGISTRY
        cfg["_registry_hit"] = True
        return cfg
    # Conservative default — NOT verified against this model's card.
    cfg = {
        "file": os.path.basename(gguf_path),
        "label": os.path.basename(gguf_path).replace(".gguf", "").replace("_", "-")[:30],
        "fmt": "chatml",
        "preset": {"temp": 0.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                   "repeat_penalty": 1.0, "presence_penalty": 0.0},
        "spike_threshold": 1.5,
        "spike_signal": "max_entropy",
        "retry_temps": [0.0, 0.3, 0.6],
        "thinking": False,
    }
    cfg["_provenance"] = {k: PROV_DEFAULT for k in cfg["preset"]}
    cfg["_provenance"]["thinking"] = PROV_DEFAULT
    cfg["_registry_hit"] = False
    return cfg


# Quantization changes the logit distribution, and entropy IS a property of
# that distribution. A Q4 and a Q8 of identical weights are different organisms
# for this kit's purposes. The registry label alone does not distinguish them
# ("qwen3-4b-instruct" covers every quant of that model), so a result is only
# properly identified by the exact file it came from.
_QUANT_TAGS = (
    "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_0", "Q4_1", "Q4_K_S", "Q4_K_M",
    "Q4_K_L", "Q4_K_XL", "Q5_0", "Q5_1", "Q5_K_S", "Q5_K_M", "Q5_K_L",
    "Q6_K", "Q6_K_L", "Q8_0", "F16", "BF16", "F32", "IQ2_XXS", "IQ3_XXS",
    "IQ4_XS", "IQ4_NL",
)


def detect_quant(filename):
    """Best-effort quantization tag from a GGUF filename."""
    up = os.path.basename(filename).upper().replace("-", "_")
    best = None
    for tag in _QUANT_TAGS:
        t = tag.replace("-", "_")
        if t in up and (best is None or len(t) > len(best)):
            best = tag
    return best or "unknown"


def model_fingerprint(path):
    """Cheap, stable identity for a GGUF: size plus a hash of its head and tail.

    Full-file hashing costs seconds on a multi-GB file for no extra safety
    here. Head+tail+size distinguishes quantizations, re-quantizations and
    truncated downloads, which is what this needs to do."""
    import hashlib
    try:
        size = os.path.getsize(path)
        h = hashlib.sha256()
        h.update(str(size).encode())
        with open(path, "rb") as f:
            h.update(f.read(1 << 20))
            if size > (2 << 20):
                f.seek(-(1 << 20), os.SEEK_END)
                h.update(f.read(1 << 20))
        return {"bytes": size, "sha256_head_tail": h.hexdigest()[:16]}
    except OSError:
        return {"bytes": None, "sha256_head_tail": None}


def describe_config(config):
    """Render the per-value provenance table shown at run start."""
    prov = config.get("_provenance", {})
    lines = ["  Sampling settings actually in use this run:"]
    width = max([len(k) for k in config["preset"]] + [8])
    for k in sorted(config["preset"]):
        src = prov.get(k, "unknown")
        flag = "  <-- UNVERIFIED" if src == PROV_DEFAULT else ""
        lines.append(f"    {k:<{width}} = {str(config['preset'][k]):<8} "
                     f"[{src}]{flag}")
    lines.append(f"    {'thinking':<{width}} = "
                 f"{str(config.get('thinking', False)):<8} "
                 f"[{prov.get('thinking', 'unknown')}]")
    if "max_tokens" in config:
        lines.append(f"    {'max_tokens':<{width}} = "
                     f"{str(config['max_tokens']):<8} "
                     f"[{prov.get('max_tokens', 'unknown')}]")
    return "\n".join(lines)


# Per-token series captured in the single generation pass, beyond the
# entropy/phi/margin series that predate them. Each gets the same generic
# summary treatment in stats(), and each summary field is automatically a
# tested, multiple-comparison-corrected candidate in scan_signals (which
# iterates every numeric key in the entropy dict).
_ONE_PASS_SERIES = (
    "full_ent",   # full-vocabulary entropy
    "mass1",      # true probability mass of the argmax token
    "mass5",      # true mass of top-5
    "mass20",     # true mass of top-20 (1 - mass20 = tail leak)
    "tail_mass",  # derived: 1 - mass20
    "kl_step",    # KL(p_t || p_{t-1})
    "kl_cent",    # KL(p_t || running centroid)
    "margin",     # top1 - top2 within the crop (full trajectory, not just first/mean)
)


def _downsample(xs, n=32):
    """Fixed-length downsample of a per-token series so later analysis questions
    can be answered by reanalysis instead of another GPU run."""
    if not xs:
        return []
    m = len(xs)
    if m <= n:
        return [round(v, 4) for v in xs]
    step = m / n
    return [round(sum(xs[int(i * step):max(int((i + 1) * step),
                                        int(i * step) + 1)])
                  / max(1, max(int((i + 1) * step), int(i * step) + 1)
                        - int(i * step)), 4)
            for i in range(n)]


def _series_summary(name, xs):
    """Generic summary statistics for a per-token series. Every key emitted
    here becomes a candidate signal: location (first/early windows), level
    (mean/max/min/std), and shape (slope, early-vs-rest, late-vs-early)."""
    if not xs:
        return {f"{name}_{s}": 0 for s in
                ("mean", "max", "min", "std", "first", "f5_mean", "f10_mean",
                 "f10_max", "slope", "early_vs_rest", "late_minus_early")}
    n = len(xs)
    mean = sum(xs) / n
    var = sum((v - mean) ** 2 for v in xs) / n
    first10 = xs[:10]
    m10 = sum(first10) / len(first10)
    k = len(first10)
    if k >= 3:
        xbar = (k - 1) / 2.0
        num = sum((i - xbar) * (v - m10) for i, v in enumerate(first10))
        den = sum((i - xbar) ** 2 for i in range(k))
        slope = num / den if den else 0.0
    else:
        slope = 0.0
    rest = xs[10:]
    half = n // 2
    return {
        f"{name}_mean": mean,
        f"{name}_max": max(xs),
        f"{name}_min": min(xs),
        f"{name}_std": var ** 0.5,
        f"{name}_first": xs[0],
        f"{name}_f5_mean": sum(xs[:5]) / min(5, n),
        f"{name}_f10_mean": m10,
        f"{name}_f10_max": max(first10),
        f"{name}_slope": slope,
        f"{name}_early_vs_rest": (m10 - sum(rest) / len(rest)) if rest else 0.0,
        f"{name}_late_minus_early": (
            sum(xs[half:]) / (n - half) - sum(xs[:half]) / half) if half else 0.0,
    }


# ─── Extended EntropyTrajectory with spike LOCATION ──────────────────────────
# The existing EntropyTrajectory in _solve_pipeline.py captures mean/max/head/plateau
# but NOT where in the generation the spike occurred. The user specifically wants
# spike location data to answer: "did spike location predict incorrectness?"
# and "did architect spike location affect coder output quality?"

class CalibratedEntropyTrajectory:
    """Extended trajectory that records spike location (quartile of max entropy),
    per-quartile entropy averages, and the token index of the spike.

    This builds on the 3-pass noise isolation from _solve_pipeline.py:
      Pass 1: structural token blacklist (punctuation/whitespace/special excluded)
      Pass 2: top-20 logit crop (isolates true competition)
      Pass 3: rolling 4-token window plateau detection
    Plus NEW:
      Pass 4: spike location — which quartile of semantic tokens had the max entropy?
      Pass 5 (one-pass capture expansion): every series below is computed from
      the same logit vector the processor already receives — no extra
      generation, no extra model call. Recorded per semantic token:
        ent       top-20-cropped softmax entropy (existing semantics kept:
                  the crop isolates true competition between near-tie tokens)
        full_ent  entropy over the whole vocabulary — tail mass outside the
                  top-20 is itself a candidate signal
        top1      top-1 probability within the crop (existing `phi`)
        margin    top1 - top2 within the crop
        mass1/5/20  TRUE probability mass of the top-1/5/20 tokens (full
                  softmax, not crop-renormalized) — the commitment curve;
                  1 - mass20 is the mass leaking past the crop
        kl_step   KL(p_t || p_{t-1}) over the union of adjacent top-20
                  supports — step-to-step belief revision
        kl_cent   KL(p_t || running mean of previous distributions) —
                  excursions from the generation's own centroid
    Structural (blacklisted) tokens keep their own entropy series —
    uncertainty leaking into formatting is a legitimate candidate too.
    """
    _TOPK = 20

    def __init__(self, blacklist=None, timeout=None, think_marker_ids=None):
        self.bl = blacklist or frozenset()
        self.deadline = (time.time() + timeout) if timeout else None
        self.structural = []
        self.semantic = []
        self.semantic_token_ids = []  # token ID for each semantic token (for location)
        # Confidence, captured from the same softmax we already compute. Entropy
        # answers "how spread is the distribution"; top-1 probability and the
        # top1-top2 margin answer "how committed is the model to this token" —
        # related but not the same, and free to record here.
        self.top1 = []
        self.margin = []
        # One-pass expansion series (all aligned with `semantic`)
        self.full_ent = []
        self.mass1 = []
        self.mass5 = []
        self.mass20 = []
        self.kl_step = []
        self.kl_cent = []
        # State for the KL series: previous step's cropped support and the
        # running centroid over cropped distributions.
        self._prev_idx = None
        self._prev_p = None
        self._cent_sum = {}   # token index -> accumulated probability mass
        self._cent_n = 0
        # Call index = generated-token index (the processor fires once per
        # generated token, not on prompt tokens — verified against recorded
        # runs where n_tokens matches generation length). semantic_pos maps
        # each semantic entry back to that index so a token-space boundary
        # (like the end of a thinking block) can split the series correctly.
        self._pos = 0
        self.semantic_pos = []
        # Sampled-token truth, computed in-processor. At call i, tokens[-1]
        # is the token sampled at step i-1 and the previous call's logit
        # vector is still on hand — so surprisal = -log p(chosen) and rank
        # are available without the response `logprobs` field (which would
        # require logits_all=True at model load on llama.cpp).
        self._prev_logits = None
        self._prev_lse = 0.0
        self.surprisal = []
        self.rank = []
        # End-of-thinking marker: token ids for the think-close tag, passed
        # in by the caller (tokenizer needed to resolve them). When one is
        # sampled, its generated index is the thinking/answer boundary.
        self.think_marker_ids = set(think_marker_ids or [])
        self.think_boundary = None

    def __call__(self, tokens, logits):
        if self.deadline is not None and time.time() > self.deadline:
            raise sp.GenTimeout("generation exceeded wall-clock budget")
        self._pos += 1
        import numpy as np
        logits = np.asarray(logits, dtype=np.float64)
        # Sampled-token bookkeeping for the token chosen at the PREVIOUS
        # step (tokens[-1] is the last sampled id; on the first call it is
        # the last prompt token, which has no recorded distribution).
        if (self._prev_logits is not None and len(tokens)
                and self._pos >= 2):
            chosen = int(tokens[-1])
            if 0 <= chosen < self._prev_logits.shape[0]:
                lp = float(self._prev_logits[chosen]) - self._prev_lse
                self.surprisal.append(-lp)
                self.rank.append(float(
                    1 + int((self._prev_logits
                             > self._prev_logits[chosen]).sum())))
            else:
                self.surprisal.append(0.0)
                self.rank.append(0.0)
            # End-of-thinking marker (id-based, so no text handling).
            if (self.think_boundary is None and self.think_marker_ids
                    and chosen in self.think_marker_ids):
                self.think_boundary = self._pos - 1
        # Stash this step's distribution for next call's surprisal.
        self._prev_lse = float(
            np.log(np.sum(np.exp(logits - np.max(logits)))) + np.max(logits))
        self._prev_logits = logits
        k = self._TOPK
        # Cropped top-20 distribution (existing behaviour, unchanged).
        top_idx = np.argpartition(logits, -k)[-k:]
        top_sorted = top_idx[np.argsort(logits[top_idx])]
        top20 = logits[top_sorted]
        probs = np.exp(top20 - np.max(top20))
        probs = probs / probs.sum()
        ent = float(-np.sum(probs * np.log(probs + 1e-10)))
        token_id = int(np.argmax(logits))
        if token_id in self.bl:
            self.structural.append(ent)
            return logits

        self.semantic.append(ent)
        self.semantic_token_ids.append(token_id)
        self.semantic_pos.append(self._pos - 1)
        # probs is ascending, so [-1] is top-1 and [-2] is top-2.
        self.top1.append(float(probs[-1]))
        self.margin.append(float(probs[-1] - probs[-2]))

        # Full-vocabulary softmax: one exp over the logit vector. ~150k
        # elements costs microseconds per token and buys true probability
        # mass (the crop renormalizes, hiding how much leaks to the tail).
        mx = float(np.max(logits))
        e = np.exp(logits - mx)
        total = float(e.sum())
        if total > 0:
            p_full = e / total
            self.full_ent.append(
                float(-np.sum(p_full * np.log(p_full + 1e-10))))
            # True mass of the top-k tokens, largest first.
            c = np.cumsum(p_full[top_sorted[::-1]])
            self.mass1.append(float(c[0]))
            self.mass5.append(float(c[4]))
            self.mass20.append(float(c[k - 1]))
        else:
            self.full_ent.append(0.0)
            self.mass1.append(0.0)
            self.mass5.append(0.0)
            self.mass20.append(0.0)

        # KL over the union of adjacent cropped supports. Off-support entries
        # get a floor probability so the divergence is finite.
        cur_idx = top_sorted
        cur_p = probs
        eps = 1e-10
        if self._prev_idx is not None:
            prev = dict(zip(self._prev_idx.tolist(), self._prev_p.tolist()))
            kl = 0.0
            for i, p in zip(cur_idx.tolist(), cur_p.tolist()):
                kl += p * np.log(p / max(prev.get(i, eps), eps))
            self.kl_step.append(float(kl))
        else:
            self.kl_step.append(0.0)
        if self._cent_n > 0:
            kl = 0.0
            for i, p in zip(cur_idx.tolist(), cur_p.tolist()):
                q = self._cent_sum.get(i, 0.0) / self._cent_n
                kl += p * np.log(p / max(q, eps))
            self.kl_cent.append(float(kl))
        else:
            self.kl_cent.append(0.0)
        for i, p in zip(cur_idx.tolist(), cur_p.tolist()):
            self._cent_sum[i] = self._cent_sum.get(i, 0.0) + p
        self._cent_n += 1
        self._prev_idx = cur_idx
        self._prev_p = cur_p
        return logits

    def stats(self):
        s = self.semantic
        if not s:
            empty = {
                "mean_entropy": 0, "max_entropy": 0, "head_entropy": 0,
                "tail_entropy": 0, "n_tokens": len(self.structural), "n_semantic": 0,
                "plateau": False, "spike_quartile": -1, "spike_token_idx": -1,
                "quartile_entropies": [0, 0, 0, 0],
                "first_token_entropy": 0, "first3_mean": 0, "first5_mean": 0,
                "first10_mean": 0, "first10_max": 0, "first10_std": 0,
                "early_slope": 0, "early_vs_rest": 0, "first_to_max_ratio": 0,
                "q_slope": 0, "q_curvature": 0, "q_argmax": -1,
                "trajectory_ds": [],
                "phi_first": 0, "phi_first10_mean": 0, "phi_mean": 0,
                "margin_first": 0, "margin_mean": 0,
                "struct_ent_mean": 0, "struct_ent_std": 0,
                "series_ds": {},
            }
            for name in _ONE_PASS_SERIES:
                empty.update(_series_summary(name, []))
            empty["think_boundary"] = 0
            empty["think_frac"] = 0.0
            for name in ("ent", "phi", "margin", "kl_step", "kl_cent",
                         "full_ent"):
                empty[f"think_{name}_mean"] = 0
                empty[f"think_{name}_std"] = 0
                empty[f"answer_{name}_mean"] = 0
                empty[f"answer_{name}_std"] = 0
            return empty
        n = len(s)
        q1 = max(1, n // 4)

        # Pass 3: rolling 4-token window plateau
        PLATEAU_THRESHOLD = 0.5
        PLATEAU_MIN_RUN = 3
        plateau = False
        plateau_start = -1
        run = 0
        for i in range(n):
            window = s[max(0, i - 3):i + 1]
            if sum(window) / len(window) > PLATEAU_THRESHOLD:
                run += 1
                if run >= PLATEAU_MIN_RUN and plateau_start < 0:
                    plateau = True
                    plateau_start = i - run + 1
            else:
                run = 0

        # Pass 4: spike location
        max_idx = int(max(range(n), key=lambda i: s[i]))
        # Quartile chunk size must match the quartile_ents boundaries below:
        # `max_idx // qsize` keeps the label consistent with the actual chunks
        # when n is not divisible by 4 (the last chunk absorbs the remainder).
        qsize = max(1, n // 4)
        spike_quartile = min(3, max_idx // qsize)  # 0=head, 1=mid-early, 2=mid-late, 3=tail

        # Per-quartile averages
        quartile_ents = []
        for q in range(4):
            start = q * qsize
            end = (q + 1) * qsize if q < 3 else n
            chunk = s[start:end]
            quartile_ents.append(sum(chunk) / len(chunk) if chunk else 0.0)

        # ── Early-trajectory features ────────────────────────────────────
        # The question these answer: does how the model *starts* generating
        # predict whether it ends up correct? Summary statistics over the whole
        # generation wash this out — a confident opening followed by a mess
        # averages to the same number as a hesitant opening that resolves.
        def _mean(xs):
            return sum(xs) / len(xs) if xs else 0.0

        first10 = s[:10]
        rest = s[10:]
        m10 = _mean(first10)
        # Least-squares slope over the opening tokens: is entropy climbing or
        # settling as the model commits to an approach?
        k = len(first10)
        if k >= 3:
            xbar = (k - 1) / 2.0
            ybar = m10
            num = sum((i - xbar) * (v - ybar) for i, v in enumerate(first10))
            den = sum((i - xbar) ** 2 for i in range(k))
            early_slope = num / den if den else 0.0
            var10 = sum((v - m10) ** 2 for v in first10) / k
            std10 = var10 ** 0.5
        else:
            early_slope = 0.0
            std10 = 0.0

        mx = max(s)
        # Quartile-shape features: coarse trajectory shape, available even in
        # runs that predate per-token capture.
        q_slope = quartile_ents[3] - quartile_ents[0]
        q_curvature = (quartile_ents[0] + quartile_ents[3]) - 2 * (
            (quartile_ents[1] + quartile_ents[2]) / 2)
        q_argmax = int(max(range(4), key=lambda i: quartile_ents[i]))

        # A fixed-length downsample of the whole trajectory, so a later
        # question about shape can be answered by reanalysis instead of
        # another run on the GPU. 16 points is ~0.2KB per generation.
        DS = 16
        if n >= DS:
            step = n / DS
            trajectory_ds = [round(_mean(s[int(i * step):max(int((i + 1) * step),
                                                            int(i * step) + 1)]), 4)
                             for i in range(DS)]
        else:
            trajectory_ds = [round(v, 4) for v in s]

        # Structural (blacklisted) token entropy — uncertainty leaking into
        # punctuation/formatting is a legitimate candidate signal.
        st = self.structural
        struct_ent_mean = _mean(st)
        struct_ent_std = (sum((v - struct_ent_mean) ** 2 for v in st)
                          / len(st)) ** 0.5 if st else 0.0

        out = {
            "mean_entropy": sum(s) / n,
            "max_entropy": mx,
            "first_token_entropy": s[0],
            "first3_mean": _mean(s[:3]),
            "first5_mean": _mean(s[:5]),
            "first10_mean": m10,
            "first10_max": max(first10) if first10 else 0.0,
            "first10_std": std10,
            "early_slope": early_slope,
            "early_vs_rest": m10 - _mean(rest) if rest else 0.0,
            "first_to_max_ratio": (s[0] / mx) if mx > 0 else 0.0,
            "q_slope": q_slope,
            "q_curvature": q_curvature,
            "q_argmax": q_argmax,
            "trajectory_ds": trajectory_ds,
            # Confidence (phi): top-1 probability of the sampled distribution.
            "phi_first": self.top1[0] if self.top1 else 0.0,
            "phi_first10_mean": _mean(self.top1[:10]),
            "phi_mean": _mean(self.top1),
            "margin_first": self.margin[0] if self.margin else 0.0,
            "margin_mean": _mean(self.margin),
            "struct_ent_mean": struct_ent_mean,
            "struct_ent_std": struct_ent_std,
            "head_entropy": sum(s[:q1]) / q1,
            "tail_entropy": sum(s[-q1:]) / q1 if n > q1 else sum(s) / n,
            "n_tokens": n + len(self.structural),
            "n_semantic": n,
            "plateau": plateau,
            "plateau_start_quartile": min(3, plateau_start // qsize) if plateau_start >= 0 else -1,
            "spike_quartile": spike_quartile,           # 0=head, 3=tail
            "spike_token_idx": max_idx,
            "spike_relative_pos": max_idx / n,           # 0.0=head, 1.0=tail
            "quartile_entropies": [round(q, 4) for q in quartile_ents],
        }

        # One-pass series: each gets the generic summary (every field is a
        # tested candidate) and a 32-point downsample persisted in the raw
        # record so statistics invented later cost no GPU time.
        import math
        tail_mass = [1.0 - v for v in self.mass20]
        series = {
            "full_ent": self.full_ent,
            "mass1": self.mass1,
            "mass5": self.mass5,
            "mass20": self.mass20,
            "tail_mass": tail_mass,
            "kl_step": self.kl_step,
            "kl_cent": self.kl_cent,
            "margin": self.margin,
            # KL against the uniform over the crop is log(k) - H: derivable
            # from the recorded entropy series, stored so the scanner sees it.
            "kl_uniform": [math.log(self._TOPK) - v for v in s],
            # Sampled-token truth (from the previous step's stored logits).
            "surprisal": self.surprisal,
            "rank": self.rank,
        }
        out["series_ds"] = {k: _downsample(v) for k, v in series.items()}
        for name, xs in series.items():
            out.update(_series_summary(name, xs))

        # Thinking-phase split (EAT). When the run produced a think-close
        # boundary, every series is summarised separately over the thinking
        # region and the answer region — pooling the two phases averages
        # away the very structure a per-model signature may live in.
        think_boundary = self.think_boundary
        out["think_boundary"] = think_boundary if think_boundary else 0
        out["think_frac"] = (think_boundary / max(self._pos, 1)
                             if think_boundary else 0.0)
        if think_boundary:
            # Number of semantic entries whose generated-token index falls
            # before the boundary (positions are 0-based generated indices).
            bidx = sum(1 for p in self.semantic_pos if p < think_boundary)
            phase_series = {"ent": s, "phi": self.top1, "margin": self.margin,
                            "kl_step": self.kl_step, "kl_cent": self.kl_cent,
                            "full_ent": self.full_ent}
            for name, xs in phase_series.items():
                think_xs = xs[:bidx]
                ans_xs = xs[bidx:]
                out[f"think_{name}_mean"] = _mean(think_xs)
                out[f"think_{name}_std"] = (
                    (sum((v - out[f"think_{name}_mean"]) ** 2
                         for v in think_xs) / len(think_xs)) ** 0.5
                    if think_xs else 0.0)
                out[f"answer_{name}_mean"] = _mean(ans_xs)
                out[f"answer_{name}_std"] = (
                    (sum((v - out[f"answer_{name}_mean"]) ** 2
                         for v in ans_xs) / len(ans_xs)) ** 0.5
                    if ans_xs else 0.0)
        return out


# ─── Generation with extended entropy capture ────────────────────────────────

_current_blacklist = None

def gen_calibrated(llm, user, preset, sys_prompt, max_tokens=1200, is_thinking=False):
    """Generate with full entropy trajectory including spike location.
    Handles thinking models by using a larger max_tokens budget."""
    if max_tokens is None:
        max_tokens = 4096 if is_thinking else 1200
    if is_thinking:
        max_tokens = max(max_tokens, 4096)
    if _NO_THINK:
        user = user + "\n/no_think"
    p = (f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
         f"<|im_start|>user\n{user}<|im_end|>\n"
         f"<|im_start|>assistant\n")
    stop_local = ["<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|end|>", "</s>"]
    think_ids = None
    try:
        ids = llm.tokenize("\u003c\u002fthink\u003e".encode("utf-8"),
                           add_bos=False)
        # Only trust a single-token marker: if the tag is not a special
        # token, tokenize() returns several ordinary ids and any one of
        # them appearing mid-generation would set a bogus boundary.
        if len(ids) == 1:
            think_ids = set(ids)
    except Exception:
        think_ids = None
    collector = CalibratedEntropyTrajectory(_current_blacklist,
                                            timeout=sp._GEN_TIMEOUT_S,
                                            think_marker_ids=think_ids)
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
    if preset.get("presence_penalty", 0) > 0:
        kwargs["presence_penalty"] = preset["presence_penalty"]
    t0 = time.time()
    try:
        try:
            r = llm.create_completion(p, **kwargs)
        except sp.GenTimeout:
            raise
        except Exception:
            kwargs.pop("presence_penalty", None)
            r = llm.create_completion(p, **kwargs)
    except sp.GenTimeout:
        elapsed = time.time() - t0
        print(f"    [timeout] generation aborted after {elapsed:.0f}s "
              f"(budget {sp._GEN_TIMEOUT_S:.0f}s) — scored as a failed generation",
              flush=True)
        stats = collector.stats()
        stats["timed_out"] = True
        return "", stats, elapsed
    elapsed = time.time() - t0
    text = r["choices"][0]["text"]
    stats = collector.stats()
    return text, stats, elapsed


def gen_architect_calibrated(llm, user, preset, is_thinking=False):
    """Generate architect output with entropy trajectory."""
    max_tokens = 4096 if is_thinking else 2048
    text, stats, elapsed = gen_calibrated(
        llm, user, preset, m.ARCHITECT_SYS, max_tokens=max_tokens, is_thinking=is_thinking)
    return text, stats, elapsed


# ─── Task unification: assembly tasks + hard function tasks ──────────────────
# We need a broad enough task set to get failures. Assembly tasks are multi-file
# (wiring), hard tasks are single-function (algorithmic). Both types produce
# different failure modes.

_CUSTOM_TASKS = None      # list of validated custom task dicts, or None
_CUSTOM_TASKS_EXTEND = False  # True = mix custom tasks with the built-in bank
_TASK_SOURCE = None       # provenance record for the profile
_NO_THINK = False         # True = append "/no_think" to every prompt


def set_no_think(on=False):
    """Append "/no_think" to every user prompt.

    Qwen3 dual-mode models honor the /no_think soft switch in the prompt to
    suppress spontaneous reasoning; without it, a "non-thinking" calibration
    can silently fill its max_tokens budget with unrequested thinking and
    produce no code at all (a contaminated run — see the discarded Qwen3-8B
    non-thinking probe). Other model families ignore the token. This is a
    generation switch, separate from the --thinking flag which only changes
    how output is handled."""
    global _NO_THINK
    _NO_THINK = bool(on)


def set_task_source(path=None, extend=False):
    """Point the calibration at a buyer's own task file.

    The file is validated AND proven (every reference implementation is run
    against its own tests) at load time — a task file with wrong expected
    values is refused here, not after hours of GPU time. Provenance is
    recorded so results from different task sets are never silently compared.
    """
    global _CUSTOM_TASKS, _CUSTOM_TASKS_EXTEND, _TASK_SOURCE
    if path is None:
        _CUSTOM_TASKS, _CUSTOM_TASKS_EXTEND, _TASK_SOURCE = None, False, None
        return
    import hashlib
    import _custom_tasks
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()[:16]
    tasks = _custom_tasks.load_task_file(path)
    builtin_ids = {t["id"] for t in m.TASKS} | {t["id"] for t in h.HARD_TASKS}
    collisions = builtin_ids & {t["id"] for t in tasks}
    if extend and collisions:
        raise _custom_tasks.TaskFileError(
            f"task id(s) collide with the built-in bank: "
            f"{sorted(collisions)}. Rename them — a shared id would mix two "
            f"different tasks' results in reports and checkpoints.")
    _CUSTOM_TASKS = tasks
    _CUSTOM_TASKS_EXTEND = extend
    _TASK_SOURCE = {
        "custom_tasks_file": os.path.basename(path),
        "custom_tasks_sha256": digest,
        "custom_tasks_count": len(tasks),
        "mode": "extend" if extend else "replace",
    }


def unified_tasks():
    """Return a list of (task_dict, task_type) where task_type is 'assembly' or 'function'."""
    tasks = []
    if _CUSTOM_TASKS is None or _CUSTOM_TASKS_EXTEND:
        for t in m.TASKS:
            tasks.append((t, "assembly"))
        for t in h.HARD_TASKS:
            tasks.append((t, "function"))
    if _CUSTOM_TASKS is not None:
        for t in _CUSTOM_TASKS:
            tasks.append((t, "function"))
    return tasks


def run_tests(code, task, task_type, tmpdir):
    """Run tests for either task type. Returns (passed, total, failures, raw_output)."""
    if task_type == "assembly":
        return sp.run_tests_with_failures(code, task, tmpdir)
    else:
        passed, total, failures = h.test_function_code(code, task, tmpdir)
        return passed, total, failures, "\n".join(failures)


def build_initial_prompt(task, task_type):
    """Build the initial coding prompt for either task type."""
    if task_type == "assembly":
        return sp.prompt_initial(task)
    else:
        return (
            f"Task: {task['desc']}\n\n"
            f"Write {task['filename']} with the function {task['func_name']}. "
            f"Output only the code in a ```python block."
        )


def build_test_retry_prompt(task, task_type, code, failures, raw_output):
    """Build the test-retry prompt for either task type."""
    if task_type == "assembly":
        return sp.prompt_test_retry(task, code, failures, raw_output)
    else:
        fail_text = "\n".join(f"  - {f}" for f in failures[:4])
        return (
            f"Task: {task['desc']}\n\n"
            f"Your previous code had these test failures:\n{fail_text}\n\n"
            f"Fix the code. Write the complete {task['filename']}. "
            f"Output only the code in a ```python block."
        )


def build_skeleton_prompt(task, task_type):
    """Build the skeleton prompt for either task type."""
    if task_type == "assembly":
        return sp.prompt_skeleton(task)
    else:
        return h.arch_prompt_plain_skel(task)


def build_skeleton_fill_prompt(task, task_type, skeleton):
    """Build the skeleton-fill prompt for either task type."""
    if task_type == "assembly":
        return sp.prompt_skeleton_fill(task, skeleton)
    else:
        return h.fill_prompt_plain(task, skeleton)


def build_arch_trace_prompt(task, task_type):
    """Build the architect trace prompt for either task type."""
    if task_type == "assembly":
        return sp.arch_prompt_trace(task)
    else:
        return h.arch_prompt_trace(task)


def build_arch_design_prompt(task, task_type):
    """Build the architect prompt-design prompt for either task type."""
    if task_type == "assembly":
        return sp.arch_prompt_design(task)
    else:
        return (
            f"Task: {task['desc']}\n\n"
            f"Write a clear, specific prompt for a novice Python coder that tells them exactly "
            f"how to write {task['filename']} with the function {task['func_name']}. "
            f"Include the algorithm steps, edge cases to handle, and the expected return format. "
            f"Keep it concise — about 250 words. "
            f"Do not write the code yourself — just write the prompt the coder will receive."
        )


def build_arch_decompose_prompt(task, task_type):
    """Build the architect decompose prompt for either task type."""
    if task_type == "assembly":
        return sp.arch_prompt_decompose(task)
    else:
        return (
            f"Task: {task['desc']}\n\n"
            f"Break this into 3-5 numbered steps for a novice coder. "
            f"Each step should be one clear action. Be specific about the algorithm."
        )


def build_coder_from_arch_design(task, task_type, arch_text):
    """Build the coder prompt from architect's design prompt."""
    clean, _ = m._strip_thinking(arch_text)
    if task_type == "assembly":
        return sp.prompt_architect_design(task, clean)
    else:
        return (
            f"A senior engineer wrote this prompt for you:\n{clean[:1500]}\n\n"
            f"Follow it to write {task['filename']} with the function {task['func_name']}. "
            f"Output only the code in a ```python block."
        )


def build_coder_from_arch_trace(task, task_type, arch_trace, tail_tokens=None):
    """Build the coder prompt from architect's reasoning trace.
    If tail_tokens is set, extract only the last N tokens of the trace."""
    clean, _ = m._strip_thinking(arch_trace)
    if tail_tokens is not None:
        # Approximate token count by words * 1.3
        words = clean.split()
        n_words = int(tail_tokens / 1.3)
        if len(words) > n_words:
            clean = " ".join(words[-n_words:])
    if task_type == "assembly":
        return sp.prompt_architect_trace(task, arch_trace if tail_tokens is None else clean)
    else:
        return (
            f"Architect's reasoning on how to solve this:\n{clean[:2000]}\n\n"
            f"Task: {task['desc']}\n\n"
            f"Write {task['filename']} with the function {task['func_name']}. "
            f"Output only the code in a ```python block."
        )


def build_decomposed_prompt(task, task_type, decomp):
    """Build the coder prompt from architect's decomposition."""
    clean, _ = m._strip_thinking(decomp)
    if task_type == "assembly":
        return sp.prompt_decomposed(task, clean)
    else:
        return (
            f"Task: {task['desc']}\n\n"
            f"The architect broke this into steps:\n{clean[:1500]}\n\n"
            f"Follow these steps. Write the complete {task['filename']}. "
            f"Output only the code in a ```python block."
        )


# ─── Error type classification ───────────────────────────────────────────────

def classify_error(failures, code):
    """Classify the dominant error type from test failures and code structure.

    Returns one of: syntax, name_error, type_error, index_error, value_error,
                    key_error, assertion, structural, timeout, empty_output,
                    logic, other

    Each failing test is classified on its own and the majority wins. The old
    approach — first match anywhere in the joined failure text — let one stray
    word ('expected' in one test's output) drown out several type_errors, which
    then fed a wrong error_type into routing statistics downstream."""
    from collections import Counter
    if not code or len(code.strip()) < 10:
        return "empty_output"
    try:
        ast.parse(code)
    except SyntaxError:
        return "syntax"
    if not failures:
        return "logic"
    counts = Counter()
    for f in failures:
        text = str(f).lower()
        if "timeout" in text:
            counts["timeout"] += 1
        elif "syntaxerror" in text:
            counts["syntax"] += 1
        elif "nameerror" in text or ("name" in text and "not defined" in text):
            counts["name_error"] += 1
        elif "typeerror" in text:
            counts["type_error"] += 1
        elif "indexerror" in text:
            counts["index_error"] += 1
        elif "valueerror" in text:
            counts["value_error"] += 1
        elif "keyerror" in text:
            counts["key_error"] += 1
        elif "importerror" in text or "modulenotfound" in text:
            counts["structural"] += 1
        elif "attributeerror" in text:
            counts["structural"] += 1
        elif "assertionerror" in text or "assert" in text or "expected" in text:
            counts["assertion"] += 1
        elif "traceback" in text:
            counts["other"] += 1
        else:
            counts["logic"] += 1
    return counts.most_common(1)[0][0]


# ─── Phase 1: Probe ──────────────────────────────────────────────────────────

def phase1_probe(coder_llm, coder_config, n_repeats=2, ck=None):
    """Run the model on all tasks with full entropy capture.
    Returns list of probe records: one per (task, repeat).
    Failures will be fed to Phase 2.

    `ck` is an optional _checkpoint.Checkpoint: already-completed
    (task, repeat) units are reloaded instead of regenerated, and each new
    one is persisted as soon as it finishes."""
    results = []
    tasks = unified_tasks()
    is_thinking = coder_config.get("thinking", False)
    _total_units = len(tasks) * n_repeats
    _done_units = 0

    for task, task_type in tasks:
        for rep in range(n_repeats):
            _done_units += 1
            _key = ("probe", task["id"], rep)
            if ck is not None and ck.has(_key):
                rec = ck.get(_key)
                results.append(rec)
                status = "OK" if rec["ok"] else f"{rec['passed']}/{rec['total']}"
                print(f"  Probe: {task['id']} ({task_type}) r{rep}... "
                      f"{status} (from checkpoint)", flush=True)
                continue
            print(f"  Probe: {task['id']} ({task_type}) r{rep}...", end="", flush=True)
            _unit_t0 = time.time()
            prompt = build_initial_prompt(task, task_type)
            _mt = coder_config.get("max_tokens")
            text, ent_stats, elapsed = gen_calibrated(
                coder_llm, prompt, coder_config["preset"], m.CODER_SYS,
                max_tokens=_mt, is_thinking=is_thinking)
            code = m.extract_code(text)
            with tempfile.TemporaryDirectory() as td:
                passed, total, failures, raw_output = run_tests(
                    code, task, task_type, td)
            error_type = classify_error(failures, code)
            rec = {
                "phase": "probe",
                "task_id": task["id"],
                "task_type": task_type,
                "repeat": rep,
                "passed": passed,
                "total": total,
                "ok": passed == total,
                "code": code[:4000],
                "code_len": len(code),
                "code_lines": code.count("\n") + 1,
                "failures": failures,
                "raw_output": raw_output[:1000],
                "error_type": error_type,
                "entropy": ent_stats,
                "elapsed": elapsed,
            }
            results.append(rec)
            if ck is not None:
                ck.add(_key, rec, duration=time.time() - _unit_t0)
            status = "OK" if rec["ok"] else f"{passed}/{total}"
            spike_q = ent_stats.get("spike_quartile", -1)
            _eta = ck.eta(_total_units - _done_units) if ck is not None else None
            _eta_s = f"  eta~{_eta}" if _eta else ""
            print(f" {status}  max_ent={ent_stats['max_entropy']:.3f}  "
                  f"spike_q={spike_q}  err={error_type}"
                  f"  [{_done_units}/{_total_units}]{_eta_s}", flush=True)
    return results


# ─── Phase 2: Intervention Sweep ─────────────────────────────────────────────
# For each failure from Phase 1, try ALL interventions in isolation.
# This gives us the coverage matrix: which interventions fix which failures.

INTERVENTIONS = [
    "test_retry",        # feed test failures back
    "temp_retry",        # fresh gen at different temp
    "skeleton_fill",     # two-call split: skeleton then fill
    "arch_design",       # architect writes prompt for coder
    "arch_trace_short",  # architect reasoning, 50-token tail
    "arch_trace_long",   # architect reasoning, 400-token tail
    "decompose",         # architect breaks into steps
]

# Interventions that cannot run without an architect model loaded.
ARCH_INTERVENTIONS = {"arch_design", "arch_trace_short", "arch_trace_long",
                      "decompose"}

def phase2_interventions(coder_llm, coder_config, arch_llm, arch_config, failures,
                         ck=None):
    """Try every intervention on every failure. Returns list of intervention records.

    `ck` is an optional _checkpoint.Checkpoint: already-completed
    (task, repeat, intervention) units are reloaded instead of re-run."""
    results = []
    _n_fail = sum(1 for f in failures if not f["ok"])
    _total_units = _n_fail * len(INTERVENTIONS)
    _done_units = 0
    coder_is_thinking = coder_config.get("thinking", False)
    arch_is_thinking = arch_config.get("thinking", False) if arch_config else False
    arch_preset = arch_config["preset"] if arch_config else None

    for fail in failures:
        if fail["ok"]:
            continue  # skip successes

        task = None
        task_type = fail["task_type"]
        # Find the task object
        for t, tt in unified_tasks():
            if t["id"] == fail["task_id"]:
                task = t
                break
        if task is None:
            continue

        print(f"\n  Interventions for {fail['task_id']} r{fail['repeat']} "
              f"({fail['passed']}/{fail['total']}, {fail['error_type']})", flush=True)

        for intervention in INTERVENTIONS:
            # decompose is architect-driven too — the arch_ prefix check used
            # to miss it and crash on a None architect every failure.
            if intervention in ARCH_INTERVENTIONS and arch_llm is None:
                print(f"    {intervention}: SKIP (no architect)", flush=True)
                continue

            _done_units += 1
            _key = ("intervention", fail["task_id"], fail["repeat"], intervention)
            if ck is not None and ck.has(_key):
                rec = ck.get(_key)
                results.append(rec)
                print(f"    {intervention}: "
                      f"{'RECOVERED' if rec.get('recovered') else 'no'} "
                      f"(from checkpoint)", flush=True)
                continue
            print(f"    {intervention}...", end="", flush=True)
            _unit_t0 = time.time()
            try:
                passed, total, ent_stats, elapsed, calls = run_intervention(
                    intervention, coder_llm, coder_config, arch_llm, arch_preset,
                    task, task_type, fail, coder_is_thinking, arch_is_thinking)
                recovered = (passed == total)
                rec = {
                    "phase": "intervention",
                    "task_id": fail["task_id"],
                    "task_type": task_type,
                    "repeat": fail["repeat"],
                    "intervention": intervention,
                    "baseline_passed": fail["passed"],
                    "baseline_total": fail["total"],
                    "passed": passed,
                    "total": total,
                    "recovered": recovered,
                    "improved": passed > fail["passed"],
                    "entropy": ent_stats,
                    "elapsed": elapsed,
                    "calls": calls,
                    "error_type": fail["error_type"],
                }
                results.append(rec)
                if ck is not None:
                    ck.add(_key, rec, duration=time.time() - _unit_t0)
                status = "RECOVERED" if recovered else (
                    f"improved {passed}/{total}" if passed > fail["passed"] else f"{passed}/{total}")
                _eta = ck.eta(_total_units - _done_units) if ck is not None else None
                _eta_s = f"  eta~{_eta}" if _eta else ""
                print(f" {status}  calls={calls}  "
                      f"max_ent={ent_stats.get('max_entropy', 0):.3f}  "
                      f"spike_q={ent_stats.get('spike_quartile', -1)}"
                      f"  [{_done_units}/{_total_units}]{_eta_s}", flush=True)
            except Exception as e:
                print(f" ERROR: {e}", flush=True)
                _err_rec = {
                    "phase": "intervention",
                    "task_id": fail["task_id"],
                    "task_type": task_type,
                    "repeat": fail["repeat"],
                    "intervention": intervention,
                    "recovered": False,
                    "improved": False,
                    "error": str(e),
                    "error_type": fail["error_type"],
                }
                results.append(_err_rec)
                if ck is not None:
                    ck.add(_key, _err_rec, duration=time.time() - _unit_t0)
    return results


def run_intervention(intervention, coder_llm, coder_config, arch_llm, arch_preset,
                     task, task_type, fail, coder_is_thinking, arch_is_thinking):
    """Run one intervention. Returns (passed, total, entropy_stats, elapsed, n_calls)."""
    preset = coder_config["preset"]
    _mt = coder_config.get("max_tokens")
    n_calls = 0
    t0 = time.time()

    if intervention == "test_retry":
        prompt = build_test_retry_prompt(task, task_type, fail["code"],
                                         fail["failures"], fail["raw_output"])
        text, ent, _ = gen_calibrated(coder_llm, prompt, preset, m.CODER_SYS,
                                      max_tokens=_mt, is_thinking=coder_is_thinking)
        n_calls = 1

    elif intervention == "temp_retry":
        retry_preset = dict(preset)
        retry_preset["temp"] = coder_config["retry_temps"][1] if len(coder_config["retry_temps"]) > 1 else 0.3
        prompt = build_initial_prompt(task, task_type)
        text, ent, _ = gen_calibrated(coder_llm, prompt, retry_preset, m.CODER_SYS,
                                      max_tokens=_mt, is_thinking=coder_is_thinking)
        n_calls = 1

    elif intervention == "skeleton_fill":
        skel_prompt = build_skeleton_prompt(task, task_type)
        retry_preset = dict(preset)
        retry_preset["temp"] = coder_config["retry_temps"][1] if len(coder_config["retry_temps"]) > 1 else 0.3
        skel_text, skel_ent, _ = gen_calibrated(coder_llm, skel_prompt, retry_preset,
                                                m.CODER_SYS, max_tokens=_mt, is_thinking=coder_is_thinking)
        skeleton = m.extract_code(skel_text)
        fill_prompt = build_skeleton_fill_prompt(task, task_type, skeleton)
        text, ent, _ = gen_calibrated(coder_llm, fill_prompt, preset, m.CODER_SYS,
                                      max_tokens=_mt, is_thinking=coder_is_thinking)
        n_calls = 2

    elif intervention == "arch_design":
        arch_prompt = build_arch_design_prompt(task, task_type)
        arch_text, arch_ent, _ = gen_architect_calibrated(
            arch_llm, arch_prompt, arch_preset, is_thinking=arch_is_thinking)
        coder_prompt = build_coder_from_arch_design(task, task_type, arch_text)
        text, ent, _ = gen_calibrated(coder_llm, coder_prompt, preset, m.CODER_SYS,
                                      max_tokens=_mt, is_thinking=coder_is_thinking)
        n_calls = 2

    elif intervention == "arch_trace_short":
        arch_prompt = build_arch_trace_prompt(task, task_type)
        arch_text, arch_ent, _ = gen_architect_calibrated(
            arch_llm, arch_prompt, arch_preset, is_thinking=arch_is_thinking)
        coder_prompt = build_coder_from_arch_trace(task, task_type, arch_text, tail_tokens=50)
        text, ent, _ = gen_calibrated(coder_llm, coder_prompt, preset, m.CODER_SYS,
                                      max_tokens=_mt, is_thinking=coder_is_thinking)
        n_calls = 2

    elif intervention == "arch_trace_long":
        arch_prompt = build_arch_trace_prompt(task, task_type)
        arch_text, arch_ent, _ = gen_architect_calibrated(
            arch_llm, arch_prompt, arch_preset, is_thinking=arch_is_thinking)
        coder_prompt = build_coder_from_arch_trace(task, task_type, arch_text, tail_tokens=400)
        text, ent, _ = gen_calibrated(coder_llm, coder_prompt, preset, m.CODER_SYS,
                                      max_tokens=_mt, is_thinking=coder_is_thinking)
        n_calls = 2

    elif intervention == "decompose":
        arch_prompt = build_arch_decompose_prompt(task, task_type)
        arch_text, arch_ent, _ = gen_architect_calibrated(
            arch_llm, arch_prompt, arch_preset, is_thinking=arch_is_thinking)
        coder_prompt = build_decomposed_prompt(task, task_type, arch_text)
        text, ent, _ = gen_calibrated(coder_llm, coder_prompt, preset, m.CODER_SYS,
                                      max_tokens=_mt, is_thinking=coder_is_thinking)
        n_calls = 2

    else:
        return 0, fail["total"], {}, 0.0, 0

    code = m.extract_code(text)
    with tempfile.TemporaryDirectory() as td:
        passed, total, failures, raw = run_tests(code, task, task_type, td)
    elapsed = time.time() - t0
    return passed, total, ent, elapsed, n_calls


# ─── Significance gating ─────────────────────────────────────────────────────
# A calibration run has ~36 probes, of which maybe 9 fail. At that sample size
# the difference between two group means is very often noise. Reporting a
# direction off the *sign* of a noisy difference is worse than reporting
# nothing: it hands the buyer a threshold that performs below chance and tells
# them it is a signal. Every directional claim is therefore gated on a
# permutation test plus a minimum effect size, and fails closed to "none".

# Two-sided permutation test, 20k resamples, fixed seed so a given dataset
# always yields the same p — a result a buyer can reproduce.
PERM_ITERS = 20000
PERM_SEED = 20260904
ALPHA = 0.05
# Minimum relative separation to bother calling a direction, independent of p.
MIN_SEPARATION = 0.08

# Structural / behavioral / length signals may correlate with failure but are
# not wrongness signatures: a high n_tokens or think_frac can mean "the task
# was long" or "the thinking budget was cut off", which are pipeline and
# budget artifacts rather than evidence the code is wrong. They stay in the
# scan table (and may appear inside product/ratio composites with real
# entropy features), they are reported as structural_best for transparency,
# and they remain usable in signal_failure_routing (splitting failure MODES
# is a different job than gating on correctness) -- but they are never
# shipped as the sole gating signal.
NON_ENTROPY_BEHAVIORAL = frozenset([
    "n_tokens", "n_semantic", "think_frac", "think_boundary",
])


def permutation_p(group_a, group_b, iters=PERM_ITERS, seed=PERM_SEED):
    """Two-sided permutation p-value for a difference in means.

    No scipy dependency. Returns 1.0 when either group is too small to say
    anything, which fails closed."""
    import random as _random
    if len(group_a) < 3 or len(group_b) < 3:
        return 1.0
    observed = abs(sum(group_a) / len(group_a) - sum(group_b) / len(group_b))
    pool = list(group_a) + list(group_b)
    n_a = len(group_a)
    rng = _random.Random(seed)
    hits = 0
    for _ in range(iters):
        rng.shuffle(pool)
        a = pool[:n_a]
        b = pool[n_a:]
        diff = abs(sum(a) / len(a) - sum(b) / len(b))
        if diff >= observed:
            hits += 1
    # +1 smoothing: a p of exactly 0 is not a claim this sample size supports.
    return (hits + 1) / (iters + 1)


# z(0.975) + z(0.80) — the standard two-sided, 80%-power constant.
_MDE_CONST = 2.80


def cohens_d(group_a, group_b):
    """Standardised mean difference. 0.2 small, 0.5 medium, 0.8 large.

    Pooled within-group SD: each group's variance is taken around its OWN
    mean, then pooled. Pooling around the grand mean instead would inflate
    the denominator by the between-group difference -- the larger the real
    effect, the more the measured d would be deflated, so the bug would be
    invisible precisely when a signal is strongest."""
    n_a, n_b = len(group_a), len(group_b)
    if n_a < 2 or n_b < 2:
        return 0.0
    mean_a = sum(group_a) / n_a
    mean_b = sum(group_b) / n_b
    var_a = sum((x - mean_a) ** 2 for x in group_a) / (n_a - 1)
    var_b = sum((x - mean_b) ** 2 for x in group_b) / (n_b - 1)
    if n_a + n_b - 2 <= 0:
        return 0.0
    pooled_var = ((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2)
    sd = pooled_var ** 0.5
    if sd == 0:
        return 0.0
    return (mean_a - mean_b) / sd


def min_detectable_effect(n_ok, n_fail):
    """Smallest effect (Cohen's d) this sample size could reliably detect.

    A run that reports "no signal" is answering one of two very different
    questions — "this model has no entropy signal" or "this run was too small
    to see one" — and the buyer needs to know which. This is what separates
    them."""
    if n_ok < 2 or n_fail < 2:
        return None
    return _MDE_CONST * ((1.0 / n_ok + 1.0 / n_fail) ** 0.5)


def repeats_needed(observed_d, n_fail, n_probe_units, current_repeats):
    """Roughly how many --repeats would give 80% power on the observed effect.

    Assumes the failure rate holds. Returns None when the observed effect is
    too small for this to be a meaningful question."""
    if not observed_d or abs(observed_d) < 0.05 or n_fail < 1 or not current_repeats:
        return None
    fail_rate = n_fail / max(n_probe_units, 1)
    if fail_rate <= 0:
        return None
    # With an ok:fail ratio of r, n_fail needed ~ (C/d)^2 * (1 + 1/r)
    ratio = max((n_probe_units - n_fail) / n_fail, 1.0)
    need_fail = (_MDE_CONST / abs(observed_d)) ** 2 * (1.0 + 1.0 / ratio)
    tasks_per_repeat = n_probe_units / current_repeats
    need_units = need_fail / fail_rate
    return max(1, int(round(need_units / tasks_per_repeat)))


def gate_direction(raw_direction, separation, p_value, n_ok, n_fail):
    """Decide whether a directional claim survives. Returns (direction, reason)."""
    if raw_direction in ("unknown", "none"):
        return raw_direction, "not enough usable samples"
    if n_ok < 3 or n_fail < 3:
        return "none", (f"too few samples to test ({n_ok} ok, {n_fail} fail) — "
                        f"a direction here would be noise")
    if p_value >= ALPHA:
        return "none", (f"difference is not distinguishable from chance "
                        f"(permutation p={p_value:.3f}, needs p<{ALPHA})")
    if separation < MIN_SEPARATION:
        return "none", (f"difference is statistically detectable but too small "
                        f"to act on (separation {separation:.3f}, "
                        f"needs >={MIN_SEPARATION})")
    return raw_direction, (f"permutation p={p_value:.3f}, "
                           f"separation {separation:.3f}")


def benjamini_hochberg(p_values, alpha=ALPHA):
    """Benjamini-Hochberg FDR correction. Returns (adjusted, survives) lists.

    The kit searches many candidate entropy signals at once and reports the
    ones that separate correct from incorrect generations. Searching k signals
    and keeping whichever clears p<0.05 will find a "signal" in a pure-noise
    dataset roughly k*5% of the time — a tool whose selling point is "we find
    the pattern your model responds to" is exactly the tool that must correct
    for this, or it becomes a machine for manufacturing false findings."""
    m = len(p_values)
    if m == 0:
        return [], []
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [1.0] * m
    running = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        val = p_values[i] * m / (rank + 1)
        running = min(running, val)
        adjusted[i] = min(1.0, running)
    return adjusted, [a < alpha for a in adjusted]


# Trajectory SHAPE features, derived from the four per-quartile entropy
# averages every run already stores. They exist because the summary statistics
# (mean_entropy, max_entropy) wash out *when* during a generation the model was
# uncertain: a confident opening that degenerates and a hesitant opening that
# resolves average to the same number. These are computed at analysis time, so
# they are available for runs recorded before the features existed.
def shape_features(ent):
    q = ent.get("quartile_entropies") or []
    if len(q) < 4:
        return {}
    q = list(q[:4])
    m = ent.get("mean_entropy") or 0.0
    out = {
        "q1": q[0], "q2": q[1], "q3": q[2], "q4": q[3],
        "q_slope": q[3] - q[0],                     # rising or falling overall
        "q_early_drop": q[0] - q[1],                # spike at the start, then settle
        "q_curvature": (q[0] + q[3]) - (q[1] + q[2]),
        "q_argmax": float(max(range(4), key=lambda i: q[i])),   # which quarter peaks
        "q_range": max(q) - min(q),
        "q_monotone_down": float(sum(1 for i in range(3) if q[i + 1] <= q[i])),
    }
    if m:
        out["q1_over_mean"] = q[0] / m              # how elevated the opening is
        out["q4_over_mean"] = q[3] / m

    # Monotonicity and spike structure, from the 16-point downsampled
    # trajectory when a run recorded one. The hypothesis these test: a
    # generation that resolves its uncertainty steadily looks different from
    # one that oscillates, even when both average to the same entropy.
    t = ent.get("trajectory_ds") or []
    if len(t) >= 6:
        n_t = len(t)
        diffs = [t[i + 1] - t[i] for i in range(n_t - 1)]
        downs = sum(1 for dd in diffs if dd < 0)
        out["mono_down_frac"] = downs / len(diffs)
        # Sign changes: how much the trajectory oscillates rather than trending.
        signs = [1 if dd > 0 else (-1 if dd < 0 else 0) for dd in diffs]
        nz = [x for x in signs if x]
        out["osc_sign_changes"] = float(
            sum(1 for i in range(len(nz) - 1) if nz[i] != nz[i + 1]))
        out["osc_rate"] = (out["osc_sign_changes"] / (len(nz) - 1)
                           if len(nz) > 1 else 0.0)
        # Total variation vs net change: 1.0 = perfectly monotone, higher =
        # more wandering to get to the same place.
        tv = sum(abs(dd) for dd in diffs)
        net = abs(t[-1] - t[0])
        out["path_ratio"] = (tv / net) if net > 1e-9 else 0.0
        out["total_variation"] = tv
        # Spearman-style rank correlation of entropy with position: does
        # uncertainty resolve sequentially?
        ranks = sorted(range(n_t), key=lambda i: t[i])
        rank_of = [0] * n_t
        for pos, i in enumerate(ranks):
            rank_of[i] = pos
        mean_r = (n_t - 1) / 2.0
        num = sum((i - mean_r) * (rank_of[i] - mean_r) for i in range(n_t))
        den = sum((i - mean_r) ** 2 for i in range(n_t))
        out["trend_rho"] = (num / den) if den else 0.0
        # Spike structure: excursions above the generation's own baseline.
        base = sum(t) / n_t
        sd_t = (sum((v - base) ** 2 for v in t) / n_t) ** 0.5
        thr = base + sd_t
        out["n_spikes"] = float(sum(1 for i in range(1, n_t)
                                    if t[i] > thr >= t[i - 1]))
        out["spike_height"] = (max(t) - base) / sd_t if sd_t > 1e-9 else 0.0
        out["late_vs_early_half"] = (sum(t[n_t // 2:]) / (n_t - n_t // 2)
                                     - sum(t[:n_t // 2]) / (n_t // 2))

    # Composite structural/entropy candidates: structural and length features
    # are never eligible as the sole gate (see NON_ENTROPY_BEHAVIORAL), but a
    # product or ratio with an entropy feature may still separate pass from
    # fail, so they are tested under the same correction as everything else.
    # The entropy side is read from `out` first so quartile features (q3 etc.)
    # computed above are usable inputs.
    for s in ("n_tokens", "think_frac"):
        sv = out.get(s) if isinstance(out.get(s), (int, float)) else ent.get(s)
        if not isinstance(sv, (int, float)):
            continue
        for e in ("mean_entropy", "q3", "full_ent_mean",
                  "tail_mass_mean", "kl_uniform_mean"):
            ev = out.get(e) if isinstance(out.get(e), (int, float)) else ent.get(e)
            if not isinstance(ev, (int, float)):
                continue
            out[f"{s}_x_{e}"] = sv * ev
            out[f"{s}_div_{e}"] = sv / (ev + 1e-9)
    return out


def deduplicate_probes(probe_results):
    """Collapse byte-identical generations to one observation each.

    A model sampling at temperature 0 is deterministic: every repeat of the
    same task returns the same tokens. `--repeats 12` on such a model produces
    12 copies of one generation, not 12 samples. Treating those copies as
    independent observations inflates every statistic downstream -- the
    p-values shrink, and cross-validation puts exact copies of training rows
    into the test fold, so it measures memorisation and calls it
    generalisation.

    Note this is invisible to the label-shuffle null: shuffling breaks the
    correspondence between duplicated rows and their shared label, so the null
    lands at chance while the real result stays inflated. The null cannot
    catch pseudo-replication. Only deduplication can.

    Returns (deduped, stats)."""
    seen = {}
    order = []
    for r in probe_results:
        key = (r.get("task_id"), r.get("code"))
        if key not in seen:
            seen[key] = dict(r)
            seen[key]["_n_duplicates"] = 1
            order.append(key)
        else:
            seen[key]["_n_duplicates"] += 1
    deduped = [seen[k] for k in order]
    n_rows = len(probe_results)
    n_uniq = len(deduped)
    stats = {
        "n_probe_rows": n_rows,
        "n_unique_generations": n_uniq,
        "pseudo_replication_factor": round(n_rows / n_uniq, 2) if n_uniq else 0,
        "deterministic": n_uniq < n_rows * 0.6,
    }
    return deduped, stats


def merged_entropy(probe_results):
    """Probe records with the derived shape features merged in."""
    out = []
    for r in probe_results:
        e = dict(r.get("entropy") or {})
        if e.get("n_semantic", 0) > 5:
            e.update(shape_features(e))
            out.append({"ok": r["ok"], "entropy": e})
    return out


# Direction vocabulary. The pipeline emits "high=bad"/"high=good"; older code
# and the methodology doc used "higher_means_bad"/"higher_means_good". Both
# spellings exist in profiles on disk, and a consumer that only knew one of
# them silently did nothing -- that is exactly how the compute-savings
# estimator ended up reporting zero for every model. Everything that compares a
# direction goes through here.
DIR_BAD = "high=bad"
DIR_GOOD = "high=good"
_DIR_ALIASES = {
    "high=bad": DIR_BAD, "higher_means_bad": DIR_BAD, "highbad": DIR_BAD,
    "high=good": DIR_GOOD, "higher_means_good": DIR_GOOD, "highgood": DIR_GOOD,
    "none": "none", "unknown": "unknown", None: "unknown", "": "unknown",
}


def normalize_direction(direction):
    """Map any known spelling of a direction onto the canonical one."""
    if isinstance(direction, str):
        return _DIR_ALIASES.get(direction.strip().lower().replace(" ", ""),
                                _DIR_ALIASES.get(direction, "unknown"))
    return _DIR_ALIASES.get(direction, "unknown")


def flags_high(direction):
    """True when HIGH values of the statistic indicate a likely-wrong output."""
    return normalize_direction(direction) == DIR_BAD


def fit_threshold(values_ok, values_fail, direction):
    """Best split point between two labelled groups, by balanced accuracy."""
    allv = sorted([(v, True) for v in values_ok] + [(v, False) for v in values_fail])
    best_t, best_s = None, -1.0
    for i in range(len(allv) - 1):
        if allv[i][0] == allv[i + 1][0]:
            continue
        t = (allv[i][0] + allv[i + 1][0]) / 2
        above = [x for x in allv if x[0] > t]
        below = [x for x in allv if x[0] <= t]
        if not above or not below:
            continue
        if flags_high(direction):
            score = (sum(1 for _, f in above if not f) / len(above)
                     + sum(1 for _, f in below if f) / len(below)) / 2
        else:
            score = (sum(1 for _, f in above if f) / len(above)
                     + sum(1 for _, f in below if not f) / len(below)) / 2
        if score > best_s:
            best_s, best_t = score, t
    return best_t, best_s


def split_probes(probe_results, seed=20260904, test_frac=0.3):
    """Stratified train/test split of the probe records.

    Searching many candidate signals and reporting the best one's accuracy on
    the same data that chose it is how a search tool reports numbers it cannot
    reproduce. Correction for multiple comparisons helps, but it cannot
    undo selection on the full dataset. A held-out split can: choose the
    signal and fit its threshold on the training half, then report accuracy on
    records that played no part in either decision. That number needs no
    correction and is the one worth quoting."""
    import random as _random
    usable = [r for r in probe_results
              if r.get("entropy", {}).get("n_semantic", 0) > 5]
    oks = [r for r in usable if r["ok"]]
    fails = [r for r in usable if not r["ok"]]
    rng = _random.Random(seed)
    rng.shuffle(oks)
    rng.shuffle(fails)
    n_ok_test = int(round(len(oks) * test_frac))
    n_fail_test = int(round(len(fails) * test_frac))
    test = oks[:n_ok_test] + fails[:n_fail_test]
    train = oks[n_ok_test:] + fails[n_fail_test:]
    return train, test


def holdout_validate(probe_results):
    """Select on train, fit on train, score on test. Returns a dict or None."""
    train, test = split_probes(probe_results)
    n_tr_f = sum(1 for r in train if not r["ok"])
    n_te_f = sum(1 for r in test if not r["ok"])
    if n_tr_f < 5 or n_te_f < 4 or len(test) < 12:
        return {
            "ran": False,
            "reason": (f"not enough failures to split ({n_tr_f} train / "
                       f"{n_te_f} test). A held-out check needs roughly 30+ "
                       f"failures; raise --repeats."),
        }

    rows, best, _structural = scan_signals(train)
    if not best:
        return {
            "ran": True,
            "n_train": len(train), "n_test": len(test),
            "n_train_failures": n_tr_f, "n_test_failures": n_te_f,
            "selected_signal": None,
            "verdict": "nothing selected on the training half",
        }

    sig, direction = best["signal"], best["direction"]
    tr = merged_entropy(train)
    te = merged_entropy(test)
    tr_ok = [r["entropy"][sig] for r in tr if r["ok"] and sig in r["entropy"]]
    tr_bad = [r["entropy"][sig] for r in tr if not r["ok"] and sig in r["entropy"]]
    thr, train_score = fit_threshold(tr_ok, tr_bad, direction)
    if thr is None:
        return {"ran": True, "selected_signal": sig,
                "verdict": "no threshold could be fitted on the training half"}

    te_ok = [r["entropy"][sig] for r in te if r["ok"] and sig in r["entropy"]]
    te_bad = [r["entropy"][sig] for r in te if not r["ok"] and sig in r["entropy"]]
    if len(te_ok) < 2 or len(te_bad) < 2:
        return {"ran": True, "selected_signal": sig,
                "verdict": "held-out half had too few of one class to score"}

    if direction == "high=bad":
        tpr = sum(1 for v in te_bad if v > thr) / len(te_bad)
        tnr = sum(1 for v in te_ok if v <= thr) / len(te_ok)
    else:
        tpr = sum(1 for v in te_ok if v > thr) / len(te_ok)
        tnr = sum(1 for v in te_bad if v <= thr) / len(te_bad)
    test_score = (tpr + tnr) / 2

    if test_score >= 0.60:
        verdict = "held up on data it never saw"
    elif test_score >= 0.55:
        verdict = "weak on held-out data — barely above chance"
    else:
        verdict = "did NOT hold up on held-out data"

    return {
        "ran": True,
        "n_train": len(train), "n_test": len(test),
        "n_train_failures": n_tr_f, "n_test_failures": n_te_f,
        "selected_signal": sig,
        "direction": direction,
        "threshold_from_train": round(thr, 4),
        "train_balanced_accuracy": round(train_score, 3),
        "test_balanced_accuracy": round(test_score, 3),
        "chance": 0.5,
        "verdict": verdict,
        "note": (
            "The signal was chosen and its threshold fitted using the training "
            "records only; test_balanced_accuracy is measured on records that "
            "played no part in either decision, so it needs no correction for "
            "the number of candidates searched. A large drop from train to "
            "test means the search found noise. Both halves are small — treat "
            "the held-out number as a direction, not a precise estimate."
        ),
    }


def task_holdout_validate(probe_results, seed=20260904, test_frac=0.3,
                          overall_best=None):
    """Like holdout_validate, but the split is by TASK, not by record.

    The record-level split answers "does the signal separate new
    generations". It cannot answer "does it separate generations of tasks
    the calibration never saw" — a record-level test set can contain
    generations of the same task as the training set, so a signal that is
    really detecting task identity passes while being useless on a new
    task. Buyers run this on tasks the bank never contained; the honest
    check is to hold out whole tasks.

    Same procedure as holdout_validate: scan and select on training tasks,
    fit the threshold there, score on tasks that played no part in either
    decision. Needs several distinct FAILING tasks — a model that fails on
    three tasks cannot demonstrate task-level transfer, and the function
    says so rather than fitting a number to four data points."""
    import random as _random
    usable = [r for r in probe_results
              if r.get("entropy", {}).get("n_semantic", 0) > 5]
    by_task = {}
    for r in usable:
        by_task.setdefault(r.get("task_id", "?"), []).append(r)
    fail_tasks = sorted(t for t, rs in by_task.items()
                        if any(not r["ok"] for r in rs))
    ok_tasks = sorted(t for t, rs in by_task.items()
                      if all(r["ok"] for r in rs))
    rng = _random.Random(seed)
    rng.shuffle(fail_tasks)
    rng.shuffle(ok_tasks)
    n_ft_test = int(round(len(fail_tasks) * test_frac))
    n_ot_test = int(round(len(ok_tasks) * test_frac))
    test_tasks = set(fail_tasks[:n_ft_test] + ok_tasks[:n_ot_test])
    train = [r for t, rs in by_task.items() if t not in test_tasks
             for r in rs]
    test = [r for t, rs in by_task.items() if t in test_tasks
            for r in rs]
    n_tr_f = sum(1 for r in train if not r["ok"])
    n_te_f = sum(1 for r in test if not r["ok"])
    n_te_ft = len([t for t in test_tasks
                   if any(not r["ok"] for r in by_task[t])])
    base = {
        "ran": True,
        "n_tasks": len(by_task), "n_fail_tasks": len(fail_tasks),
        "n_test_tasks": len(test_tasks), "n_test_fail_tasks": n_te_ft,
        "n_train_failures": n_tr_f, "n_test_failures": n_te_f,
    }

    # Repeated task-grouped splits for the signal the FULL run selected.
    # One random split is a coin flip with ~10 failing tasks; repeating it
    # estimates how often the discovered signal still separates unseen
    # tasks. Caveat recorded in the note: the signal was chosen on all the
    # data, so this estimates transfer of a known signal, not unbiased
    # selection — the strict path below still answers the harder question.
    transfer = None
    if overall_best and overall_best.get("signal"):
        sig = overall_best["signal"]
        direction = overall_best.get("direction") or "high=bad"
        scores = []
        import random as _r2, statistics as _st
        rr = _r2.Random(seed + 7)
        order = sorted(by_task)
        for _ in range(300):
            rr.shuffle(order)
            te_set = set(order[:max(4, int(round(len(order) * test_frac)))])
            tr = [x for t in order if t not in te_set for x in by_task[t]]
            te = [x for t in order if t in te_set for x in by_task[t]]
            tr_ok = [x["entropy"][sig] for x in tr
                     if x["ok"] and sig in x["entropy"]]
            tr_bad = [x["entropy"][sig] for x in tr
                      if not x["ok"] and sig in x["entropy"]]
            te_ok = [x["entropy"][sig] for x in te
                     if x["ok"] and sig in x["entropy"]]
            te_bad = [x["entropy"][sig] for x in te
                      if not x["ok"] and sig in x["entropy"]]
            if len(tr_bad) < 3 or not te_bad or len(te_ok) < 2:
                continue
            thr = (_st.mean(tr_ok) + _st.mean(tr_bad)) / 2
            if direction == "high=bad":
                tpr = sum(1 for v in te_bad if v > thr) / len(te_bad)
                tnr = sum(1 for v in te_ok if v <= thr) / len(te_ok)
            else:
                tpr = sum(1 for v in te_ok if v > thr) / len(te_ok)
                tnr = sum(1 for v in te_bad if v <= thr) / len(te_bad)
            scores.append((tpr + tnr) / 2)
        if scores:
            scores.sort()
            transfer = {
                "signal": sig, "direction": direction,
                "n_splits": len(scores),
                "mean_balanced_accuracy": round(_st.mean(scores), 3),
                "p5": round(scores[int(0.05 * len(scores))], 3),
                "p95": round(scores[min(len(scores) - 1,
                                        int(0.95 * len(scores)))], 3),
                "frac_above_chance": round(
                    sum(s > 0.5 for s in scores) / len(scores), 2),
            }

    if len(fail_tasks) < 6 or n_tr_f < 5 or n_te_f < 2 or len(test) < 8:
        out = dict(base)
        out.update({
            "ran": False,
            "reason": (f"task-level selection needs several distinct failing "
                       f"tasks (this run has {len(fail_tasks)} failing tasks "
                       f"out of {len(by_task)}). Task-transfer cannot be "
                       f"demonstrated at this scale — treat any usable "
                       f"signal as proven for THIS bank only."),
        })
        if transfer:
            out["transfer_estimate"] = transfer
        return out

    rows, best, _structural = scan_signals(train)
    def _out(**kw):
        d = dict(base)
        if transfer:
            d["transfer_estimate"] = transfer
        d.update(kw)
        return d

    if not best:
        return _out(selected_signal=None,
                    verdict="nothing selected on the training tasks")

    sig, direction = best["signal"], best["direction"]
    tr_ok = [r["entropy"][sig] for r in train
             if r["ok"] and sig in r["entropy"]]
    tr_bad = [r["entropy"][sig] for r in train
              if not r["ok"] and sig in r["entropy"]]
    thr, train_score = fit_threshold(tr_ok, tr_bad, direction)
    if thr is None:
        return _out(selected_signal=sig,
                    verdict="no threshold could be fitted on the training tasks")

    te_ok = [r["entropy"][sig] for r in test
             if r["ok"] and sig in r["entropy"]]
    te_bad = [r["entropy"][sig] for r in test
              if not r["ok"] and sig in r["entropy"]]
    if len(te_ok) < 2 or len(te_bad) < 2:
        return _out(selected_signal=sig,
                    verdict="held-out tasks had too few of one class to score")

    if direction == "high=bad":
        tpr = sum(1 for v in te_bad if v > thr) / len(te_bad)
        tnr = sum(1 for v in te_ok if v <= thr) / len(te_ok)
    else:
        tpr = sum(1 for v in te_ok if v > thr) / len(te_ok)
        tnr = sum(1 for v in te_bad if v <= thr) / len(te_bad)
    test_score = (tpr + tnr) / 2

    if test_score >= 0.60:
        verdict = "generalized to tasks it never saw"
    elif test_score >= 0.55:
        verdict = "weak task-transfer — barely above chance"
    else:
        verdict = ("did NOT transfer to unseen tasks — the signal may be "
                   "detecting which task it is, not whether the answer is "
                   "wrong")
    out = _out(
        selected_signal=sig, direction=direction,
        threshold_from_train=round(thr, 4),
        train_balanced_accuracy=round(train_score, 3),
        test_balanced_accuracy=round(test_score, 3),
        chance=0.5, verdict=verdict)
    out["note"] = (
            "The split is by task: every generation of a held-out task was "
            "excluded from selection and fitting. This is the check for "
            "'does the signal apply to new questions', which record-level "
            "holdout cannot answer. With few failing tasks this number is "
            "low-power — a pass is meaningful, a fail means 'not proven', "
            "not 'proven false'. If a signal was selected on the full run, "
            "transfer_estimate also shows how often THAT signal separates "
            "unseen tasks over 300 random task splits — it answers 'does the "
            "discovered signal travel', which selection-based validation "
            "cannot answer at this scale."
        )
    return out


# ─── When is a signal available, and what is it therefore worth? ────────────
# This is the difference between a signal that saves a test and one that saves
# a generation. `first10_max` is computable after ten tokens: a bail rule on it
# aborts a doomed generation before ~95% of its tokens are spent. `q_argmax`
# needs the finished trajectory, so it can only tell you not to bother testing
# something you have already paid to generate in full.
#
# For compute saving the availability point matters more than the effect size.
# A weaker signal available at token 10 is worth more than a stronger one that
# arrives at the end.

EARLY_WINDOW = 10   # tokens after which the early signals are computable

_EARLY_PREFIXES = ("first_token_", "first3_", "first5_", "first10_",
                   "phi_first", "margin_first", "early_")
_FINAL_ONLY = ("q1", "q2", "q3", "q4", "q_slope", "q_early_drop", "q_curvature",
               "q_argmax", "q_range", "q_monotone_down", "q1_over_mean",
               "q4_over_mean", "tail_entropy", "n_tokens", "n_semantic",
               "plateau", "plateau_start_quartile", "spike_quartile",
               "spike_token_idx", "spike_relative_pos", "mono_down_frac",
               "osc_sign_changes", "osc_rate", "path_ratio", "total_variation",
               "trend_rho", "n_spikes", "spike_height", "late_vs_early_half",
               "mean_entropy", "max_entropy", "head_entropy", "phi_mean",
               "margin_mean")


def signal_availability(signal):
    """'early' if computable at EARLY_WINDOW tokens, else 'final'."""
    if any(signal.startswith(p) for p in _EARLY_PREFIXES):
        return "early"
    if signal in _FINAL_ONLY:
        return "final"
    return "final"


def compute_savings(recs, rule_kind, rule, cv):
    """Tokens saved per 1000 generations, from this run's own token counts.

    Baseline: generate every candidate in full, test it, regenerate on failure.
    The question is what a rule changes about that, priced in tokens -- the
    thing that actually costs time on a local model."""
    lens = [r["entropy"].get("n_tokens") or 0 for r in recs]
    lens = [x for x in lens if x > 0]
    if not lens:
        return None
    avg_len = sum(lens) / len(lens)
    n_fail = sum(1 for r in recs if not r["ok"])
    fail_rate = n_fail / len(recs) if recs else 0

    sig = rule.get("signal")
    avail = signal_availability(sig) if sig else "final"
    # An early signal lets you abort after EARLY_WINDOW tokens; a final signal
    # only arrives once the full generation is already paid for.
    abort_cost = EARLY_WINDOW if avail == "early" else avg_len
    saved_per_abort = max(0.0, avg_len - abort_cost)

    out = {"avg_generation_tokens": round(avg_len, 1),
           "failure_rate": round(fail_rate, 3),
           "signal_available": avail,
           "tokens_if_aborted": abort_cost}

    if rule_kind in ("bail", "two_sided"):
        recall = cv.get("recall", cv.get("bail_recall", 0))
        fp = cv.get("fp_rate")
        if fp is None:
            # two-sided: false flags inside the bail zone
            prec = rule.get("bail_precision", 1.0)
            fp_count = (1 - prec) * (recall * n_fail) / max(prec, 1e-9)
            fp = fp_count / max(len(recs) - n_fail, 1)
        # Per 1000 generations: aborted failures save the tail of a doomed run.
        caught = 1000 * fail_rate * recall
        false_flags = 1000 * (1 - fail_rate) * fp
        saved = caught * saved_per_abort
        # A false flag throws away correct work: you pay the abort, then a full
        # regeneration to replace it.
        wasted = false_flags * (abort_cost + avg_len)
        out["bail"] = {
            "failures_aborted_per_1000": round(caught, 1),
            "correct_wrongly_aborted_per_1000": round(false_flags, 1),
            "tokens_saved": round(saved),
            "tokens_wasted": round(wasted),
            "net_tokens_per_1000": round(saved - wasted),
            "net_pct_of_baseline": round(
                100 * (saved - wasted) / (1000 * avg_len), 1),
        }
    if rule_kind in ("trust", "two_sided"):
        cov = cv.get("coverage", cv.get("trust_coverage", 0))
        pur = cv.get("purity", cv.get("trust_purity", 0))
        # Trust saves the test, not the generation -- the tokens are already
        # spent by the time any signal is read.
        out["trust"] = {
            "shipped_untested_per_1000": round(1000 * cov, 1),
            "defects_shipped_per_1000": round(1000 * cov * (1 - pur), 1),
            "note": ("Saves test execution, not generation tokens -- the "
                     "generation is already paid for. Worth it when the test "
                     "suite is expensive or when latency matters more than "
                     "tokens. The defect count is the price."),
        }
    return out


# ─── Rule recommendation: how to actually use this model's signal ───────────
# Three different jobs, three different operating points on the same signal.
# The pipeline picks each from the model's own data and reports what it costs.
#
#   BAIL  — catch WRONG output. Flag likely-bad generations and regenerate.
#           Judged by how many failures it catches and how much correct work it
#           throws away.
#   TRUST — identify RIGHT output. Find the zone where the model is reliably
#           correct, so that output can ship without running the tests. Judged
#           by how much of the output it covers and how often it is wrong
#           inside that zone. A trust rule with a 5% error rate is useless;
#           this targets high purity and reports the coverage it buys.
#   BOTH  — a two-sided rule: a trust zone, a bail zone, and an uncertain band
#           in the middle that still needs testing. The band is the honest
#           part -- it is what the signal cannot decide.

TRUST_MIN_PURITY = 0.95     # a trust zone must be at least this correct
BAIL_MAX_FP = 0.35          # a bail rule may not flag more than this share of
                            # correct work


def _candidate_thresholds(values, limit=60):
    """Midpoints between sorted distinct values, capped for cost."""
    vals = sorted(set(values))
    if len(vals) < 2:
        return []
    mids = [(vals[i] + vals[i + 1]) / 2 for i in range(len(vals) - 1)]
    if len(mids) <= limit:
        return mids
    step = len(mids) / limit
    return [mids[int(i * step)] for i in range(limit)]


def _side_masks(recs, signal, thr):
    """Split records by threshold. Returns (below, above) as index lists."""
    below, above = [], []
    for i, r in enumerate(recs):
        v = r["entropy"].get(signal)
        if v is None:
            continue
        (below if v <= thr else above).append(i)
    return below, above


def _purity(recs, idxs):
    """Share of a subset that is CORRECT."""
    if not idxs:
        return 0.0, 0
    ok = sum(1 for i in idxs if recs[i]["ok"])
    return ok / len(idxs), len(idxs)


def fit_bail_rule(recs, signal):
    """Threshold catching the most failures within the false-flag budget."""
    vals = [r["entropy"][signal] for r in recs if signal in r["entropy"]]
    n_fail = sum(1 for r in recs if not r["ok"])
    n_ok = sum(1 for r in recs if r["ok"])
    if n_fail < 3 or n_ok < 3:
        return None
    best = None
    for thr in _candidate_thresholds(vals):
        for side in ("below", "above"):
            below, above = _side_masks(recs, signal, thr)
            flagged = below if side == "below" else above
            if not flagged:
                continue
            caught = sum(1 for i in flagged if not recs[i]["ok"])
            false_flags = sum(1 for i in flagged if recs[i]["ok"])
            fp = false_flags / n_ok
            if fp > BAIL_MAX_FP:
                continue
            recall = caught / n_fail
            key = (round(recall, 4), -fp)
            if best is None or key > best[0]:
                best = (key, {"signal": signal, "threshold": round(thr, 4),
                              "flag_when": side, "recall": round(recall, 3),
                              "fp_rate": round(fp, 3)})
    return best[1] if best else None


def fit_trust_rule(recs, signal):
    """Widest zone that is at least TRUST_MIN_PURITY correct.

    This is the rule that saves work: everything inside the zone can ship
    without running the tests."""
    vals = [r["entropy"][signal] for r in recs if signal in r["entropy"]]
    total = len(recs)
    if total < 10:
        return None
    best = None
    for thr in _candidate_thresholds(vals):
        for side in ("below", "above"):
            below, above = _side_masks(recs, signal, thr)
            zone = below if side == "below" else above
            purity, n = _purity(recs, zone)
            if n < 5 or purity < TRUST_MIN_PURITY:
                continue
            coverage = n / total
            key = (round(coverage, 4), round(purity, 4))
            if best is None or key > best[0]:
                best = (key, {"signal": signal, "threshold": round(thr, 4),
                              "trust_when": side, "coverage": round(coverage, 3),
                              "purity": round(purity, 3), "n_in_zone": n})
    return best[1] if best else None


def evaluate_rule(recs, rule, kind):
    """Score a fitted rule on records it was not fitted to."""
    if not rule:
        return None
    sig, thr = rule["signal"], rule["threshold"]
    below, above = _side_masks(recs, sig, thr)
    n_fail = sum(1 for r in recs if not r["ok"])
    n_ok = sum(1 for r in recs if r["ok"])
    if kind == "bail":
        flagged = below if rule["flag_when"] == "below" else above
        if not n_fail or not n_ok:
            return None
        caught = sum(1 for i in flagged if not recs[i]["ok"])
        ff = sum(1 for i in flagged if recs[i]["ok"])
        return {"recall": round(caught / n_fail, 3),
                "fp_rate": round(ff / n_ok, 3),
                "balanced_accuracy": round(
                    ((caught / n_fail) + (1 - ff / n_ok)) / 2, 3)}
    zone = below if rule["trust_when"] == "below" else above
    purity, n = _purity(recs, zone)
    return {"coverage": round(n / len(recs), 3) if recs else 0,
            "purity": round(purity, 3), "n_in_zone": n}


def fit_two_sided(recs, signal):
    """One signal, two ordered cut points: trust zone, bail zone, band between.

    Fitted jointly, because fitting the two sides independently produces
    overlapping zones -- a value that is simultaneously "ship untested" and
    "regenerate". The cut points must be ordered by construction."""
    vals = [r["entropy"][signal] for r in recs if signal in r["entropy"]]
    thrs = _candidate_thresholds(vals)
    if len(thrs) < 2 or len(recs) < 20:
        return None
    n_fail = sum(1 for r in recs if not r["ok"])
    if n_fail < 3:
        return None

    # Which side is "good" for this signal, from the data.
    ok_v = [r["entropy"][signal] for r in recs if r["ok"] and signal in r["entropy"]]
    bad_v = [r["entropy"][signal] for r in recs if not r["ok"] and signal in r["entropy"]]
    if not ok_v or not bad_v:
        return None
    good_is_high = (sum(ok_v) / len(ok_v)) > (sum(bad_v) / len(bad_v))

    best = None
    for i, t_lo in enumerate(thrs):
        for t_hi in thrs[i:]:
            if good_is_high:
                bail = [j for j, r in enumerate(recs)
                        if r["entropy"].get(signal) is not None
                        and r["entropy"][signal] <= t_lo]
                trust = [j for j, r in enumerate(recs)
                         if r["entropy"].get(signal) is not None
                         and r["entropy"][signal] > t_hi]
            else:
                bail = [j for j, r in enumerate(recs)
                        if r["entropy"].get(signal) is not None
                        and r["entropy"][signal] > t_hi]
                trust = [j for j, r in enumerate(recs)
                         if r["entropy"].get(signal) is not None
                         and r["entropy"][signal] <= t_lo]
            purity, n_trust = _purity(recs, trust)
            if n_trust < 5 or purity < TRUST_MIN_PURITY:
                continue
            caught = sum(1 for j in bail if not recs[j]["ok"])
            if not bail:
                continue
            bail_precision = caught / len(bail)
            recall = caught / n_fail
            band = len(recs) - n_trust - len(bail)
            # Value: work skipped plus failures caught, minus the band that
            # still has to be tested.
            score = (n_trust / len(recs)) + recall
            key = (round(score, 4), -band)
            if best is None or key > best[0]:
                best = (key, {
                    "signal": signal,
                    "good_is_high": good_is_high,
                    "trust_threshold": round(t_hi, 4),
                    "bail_threshold": round(t_lo, 4),
                    "trust_coverage": round(n_trust / len(recs), 3),
                    "trust_purity": round(purity, 3),
                    "bail_recall": round(recall, 3),
                    "bail_precision": round(bail_precision, 3),
                    "band_share": round(band / len(recs), 3),
                })
    return best[1] if best else None


def evaluate_two_sided(recs, rule):
    if not rule:
        return None
    sig = rule["signal"]
    hi, lo = rule["trust_threshold"], rule["bail_threshold"]
    vals = {i: r["entropy"].get(sig) for i, r in enumerate(recs)}
    if rule["good_is_high"]:
        trust = [i for i, v in vals.items() if v is not None and v > hi]
        bail = [i for i, v in vals.items() if v is not None and v <= lo]
    else:
        trust = [i for i, v in vals.items() if v is not None and v <= lo]
        bail = [i for i, v in vals.items() if v is not None and v > hi]
    n_fail = sum(1 for r in recs if not r["ok"])
    purity, n_trust = _purity(recs, trust)
    caught = sum(1 for i in bail if not recs[i]["ok"])
    band = len(recs) - n_trust - len(bail)
    return {
        "trust_coverage": round(n_trust / len(recs), 3) if recs else 0,
        "trust_purity": round(purity, 3),
        "bail_recall": round(caught / n_fail, 3) if n_fail else 0,
        "band_share": round(band / len(recs), 3) if recs else 0,
    }


def recommend_rules(probe_results, candidates, folds=5, seed=20260904):
    """For this model: which rule to use, how, and what it costs.

    Every threshold is fitted inside cross-validation folds and scored on
    records that fold never saw. The reported numbers are what the rule does on
    unseen output from this model, not what it does on the data it was fitted
    to."""
    recs = merged_entropy(probe_results)
    if len(recs) < 20:
        return {"ran": False, "reason": f"only {len(recs)} unique generations"}

    import random as _random
    fails = [i for i, r in enumerate(recs) if not r["ok"]]
    oks = [i for i, r in enumerate(recs) if r["ok"]]
    if len(fails) < 8 or len(oks) < 8:
        return {"ran": False,
                "reason": (f"needs 8+ of each outcome to fit and validate a "
                           f"rule ({len(fails)} failures, {len(oks)} correct)")}
    rng = _random.Random(seed)
    fs, os_ = list(fails), list(oks)
    rng.shuffle(fs)
    rng.shuffle(os_)
    fold_of = {}
    for j, i in enumerate(fs):
        fold_of[i] = j % folds
    for j, i in enumerate(os_):
        fold_of[i] = j % folds

    out = {}
    for kind, fitter in (("bail", fit_bail_rule), ("trust", fit_trust_rule)):
        scores, chosen = [], []
        for f in range(folds):
            tr = [recs[i] for i in range(len(recs)) if fold_of[i] != f]
            te = [recs[i] for i in range(len(recs)) if fold_of[i] == f]
            best_rule, best_key = None, None
            for sig in candidates:
                r = fitter(tr, sig)
                if not r:
                    continue
                key = (r["recall"] if kind == "bail" else r["coverage"])
                if best_key is None or key > best_key:
                    best_key, best_rule = key, r
            if not best_rule:
                continue
            ev = evaluate_rule(te, best_rule, kind)
            if ev:
                scores.append(ev)
                chosen.append(best_rule["signal"])
        if not scores:
            out[kind] = {"available": False,
                         "reason": "no threshold met the requirement in any fold"}
            continue
        from collections import Counter
        picks = Counter(chosen)
        keys = scores[0].keys()
        avg = {k: round(sum(s[k] for s in scores) / len(scores), 3) for k in keys}
        # Final rule fitted on everything, using the most consistently chosen signal.
        top_sig = picks.most_common(1)[0][0]
        final = fitter(recs, top_sig)
        out[kind] = {
            "available": True,
            "signal": top_sig,
            "signal_chosen_in_folds": picks[top_sig],
            "of_folds": len(scores),
            "cross_validated": avg,
            "rule": final,
        }

    # Two-sided: fitted jointly so the zones cannot overlap.
    ts_scores, ts_sigs = [], []
    for f in range(folds):
        tr = [recs[i] for i in range(len(recs)) if fold_of[i] != f]
        te = [recs[i] for i in range(len(recs)) if fold_of[i] == f]
        best_r, best_k = None, None
        for sig in candidates:
            r = fit_two_sided(tr, sig)
            if not r:
                continue
            k = r["trust_coverage"] + r["bail_recall"]
            if best_k is None or k > best_k:
                best_k, best_r = k, r
        if not best_r:
            continue
        ev = evaluate_two_sided(te, best_r)
        if ev:
            ts_scores.append(ev)
            ts_sigs.append(best_r["signal"])
    if ts_scores:
        from collections import Counter as _C
        picks = _C(ts_sigs)
        top = picks.most_common(1)[0][0]
        keys = ts_scores[0].keys()
        avg = {k: round(sum(x[k] for x in ts_scores) / len(ts_scores), 3)
               for k in keys}
        out["two_sided"] = {
            "available": True,
            "signal": top,
            "signal_chosen_in_folds": picks[top],
            "of_folds": len(ts_scores),
            "cross_validated": avg,
            "rule": fit_two_sided(recs, top),
            "note": ("Ship the trust zone untested, regenerate the bail zone, "
                     "test the band between them. Both cut points come from "
                     "one fit on one signal, ordered so the zones cannot "
                     "overlap. The band is what the signal cannot decide -- "
                     "the honest residue, not a gap in the analysis."),
        }
    else:
        out["two_sided"] = {"available": False,
                            "reason": "no ordered pair of cut points met both "
                                      "the trust-purity and bail requirements"}
    for kind in ("bail", "trust", "two_sided"):
        blk = out.get(kind) or {}
        if blk.get("available") and blk.get("rule"):
            blk["economics"] = compute_savings(
                recs, kind, blk["rule"], blk.get("cross_validated", {}))
            blk["availability"] = signal_availability(blk["rule"]["signal"])

    # Rank candidates by tokens saved, not by accuracy. A weaker signal
    # readable at token 10 beats a stronger one that arrives at the end.
    best_econ, best_net = None, None
    for kind in ("bail", "two_sided"):
        blk = out.get(kind) or {}
        econ = (blk.get("economics") or {}).get("bail")
        if econ and (best_net is None or econ["net_tokens_per_1000"] > best_net):
            best_net = econ["net_tokens_per_1000"]
            best_econ = kind
    out["best_for_compute"] = best_econ
    out["ran"] = True
    out["n_unique_generations"] = len(recs)
    out["n_failures"] = len(fails)
    out["note"] = (
        "Every threshold was fitted inside cross-validation folds and scored on "
        "records that fold never saw. `cross_validated` is what the rule does "
        "on unseen output from this model. `rule` is the same procedure fitted "
        "to all the data, for use."
    )
    return out


# ─── Signal combination: which SET of signals covers the most failures ──────
# The single best statistic is rarely the whole story. Different failures can
# carry different signatures -- one generation opens over-confident, another
# oscillates late -- so a set of signals can catch failures no single one does.
# This is the same greedy set-cover the intervention layer already uses, run
# over detection rules instead of repair strategies.
#
# Two things make this dangerous and are handled explicitly:
#   1. Greedy selection over ~40 candidates on ~30 failures overfits badly.
#      Selection therefore happens inside cross-validation folds, and the
#      reported numbers come from folds the selection never saw.
#   2. A union of OR-ed rules trivially reaches 100% recall by flagging
#      everything. Every step reports what it costs in false flags, and a step
#      that buys recall only by flagging correct work is refused.

MAX_COMBO = 4               # more than this cannot be honestly fitted at these n
MIN_NEW_FAILURES = 2        # a step must catch at least this many new failures
MAX_FP_RATE = 0.40          # and must not push the false-flag rate past this


def _rule_from_train(train, signal):
    """Fit one threshold rule for `signal` on training records.

    Returns (threshold, direction) or None. Direction is taken from the
    training data, never assumed."""
    ok = [r["entropy"][signal] for r in train if r["ok"] and signal in r["entropy"]]
    bad = [r["entropy"][signal] for r in train
           if not r["ok"] and signal in r["entropy"]]
    if len(ok) < 3 or len(bad) < 3:
        return None
    d = cohens_d(ok, bad)
    if d == 0.0:
        return None
    # d > 0 means the statistic runs higher on CORRECT output, so LOW values
    # are the suspicious ones.
    direction = "high=good" if d > 0 else "high=bad"
    thr, _score = fit_threshold(ok, bad, direction)
    if thr is None:
        return None
    return (thr, direction)


def _flags(records, signal, rule):
    """Which records this rule flags as suspect. Returns a set of indices."""
    thr, direction = rule
    out = set()
    for i, r in enumerate(records):
        v = r["entropy"].get(signal)
        if v is None:
            continue
        suspect = (v > thr) if direction == "high=bad" else (v < thr)
        if suspect:
            out.add(i)
    return out


def _combo_stats(records, combo):
    """Recall on failures and false-flag rate on correct output, for a combo."""
    n = len(records)
    fails = {i for i, r in enumerate(records) if not r["ok"]}
    oks = {i for i, r in enumerate(records) if r["ok"]}
    flagged = set()
    for signal, rule in combo:
        flagged |= _flags(records, signal, rule)
    caught = flagged & fails
    false_flags = flagged & oks
    recall = len(caught) / len(fails) if fails else 0.0
    fp_rate = len(false_flags) / len(oks) if oks else 0.0
    return {
        "n_failures": len(fails),
        "caught": len(caught),
        "recall": round(recall, 3),
        "false_flags": len(false_flags),
        "n_correct": len(oks),
        "fp_rate": round(fp_rate, 3),
        "balanced_accuracy": round((recall + (1 - fp_rate)) / 2, 3),
    }


def build_combination(train, candidates, max_signals=MAX_COMBO):
    """Greedy set cover over failures, on training records only.

    Each step takes the signal that catches the most failures not already
    caught, and is refused if it does not clear the marginal-gain floor or if
    it pushes the false-flag rate past the budget."""
    fails = {i for i, r in enumerate(train) if not r["ok"]}
    oks = {i for i, r in enumerate(train) if r["ok"]}
    if len(fails) < 6 or len(oks) < 6:
        return []

    rules = {}
    for sig in candidates:
        rule = _rule_from_train(train, sig)
        if rule:
            rules[sig] = rule

    combo, covered, flagged_ok = [], set(), set()
    while len(combo) < max_signals:
        best = None
        for sig, rule in rules.items():
            if any(sig == c[0] for c in combo):
                continue
            f = _flags(train, sig, rule)
            new = (f & fails) - covered
            if len(new) < MIN_NEW_FAILURES:
                continue
            fp_after = (flagged_ok | (f & oks))
            if len(fp_after) / len(oks) > MAX_FP_RATE:
                continue
            # Rank by new failures caught, breaking ties by fewest new false flags.
            key = (len(new), -len((f & oks) - flagged_ok))
            if best is None or key > best[0]:
                best = (key, sig, rule, new, f & oks)
        if best is None:
            break
        _key, sig, rule, new, fps = best
        combo.append((sig, rule))
        covered |= new
        flagged_ok |= fps
    return combo


# 40 shuffles puts the empirical-p floor at 1/41 = 0.024, which leaves real
# headroom below the 0.05 gate. At 20 the floor is 0.048 and beating every
# shuffle passes automatically -- the gate would be a formality.
NULL_SHUFFLES = 40


def _null_distribution(recs, candidates, folds, seed, n_shuffles=NULL_SHUFFLES):
    """Re-run the whole selection procedure on shuffled pass/fail labels.

    Greedy selection over many candidates can find structure in anything, and
    cross-validation alone does not prove it hasn't: CV shows the *procedure*
    generalises, not that there was a pattern to find. Shuffling the labels
    destroys any real relationship while leaving every other property of the
    data intact. If shuffled labels score as well as real ones, the number
    means nothing."""
    import random as _random
    out = []
    for t in range(n_shuffles):
        rng = _random.Random(seed + 1000 + t)
        labels = [r["ok"] for r in recs]
        rng.shuffle(labels)
        shuffled = [dict(r, ok=l) for r, l in zip(recs, labels)]
        res = _coverage_core(shuffled, candidates, folds, seed, with_null=False)
        if res.get("ran") and res.get("cv_balanced_accuracy") is not None:
            out.append(res["cv_balanced_accuracy"])
    return out


def coverage_analysis(probe_results, candidates, folds=5, seed=20260904):
    return _coverage_core(probe_results, candidates, folds, seed, with_null=True)


def _coverage_core(probe_results, candidates, folds=5, seed=20260904,
                   with_null=True):
    """Cross-validated estimate of what a fitted combination actually achieves.

    The combination is rebuilt from scratch inside every fold, so the reported
    recall and false-flag rate come from records that played no part in
    choosing or fitting it. A final combination fitted on all data is returned
    for use, with the CV numbers as its honest performance estimate."""
    import random as _random
    recs = merged_entropy(probe_results)
    fails = [i for i, r in enumerate(recs) if not r["ok"]]
    oks = [i for i, r in enumerate(recs) if r["ok"]]
    if len(fails) < 12 or len(oks) < 12:
        return {
            "ran": False,
            "reason": (f"needs ~12+ failures to cross-validate a combination "
                       f"({len(fails)} present). Raise --repeats."),
        }

    rng = _random.Random(seed)
    fs, os_ = list(fails), list(oks)
    rng.shuffle(fs)
    rng.shuffle(os_)
    fold_of = {}
    for j, i in enumerate(fs):
        fold_of[i] = j % folds
    for j, i in enumerate(os_):
        fold_of[i] = j % folds

    per_fold, sizes = [], []
    for f in range(folds):
        tr = [recs[i] for i in range(len(recs)) if fold_of[i] != f]
        te = [recs[i] for i in range(len(recs)) if fold_of[i] == f]
        combo = build_combination(tr, candidates)
        if not combo:
            continue
        st_ = _combo_stats(te, combo)
        if st_["n_failures"] == 0 or st_["n_correct"] == 0:
            continue
        per_fold.append({
            "signals": [c[0] for c in combo],
            "recall": st_["recall"],
            "fp_rate": st_["fp_rate"],
            "balanced_accuracy": st_["balanced_accuracy"],
        })
        sizes.append(len(combo))

    if not per_fold:
        return {"ran": False,
                "reason": "no combination cleared the marginal-gain floor in "
                          "any fold -- no set of signals covers this model's "
                          "failures better than chance."}

    def _mean(key):
        return round(sum(p[key] for p in per_fold) / len(per_fold), 3)

    final = build_combination(recs, candidates)
    final_stats = _combo_stats(recs, final) if final else None

    # How often each signal was chosen across folds -- a signal picked in one
    # fold of five is a fitting artefact, not part of this model's pattern.
    from collections import Counter
    picked = Counter(s for p in per_fold for s in p["signals"])

    result = {
        "ran": True,
        "folds": len(per_fold),
        "cv_recall": _mean("recall"),
        "cv_fp_rate": _mean("fp_rate"),
        "cv_balanced_accuracy": _mean("balanced_accuracy"),
        "mean_combo_size": round(sum(sizes) / len(sizes), 1),
        "signal_stability": [
            {"signal": s, "chosen_in_folds": c, "of": len(per_fold)}
            for s, c in picked.most_common()
        ],
        "final_combination": [
            {"signal": sig, "threshold": round(rule[0], 4),
             "direction": rule[1], "flag_when":
             ("above" if rule[1] == "high=bad" else "below")}
            for sig, rule in final
        ],
        "final_fit_stats": final_stats,
        "note": (
            "cv_* numbers are the honest estimate: the combination was rebuilt "
            "from scratch in each fold and scored on records that fold never "
            "saw. final_fit_stats describes the shipped combination measured on "
            "all the data it was fitted to, so it is optimistic by "
            "construction -- quote the cv numbers. A signal chosen in only one "
            "or two folds is a fitting artefact, not part of this model's "
            "pattern; signal_stability shows which held up."
        ),
    }

    if with_null:
        nulls = _null_distribution(recs, candidates, folds, seed)
        if nulls:
            nulls.sort()
            real = result["cv_balanced_accuracy"]
            beat = sum(1 for x in nulls if x >= real)
            p = (beat + 1) / (len(nulls) + 1)
            result["null_test"] = {
                "shuffles": len(nulls),
                "null_median_balanced_accuracy": round(
                    nulls[len(nulls) // 2], 3),
                "null_max_balanced_accuracy": round(nulls[-1], 3),
                "real_balanced_accuracy": real,
                "beats_n_shuffles": len(nulls) - beat,
                "empirical_p": round(p, 4),
                "usable": bool(p < 0.05 and real >= 0.60),
                "note": (
                    f"The entire selection procedure was re-run on "
                    f"{len(nulls)} label shuffles. Shuffled labels landing at "
                    f"~0.5 means the procedure is not manufacturing structure. "
                    f"empirical_p has a floor of 1/{len(nulls) + 1} = "
                    f"{1 / (len(nulls) + 1):.3f} -- it cannot report smaller "
                    f"than that no matter how strong the effect."
                ),
            }
            if not result["null_test"]["usable"]:
                result["final_combination"] = []
                result["verdict"] = (
                    "No usable combination: the score did not clear the "
                    "label-shuffle null. Nothing is shipped.")
    return result


def scan_signals(probe_results):
    """Test every numeric entropy statistic, then correct for having tested
    them all. Returns (scan_table, best, structural_best): the table, the best
    surviving gating signal (or None), and the best surviving structural/
    behavioral signal reported for transparency (never used as the gate)."""
    usable = [r for r in probe_results
              if r.get("entropy", {}).get("n_semantic", 0) > 5]
    if len(usable) < 6:
        return [], None, None

    # Merge the recorded statistics with the derived shape features, so both
    # are tested together and the correction accounts for all of them.
    merged = []
    for r in usable:
        e = dict(r["entropy"])
        e.update(shape_features(r["entropy"]))
        merged.append({"ok": r["ok"], "entropy": e})
    usable = merged

    keys = sorted(k for k, v in usable[0]["entropy"].items()
                  if isinstance(v, (int, float)) and not isinstance(v, bool))
    rows = []
    for k in keys:
        ok = [r["entropy"][k] for r in usable if r["ok"] and k in r["entropy"]]
        fail = [r["entropy"][k] for r in usable if not r["ok"] and k in r["entropy"]]
        if len(ok) < 3 or len(fail) < 3:
            continue
        d = cohens_d(ok, fail)
        if d == 0.0:
            continue
        rows.append({
            "signal": k,
            "cohens_d": round(d, 3),
            "direction": "high=good" if d > 0 else "high=bad",
            "p_raw": round(permutation_p(ok, fail), 4),
            "n_ok": len(ok),
            "n_fail": len(fail),
        })
    if not rows:
        return [], None, None

    # Pre-registration. Deriving a feature after seeing the data and then
    # testing it on that same data is not something a multiple-comparison
    # correction fixes -- the correction covers the tests you ran, not the
    # ones your choice of features was informed by. Setting
    # CALIBRATION_KIT_PREREGISTER to a comma-separated list restricts this run
    # to those signals only, so a confirmation run is a confirmation and not a
    # second search.
    prereg = os.environ.get("CALIBRATION_KIT_PREREGISTER", "").strip()
    if prereg:
        wanted = {x.strip() for x in prereg.split(",") if x.strip()}
        kept = [r for r in rows if r["signal"] in wanted]
        if kept:
            missing = wanted - {r["signal"] for r in kept}
            print(f"  Pre-registered scan: testing only "
                  f"{', '.join(sorted(x['signal'] for x in kept))}"
                  + (f" (not found: {', '.join(sorted(missing))})" if missing else ""),
                  flush=True)
            rows = kept
        else:
            print(f"  WARNING: CALIBRATION_KIT_PREREGISTER named no signal this "
                  f"run produced -- ignoring it and scanning everything.",
                  flush=True)

    adj, survives = benjamini_hochberg([r["p_raw"] for r in rows])
    for r, a, sv in zip(rows, adj, survives):
        r["p_adjusted"] = round(a, 4)
        r["survives_correction"] = bool(sv)
        r["nominally_significant"] = r["p_raw"] < ALPHA
    rows.sort(key=lambda r: r["p_raw"])
    winners = [r for r in rows
               if r["survives_correction"] and abs(r["cohens_d"]) >= 0.2]
    # Structural/behavioral signals are reported separately and are never the
    # selected gate -- see NON_ENTROPY_BEHAVIORAL for why.
    entropy_winners = [r for r in winners
                       if r["signal"] not in NON_ENTROPY_BEHAVIORAL]
    structural_winners = [r for r in winners
                          if r["signal"] in NON_ENTROPY_BEHAVIORAL]
    best = (max(entropy_winners, key=lambda r: abs(r["cohens_d"]))
            if entropy_winners else None)
    structural_best = (max(structural_winners, key=lambda r: abs(r["cohens_d"]))
                       if structural_winners else None)
    return rows, best, structural_best


def _wrap(text, width):
    words, out, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        out.append(cur)
    return out


# ─── Signal-based failure pattern routing ─────────────────────────────────────

def _signal_failure_routing(probe_results, intervention_results, st, ed):
    """Cluster failures by signal profile and recommend interventions per cluster.

    This is the pre-test routing layer. Unlike error_type_effectiveness
    (which needs test results), this uses signals available right after
    generation to predict the failure mode and recommend which intervention
    to try first.

    Returns a dict with:
      - clusters: list of failure clusters, each with signal profile,
        dominant error types, count, and per-intervention recovery rates
      - routing_rules: list of "if signal matches cluster X, try Y first"
      - note: honest caveat about sample size and validation
    """
    import statistics as _stats

    failed = [r for r in probe_results if not r.get("ok")]
    if len(failed) < 5:
        return {"ran": False, "reason": "too few failures (<5) for pattern routing",
                "clusters": [], "routing_rules": []}

    # ── Step 1: Identify the best signal for splitting failures into clusters ──
    # We test the selected signal plus a few structural candidates.
    candidate_signals = []
    sig_name = st.get("signal") or "max_entropy"
    if sig_name:
        candidate_signals.append(sig_name)
    # Add structural signals that often distinguish failure modes
    for s in ["think_frac", "think_boundary", "n_tokens", "max_entropy",
              "tail_entropy", "mean_entropy", "plateau_start_quartile"]:
        if s not in candidate_signals:
            candidate_signals.append(s)

    # For each candidate, check if it splits failures into 2+ groups
    # with different error-type compositions
    best_split_signal = None
    best_split_score = 0
    best_split_threshold = None
    best_split_clusters = None

    for sig in candidate_signals:
        vals = []
        for r in failed:
            v = r.get("entropy", {}).get(sig)
            if v is not None and isinstance(v, (int, float)):
                vals.append((v, r))

        if len(vals) < 5:
            continue

        # Generate candidate thresholds: median, mean, and midpoint
        # (midpoint handles bimodal signals like think_frac where values
        # cluster at 0.0 and ~0.95 — the median would be 0.0 and split
        # nothing, but 0.5 splits the two modes cleanly)
        sorted_vals = sorted(vals, key=lambda x: x[0])
        median = sorted_vals[len(sorted_vals) // 2][0]
        mean_val = sum(v for v, _ in vals) / len(vals)
        vmin = sorted_vals[0][0]
        vmax = sorted_vals[-1][0]
        midpoint = (vmin + vmax) / 2

        # Also try the calibrated threshold if this is the selected signal
        # Order matters: prefer midpoint for bimodal signals (gives a more
        # readable threshold than 0.0), then calibrated threshold, then mean
        thresholds = [midpoint, mean_val, median]
        if sig == sig_name and st.get("threshold") is not None:
            thresholds.append(st["threshold"])

        for threshold in thresholds:
            below = [r for v, r in vals if v <= threshold]
            above = [r for v, r in vals if v > threshold]

            if len(below) < 2 or len(above) < 2:
                continue

            # Score: how different are the error-type distributions?
            from collections import Counter
            et_below = Counter(r.get("error_type", "unknown") for r in below)
            et_above = Counter(r.get("error_type", "unknown") for r in above)

            # Simple separation score: sum of |p_below - p_above| for each error type
            all_types = set(et_below.keys()) | set(et_above.keys())
            sep = 0
            for et in all_types:
                p_below = et_below.get(et, 0) / len(below)
                p_above = et_above.get(et, 0) / len(above)
                sep += abs(p_below - p_above)

            # All signals tested equally — no preference for the calibrated
            # signal. The best splitter depends on the model: think_frac for
            # Qwen3-8B thinking, n_tokens or plateau_start_quartile for others.
            if sep > best_split_score:
                best_split_score = sep
                best_split_signal = sig
                best_split_threshold = threshold
                best_split_clusters = (below, above)

    if best_split_score < 0.5 or best_split_signal is None:
        return {"ran": False,
                "reason": "no signal splits failures into distinct error-type groups",
                "clusters": [], "routing_rules": [],
                "best_split_signal": best_split_signal,
                "best_split_score": round(best_split_score, 3)}

    # ── Step 2: Build cluster profiles ────────────────────────────────────────
    below, above = best_split_clusters

    # Figure out which side is which (label them by dominant error type)
    def cluster_profile(members, label):
        from collections import Counter
        et_counts = Counter(r.get("error_type", "unknown") for r in members)
        dominant = et_counts.most_common(3)

        # Signal stats for this cluster
        sig_vals = [r.get("entropy", {}).get(best_split_signal, 0) for r in members]
        sig_mean = sum(sig_vals) / len(sig_vals) if sig_vals else 0

        # Recovery rates per intervention
        task_ids = set(r.get("task_id") for r in members)
        interv_stats = defaultdict(lambda: {"attempted": 0, "recovered": 0})
        for r in intervention_results:
            if r.get("task_id") in task_ids:
                inv = r.get("intervention", "?")
                interv_stats[inv]["attempted"] += 1
                if r.get("recovered"):
                    interv_stats[inv]["recovered"] += 1

        # Sort interventions by recovery rate
        interv_ranked = []
        for inv, stats in interv_stats.items():
            if stats["attempted"] > 0:
                rate = stats["recovered"] / stats["attempted"]
                interv_ranked.append({
                    "intervention": inv,
                    "recovered": stats["recovered"],
                    "attempted": stats["attempted"],
                    "rate": round(rate, 2),
                })
        interv_ranked.sort(key=lambda x: -x["rate"])

        # Best intervention
        best_interv = interv_ranked[0] if interv_ranked else None

        return {
            "label": label,
            "count": len(members),
            "signal_range": [round(min(sig_vals), 3), round(max(sig_vals), 3)] if sig_vals else [0, 0],
            "signal_mean": round(sig_mean, 3),
            "dominant_error_types": [{"type": et, "count": c} for et, c in dominant],
            "intervention_ranking": interv_ranked,
            "best_intervention": best_interv,
            "recovery_rate": round(
                sum(1 for r in members if any(
                    ir.get("task_id") == r.get("task_id") and ir.get("recovered")
                    for ir in intervention_results
                )) / len(members), 2),
        }

    # Determine which cluster is "low signal" vs "high signal"
    below_mean = sum(r.get("entropy", {}).get(best_split_signal, 0) for r in below) / len(below)
    above_mean = sum(r.get("entropy", {}).get(best_split_signal, 0) for r in above) / len(above)

    low_cluster = cluster_profile(below, "low_signal" if below_mean < above_mean else "high_signal")
    high_cluster = cluster_profile(above, "high_signal" if below_mean < above_mean else "low_signal")

    # ── Step 3: Build routing rules ───────────────────────────────────────────
    routing_rules = []

    for cluster in [low_cluster, high_cluster]:
        if cluster["best_intervention"] is None:
            continue

        signal_dir = "below" if cluster["label"] == "low_signal" else "above"
        best = cluster["best_intervention"]

        # Determine predicted error types
        predicted_types = [et["type"] for et in cluster["dominant_error_types"]
                          if et["count"] >= max(2, cluster["count"] // 3)]

        rule = {
            "signal": best_split_signal,
            "threshold": round(best_split_threshold, 4),
            "when": f"{best_split_signal} {signal_dir} {round(best_split_threshold, 4)}",
            "predicted_error_types": predicted_types,
            "cluster_size": cluster["count"],
            "recommended_first": best["intervention"],
            "recovery_rate": best["rate"],
            "recovered": best["recovered"],
            "attempted": best["attempted"],
        }
        routing_rules.append(rule)

    # ── Step 4: Honest caveats ────────────────────────────────────────────────
    total_failures = len(failed)
    n_clusters = len(routing_rules)

    # Check if the split is stable: would a different threshold give similar clusters?
    # Simple check: is the separation score high enough?
    stable = best_split_score >= 0.7

    note = (f"Failures split into {n_clusters} clusters on {best_split_signal} "
            f"(separation score {best_split_score:.2f}). "
            f"Each cluster has a different best intervention. "
            f"Based on {total_failures} failures — treat as provisional when any "
            f"cluster has fewer than 5 members.")

    return {
        "ran": True,
        "split_signal": best_split_signal,
        "split_threshold": round(best_split_threshold, 4),
        "separation_score": round(best_split_score, 3),
        "stable": stable,
        "clusters": [low_cluster, high_cluster],
        "routing_rules": routing_rules,
        "note": note,
    }


# ─── Phase 3: Analysis ───────────────────────────────────────────────────────

def phase3_analyze(probe_results, intervention_results, model_label):
    """Analyze the data and produce the model profile."""
    # Every statistic below is computed on UNIQUE generations. Repeats of a
    # deterministic model are copies, not samples, and counting them as
    # observations inflates everything.
    _all_rows = list(probe_results)
    probe_results, _dedup = deduplicate_probes(probe_results)
    if _dedup["deterministic"]:
        print(f"\n  WARNING: {_dedup['n_probe_rows']} probe runs produced only "
              f"{_dedup['n_unique_generations']} unique generations "
              f"({_dedup['pseudo_replication_factor']}x duplication). This "
              f"model is decoding deterministically -- most likely temp=0 -- so "
              f"--repeats is producing copies, not samples. All statistics "
              f"below use the {_dedup['n_unique_generations']} unique "
              f"generations. To get more statistical power on this model you "
              f"need more TASKS, not more repeats.\n", flush=True)
    profile = {
        "sampling_independence": _dedup,
        "model_label": model_label,
        "calibration_date": time.strftime("%Y-%m-%d %H:%M"),
        "n_probe_runs": len(probe_results),
        "n_probe_rows_before_dedup": len(_all_rows),
        "n_failures": sum(1 for r in probe_results if not r["ok"]),
        "n_intervention_runs": len(intervention_results),
    }

    # ── 3a: Entropy direction ────────────────────────────────────────────────
    # Does high entropy correlate with failure or success for this model?
    # From the entropy clustering experiment, we know this is MODEL-SPECIFIC:
    #   qwen3-4b-instruct: high entropy = good (STRONG separation)
    #   vibethinker-3b: low entropy = good (moderate separation)
    #   mini-coder-4b: no separation at all
    oks = [r for r in probe_results if r["ok"]]
    fails = [r for r in probe_results if not r["ok"]]
    ok_ents = [r["entropy"]["max_entropy"] for r in oks if r["entropy"]["n_semantic"] > 5]
    fail_ents = [r["entropy"]["max_entropy"] for r in fails if r["entropy"]["n_semantic"] > 5]

    if ok_ents and fail_ents:
        ok_mean = sum(ok_ents) / len(ok_ents)
        fail_mean = sum(fail_ents) / len(fail_ents)
        raw_direction = ("high=bad" if fail_mean > ok_mean
                         else "high=good" if fail_mean < ok_mean else "none")
        # Separation score: how well does the mean separate?
        sep = abs(ok_mean - fail_mean) / max(ok_mean, fail_mean, 0.001)
        p_value = permutation_p(ok_ents, fail_ents)
    else:
        ok_mean = 0
        fail_mean = 0
        raw_direction = "unknown"
        sep = 0
        p_value = 1.0

    # The sign of a difference in means is not a finding. Gate it.
    direction, gate_reason = gate_direction(
        raw_direction, sep, p_value, len(ok_ents), len(fail_ents))

    # "No signal" and "couldn't tell" are different answers. Say which.
    observed_d = cohens_d(ok_ents, fail_ents) if (ok_ents and fail_ents) else 0.0
    mde = min_detectable_effect(len(ok_ents), len(fail_ents))
    n_units = len(probe_results)
    reps_now = max(1, round(n_units / max(len(unified_tasks()), 1)))
    reps_needed = repeats_needed(observed_d, len(fail_ents), n_units, reps_now)
    if direction == "none" and mde is not None and abs(observed_d) < mde:
        power_verdict = "underpowered"
        power_note = (
            f"This run could only reliably detect an effect of d>={mde:.2f}; "
            f"the effect it saw was d={observed_d:+.2f}. That means this run "
            f"cannot tell 'no entropy signal' apart from 'too few failures to "
            f"see one'."
            + (f" Re-running with --repeats {reps_needed} (this run used "
               f"{reps_now}) would give ~80% power on an effect that size."
               if reps_needed and reps_needed <= 20 else
               (f" Confirming an effect this small would take --repeats "
                f"{reps_needed}, which is not a practical run. Treat entropy "
                f"as unusable for this model: even if the effect is real, it "
                f"is too small to route decisions on."
                if reps_needed else
                " The effect is small enough that no practical sample size "
                "would make it actionable."))
        )
    elif direction == "none":
        power_verdict = "adequately powered"
        power_note = (
            f"This run could detect effects of d>={mde:.2f} and saw only "
            f"d={observed_d:+.2f}. Entropy genuinely does not look like a "
            f"usable signal for this model — a real result, not a failed run."
            if mde is not None else "Sample too small to assess power."
        )
    else:
        power_verdict = "signal detected"
        power_note = (f"Observed effect d={observed_d:+.2f}; this run could "
                      f"detect d>={mde:.2f}." if mde is not None else "")

    profile["entropy_direction"] = {
        "direction": direction,
        "raw_direction_before_gating": raw_direction,
        "gate_reason": gate_reason,
        "permutation_p": round(p_value, 4),
        "separation": round(sep, 3),
        "ok_mean_max_entropy": round(ok_mean, 4),
        "fail_mean_max_entropy": round(fail_mean, 4),
        "n_ok_samples": len(ok_ents),
        "n_fail_samples": len(fail_ents),
        "observed_effect_cohens_d": round(observed_d, 3),
        "min_detectable_effect_d": round(mde, 3) if mde is not None else None,
        "power_verdict": power_verdict,
        "power_note": power_note,
        "repeats_used": reps_now,
        "repeats_for_80pct_power": reps_needed,
        "note": (
            "high=bad means high entropy predicts failure -> bail early on "
            "high-entropy generations. high=good means high entropy predicts "
            "success -> verify high-entropy candidates first instead of "
            "bailing. none means entropy is not a usable signal for this "
            "model, which is a real and useful result, not a failed run. "
            "A direction is only reported when the difference survives a "
            f"two-sided permutation test (p<{ALPHA}, {PERM_ITERS} resamples) "
            f"AND exceeds a minimum separation of {MIN_SEPARATION}. "
            "raw_direction_before_gating is the unfiltered sign of the mean "
            "difference; it is recorded for transparency and must not be used "
            "as a finding."
        ),
    }

    # ── 3b: Spike location vs incorrectness ──────────────────────────────────
    # Where in the generation did the max entropy spike occur?
    # Does spike location predict incorrectness?
    ok_spikes = [r["entropy"]["spike_quartile"] for r in oks if r["entropy"]["n_semantic"] > 5]
    fail_spikes = [r["entropy"]["spike_quartile"] for r in fails if r["entropy"]["n_semantic"] > 5]
    ok_spike_pos = [r["entropy"]["spike_relative_pos"] for r in oks if r["entropy"]["n_semantic"] > 5]
    fail_spike_pos = [r["entropy"]["spike_relative_pos"] for r in fails if r["entropy"]["n_semantic"] > 5]

    # ── 3a2: Multi-signal scan, corrected ────────────────────────────────────
    scan_rows, best_signal, structural_best = scan_signals(probe_results)
    n_tested = len(scan_rows)
    nominal_only = [r["signal"] for r in scan_rows
                    if r.get("nominally_significant")
                    and not r.get("survives_correction")]
    # Which SET of signals covers the most failures for this model. Candidates
    # are limited to those showing a non-trivial univariate effect -- combining
    # pure noise sources just buys false flags.
    _cands = [r["signal"] for r in scan_rows
              if abs(r.get("cohens_d", 0)) >= 0.2][:15]
    # Rule-fitting candidates exclude structural/behavioral signals: a combo
    # rule ORs its members' flags, so a blacklisted member would still gate
    # alone inside the combination. Coverage analysis stays descriptive and
    # keeps them.
    _gate_cands = [c for c in _cands if c not in NON_ENTROPY_BEHAVIORAL]
    profile["signal_coverage"] = (coverage_analysis(probe_results, _cands)
                                  if _cands else
                                  {"ran": False,
                                   "reason": "no candidate showed an effect "
                                             "worth combining (|d| >= 0.2)."})

    profile["holdout_validation"] = holdout_validate(probe_results)
    profile["task_holdout_validation"] = task_holdout_validate(
        probe_results, overall_best=best_signal)
    profile["rule_recommendation"] = (recommend_rules(probe_results, _gate_cands)
                                      if _gate_cands else
                                      {"ran": False,
                                       "reason": "no candidate signal"})
    profile["signal_scan"] = {
        "n_signals_tested": n_tested,
        "preregistered": os.environ.get("CALIBRATION_KIT_PREREGISTER", "") or None,
        "alpha": ALPHA,
        "correction": "Benjamini-Hochberg FDR",
        "best_surviving_signal": best_signal,
        "structural_best": structural_best,
        "structural_note": (
            "A structural/behavioral signal "
            f"({structural_best['signal']}, "
            f"d={structural_best['cohens_d']:+.3f}, "
            f"p_adj={structural_best['p_adjusted']:.4f}) separated pass from "
            "fail at least as strongly as any entropy signal. It is reported "
            "for transparency but is never shipped as the sole gate — "
            "length/thinking-budget signals can reflect task shape or "
            "pipeline artifacts rather than wrongness."
            if structural_best else None
        ),
        "nominally_significant_but_not_surviving": nominal_only,
        "signals": scan_rows,
        "note": (
            f"{n_tested} candidate entropy statistics were tested against the "
            "same pass/fail data, so raw p-values are corrected for multiple "
            "comparisons (Benjamini-Hochberg). A signal is only reported as "
            "usable if its corrected p clears alpha AND |d| >= 0.2. Signals "
            "listed in nominally_significant_but_not_surviving cleared p<0.05 "
            "on their own but not after correction — with this many tests, "
            "that is the expected behaviour of noise, not a lead. They are "
            "candidates for a pre-registered test on a fresh run, never "
            "findings."
        ),
    }

    profile["spike_location"] = {
        "ok_spike_quartiles": ok_spikes,
        "fail_spike_quartiles": fail_spikes,
        "ok_mean_spike_pos": round(sum(ok_spike_pos) / len(ok_spike_pos), 3) if ok_spike_pos else None,
        "fail_mean_spike_pos": round(sum(fail_spike_pos) / len(fail_spike_pos), 3) if fail_spike_pos else None,
        "ok_quartile_entropies": [r["entropy"]["quartile_entropies"] for r in oks if r["entropy"]["n_semantic"] > 5][:10],
        "fail_quartile_entropies": [r["entropy"]["quartile_entropies"] for r in fails if r["entropy"]["n_semantic"] > 5][:10],
        "note": (
            "spike_quartile: 0=head(early), 3=tail(late). "
            "If fail spikes cluster in a different quartile than ok spikes, "
            "spike location is a useful incorrectness predictor for this model."
        ),
    }

    # ── 3c: Spike threshold calibration ──────────────────────────────────────
    # Find the threshold that best separates ok from fail.
    # Only meaningful if 3a found a direction that survived gating — a
    # threshold fitted to a non-signal is a threshold fitted to noise, and
    # shipping one is how a buyer ends up acting on nothing.
    # If the corrected scan found a usable signal, the rule should be built on
    # THAT signal -- fitting a threshold to max_entropy when max_entropy is not
    # the thing that separates would throw away the finding.
    _hv = profile.get("holdout_validation") or {}
    if (best_signal and _hv.get("ran") and _hv.get("test_balanced_accuracy")
            is not None and _hv.get("test_balanced_accuracy") < 0.55):
        # The search found it; held-out data did not confirm it. Do not ship a
        # gate on that basis -- report it as a lead instead.
        best_signal = None

    if best_signal:
        _m = merged_entropy(probe_results)
        _sig = best_signal["signal"]
        _dir = best_signal["direction"]
        _ok = [r["entropy"][_sig] for r in _m if r["ok"] and _sig in r["entropy"]]
        _bad = [r["entropy"][_sig] for r in _m if not r["ok"] and _sig in r["entropy"]]
        _t, _score = fit_threshold(_ok, _bad, _dir)
        if _t is not None:
            _n = len(_ok) + len(_bad)
            profile["spike_threshold_calibrated"] = {
                "signal": _sig,
                "threshold": round(_t, 4),
                "usable": True,
                "accuracy": round(_score, 3),
                "balanced_accuracy": round(_score, 3),
                "chance_balanced_accuracy": 0.5,
                "raw_accuracy_of_always_guessing_pass": round(
                    max(len(_ok), len(_bad)) / _n, 3) if _n else 0,
                "direction": _dir,
                "cohens_d": best_signal["cohens_d"],
                "p_adjusted": best_signal["p_adjusted"],
                "note": (
                    f"Fitted on {_sig}, the signal that survived correction for "
                    f"{n_tested} tested candidates -- not on max_entropy, which "
                    f"did not separate. balanced_accuracy compares to 0.5."
                ),
            }
        else:
            best_signal = None

    if best_signal:
        pass
    elif direction in ("none", "unknown"):
        profile["spike_threshold_calibrated"] = {
            "signal": "max_entropy",
            "threshold": None,
            "usable": False,
            "accuracy": 0,          # legacy key, kept for older consumers
            "balanced_accuracy": None,
            "chance_balanced_accuracy": 0.5,
            "direction": direction,
            "reason": (
                "No entropy threshold is shipped for this model: "
                + gate_reason
                + ". Fitting a cut point to a difference this size would "
                "produce a number that looks actionable and is not."
            ),
        }
    elif ok_ents and fail_ents:
        all_ents = sorted([(e, True) for e in ok_ents] + [(e, False) for e in fail_ents])
        best_thresh = 0
        best_score = -1
        for i in range(len(all_ents) - 1):
            thresh = (all_ents[i][0] + all_ents[i + 1][0]) / 2
            above = [x for x in all_ents if x[0] > thresh]
            below = [x for x in all_ents if x[0] <= thresh]
            if not above or not below:
                continue
            if direction == "high=bad":
                above_fail = sum(1 for _, f in above if not f) / len(above)
                below_ok = sum(1 for _, f in below if f) / len(below)
                score = (above_fail + below_ok) / 2
            elif direction == "high=good":
                above_ok = sum(1 for _, f in above if f) / len(above)
                below_fail = sum(1 for _, f in below if not f) / len(below)
                score = (above_ok + below_fail) / 2
            else:
                score = 0
            if score > best_score:
                best_score = score
                best_thresh = thresh
        # `score` is BALANCED accuracy — the mean of the two per-class rates —
        # not raw accuracy. Chance is 0.5, not the majority-class rate. Both
        # are reported so the number can't be read as better than it is.
        n_all = len(ok_ents) + len(fail_ents)
        majority = max(len(ok_ents), len(fail_ents)) / n_all if n_all else 0
        profile["spike_threshold_calibrated"] = {
            "threshold": round(best_thresh, 4),
            "usable": True,
            "accuracy": round(best_score, 3),   # legacy key == balanced_accuracy
            "balanced_accuracy": round(best_score, 3),
            "chance_balanced_accuracy": 0.5,
            "raw_accuracy_of_always_guessing_pass": round(majority, 3),
            "direction": direction,
            "note": (
                "balanced_accuracy is the mean of the true-positive and "
                "true-negative rates; compare it to 0.5, not to "
                "raw_accuracy_of_always_guessing_pass. The latter is shown "
                "only because a raw-accuracy number on an imbalanced sample "
                "is easy to misread as skill."
            ),
        }
    else:
        profile["spike_threshold_calibrated"] = {
            "threshold": None,
            "usable": False,
            "accuracy": 0,
            "balanced_accuracy": None,
            "chance_balanced_accuracy": 0.5,
            "direction": direction,
            "note": ("Insufficient data to calibrate a threshold. No value is "
                     "shipped — the previous behaviour of falling back to a "
                     "hardcoded 1.5 handed out an invented number that looked "
                     "measured."),
        }

    # ── 3d: Coverage matrix ──────────────────────────────────────────────────
    # Which interventions recovered which failures?
    # Build: intervention -> set of (task_id, repeat) it recovered
    coverage = defaultdict(set)
    unique_coverage = defaultdict(set)  # failures ONLY this intervention recovered
    total_failures = set()
    for r in intervention_results:
        key = (r["task_id"], r["repeat"])
        total_failures.add(key)
        if r.get("recovered"):
            coverage[r["intervention"]].add(key)

    # Unique coverage: failures recovered by this intervention but no other
    all_recovered = set()
    for s in coverage.values():
        all_recovered |= s
    for interv, recovered in coverage.items():
        unique_coverage[interv] = recovered.copy()
        for other_interv, other_recovered in coverage.items():
            if other_interv != interv:
                unique_coverage[interv] -= other_recovered

    profile["coverage_matrix"] = {
        intervention: {
            "recovered": len(coverage[intervention]),
            "unique_recovered": len(unique_coverage[intervention]),
            "recovered_keys": sorted(list(coverage[intervention])),
            "unique_keys": sorted(list(unique_coverage[intervention])),
        }
        for intervention in INTERVENTIONS
        if intervention in coverage
    }
    profile["total_failures"] = len(total_failures)
    profile["total_recoverable"] = len(all_recovered)

    # ── 3d2: Failure-type mix ────────────────────────────────────────────────
    # A run whose failures are all one type can only teach the kit about that
    # one failure mode — and a model that only fails one way may not expose a
    # robust wrongness signature at all. Surface the mix so a monotone result
    # is visible instead of hiding inside per-type statistics.
    from collections import Counter
    _fail_types = Counter(r.get("error_type", "unknown") for r in probe_results
                          if not r["ok"])
    _n_fail_total = sum(_fail_types.values())
    profile["failure_type_mix"] = {
        "counts": dict(_fail_types.most_common()),
        "all_same_type": (_n_fail_total > 0 and len(_fail_types) == 1),
        "note": (
            f"All {_n_fail_total} failures are '{_fail_types.most_common(1)[0][0]}'. "
            "A model that only fails one way may not reveal a robust "
            "wrongness signature — try more repeats, a higher temperature, "
            "or a task bank that exercises other failure modes."
            if _n_fail_total > 0 and len(_fail_types) == 1 else None
        ),
    }

    # ── 3e: Per-error-type effectiveness ─────────────────────────────────────
    error_type_coverage = defaultdict(lambda: defaultdict(lambda: {"attempted": 0, "recovered": 0}))
    for r in intervention_results:
        etype = r.get("error_type", "unknown")
        interv = r["intervention"]
        error_type_coverage[etype][interv]["attempted"] += 1
        if r.get("recovered"):
            error_type_coverage[etype][interv]["recovered"] += 1

    profile["error_type_effectiveness"] = {
        etype: {
            interv: {
                "recovered": stats["recovered"],
                "attempted": stats["attempted"],
                "rate": round(stats["recovered"] / stats["attempted"], 2) if stats["attempted"] else 0,
            }
            for interv, stats in interventions.items()
        }
        for etype, interventions in error_type_coverage.items()
    }

    # ── 3f: Greedy set cover for optimal intervention order ──────────────────
    # Find the minimum set of interventions that covers the most failures.
    # This is the recommended escalation order.
    remaining = all_recovered.copy()
    order = []
    while remaining:
        best_interv = None
        best_cover = set()
        for interv, recovered in coverage.items():
            if interv in [o[0] for o in order]:
                continue
            cover = recovered & remaining
            if len(cover) > len(best_cover):
                best_interv = interv
                best_cover = cover
        if not best_interv:
            break
        order.append((best_interv, len(best_cover)))
        remaining -= best_cover

    profile["recommended_intervention_order"] = [
        {"intervention": interv, "new_coverage": n} for interv, n in order
    ]

    # ── 3g: Architect spike location vs coder output quality ─────────────────
    # Did the architect's spike location affect the coder's output?
    # This requires matching architect entropy from intervention results
    # with the coder's recovery status.
    arch_spike_vs_coder = []
    for r in intervention_results:
        if r["intervention"].startswith("arch_") and r.get("entropy"):
            arch_spike_vs_coder.append({
                "intervention": r["intervention"],
                "task_id": r["task_id"],
                "recovered": r.get("recovered", False),
                "arch_spike_quartile": r["entropy"].get("spike_quartile", -1),
                "arch_max_entropy": r["entropy"].get("max_entropy", 0),
                "arch_plateau": r["entropy"].get("plateau", False),
            })
    profile["arch_spike_vs_coder_quality"] = arch_spike_vs_coder

    # ── 3h: Temp sweep results ───────────────────────────────────────────────
    # Which retry temps worked best?
    temp_results = defaultdict(lambda: {"attempted": 0, "recovered": 0})
    for r in intervention_results:
        if r["intervention"] == "temp_retry":
            # We don't have the exact temp in the result, but we know it was retry_temps[1]
            temp_results["retry_temp_1"]["attempted"] += 1
            if r.get("recovered"):
                temp_results["retry_temp_1"]["recovered"] += 1
    profile["temp_sweep"] = dict(temp_results)

    # ── 3i: Signal-based failure pattern routing ────────────────────────────
    # Cluster failures by their signal profile (not just error type), then
    # check which intervention works best per cluster. This produces pre-test
    # routing: "if signal X indicates cluster Y, try intervention Z first."
    #
    # Unlike error_type_effectiveness (which requires running tests to know
    # the error type), this uses signals available right after generation to
    # predict the failure mode and recommend an intervention before testing.
    profile["signal_failure_routing"] = _signal_failure_routing(
        probe_results, intervention_results,
        profile.get("spike_threshold_calibrated", {}),
        profile.get("entropy_direction", {}))

    return profile


# ─── Phase 4: Recommendation ─────────────────────────────────────────────────

def phase4_recommend(profile, model_label):
    """Generate human-readable recommendation from the profile."""
    lines = []
    lines.append(f"Calibration Report: {model_label}")
    lines.append("=" * 70)
    lines.append(f"Date: {profile['calibration_date']}")
    si = profile.get("sampling_independence") or {}
    if si.get("deterministic"):
        lines.append("")
        lines.append("!! SAMPLING WARNING")
        lines.append("-" * 40)
        lines.append(f"  {si['n_probe_rows']} probe runs -> only "
                     f"{si['n_unique_generations']} unique generations "
                     f"({si['pseudo_replication_factor']}x duplication).")
        lines.append("  This model decodes deterministically (temp=0), so "
                     "--repeats produces")
        lines.append("  copies rather than samples. Every statistic below uses "
                     "the unique")
        lines.append("  generations only. More repeats will not add power on "
                     "this model --")
        lines.append("  more TASKS will.")
        lines.append("")
    lines.append(f"Probe runs: {profile['n_probe_runs']}  "
                 f"Failures: {profile['n_failures']}  "
                 f"Intervention runs: {profile['n_intervention_runs']}")
    lines.append("")

    # Entropy direction
    ed = profile["entropy_direction"]
    lines.append("ENTROPY DIRECTION")
    lines.append("-" * 40)
    lines.append(f"  Direction: {ed['direction']}")
    if ed.get("gate_reason"):
        lines.append(f"  Basis: {ed['gate_reason']}")
    if ed.get("direction") == "none" and ed.get("raw_direction_before_gating") \
            not in (None, "none", "unknown"):
        lines.append(f"  (Unfiltered sign of the difference was "
                     f"{ed['raw_direction_before_gating']} — reported here for "
                     f"transparency only. It did not survive testing and must "
                     f"not be used as a finding.)")
    lines.append(f"  Separation: {ed['separation']}")
    if ed.get("permutation_p") is not None:
        lines.append(f"  Permutation p: {ed['permutation_p']}")
    if ed.get("power_note"):
        lines.append(f"  Statistical power: {ed.get('power_verdict')}")
        for _ln in _wrap(ed["power_note"], 66):
            lines.append(f"    {_ln}")
    lines.append(f"  OK mean max_entropy: {ed['ok_mean_max_entropy']}")
    lines.append(f"  Fail mean max_entropy: {ed['fail_mean_max_entropy']}")
    lines.append(f"  Samples: {ed['n_ok_samples']} ok, {ed['n_fail_samples']} fail")
    lines.append("")

    # Held-out validation
    hv = profile.get("holdout_validation") or {}
    if hv.get("ran") and hv.get("selected_signal"):
        lines.append("HELD-OUT VALIDATION")
        lines.append("-" * 40)
        lines.append(f"  Split: {hv['n_train']} train "
                     f"({hv['n_train_failures']} failures) / "
                     f"{hv['n_test']} test ({hv['n_test_failures']} failures)")
        lines.append(f"  Selected on train: {hv['selected_signal']} "
                     f"({hv.get('direction')}), threshold "
                     f"{hv.get('threshold_from_train')}")
        lines.append(f"  Balanced accuracy: "
                     f"train {hv.get('train_balanced_accuracy')} -> "
                     f"test {hv.get('test_balanced_accuracy')}  (chance 0.5)")
        if hv.get("n_test_failures", 1) == 0:
            lines.append("  NOTE: the held-out half contained zero actual "
                         "failures — the number above cannot distinguish a "
                         "real signal from luck.")
        lines.append(f"  Verdict: {hv['verdict']}")
        lines.append("")
    elif hv.get("ran"):
        lines.append("HELD-OUT VALIDATION")
        lines.append("-" * 40)
        lines.append(f"  Ran, but: {hv.get('verdict', 'nothing selected')}")
        lines.append("")
    elif hv.get("ran") is False:
        lines.append("HELD-OUT VALIDATION")
        lines.append("-" * 40)
        lines.append(f"  Not run: {hv.get('reason')}")
        lines.append("")

    # Task-level holdout — the "does it apply to new questions" check. The
    # record-level split above cannot answer that: a held-out generation can
    # come from the same task as a training one, so a signal detecting task
    # identity (not wrongness) would pass it.
    thv = profile.get("task_holdout_validation") or {}
    lines.append("TASK-LEVEL HOLDOUT (new-task transfer)")
    lines.append("-" * 40)
    if thv.get("ran") and thv.get("selected_signal"):
        lines.append(f"  Split: {thv['n_fail_tasks']} failing tasks / "
                     f"{thv['n_test_tasks']} tasks held out "
                     f"({thv['n_test_fail_tasks']} of them failing)")
        lines.append(f"  Selected on training tasks: "
                     f"{thv['selected_signal']} ({thv.get('direction')})")
        lines.append(f"  Balanced accuracy: "
                     f"train {thv.get('train_balanced_accuracy')} -> "
                     f"test {thv.get('test_balanced_accuracy')}  "
                     f"(chance 0.5)")
        lines.append(f"  Verdict: {thv['verdict']}")
    elif thv.get("ran") is False:
        lines.append(f"  Not run: {thv.get('reason')}")
    else:
        lines.append("  Nothing selected on the training tasks.")
    tr = thv.get("transfer_estimate")
    if tr:
        lines.append(
            f"  Transfer of the run's selected signal "
            f"({tr['signal']}, {tr['direction']}): "
            f"mean {tr['mean_balanced_accuracy']} balanced accuracy on unseen "
            f"tasks over {tr['n_splits']} task splits "
            f"[{tr['p5']}–{tr['p95']}], above chance in "
            f"{int(tr['frac_above_chance'] * 100)}% of draws.")
    lines.append("")

    # How to use this model's signal
    rr = profile.get("rule_recommendation") or {}
    if rr.get("ran"):
        lines.append("HOW TO USE THIS MODEL'S SIGNAL")
        lines.append("-" * 40)
        lines.append(f"  {rr['n_unique_generations']} unique generations, "
                     f"{rr['n_failures']} failures. One signal, one curve --")
        lines.append("  what changes is where you cut it and what you do with "
                     "each side.")
        lines.append("")
        b = rr.get("bail") or {}
        if b.get("available"):
            cvb = b["cross_validated"]
            r = b["rule"]
            lines.append(f"  CATCH WRONG  ({b['signal']}, chosen in "
                         f"{b['signal_chosen_in_folds']}/{b['of_folds']} folds)")
            lines.append(f"    rule   : regenerate when {r['signal']} "
                         f"{'<=' if r['flag_when'] == 'below' else '>'} "
                         f"{r['threshold']}")
            lines.append(f"    catches: {cvb['recall'] * 100:.0f}% of failures")
            lines.append(f"    costs  : {cvb['fp_rate'] * 100:.0f}% of correct "
                         f"work regenerated needlessly")
        else:
            lines.append(f"  CATCH WRONG  : not available -- "
                         f"{b.get('reason', 'n/a')}")
        lines.append("")
        t = rr.get("trust") or {}
        if t.get("available"):
            cvt = t["cross_validated"]
            r = t["rule"]
            lines.append(f"  TRUST RIGHT  ({t['signal']}, chosen in "
                         f"{t['signal_chosen_in_folds']}/{t['of_folds']} folds)")
            lines.append(f"    rule   : ship untested when {r['signal']} "
                         f"{'<=' if r['trust_when'] == 'below' else '>'} "
                         f"{r['threshold']}")
            lines.append(f"    covers : {cvt['coverage'] * 100:.0f}% of "
                         f"generations")
            lines.append(f"    purity : {cvt['purity'] * 100:.1f}% of those are "
                         f"correct")
        else:
            lines.append(f"  TRUST RIGHT  : not available -- "
                         f"{t.get('reason', 'n/a')}")
        lines.append("")
        ts = rr.get("two_sided") or {}
        if ts.get("available"):
            r = ts["rule"]
            c = ts["cross_validated"]
            sig = r["signal"]
            if r["good_is_high"]:
                trust_s = f"{sig} > {r['trust_threshold']}"
                bail_s = f"{sig} <= {r['bail_threshold']}"
            else:
                trust_s = f"{sig} <= {r['bail_threshold']}"
                bail_s = f"{sig} > {r['trust_threshold']}"
            lines.append(f"  BOTH  ({sig}, chosen in "
                         f"{ts['signal_chosen_in_folds']}/{ts['of_folds']} folds)")
            lines.append(f"    ship untested : {trust_s}")
            lines.append(f"                    {c['trust_coverage'] * 100:.0f}% "
                         f"of output, {c['trust_purity'] * 100:.1f}% correct")
            lines.append(f"    regenerate    : {bail_s}")
            lines.append(f"                    catches "
                         f"{c['bail_recall'] * 100:.0f}% of failures")
            lines.append(f"    still test    : between them, "
                         f"{c['band_share'] * 100:.0f}% of output")
        elif ts.get("reason"):
            lines.append(f"  BOTH         : not available -- {ts['reason']}")
        lines.append("")
    elif rr.get("reason"):
        lines.append("HOW TO USE THIS MODEL'S SIGNAL")
        lines.append("-" * 40)
        lines.append(f"  Not available: {rr['reason']}")
        lines.append("")

    # Signal combination
    cv = profile.get("signal_coverage") or {}
    if cv.get("ran"):
        lines.append("SIGNAL COMBINATION (cross-validated)")
        lines.append("-" * 40)
        lines.append(f"  {cv['folds']}-fold CV, combination rebuilt in every fold")
        nt = cv.get("null_test")
        if nt:
            lines.append(f"  Label-shuffle null: {nt['shuffles']} shuffles, "
                         f"median {nt['null_median_balanced_accuracy']}, "
                         f"max {nt['null_max_balanced_accuracy']}")
            lines.append(f"  Beats {nt['beats_n_shuffles']}/{nt['shuffles']} "
                         f"shuffles, empirical p={nt['empirical_p']} "
                         f"(floor {1 / (nt['shuffles'] + 1):.3f})"
                         + ("" if nt["usable"] else "   <-- NOT USABLE"))
        lines.append(f"  Failures caught : {cv['cv_recall'] * 100:.0f}%")
        lines.append(f"  Correct flagged : {cv['cv_fp_rate'] * 100:.0f}%  "
                     f"(cost of the gate)")
        lines.append(f"  Balanced acc    : {cv['cv_balanced_accuracy']}  "
                     f"(chance 0.5)")
        lines.append(f"  Typical size    : {cv['mean_combo_size']} signals")
        lines.append("")
        lines.append("  Signal stability across folds:")
        for e in cv.get("signal_stability", [])[:8]:
            bar = "#" * e["chosen_in_folds"]
            lines.append(f"    {e['signal']:<24} {e['chosen_in_folds']}/"
                         f"{e['of']} {bar}")
        lines.append("")
        if cv.get("final_combination"):
            lines.append("  Combination to ship (flag a generation if ANY fires):")
            for c in cv["final_combination"]:
                lines.append(f"    {c['signal']:<24} {c['flag_when']:<6} "
                             f"{c['threshold']}")
        lines.append("")
    elif cv.get("reason"):
        lines.append("SIGNAL COMBINATION")
        lines.append("-" * 40)
        lines.append(f"  Not run: {cv['reason']}")
        lines.append("")

    # Multi-signal scan
    sc = profile.get("signal_scan")
    if sc and sc.get("n_signals_tested"):
        lines.append("SIGNAL SCAN (all candidates, corrected)")
        lines.append("-" * 40)
        lines.append(f"  {sc['n_signals_tested']} signals tested, "
                     f"{sc['correction']}, alpha={sc['alpha']}")
        lines.append(f"  {'signal':<24}{'d':>8}{'p':>9}{'p_adj':>9}  usable")
        for r in sc["signals"]:
            mark = "YES" if r["survives_correction"] else ""
            lines.append(f"  {r['signal']:<24}{r['cohens_d']:>+8.3f}"
                         f"{r['p_raw']:>9.4f}{r['p_adjusted']:>9.4f}  {mark}")
        bs = sc.get("best_surviving_signal")
        if bs:
            lines.append(f"  --> Usable signal: {bs['signal']} "
                         f"({bs['direction']}, d={bs['cohens_d']:+.3f}, "
                         f"p_adj={bs['p_adjusted']})")
        else:
            lines.append("  --> No entropy-based signal survives correction.")
            if sc.get("nominally_significant_but_not_surviving"):
                lines.append(
                    "      " + ", ".join(
                        sc["nominally_significant_but_not_surviving"])
                    + " cleared p<0.05 alone but not after correcting for "
                      f"{sc['n_signals_tested']} tests. Candidates for a "
                      "pre-registered check, not findings.")
        sb = sc.get("structural_best")
        if sb:
            lines.append(f"  --> Structural signal (not a gate): "
                         f"{sb['signal']} "
                         f"({sb['direction']}, d={sb['cohens_d']:+.3f}, "
                         f"p_adj={sb['p_adjusted']})")
            lines.append("      Length/thinking-budget signals can reflect "
                         "task shape or pipeline artifacts rather than "
                         "wrongness — reported, never shipped as the sole gate.")
        lines.append("")

    # Spike location
    sl = profile["spike_location"]
    lines.append("SPIKE LOCATION")
    lines.append("-" * 40)
    lines.append(f"  OK spike quartiles: {sl['ok_spike_quartiles']}")
    lines.append(f"  Fail spike quartiles: {sl['fail_spike_quartiles']}")
    if sl["ok_mean_spike_pos"] is not None and sl["fail_mean_spike_pos"] is not None:
        diff = abs(sl["ok_mean_spike_pos"] - sl["fail_mean_spike_pos"])
        lines.append(f"  OK mean spike pos: {sl['ok_mean_spike_pos']}")
        lines.append(f"  Fail mean spike pos: {sl['fail_mean_spike_pos']}")
        lines.append(f"  Location difference: {diff:.3f}"
                     + (" (SIGNIFICANT)" if diff > 0.15 else " (small)"))
    lines.append("")

    # Spike threshold
    st = profile["spike_threshold_calibrated"]
    lines.append("SPIKE THRESHOLD (CALIBRATED)")
    lines.append("-" * 40)
    if not st.get("usable", True):
        lines.append("  No usable threshold for this model.")
        lines.append(f"  Reason: {st.get('reason') or st.get('note', '')}")
    else:
        lines.append(f"  Threshold: {st['threshold']}")
        lines.append(f"  Balanced accuracy: {st['balanced_accuracy']}  "
                     f"(chance = 0.5)")
        lines.append(f"  For reference, always guessing 'pass' scores "
                     f"{st.get('raw_accuracy_of_always_guessing_pass')} raw — "
                     f"a different metric, shown so the number above isn't "
                     f"read as beating it.")
        lines.append(f"  Direction: {st['direction']}")
    lines.append("")

    # Coverage matrix
    lines.append("COVERAGE MATRIX")
    lines.append("-" * 40)
    lines.append(f"  Total failures: {profile['total_failures']}")
    lines.append(f"  Total recoverable: {profile['total_recoverable']}")
    lines.append(f"  {'Intervention':<22} {'Recovered':>10} {'Unique':>8}")
    for interv in INTERVENTIONS:
        if interv in profile["coverage_matrix"]:
            cm = profile["coverage_matrix"][interv]
            lines.append(f"  {interv:<22} {cm['recovered']:>10} {cm['unique_recovered']:>8}")
    lines.append("")

    # Failure-type mix — a single-type run is flagged before the per-type table
    ftm = profile.get("failure_type_mix", {})
    if ftm.get("counts"):
        lines.append("FAILURE-TYPE MIX")
        lines.append("-" * 40)
        for etype, cnt in ftm["counts"].items():
            lines.append(f"  {etype:<20} {cnt}")
        if ftm.get("all_same_type") and ftm.get("note"):
            lines.append(f"  WARNING: {ftm['note']}")
        lines.append("")

    # Per-error-type
    lines.append("PER-ERROR-TYPE EFFECTIVENESS")
    lines.append("-" * 40)
    for etype, interventions in profile.get("error_type_effectiveness", {}).items():
        lines.append(f"  {etype}:")
        for interv, stats in interventions.items():
            if stats["attempted"] > 0:
                lines.append(f"    {interv:<22} {stats['recovered']}/{stats['attempted']} "
                             f"({stats['rate']:.0%})")
    lines.append("")

    # Signal-based failure pattern routing (pre-test)
    sfr = profile.get("signal_failure_routing", {})
    lines.append("SIGNAL-BASED FAILURE ROUTING (pre-test)")
    lines.append("-" * 40)
    if not sfr.get("ran"):
        lines.append(f"  Not available: {sfr.get('reason', 'unknown')}")
    else:
        lines.append(f"  Split signal: {sfr['split_signal']} "
                     f"(separation {sfr['separation_score']:.2f})")
        lines.append(f"  Threshold: {sfr['split_threshold']}")
        lines.append("")
        for cluster in sfr.get("clusters", []):
            label = cluster["label"]
            lines.append(f"  Cluster: {label} ({cluster['count']} failures)")
            lines.append(f"    Signal range: {cluster['signal_range'][0]}–{cluster['signal_range'][1]} "
                         f"(mean {cluster['signal_mean']})")
            dom_types = ", ".join(f"{t['type']}({t['count']})" for t in cluster["dominant_error_types"])
            lines.append(f"    Dominant errors: {dom_types}")
            lines.append(f"    Recovery rate: {cluster['recovery_rate']:.0%}")
            if cluster["best_intervention"]:
                bi = cluster["best_intervention"]
                lines.append(f"    Best intervention: {bi['intervention']} "
                             f"({bi['recovered']}/{bi['attempted']} = {bi['rate']:.0%})")
            lines.append(f"    Full ranking:")
            for ir in cluster["intervention_ranking"]:
                lines.append(f"      {ir['intervention']:<22} {ir['recovered']}/{ir['attempted']} "
                             f"({ir['rate']:.0%})")
            lines.append("")
        lines.append(f"  Routing rules:")
        for rule in sfr.get("routing_rules", []):
            types_str = ", ".join(rule["predicted_error_types"]) if rule["predicted_error_types"] else "various"
            lines.append(f"    IF {rule['when']} → likely: {types_str}")
            lines.append(f"      → try {rule['recommended_first']} first "
                         f"({rule['recovery_rate']:.0%} recovery, "
                         f"{rule['recovered']}/{rule['attempted']})")
        lines.append("")
        lines.append(f"  Note: {sfr.get('note', '')}")
    lines.append("")

    # Recommended order
    lines.append("RECOMMENDED INTERVENTION ORDER (greedy set cover)")
    lines.append("-" * 40)
    for i, rec in enumerate(profile["recommended_intervention_order"]):
        lines.append(f"  {i+1}. {rec['intervention']:<22} +{rec['new_coverage']} new recoveries")
    lines.append("")

    # Architect spike vs coder quality
    arch_data = profile.get("arch_spike_vs_coder_quality", [])
    if arch_data:
        lines.append("ARCHITECT SPIKE vs CODER QUALITY")
        lines.append("-" * 40)
        recovered = [a for a in arch_data if a["recovered"]]
        not_recovered = [a for a in arch_data if not a["recovered"]]
        if recovered:
            rec_spikes = [a["arch_spike_quartile"] for a in recovered if a["arch_spike_quartile"] >= 0]
            if rec_spikes:
                lines.append(f"  Recovered: arch spike quartiles = {rec_spikes}")
        if not_recovered:
            norec_spikes = [a["arch_spike_quartile"] for a in not_recovered if a["arch_spike_quartile"] >= 0]
            if norec_spikes:
                lines.append(f"  Not recovered: arch spike quartiles = {norec_spikes}")
        lines.append("")

    # Creation/coding/deconstruction/repair combo
    lines.append("RECOMMENDED COMBO")
    lines.append("-" * 40)
    ed_dir = ed["direction"]
    st_thresh = st["threshold"]
    st_sig = st.get("signal") or "max_entropy"
    st_dir = st.get("direction") or ed_dir
    lines.append(f"  Creation (initial gen):")
    if not st.get("usable", True) or st_thresh is None:
        lines.append(f"    - No entropy gate for this model. "
                     f"{st.get('reason') or st.get('note', '')}")
        lines.append(f"    - Generate normally and rely on the repair order "
                     f"below. This is a result, not a gap: an entropy gate "
                     f"here would cost compute and buy nothing.")
    else:
        # The rule names the signal it was fitted on — printing max_entropy
        # here when the calibrated signal is something else (e.g.
        # plateau_start_quartile, whose values are -1..3) would hand the
        # buyer a nonsense rule.
        lines.append(f"    - Use calibrated gate: signal={st_sig} "
                     f"threshold={st_thresh} ({st_dir})")
        if st_dir == "high=bad":
            lines.append(f"    - If {st_sig} > {st_thresh}, discard and regen at retry temp")
        elif st_dir == "high=good":
            lines.append(f"    - If {st_sig} < {st_thresh}, discard and regen (low = bad for this model)")
    if ed_dir == "none" and not st.get("usable"):
        lines.append(f"    - Entropy is NOT a useful signal for this model; skip spike detection")
    lines.append(f"  Coding (main approach):")
    lines.append(f"    - Initial gen with interface block (condition B)")
    lines.append(f"    - On failure: test_retry (feed failures back)")
    lines.append(f"  Deconstruction:")
    # Check if decompose has coverage
    decomp_cov = profile["coverage_matrix"].get("decompose", {})
    if decomp_cov.get("recovered", 0) > 0:
        lines.append(f"    - Decompose recovered {decomp_cov['recovered']} failures "
                     f"({decomp_cov.get('unique_recovered', 0)} unique)")
        lines.append(f"    - Use selectively (only on repeated failure)")
    else:
        lines.append(f"    - Decompose did NOT recover any failures for this model")
        lines.append(f"    - Skip decomposition for this model")
    lines.append(f"  Repair (escalation order):")
    for i, rec in enumerate(profile["recommended_intervention_order"]):
        lines.append(f"    {i+1}. {rec['intervention']}")
    lines.append("")

    return "\n".join(lines)


# ─── Converge: merge two profiles into a roster config ───────────────────────

def converge_profiles(coder_profile_path, architect_profile_path):
    """Merge a coder profile and an architect profile into a roster config.
    This is called after both models have been calibrated individually."""
    with open(coder_profile_path, encoding="utf-8") as f:
        coder = json.load(f)
    with open(architect_profile_path, encoding="utf-8") as f:
        architect = json.load(f)

    roster = {
        "converge_date": time.strftime("%Y-%m-%d %H:%M"),
        "coder": coder["model_label"],
        "architect": architect["model_label"],
    }

    # Coder config
    roster["coder_config"] = {
        "spike_threshold": coder["spike_threshold_calibrated"]["threshold"],
        "spike_threshold_usable": coder["spike_threshold_calibrated"].get("usable", True),
        "spike_direction": coder["entropy_direction"]["direction"],
        "spike_signal": "max_entropy",
        "retry_temps": [0.0, 0.3, 0.6],  # default; could be tuned
    }

    # Architect config — which architect interventions worked best
    arch_interventions = ["arch_design", "arch_trace_short", "arch_trace_long", "decompose"]
    best_arch = None
    best_cover = 0
    for interv in arch_interventions:
        cm = coder["coverage_matrix"].get(interv, {})
        if cm.get("recovered", 0) > best_cover:
            best_cover = cm["recovered"]
            best_arch = interv

    roster["architect_config"] = {
        "best_intervention": best_arch,
        "coverage": best_cover,
        "architect_spike_direction": architect["entropy_direction"]["direction"],
        "architect_spike_threshold": architect["spike_threshold_calibrated"]["threshold"],
    }

    # Tail length recommendation
    short_cov = coder["coverage_matrix"].get("arch_trace_short", {}).get("recovered", 0)
    long_cov = coder["coverage_matrix"].get("arch_trace_long", {}).get("recovered", 0)
    if long_cov > short_cov:
        roster["tail_recommendation"] = {
            "preferred": "long (400 tokens)",
            "long_coverage": long_cov,
            "short_coverage": short_cov,
        }
    elif short_cov > long_cov:
        roster["tail_recommendation"] = {
            "preferred": "short (50 tokens)",
            "long_coverage": long_cov,
            "short_coverage": short_cov,
        }
    else:
        roster["tail_recommendation"] = {
            "preferred": "either (equal coverage)",
            "long_coverage": long_cov,
            "short_coverage": short_cov,
        }

    # Full escalation order
    roster["escalation_order"] = coder["recommended_intervention_order"]

    # Architect spike location vs coder quality (cross-model signal)
    arch_spike_data = coder.get("arch_spike_vs_coder_quality", [])
    if arch_spike_data:
        recovered_spikes = [a["arch_spike_quartile"] for a in arch_spike_data
                           if a["recovered"] and a["arch_spike_quartile"] >= 0]
        norec_spikes = [a["arch_spike_quartile"] for a in arch_spike_data
                       if not a["recovered"] and a["arch_spike_quartile"] >= 0]
        roster["arch_spike_vs_coder"] = {
            "recovered_arch_spikes": recovered_spikes,
            "not_recovered_arch_spikes": norec_spikes,
            "note": "If recovered arch spikes cluster differently from not-recovered, "
                    "architect spike location predicts coder recovery success.",
        }

    return roster


# ─── Main ────────────────────────────────────────────────────────────────────

def calibrate_model(gguf_path, architect_path=None, n_repeats=2,
                     preset_overrides=None, thinking_override=None,
                     resume=True, probe_only=False, seed=None,
                     max_tokens_override=None):
    """Run the full 4-phase calibration on one model.

    preset_overrides / thinking_override let the caller override find_config()'s
    result with values verified from the model's actual HF card (SKILL.md
    Step 3) — important for any model that isn't already in this script's own
    KNOWN_CONFIGS registry, which defaults to a generic, unverified preset.
    """
    config = find_config(gguf_path)
    if preset_overrides:
        config["preset"] = dict(config["preset"], **preset_overrides)
        for k in preset_overrides:
            config["_provenance"][k] = PROV_CLI
    if thinking_override is not None:
        config["thinking"] = thinking_override
        config["_provenance"]["thinking"] = PROV_CLI
    if max_tokens_override is not None:
        config["max_tokens"] = max_tokens_override
        config["_provenance"]["max_tokens"] = PROV_CLI
    label = config["label"]
    _quant = detect_quant(gguf_path)
    _fingerprint = model_fingerprint(gguf_path)
    print(f"\n{'='*70}")
    print(f"CALIBRATING: {label}")
    print(f"File: {os.path.basename(gguf_path)}")
    print(f"Quantization: {_quant}   "
          f"({(_fingerprint['bytes'] or 0) / (1024**3):.2f} GB, "
          f"id {_fingerprint['sha256_head_tail']})")
    print(f"Results apply to THIS file. A different quantization of the same "
          f"weights is a different distribution and gets its own calibration.")
    print(describe_config(config))
    if fname_lower := os.path.basename(gguf_path).lower():
        if fname_lower not in KNOWN_CONFIGS and not preset_overrides and thinking_override is None:
            print("WARNING: this model isn't in the built-in registry — using a generic "
                  "default preset (temp=0.0, top_k=20, thinking=False). Check the model's "
                  "HF card (SKILL.md Step 3) and pass --temp/--top-k/--thinking etc. if "
                  "those defaults are wrong for this model. Wrong presets produce silent "
                  "garbage data, not an error.")
    print(f"{'='*70}\n")

    # Load model
    print(f"  Loading model...", flush=True)
    t0 = time.time()
    coder_llm = m.load_model(gguf_path, config["fmt"], seed=seed)
    print(f"  Loaded in {time.time()-t0:.1f}s", flush=True)

    # Setup entropy: build blacklist + calibrate thresholds
    global _current_blacklist
    struggle_base, spike_threshold, _plateau, _ed, _cd = sp.setup_model_entropy(
        coder_llm, config["preset"], label=label)
    config["spike_threshold"] = spike_threshold
    config["struggle_base"] = struggle_base

    # Load architect if provided
    arch_llm = None
    arch_config = None
    if architect_path:
        arch_config = find_config(architect_path)
        # architect_path is already a resolved, checked path (main() resolved it
        # against DOWNLOADS if needed) — use it directly. Previously this
        # re-joined DOWNLOADS with arch_config["file"], which silently discarded
        # the real path for any architect not already in KNOWN_CONFIGS.
        arch_path_full = architect_path
        if not os.path.exists(arch_path_full):
            arch_path_full = architect_path
        if os.path.exists(arch_path_full):
            print(f"\n  Loading architect: {arch_config['label']}...", flush=True)
            t0 = time.time()
            arch_llm = m.load_model(arch_path_full, arch_config["fmt"], seed=seed)
            print(f"  Loaded in {time.time()-t0:.1f}s", flush=True)
            # Architect also needs entropy setup
            old_bl = _current_blacklist
            sp.setup_model_entropy(arch_llm, arch_config["preset"], label=arch_config["label"])
            _current_blacklist = old_bl  # restore coder's blacklist
        else:
            print(f"  WARNING: Architect model not found at {arch_path_full}", flush=True)

    # Checkpoint — lets a multi-hour run survive interruption and resume.
    # Gated on an exact run signature so results from different settings
    # are never silently mixed.
    _tasks = unified_tasks()
    _signature = ckpt_mod.make_signature(
        label=label,
        preset=config["preset"],
        n_repeats=n_repeats,
        task_ids=[t["id"] for t, _tt in _tasks],
        thinking=config.get("thinking", False),
        architect=(arch_config["label"] if arch_config else None),
    )
    _signature["probe_only"] = bool(probe_only)
    # The seed is part of what a run IS. Two runs at different seeds are
    # different samples and must never share a checkpoint.
    _signature["seed"] = m.DEFAULT_SEED if seed is None else int(seed)
    # Identify the run by the exact file, not the registry label. Two
    # quantizations of the same weights share a label and would otherwise
    # share a checkpoint.
    _signature["model_file"] = os.path.basename(gguf_path)
    _signature["model_fingerprint"] = _fingerprint.get("sha256_head_tail")
    # A custom task file is part of what a run IS — its content hash goes in
    # the signature so a checkpoint from a different task set is refused.
    if _TASK_SOURCE:
        _signature["task_source"] = _TASK_SOURCE
    ck = ckpt_mod.Checkpoint(BENCH, label, _signature, enabled=resume)

    # Phase 1: Probe
    #
    # Warn BEFORE the GPU time is spent, not after. At temperature 0 every
    # repeat of a task is byte-identical to the first, so repeats past the
    # first buy nothing and the run costs n_repeats times what it needs to.
    # The post-run warning further down catches this too, but only once the
    # hours are already gone.
    if n_repeats > 1 and config["preset"].get("temp", 0) == 0:
        print(f"\n  NOTE: temp=0 and --repeats {n_repeats}. A deterministic "
              f"model returns the identical generation every repeat, so this "
              f"run will spend {n_repeats}x the GPU time for one task's worth "
              f"of information per task. Statistical power comes from the "
              f"{len(_tasks)} tasks, not from repeats -- consider "
              f"--repeats 1.\n", flush=True)

    print(f"\n{'='*70}")
    print(f"PHASE 1: PROBE ({n_repeats} repeats x {len(_tasks)} tasks)")
    print(f"{'='*70}")
    probe_results = phase1_probe(coder_llm, config, n_repeats=n_repeats, ck=ck)
    failures = [r for r in probe_results if not r["ok"]]
    n_ok = sum(1 for r in probe_results if r["ok"])
    print(f"\n  Probe complete: {n_ok}/{len(probe_results)} passed, "
          f"{len(failures)} failures to sweep", flush=True)

    # Phase 2: Intervention Sweep
    if probe_only:
        print(f"\n{'='*70}")
        print(f"PHASE 2: SKIPPED (--probe-only)")
        print(f"{'='*70}")
        print("  The signal question is answered entirely by Phase 1. Skipping "
              "the repair sweep answers it in a fraction of the time -- useful "
              "when re-running only to bring a model onto the current feature "
              "set. The resulting profile has no repair order or error-type "
              "routing, and says so.", flush=True)
        intervention_results = []
    else:
        print(f"\n{'='*70}")
        print(f"PHASE 2: INTERVENTION SWEEP ({len(failures)} failures x {len(INTERVENTIONS)} interventions)")
        print(f"{'='*70}")
        intervention_results = phase2_interventions(
            coder_llm, config, arch_llm, arch_config, probe_results, ck=ck)

    # Phase 3: Analysis
    print(f"\n{'='*70}")
    print(f"PHASE 3: ANALYSIS")
    print(f"{'='*70}")
    profile = phase3_analyze(probe_results, intervention_results, label)

    # Tokenizer-derived metadata for the runtime proxy. The proxy never loads
    # a GGUF, so the profile must carry the exact token texts it needs.
    def _piece(tid):
        s = coder_llm._model.token_to_piece(int(tid))
        if isinstance(s, bytes):
            s = s.split(b"\x00")[0].decode("utf-8", errors="ignore")
        return s.rstrip("\x00")

    profile["structural_tokens"] = [_piece(tid) for tid in (sp._current_blacklist or [])]
    try:
        _think_ids = coder_llm.tokenize("\u003c\u002fthink\u003e".encode("utf-8"),
                                        add_bos=False)
        if len(_think_ids) == 1:
            profile["thinking_markers"] = [_piece(_think_ids[0])]
        else:
            profile["thinking_markers"] = []
    except Exception:
        profile["thinking_markers"] = []

    profile["model_file"] = os.path.basename(gguf_path)
    profile["config"] = config
    # Thinking and non-thinking generations have different fingerprints; the
    # proxy uses this stamp to refuse cross-mode gating and to partition
    # logged records by mode during reanalysis.
    profile["generation_mode"] = "thinking" if config.get("thinking") else "nonthinking"
    # Persist exactly what was used, and where each value came from, so a
    # published result can always be audited back to its settings.
    profile["probe_only"] = bool(probe_only)
    profile["seed"] = m.DEFAULT_SEED if seed is None else int(seed)
    profile["quantization"] = _quant
    profile["model_fingerprint"] = _fingerprint
    profile["scope_note"] = (
        f"These results were measured on {os.path.basename(gguf_path)} "
        f"({_quant}) and apply to that file. Quantization changes the logit "
        f"distribution, and every signal here is a property of that "
        f"distribution, so a different quantization of the same weights is "
        f"outside this profile's scope and needs its own run."
    )
    profile["config_provenance"] = config.get("_provenance", {})
    profile["pipeline_version"] = ckpt_mod.PIPELINE_VERSION
    # Which per-token series this run captured. Runs before the one-pass
    # expansion lack these fields, so a statistic that needs them simply
    # isn't a candidate on old data — never silently mixed.
    if _TASK_SOURCE:
        profile["task_source"] = _TASK_SOURCE
    profile["signal_capture"] = {
        "version": 2,
        "series": ["entropy", "phi", "margin", "full_ent", "mass1", "mass5",
                   "mass20", "tail_mass", "kl_step", "kl_cent", "kl_uniform",
                   "surprisal", "rank", "structural_entropy"],
    }
    profile["unverified_preset"] = any(
        v == PROV_DEFAULT for v in config.get("_provenance", {}).values())

    # Phase 4: Recommendation
    print(f"\n{'='*70}")
    print(f"PHASE 4: RECOMMENDATION")
    print(f"{'='*70}")
    report = phase4_recommend(profile, label)
    print(report)

    # Save profile. A probe-only run carries no repair data, so it writes to
    # its own name -- silently replacing a full profile with a partial one
    # would destroy the repair order and error-type routing that took the
    # bulk of the GPU time to produce.
    suffix = "_probe" if probe_only else ""
    profile_path = os.path.join(BENCH, f"_calibration_{label}{suffix}.json")
    # The registry label does not carry the quantization, so two quants of the
    # same weights would write to this same path. Refuse to silently replace a
    # profile that came from a different file.
    if os.path.exists(profile_path):
        try:
            with open(profile_path, encoding="utf-8") as _f:
                _prev = json.load(_f)
            _prev_fp = (_prev.get("model_fingerprint") or {}).get("sha256_head_tail")
            _prev_file = _prev.get("model_file")
            if _prev_fp and _prev_fp != _fingerprint.get("sha256_head_tail"):
                print(f"\n  WARNING: {os.path.basename(profile_path)} already "
                      f"exists and was produced from a DIFFERENT file "
                      f"({_prev_file}, id {_prev_fp}). These are different "
                      f"quantizations or different downloads of the same model "
                      f"and their results do not transfer to each other.")
                _keep = profile_path.replace(".json", f"_{_prev_fp}.json")
                os.replace(profile_path, _keep)
                print(f"  Previous profile preserved as "
                      f"{os.path.basename(_keep)} rather than overwritten.\n")
        except (OSError, ValueError):
            pass
    with open(profile_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2, default=str)
    print(f"\n  Profile saved: {profile_path}")

    # Save report
    report_path = os.path.join(BENCH, f"_calibration_{label}{suffix}_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  Report saved: {report_path}")

    # Save raw results
    raw_path = os.path.join(BENCH, f"_calibration_{label}{suffix}_raw.jsonl")
    with open(raw_path, "w", encoding="utf-8") as f:
        for r in probe_results:
            f.write(json.dumps(r, default=str) + "\n")
        for r in intervention_results:
            f.write(json.dumps(r, default=str) + "\n")
    print(f"  Raw data saved: {raw_path}")

    # Run finished cleanly — drop the checkpoint.
    ck.finalize()

    # Cleanup
    del coder_llm
    if arch_llm:
        del arch_llm
    gc.collect()
    time.sleep(2)

    return profile_path


def main():
    parser = argparse.ArgumentParser(
        description="Calibrate a model's creation/repair/decompose profile")
    parser.add_argument("--model", action="append", required=False,
                        help="Path or filename of model to calibrate (can repeat)")
    parser.add_argument("--architect", action="append", required=False,
                        help="Path or filename of architect model (for intervention sweep)")
    parser.add_argument("--converge", nargs=2, metavar=("CODER_PROFILE", "ARCH_PROFILE"),
                        help="Merge two calibrated profiles into a roster config")
    parser.add_argument("--repeats", type=int, default=2,
                        help="Number of repeats per task in probe phase (default 2)")
    parser.add_argument("--temp", type=float, default=None,
                        help="Override sampling temperature (check the model's HF card first)")
    parser.add_argument("--top-p", type=float, default=None, help="Override top_p")
    parser.add_argument("--top-k", type=int, default=None, help="Override top_k")
    parser.add_argument("--min-p", type=float, default=None, help="Override min_p")
    parser.add_argument("--repeat-penalty", type=float, default=None,
                        help="Override repeat_penalty")
    parser.add_argument("--presence-penalty", type=float, default=None,
                        help="Override presence_penalty")
    parser.add_argument("--seed", type=int, default=None,
                        help="Sampling seed (default %d). Runs are reproducible "
                             "at a fixed seed -- which also means re-running "
                             "the same command replays the SAME generations. "
                             "To draw an independent second sample from the "
                             "same model and settings, change this."
                             % 20260904)
    parser.add_argument("--probe-only", action="store_true",
                        help="Run Phase 1 only and skip the repair sweep. The "
                             "entropy/signal analysis needs only Phase 1, so "
                             "this answers the signal question in a fraction "
                             "of the time. Produces no repair order.")
    parser.add_argument("--no-resume", dest="resume", action="store_false",
                        default=True,
                        help="Ignore any existing checkpoint and start the run "
                             "from scratch. By default an interrupted run "
                             "resumes automatically, but only if the model, "
                             "preset, repeat count and task set are identical "
                             "to the interrupted attempt.")
    parser.add_argument("--gen-timeout", type=float, default=None,
                        help="Wall-clock budget in seconds for a single "
                             "generation. A generation that exceeds it is "
                             "aborted and scored as a failure, so one hung "
                             "generation cannot stall an unattended sweep. "
                             "Default: no limit (or the CALKIT_GEN_TIMEOUT "
                             "environment variable, if set).")
    parser.add_argument("--tasks", default=None, metavar="PATH.json",
                        help="Calibrate on your own task file instead of the "
                             "built-in bank. Every task is validated and its "
                             "reference implementation is proven against its "
                             "own tests before any GPU time is spent. See "
                             "CUSTOM_TASKS.md for the schema.")
    parser.add_argument("--tasks-mode", choices=("replace", "extend"),
                        default="replace",
                        help="replace: run only your tasks (default). "
                             "extend: run yours in addition to the built-in bank.")
    thinking_group = parser.add_mutually_exclusive_group()
    thinking_group.add_argument("--thinking", dest="thinking", action="store_true",
                        default=None,
                        help="Force thinking-mode handling (bumps max_tokens, "
                             "expects <think> blocks). Set this if the model's "
                             "card says it always/optionally reasons before answering.")
    thinking_group.add_argument("--no-thinking", dest="thinking", action="store_false",
                        help="Force non-thinking-mode handling")
    parser.add_argument("--no-think", dest="no_think", action="store_true",
                        help="Append /no_think to every prompt. Qwen3 dual-mode "
                             "models honor this soft switch to suppress "
                             "spontaneous reasoning; other families ignore the "
                             "token. Prevents a non-thinking calibration from "
                             "being contaminated by unrequested thinking that "
                             "eats the max_tokens budget. Different from "
                             "--no-thinking, which only changes how output is "
                             "handled.")
    parser.add_argument("--max-tokens", type=int, default=None, metavar="N",
                        help="Override the per-generation max_tokens budget. "
                             "The default is 1200 for non-thinking, 4096 for "
                             "thinking. Some models (e.g. Qwen3 in non-thinking "
                             "mode) produce verbose reasoning before the code "
                             "block and need a higher budget (e.g. 3072) to "
                             "avoid truncation. Check the model's card.")
    args = parser.parse_args()

    if args.gen_timeout:
        sp.set_gen_timeout(args.gen_timeout)
        print(f"[timeout] per-generation budget: {args.gen_timeout:.0f}s", flush=True)

    if getattr(args, "no_think", False):
        set_no_think(True)
        print("[prompt] /no_think soft switch will be appended to every prompt",
              flush=True)

    if args.tasks:
        import _custom_tasks
        try:
            set_task_source(args.tasks, extend=(args.tasks_mode == "extend"))
        except _custom_tasks.TaskFileError as e:
            print(f"ERROR: task file refused: {e}")
            sys.exit(1)
        n = len(_CUSTOM_TASKS)
        print(f"Custom tasks: {n} validated and proven "
              f"({args.tasks_mode} mode).", flush=True)

    # Any model not already in this script's own registry (i.e. every model a
    # buyer actually points this at) falls back to a generic default preset
    # instead of the card-verified one — see find_config() below. These flags
    # let you pass in what you verified from the model's card/README per
    # SKILL.md Step 3, rather than silently running on the generic default.
    cli_overrides = {}
    for flag, key in (("temp", "temp"), ("top_p", "top_p"), ("top_k", "top_k"),
                       ("min_p", "min_p"), ("repeat_penalty", "repeat_penalty"),
                       ("presence_penalty", "presence_penalty")):
        val = getattr(args, flag)
        if val is not None:
            cli_overrides[key] = val

    if args.converge:
        print("CONVERGING PROFILES")
        roster = converge_profiles(args.converge[0], args.converge[1])
        roster_path = os.path.join(BENCH, "_calibration_roster.json")
        with open(roster_path, "w", encoding="utf-8") as f:
            json.dump(roster, f, indent=2, default=str)
        print(f"\nRoster config saved: {roster_path}")
        print(json.dumps(roster, indent=2, default=str))
        return

    if not args.model:
        parser.error("--model is required (unless using --converge)")

    # Resolve model paths
    model_paths = []
    for mp in args.model:
        if os.path.isabs(mp) and os.path.exists(mp):
            model_paths.append(mp)
        else:
            full = os.path.join(DOWNLOADS, mp)
            if os.path.exists(full):
                model_paths.append(full)
            else:
                print(f"ERROR: Model not found: {mp}")
                sys.exit(1)

    # Resolve architect path (use first one for all models)
    arch_path = None
    if args.architect:
        ap = args.architect[0]
        if os.path.isabs(ap) and os.path.exists(ap):
            arch_path = ap
        else:
            full = os.path.join(DOWNLOADS, ap)
            if os.path.exists(full):
                arch_path = full
            else:
                print(f"WARNING: Architect not found: {ap}")

    # Calibrate each model
    profile_paths = []
    for mp in model_paths:
        profile_path = calibrate_model(mp, architect_path=arch_path, n_repeats=args.repeats,
                                        preset_overrides=cli_overrides,
                                        thinking_override=args.thinking,
                                        resume=args.resume,
                                        probe_only=args.probe_only,
                                        seed=args.seed,
                                        max_tokens_override=args.max_tokens)
        profile_paths.append(profile_path)

    # If we calibrated exactly 2 models, offer to converge
    if len(profile_paths) == 2:
        print(f"\n{'='*70}")
        print(f"Both models calibrated. Run --converge to merge into a roster config:")
        print(f"  python _calibrate_pipeline.py --converge \"{profile_paths[0]}\" \"{profile_paths[1]}\"")
        print(f"{'='*70}")


if __name__ == "__main__":
    main()
