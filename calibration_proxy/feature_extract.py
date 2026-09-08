# -*- coding: utf-8 -*-
"""Feature extraction from OpenAI-compatible `logprobs` payloads.

The in-process `CalibratedEntropyTrajectory` in `_calibrate_pipeline.py` operates
on the full logit vector. This module does the same math on the `top_logprobs`
array returned by `llama-server` and other OpenAI-compatible backends. It is
deliberately separated so the proxy can run without a model in-process.
"""
import math
from typing import List, Dict, Any, Optional, Set

# Reuse the kit's derived-feature helpers. These are pure math and have no
# side effects; importing them keeps the proxy and the kit in sync.
from _calibrate_pipeline import _series_summary, _downsample, shape_features
from _solve_pipeline import _PUNCT_CHARS


_KNOWN_SPECIAL_TOKENS = {
    "</s>", "<|end|>", "<|eot_id|>", "<end_of_turn>",
    "<|im_start|>", "<|im_end|>", "<|tool_call|>", "<|assistant|>",
    "<|user|>", "<|system|>", "<|begin_of_text|>", "<|end_of_text|>",
}


def _is_structural_token(token: str, structural_tokens: Optional[Set[str]] = None,
                         structural_stripped: Optional[Set[str]] = None) -> bool:
    """Classify a token as structural (whitespace/punctuation/special).

    Mirrors `build_structural_blacklist()` in `_solve_pipeline.py`, but works on
    token text instead of token ids so the proxy does not need to load a GGUF.
    A profile may supply an exact `structural_tokens` set for higher fidelity.
    """
    if structural_tokens is not None and token in structural_tokens:
        return True
    if structural_stripped is not None and token.strip() in structural_stripped:
        return True
    if not token:
        return True
    if token in _KNOWN_SPECIAL_TOKENS:
        return True
    s = token.rstrip("\x00")
    if not s.strip():
        return True
    if s.startswith("<|") and s.endswith("|>"):
        return True
    stripped = s.lstrip()
    return bool(stripped) and all(c in _PUNCT_CHARS for c in stripped)


class APIEntropyTrajectory:
    """Collect per-token entropy and shape features from an API logprobs stream.

    Each `add()` call consumes one token's `logprobs.content` entry (OpenAI
    shape: `{token, logprob, top_logprobs: [{token, logprob}]}`). After the
    generation finishes, `stats()` returns the same `entropy` dict that the
    kit's `CalibratedEntropyTrajectory` produces for the API-computable subset.
    """

    def __init__(
        self,
        structural_tokens: Optional[Set[str]] = None,
        thinking_markers: Optional[Set[str]] = None,
        topk: int = 20,
        plateau_threshold: float = 0.5,
    ):
        self.structural_tokens = structural_tokens
        self.thinking_markers = thinking_markers or set()
        self._structural_stripped = {s.strip() for s in self.structural_tokens or [] if s.strip()}
        self.topk = topk
        self.plateau_threshold = plateau_threshold

        self._pos = 0
        self.semantic: List[float] = []
        self.structural: List[float] = []
        self.semantic_pos: List[int] = []

        self.top1: List[float] = []
        self.margin: List[float] = []
        self.surprisal: List[float] = []
        self.rank: List[float] = []
        self.kl_step: List[float] = []
        self.kl_cent: List[float] = []
        self.kl_uniform: List[float] = []

        self._prev_idx: Optional[List[str]] = None
        self._prev_p: Optional[List[float]] = None
        self._cent_sum: Dict[str, float] = {}
        self._cent_n = 0

        self.think_boundary: Optional[int] = None

    def _softmax(self, logprobs: List[float]) -> List[float]:
        """Stable softmax over a list of log probabilities."""
        if not logprobs:
            return []
        m = max(logprobs)
        ex = [math.exp(lp - m) for lp in logprobs]
        total = sum(ex)
        if total == 0:
            return [0.0] * len(logprobs)
        return [e / total for e in ex]

    def _kl(self, cur: Dict[str, float], prev: Dict[str, float]) -> float:
        eps = 1e-10
        kl = 0.0
        for k, p in cur.items():
            if p <= 0:
                continue
            q = prev.get(k, eps)
            if q <= 0:
                q = eps
            ratio = p / q
            if ratio <= 0:
                continue
            kl += p * math.log(ratio)
        return kl

    def add(self, token_entry: Dict[str, Any]) -> None:
        """Add one token's logprobs to the trajectory.

        `token_entry` must contain `token`, `logprob`, and `top_logprobs`.
        """
        pos = self._pos
        self._pos += 1

        token_str = token_entry.get("token", "")
        chosen_logprob = float(token_entry.get("logprob")
                               if token_entry.get("logprob") is not None else 0.0)
        top = token_entry.get("top_logprobs") or []

        if not top:
            # No distribution available; we cannot compute features for this token.
            # Still count it for token totals.
            if _is_structural_token(token_str, self.structural_tokens, self._structural_stripped):
                self.structural.append(0.0)
            return

        top_logprobs = [float(t.get("logprob")
                              if t.get("logprob") is not None else -1e9) for t in top]
        top_tokens = [t.get("token", "") for t in top]
        probs = self._softmax(top_logprobs)

        ent = -sum(p * math.log(p + 1e-10) for p in probs if p > 0)
        top1 = max(probs) if probs else 0.0
        sorted_idx = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
        margin = (probs[sorted_idx[0]] - probs[sorted_idx[1]]) if len(sorted_idx) > 1 else 0.0

        # Surprisal and rank of the *chosen* token.
        surprisal = float(-chosen_logprob)
        chosen_idx = None
        for i, t in enumerate(top):
            if t.get("token") == token_str and abs(t.get("logprob", 0.0) - chosen_logprob) < 1e-6:
                chosen_idx = i
                break
        if chosen_idx is not None:
            # Rank is the chosen token's position in the probability-sorted top-N.
            rank = sorted_idx.index(chosen_idx) + 1
        else:
            rank = len(top) + 1

        # KL vs previous distribution.
        cur_dist = dict(zip(top_tokens, probs))
        if self._prev_p is not None and self._prev_idx is not None:
            prev = dict(zip(self._prev_idx, self._prev_p))
            self.kl_step.append(self._kl(cur_dist, prev))
        else:
            self.kl_step.append(0.0)

        if self._cent_n > 0:
            cent = {k: self._cent_sum.get(k, 0.0) / self._cent_n for k in cur_dist}
            self.kl_cent.append(self._kl(cur_dist, cent))
        else:
            self.kl_cent.append(0.0)

        # Update running centroid.
        for k, p in cur_dist.items():
            self._cent_sum[k] = self._cent_sum.get(k, 0.0) + p
        self._cent_n += 1

        self._prev_idx = top_tokens
        self._prev_p = probs

        # Thinking-boundary detection.
        if self.think_boundary is None and token_str in self.thinking_markers:
            self.think_boundary = pos + 1  # 1-based token count, matches kit

        # Structural vs semantic split.
        if _is_structural_token(token_str, self.structural_tokens, self._structural_stripped):
            self.structural.append(ent)
            return

        self.semantic.append(ent)
        self.semantic_pos.append(pos)
        self.top1.append(top1)
        self.margin.append(margin)
        self.surprisal.append(surprisal)
        self.rank.append(float(rank))
        self.kl_uniform.append(math.log(len(probs)) - ent)

    def stats(self) -> Dict[str, Any]:
        """Return the entropy feature dict for this generation."""
        s = self.semantic
        n_total = self._pos
        n_sem = len(s)

        if not s:
            empty = {
                "mean_entropy": 0, "max_entropy": 0, "head_entropy": 0,
                "tail_entropy": 0, "n_tokens": n_total, "n_semantic": 0,
                "plateau": False, "plateau_start_quartile": -1, "spike_quartile": -1,
                "spike_token_idx": -1, "quartile_entropies": [0, 0, 0, 0],
                "first_token_entropy": 0, "first3_mean": 0, "first5_mean": 0,
                "first10_mean": 0, "first10_max": 0, "first10_std": 0,
                "early_slope": 0, "early_vs_rest": 0, "first_to_max_ratio": 0,
                "q_slope": 0, "q_curvature": 0, "q_argmax": -1,
                "trajectory_ds": [],
                "phi_first": 0, "phi_first10_mean": 0, "phi_mean": 0,
                "margin_first": 0, "margin_mean": 0,
                "struct_ent_mean": 0, "struct_ent_std": 0,
                "think_boundary": self.think_boundary or 0,
                "think_frac": 0.0,
                "series_ds": {},
            }
            for name in ("kl_step", "kl_cent", "surprisal", "rank"):
                empty.update(_series_summary(name, []))
            empty.update(shape_features(empty))
            return empty

        n = len(s)
        q1 = max(1, n // 4)

        # Plateau detection on the semantic entropy series.
        plateau = False
        plateau_start = -1
        run = 0
        for i in range(n):
            window = s[max(0, i - 3):i + 1]
            if sum(window) / len(window) > self.plateau_threshold:
                run += 1
                if run >= 3 and plateau_start < 0:
                    plateau = True
                    plateau_start = i - run + 1
            else:
                run = 0

        max_idx = int(max(range(n), key=lambda i: s[i]))
        max_val = s[max_idx]
        # Quartile boundaries match the quartile_ents chunks below (the last
        # chunk absorbs the remainder when n is not divisible by 4). Must stay
        # identical to _calibrate_pipeline so a profile's fitted threshold
        # compares like with like.
        qsize = max(1, n // 4)
        spike_quartile = min(3, max_idx // qsize)

        quartile_ents = []
        for q in range(4):
            start = q * qsize
            end = (q + 1) * qsize if q < 3 else n
            chunk = s[start:end]
            quartile_ents.append(sum(chunk) / len(chunk) if chunk else 0.0)

        def _mean(xs):
            return sum(xs) / len(xs) if xs else 0.0

        first10 = s[:10]
        rest = s[10:]
        m10 = _mean(first10)
        k = len(first10)
        if k >= 3:
            xbar = (k - 1) / 2.0
            num = sum((i - xbar) * (v - m10) for i, v in enumerate(first10))
            den = sum((i - xbar) ** 2 for i in range(k))
            early_slope = num / den if den else 0.0
            var10 = sum((v - m10) ** 2 for v in first10) / k
            std10 = var10 ** 0.5
        else:
            early_slope = 0.0
            std10 = 0.0

        q_slope = quartile_ents[3] - quartile_ents[0]
        q_curvature = (quartile_ents[0] + quartile_ents[3]) - 2 * (
            (quartile_ents[1] + quartile_ents[2]) / 2)
        q_argmax = int(max(range(4), key=lambda i: quartile_ents[i]))

        trajectory_ds = _downsample(s, n=16)

        st = self.structural
        struct_ent_mean = _mean(st)
        struct_ent_std = (
            (sum((v - struct_ent_mean) ** 2 for v in st) / len(st)) ** 0.5
            if st else 0.0
        )

        out: Dict[str, Any] = {
            "mean_entropy": _mean(s),
            "max_entropy": max_val,
            "first_token_entropy": s[0],
            "first3_mean": _mean(s[:3]),
            "first5_mean": _mean(s[:5]),
            "first10_mean": m10,
            "first10_max": max(first10) if first10 else 0.0,
            "first10_std": std10,
            "early_slope": early_slope,
            "early_vs_rest": m10 - _mean(rest) if rest else 0.0,
            "first_to_max_ratio": (s[0] / max_val) if max_val > 0 else 0.0,
            "q_slope": q_slope,
            "q_curvature": q_curvature,
            "q_argmax": q_argmax,
            "trajectory_ds": trajectory_ds,
            "phi_first": self.top1[0] if self.top1 else 0.0,
            "phi_first10_mean": _mean(self.top1[:10]),
            "phi_mean": _mean(self.top1),
            "margin_first": self.margin[0] if self.margin else 0.0,
            "margin_mean": _mean(self.margin),
            "struct_ent_mean": struct_ent_mean,
            "struct_ent_std": struct_ent_std,
            "head_entropy": _mean(s[:q1]),
            "tail_entropy": _mean(s[-q1:]) if n > q1 else _mean(s),
            "n_tokens": n_total,
            "n_semantic": n_sem,
            "plateau": plateau,
            "plateau_start_quartile": min(3, plateau_start // qsize) if plateau_start >= 0 else -1,
            "spike_quartile": spike_quartile,
            "spike_token_idx": max_idx,
            "spike_relative_pos": max_idx / n,
            "quartile_entropies": [round(q, 4) for q in quartile_ents],
        }

        # Per-token series summaries and downsamples.
        series = {
            "kl_step": self.kl_step,
            "kl_cent": self.kl_cent,
            "margin": self.margin,
            "kl_uniform": self.kl_uniform,
            "surprisal": self.surprisal,
            "rank": self.rank,
        }
        out["series_ds"] = {k: _downsample(v) for k, v in series.items()}
        for name, xs in series.items():
            out.update(_series_summary(name, xs))

        # Thinking-phase splits.
        think_boundary = self.think_boundary
        out["think_boundary"] = think_boundary if think_boundary else 0
        out["think_frac"] = (think_boundary / max(n_total, 1)) if think_boundary else 0.0
        if think_boundary:
            bidx = sum(1 for p in self.semantic_pos if p < think_boundary)
            phase_series = {
                "ent": s,
                "phi": self.top1,
                "margin": self.margin,
                "kl_uniform": self.kl_uniform,
            }
            for name, xs in phase_series.items():
                t_xs = xs[:bidx]
                a_xs = xs[bidx:]
                out[f"think_{name}_mean"] = _mean(t_xs)
                out[f"think_{name}_std"] = (
                    (sum((v - out[f"think_{name}_mean"]) ** 2 for v in t_xs) / len(t_xs)) ** 0.5
                    if t_xs else 0.0
                )
                out[f"answer_{name}_mean"] = _mean(a_xs)
                out[f"answer_{name}_std"] = (
                    (sum((v - out[f"answer_{name}_mean"]) ** 2 for v in a_xs) / len(a_xs)) ** 0.5
                    if a_xs else 0.0
                )

        out.update(shape_features(out))
        return out


def detect_mode(entropy: Optional[Dict[str, Any]]) -> str:
    """'thinking' if the generation contained a detected thinking block,
    else 'nonthinking'.

    The ground truth is what the model emitted, not what the request asked
    for: a `/no_think` request the model ignores still produced thinking
    tokens. Detection uses the recorded think boundary/fraction. A thinking
    generation truncated before its close marker reads as 'nonthinking' —
    those are degenerate records anyway.
    """
    ent = entropy or {}
    if ent.get("think_boundary") or (ent.get("think_frac") or 0) > 0.02:
        return "thinking"
    return "nonthinking"


def profile_mode(profile: Optional[Dict[str, Any]]) -> Optional[str]:
    """The generation mode a profile was calibrated on, or None if the
    profile predates mode tracking (learned profiles and pipeline profiles
    both stamp it; anything older is treated as unknown rather than
    assumed)."""
    p = profile or {}
    mode = p.get("generation_mode")
    if mode in ("thinking", "nonthinking"):
        return mode
    cfg = p.get("config") or {}
    if "thinking" in cfg:
        return "thinking" if cfg["thinking"] else "nonthinking"
    return None


def from_logprobs(logprobs_content: List[Dict[str, Any]], **kwargs) -> Dict[str, Any]:
    """Convenience: build an `APIEntropyTrajectory` and return `stats()` in one call."""
    traj = APIEntropyTrajectory(**kwargs)
    for entry in logprobs_content:
        traj.add(entry)
    return traj.stats()
