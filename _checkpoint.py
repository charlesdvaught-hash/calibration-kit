# -*- coding: utf-8 -*-
"""Resumable checkpointing for long calibration runs.

A full calibration is hours of GPU work. Without checkpointing, any
interruption — a crash, a reboot, a closed terminal, an OOM on the last
task — throws all of it away, which in practice means long runs never get
repeated and the evidence base stays thin.

HOW IT WORKS
  Every completed unit of work (one probe generation, one intervention
  attempt) is appended to `_ckpt_<label>.jsonl` and flushed immediately.
  A sidecar `_ckpt_<label>.meta.json` records a *run signature*: the model
  label, the exact sampling preset, repeat count, task id list, and the
  pipeline version.

  On restart, the checkpoint is reused ONLY if the signature matches
  exactly. Change the temperature, the repeat count, the task set, or the
  pipeline version and the old checkpoint is refused, not silently mixed
  in — half a run at temp 0.0 and half at temp 0.7 is worse than no run.

  On successful completion the checkpoint files are deleted.

USAGE
    ck = Checkpoint(BENCH, label, signature, enabled=True)
    if ck.has(key):
        rec = ck.get(key)
    else:
        rec = do_expensive_work()
        ck.add(key, rec)
    ...
    ck.finalize()
"""

import os
import json
import time

# Bump when a change alters what a run *means* (task bank, scoring,
# sandbox semantics, entropy computation). Old checkpoints are then
# refused rather than mixed with new results.
PIPELINE_VERSION = "2026.09.04"


def make_signature(label, preset, n_repeats, task_ids, thinking=False,
                   architect=None):
    """Build the run signature that gates checkpoint reuse."""
    return {
        "pipeline_version": PIPELINE_VERSION,
        "label": label,
        "preset": {k: preset[k] for k in sorted(preset)},
        "n_repeats": n_repeats,
        "thinking": bool(thinking),
        "architect": architect,
        "task_ids": sorted(task_ids),
    }


def _keystr(key):
    return "|".join(str(k) for k in key)


class Checkpoint:
    """Append-only, flush-on-write checkpoint keyed by unit of work."""

    def __init__(self, directory, label, signature, enabled=True):
        self.enabled = enabled
        self.signature = signature
        self.jsonl = os.path.join(directory, f"_ckpt_{label}.jsonl")
        self.meta = os.path.join(directory, f"_ckpt_{label}.meta.json")
        self._done = {}          # keystr -> record
        self._fh = None
        self._durations = []     # seconds per completed unit, this session
        self.resumed = 0

        if not self.enabled:
            return

        if self._signature_matches():
            self._load()
        else:
            self._discard_stale()

        self._fh = open(self.jsonl, "a", encoding="utf-8")
        if not os.path.exists(self.meta) or not self._signature_matches():
            with open(self.meta, "w", encoding="utf-8") as f:
                json.dump(self.signature, f, indent=2, sort_keys=True,
                          default=str)

    # ── signature handling ──────────────────────────────────────────────
    def _signature_matches(self):
        if not (os.path.exists(self.meta) and os.path.exists(self.jsonl)):
            return False
        try:
            with open(self.meta, encoding="utf-8") as f:
                old = json.load(f)
        except (OSError, ValueError):
            return False
        a = json.dumps(old, sort_keys=True, default=str)
        b = json.dumps(self.signature, sort_keys=True, default=str)
        return a == b

    def _discard_stale(self):
        for p in (self.jsonl, self.meta):
            if os.path.exists(p):
                stale = p + ".stale"
                try:
                    if os.path.exists(stale):
                        os.remove(stale)
                    os.rename(p, stale)
                    print(f"  Checkpoint: run settings changed since last "
                          f"attempt — old data set aside as "
                          f"{os.path.basename(stale)}, starting fresh.",
                          flush=True)
                except OSError:
                    pass

    def _load(self):
        try:
            with open(self.jsonl, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        continue  # torn final write — drop it
                    self._done[entry["_key"]] = entry["record"]
        except OSError:
            self._done = {}
        self.resumed = len(self._done)
        if self.resumed:
            print(f"  Checkpoint: resuming — {self.resumed} completed units "
                  f"reloaded, they will not be re-run.", flush=True)

    # ── work tracking ───────────────────────────────────────────────────
    def has(self, key):
        return self.enabled and _keystr(key) in self._done

    def get(self, key):
        return self._done[_keystr(key)]

    def add(self, key, record, duration=None):
        if duration is not None:
            self._durations.append(duration)
        if not self.enabled:
            return
        ks = _keystr(key)
        self._done[ks] = record
        self._fh.write(json.dumps({"_key": ks, "record": record},
                                  default=str) + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def records(self, phase):
        """All reloaded+new records for one phase, in insertion order."""
        return [r for r in self._done.values() if r.get("phase") == phase]

    # ── progress reporting ──────────────────────────────────────────────
    def eta(self, remaining_units):
        """Human-readable ETA from this session's own timings, or None."""
        if remaining_units <= 0 or len(self._durations) < 3:
            return None
        avg = sum(self._durations[-20:]) / len(self._durations[-20:])
        return _fmt_duration(avg * remaining_units)

    def finalize(self):
        """Run completed — drop the checkpoint."""
        if self._fh:
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None
        if not self.enabled:
            return
        for p in (self.jsonl, self.meta):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass


def _fmt_duration(seconds):
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    mnt, s = divmod(rem, 60)
    if h:
        return f"{h}h{mnt:02d}m"
    if mnt:
        return f"{mnt}m{s:02d}s"
    return f"{s}s"


fmt_duration = _fmt_duration
