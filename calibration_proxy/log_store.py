# -*- coding: utf-8 -*-
"""Append-only local log for proxy requests, outcomes, and feedback."""
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


class LogStore:
    """Append JSONL records to a local file, with optional size rotation.

    Records are never mutated in place. Later outcomes are appended as new
    records keyed by `request_id`. This keeps the store safe and auditable.
    """

    def __init__(self, path: Optional[str] = None, max_size_mb: int = 100):
        self.path = Path(path) if path else Path.cwd() / "calibration_proxy.jsonl"
        self.max_size_mb = max_size_mb
        self._lock = threading.Lock()
        self._ensure_dir()

    def _ensure_dir(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _new_request_id(self) -> str:
        return str(uuid.uuid4())

    def append(self, record: Dict[str, Any]) -> str:
        """Append a record and return its request_id."""
        rid = record.get("request_id") or self._new_request_id()
        record["request_id"] = rid
        record.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            # Simple rotation by size.
            if self.path.exists() and self.path.stat().st_size > self.max_size_mb * 1024 * 1024:
                base = self.path.with_suffix("")
                rotated = Path(f"{base}.{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}.jsonl")
                try:
                    os.replace(self.path, rotated)
                except OSError:
                    pass
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        return rid

    def add_outcome(self, request_id: str, outcome: Dict[str, Any]) -> None:
        """Append an outcome record linked to a prior request."""
        self.append({
            "event": "outcome",
            "request_id": request_id,
            "outcome": outcome,
        })

    def iter_records(self) -> Iterable[Dict[str, Any]]:
        """Yield all records in order."""
        if not self.path.exists():
            return
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue

    def iter_requests(self) -> Iterable[Dict[str, Any]]:
        """Yield only top-level request records (exclude outcome-only events)."""
        for r in self.iter_records():
            if r.get("event") == "outcome":
                continue
            yield r

    def last_n(self, n: int) -> list:
        """Return the last n request records (newest last)."""
        records = list(self.iter_requests())
        return records[-n:] if n < len(records) else records

    def count_requests(self) -> int:
        """Count request records without materializing the full list."""
        return sum(1 for _ in self.iter_requests())
