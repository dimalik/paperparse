"""Append-only event log ``<corpus>/log/events-YYYY-MM.jsonl`` (design §9.2).

One JSON object per line: ``{"ts", "session", "type", "components", "data"}``. Each line is one
``write`` on a file opened with ``O_APPEND``, so concurrent writers do not interleave lines.
Texts and credentials are never put into events.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .config import log_dir

__all__ = ["append", "log_path"]


def log_path(corpus: Path, when: datetime | None = None) -> Path:
    when = when or datetime.now(timezone.utc)
    return log_dir(corpus) / f"events-{when:%Y-%m}.jsonl"


def append(corpus: Path, type: str, data: dict, session: str | None = None, components: dict | None = None) -> dict:
    now = datetime.now(timezone.utc)
    ev = {"ts": now.strftime("%Y-%m-%dT%H:%M:%S.%fZ"), "session": session, "type": type,
          "components": components, "data": data}
    line = (json.dumps(ev, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    path = log_path(Path(corpus), now)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)
    return ev
