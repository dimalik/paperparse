"""Content-hash cache for LLM calls (design §13).

Keys are the sha256 of the canonical JSON of everything that determines the model's
output (model tag, stage, prompt version, sampling knobs, schema, attempt, messages).
Image data-URLs are replaced by ``"sha256:<hex of decoded bytes>"`` both in the key
material and in the stored request, so cache files never contain base64 payloads.
Transport settings (``base_url``, ``timeout``) are deliberately not part of the key.
A request that reached the server but gave an unusable answer is stored as a *failure
record* under its normal key (``put_failure``: the entry plus ``"failure": {type,
message}``); only ``ro`` reads it (the client re-raises it), ``rw`` treats it as a miss.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

MODES = ("rw", "ro", "refresh", "off")


class CacheMiss(LookupError):
    """Raised (by the client) when a ``ro`` cache has no entry for a request."""


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _hash_data_url(url: str) -> str | None:
    """Return ``sha256:<hex>`` for a base64 data-URL, else None."""
    if not url.startswith("data:"):
        return None
    header, sep, payload = url.partition(",")
    if not sep or not header.endswith(";base64"):
        return None
    raw = base64.b64decode(payload)
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def normalize_messages(obj: Any) -> Any:
    """Deep-copy ``obj`` with every base64 data-URL string replaced by its content hash."""
    if isinstance(obj, dict):
        return {k: normalize_messages(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [normalize_messages(v) for v in obj]
    if isinstance(obj, str):
        hashed = _hash_data_url(obj)
        return hashed if hashed is not None else obj
    return obj


def key_material(
    *,
    model_tag: str,
    stage: str,
    prompt_version: str,
    think: bool,
    max_tokens: int,
    temperature: float,
    json_schema: dict | None,
    attempt: int,
    messages: list[dict],
) -> dict:
    """The (image-hashed) request description that is hashed into the key and stored."""
    return {
        "model_tag": model_tag,
        "stage": stage,
        "prompt_version": prompt_version,
        "think": think,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "json_schema": json_schema,
        "attempt": attempt,
        "messages": normalize_messages(messages),
    }


def make_key(
    *,
    model_tag: str,
    stage: str,
    prompt_version: str,
    think: bool,
    max_tokens: int,
    temperature: float,
    json_schema: dict | None,
    attempt: int,
    messages: list[dict],
) -> str:
    material = key_material(
        model_tag=model_tag,
        stage=stage,
        prompt_version=prompt_version,
        think=think,
        max_tokens=max_tokens,
        temperature=temperature,
        json_schema=json_schema,
        attempt=attempt,
        messages=messages,
    )
    return hashlib.sha256(canonical_json(material).encode("utf-8")).hexdigest()


class LLMCache:
    """On-disk cache at ``<dir>/<key[:2]>/<key>.json``.

    Modes: ``rw`` read+write; ``ro`` read only (the client raises ``CacheMiss`` on a
    miss); ``refresh`` never reads, always writes; ``off`` neither reads nor writes.
    """

    def __init__(self, dir: str | os.PathLike[str], mode: str = "rw") -> None:
        if mode not in MODES:
            raise ValueError(f"unknown cache mode {mode!r}; expected one of {MODES}")
        self.dir = Path(dir)
        self.mode = mode

    @property
    def readable(self) -> bool:
        return self.mode in ("rw", "ro")

    @property
    def writable(self) -> bool:
        return self.mode in ("rw", "refresh")

    def path(self, key: str) -> Path:
        return self.dir / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        """Return the stored entry ``{key, request, response, created}`` (a failure
        record also has ``failure``; see `put_failure`) or None."""
        if not self.readable:
            return None
        p = self.path(key)
        try:
            with p.open("r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return None
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None  # corrupt entry: treat as a miss

    def put(self, key: str, request: dict, response: dict) -> None:
        if not self.writable:
            return
        self._write(key, {"key": key, "request": normalize_messages(request),
                          "response": response, "created": time.time()})

    def put_failure(self, key: str, request: dict, failure_type: str, message: str,
                    response: dict | None = None) -> None:
        """Record a failed attempt (an exception class name + message) under `key`.

        Never replaces an answer entry (an existing readable entry without a
        ``"failure"`` key); an answer (`put`) always replaces a failure record."""
        if not self.writable:
            return
        p = self.path(key)
        try:
            with p.open("r", encoding="utf-8") as f:
                old = json.load(f)
            if not (isinstance(old, dict) and "failure" in old):
                return
        except FileNotFoundError:
            pass
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass  # corrupt entry: overwrite
        self._write(key, {"key": key, "request": normalize_messages(request),
                          "response": response, "created": time.time(),
                          "failure": {"type": failure_type, "message": message}})

    def _write(self, key: str, entry: dict) -> None:
        """Atomic write of `entry` (never stores base64 payloads: callers normalise)."""
        p = self.path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{key}.", suffix=".tmp", dir=p.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(canonical_json(entry))
            os.replace(tmp, p)
        except BaseException:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            raise
