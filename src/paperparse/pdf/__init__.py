"""PDF text-layer extraction and rendering.

PyMuPDF is not thread-safe, and extraction pins a process-global PyMuPDF setting
(`textlayer.pinned_quad_corrections`). Every PyMuPDF use reachable from a benchmark pair
thread holds `PDF_LOCK` (re-entrant); LLM calls are never made while holding it.
"""
from __future__ import annotations

import functools
import threading
from typing import Any, Callable, TypeVar

__all__ = ["PDF_LOCK", "pdf_locked"]

PDF_LOCK = threading.RLock()

F = TypeVar("F", bound=Callable[..., Any])


def pdf_locked(fn: F) -> F:
    """Run `fn` while holding `PDF_LOCK`."""
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with PDF_LOCK:
            return fn(*args, **kwargs)
    return wrapper  # type: ignore[return-value]
