"""Provider protocol: submit / poll / fetch. Real adapters are a later package."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Protocol, runtime_checkable

from ..models import EscalationRequest, EscalationResult, SubmitHandle

__all__ = ["Provider", "SubmitNotAccepted"]


class SubmitNotAccepted(Exception):
    """Raised by Provider.submit ONLY when the provider is certain that the job was not
    accepted and nothing is billable (rejected before sending, or an explicit rejection by
    the provider). Every other exception from submit is treated as ambiguous."""


@runtime_checkable
class Provider(Protocol):
    name: str
    supports_batch: bool

    def submit(self, requests: Sequence[EscalationRequest], *, model: str,
               mode: Literal["batch", "sync"]) -> SubmitHandle: ...

    def poll(self, handle: SubmitHandle) -> Literal["pending", "done", "failed"]: ...

    def fetch(self, handle: SubmitHandle) -> list[EscalationResult]: ...
