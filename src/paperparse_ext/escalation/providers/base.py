"""Provider protocol: submit / poll / fetch / reconcile. Real adapters are a later package."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, Protocol, runtime_checkable

from ..models import EscalationRequest, EscalationResult, SubmitHandle

__all__ = ["Provider", "SubmitNotAccepted", "Billing"]

# Answer of Provider.reconcile. "not_billable" is a promise by the adapter: the job is
# terminal (failed, cancelled or expired) and nothing was or will be charged for it.
# Anything the adapter cannot state with certainty is "unknown".
Billing = Literal["not_billable", "billable", "unknown"]


class SubmitNotAccepted(Exception):
    """Raised by Provider.submit ONLY when the provider is certain that the job was not
    accepted and nothing is billable (rejected before sending, or an explicit rejection by
    the provider). Every other exception from submit is treated as ambiguous."""


@runtime_checkable
class Provider(Protocol):
    name: str
    supports_batch: bool

    def submit(self, requests: Sequence[EscalationRequest], *, model: str,
               mode: Literal["batch", "sync"], max_output_tokens: Mapping[str, int],
               idempotency_key: str) -> SubmitHandle:
        """`max_output_tokens` maps every request id to its output-token limit; the adapter
        must pass it to the provider so that the reserved amount is a bound.

        `idempotency_key` is derived from the request ids and their attempt numbers. A
        second submit with the same key must not create (or bill) a second job; it returns
        the first submission's handle. How a real provider honours it is a condition of
        the first adapter (design §8.1)."""
        ...

    def poll(self, handle: SubmitHandle) -> Literal["pending", "done", "failed"]: ...

    def fetch(self, handle: SubmitHandle) -> list[EscalationResult]: ...

    def reconcile(self, handle: SubmitHandle) -> Billing: ...
