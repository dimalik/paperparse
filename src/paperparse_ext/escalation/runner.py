"""Run escalation requests through one provider under the budget (design §4.6)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date
from typing import Literal

from .budget import Budget
from .estimate import estimate
from .models import EscalationRequest, EscalationResult
from .overlay import OverlayStore
from .pricing import PriceBook, resolve
from .providers.base import Provider, SubmitNotAccepted
from .results import ResultStore

__all__ = ["run_escalation", "EscalationRunError", "UnresolvedReservations",
           "ProviderProtocolError", "IncompleteFetch"]

ProtocolReason = Literal["duplicate_ids", "unknown_ids", "identity_mismatch"]


class EscalationRunError(RuntimeError):
    """Base of the run errors that leave money-relevant state for an operator."""


class UnresolvedReservations(EscalationRunError):
    def __init__(self, request_ids: list[str]) -> None:
        super().__init__(
            f"requests with open reservations: {', '.join(request_ids)}; reconcile with the "
            f"provider, then Budget.settle or Budget.release them before running again")
        self.request_ids = request_ids


class ProviderProtocolError(EscalationRunError):
    def __init__(self, reason: ProtocolReason, provider: str) -> None:
        super().__init__(f"provider {provider} returned an invalid result list "
                         f"({reason}); reservations kept on hold")
        self.reason = reason


class IncompleteFetch(EscalationRunError):
    def __init__(self, *, results: list[EscalationResult], missing: list[str]) -> None:
        super().__init__(f"{len(missing)} submitted request(s) without a result: "
                         f"{', '.join(missing)}; reservations kept on hold")
        self.results = results
        self.missing = missing


def _protocol_problem(fetched: Sequence[EscalationResult], todo_ids: set[str],
                      identity: tuple[str, str, str]) -> ProtocolReason | None:
    ids = [r.request_id for r in fetched]
    if len(set(ids)) != len(ids):
        return "duplicate_ids"
    if any(i not in todo_ids for i in ids):
        return "unknown_ids"
    if any((r.provider, r.model, r.mode) != identity for r in fetched):
        return "identity_mismatch"
    return None


def run_escalation(requests: Sequence[EscalationRequest], *, provider: Provider, model: str,
                   mode: Literal["batch", "sync"], book: PriceBook, budget: Budget,
                   results: ResultStore, overlays: OverlayStore, on: date,
                   max_polls: int = 100, sleep: Callable[[float], None] = lambda s: None
                   ) -> list[EscalationResult]:
    prov_name, bare = resolve(book, model)
    if prov_name != provider.name:
        raise ValueError(f"model {model!r} belongs to provider {prov_name!r}, "
                         f"not {provider.name!r}")
    todo = [r for r in requests if not results.has_ok(r.request_id, provider.name, bare)]
    if not todo:
        return []

    # A request with an open reservation may already be billed: never resubmit it.
    open_ids = budget.spent()["open_reservations"]
    unresolved = [r.request_id for r in todo if r.request_id in open_ids]
    if unresolved:
        raise UnresolvedReservations(unresolved)

    est = estimate(todo, f"{prov_name}/{bare}", mode=mode, on=on, book=book)
    budget.reserve(todo, est)

    def release_all() -> None:
        for r in todo:
            budget.release(r.request_id)

    try:
        handle = provider.submit(todo, model=bare, mode=mode)
    except SubmitNotAccepted:
        release_all()
        raise
    except BaseException as exc:
        # Ambiguous: the job may have been accepted. Keep the money reserved; record only
        # the exception type name (a provider message can carry request headers).
        for r in todo:
            budget.hold(r.request_id, "submit_ambiguous", type(exc).__name__)
        raise

    state = "pending"
    for i in range(max_polls):
        state = provider.poll(handle)
        if state != "pending":
            break
        if i + 1 < max_polls:
            sleep(1.0)
    if state != "done":
        # Revisit before real providers (design doc §8, gate "Before N5").
        release_all()
        raise RuntimeError(f"provider {provider.name} handle {handle.handle_id}: "
                           f"{'failed' if state == 'failed' else 'not done after ' + str(max_polls) + ' polls'}")

    fetched = provider.fetch(handle)
    by_id = {r.request_id: r for r in todo}
    reason = _protocol_problem(fetched, set(by_id), (provider.name, bare, mode))
    if reason is not None:
        for r in todo:
            budget.hold(r.request_id, "fetch_protocol_error", reason)
        raise ProviderProtocolError(reason, provider.name)

    for res in fetched:
        req = by_id[res.request_id]
        results.add(res)
        budget.settle(res, req.source_sha256)
        if res.status == "ok":
            overlays.propose(req, res)

    got = {res.request_id for res in fetched}
    missing = [r.request_id for r in todo if r.request_id not in got]
    if missing:
        for rid in missing:
            budget.hold(rid, "fetch_missing_result")
        raise IncompleteFetch(results=fetched, missing=missing)
    return fetched
