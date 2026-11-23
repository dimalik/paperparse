"""Run escalation requests through one provider under the budget (design §4.6–§4.7).

Money rules (design §4.7, §8.1 "Before N5"):
- every reservation has an attempt number; a result is stored at most once per
  (request id, attempt) and settles only the reservation of its own attempt;
- a reservation is released only when it is certain that nothing is billable: the adapter
  raised ``SubmitNotAccepted``, or ``Provider.reconcile`` answered ``not_billable``;
- a billed result is never dropped: without an open reservation of its attempt it is still
  stored and settled, flagged ``settled_without_reservation``;
- an intent record is written before ``Provider.submit``; the handle is written before the
  first poll; ``resume_escalation`` continues from the persisted handles and intents, even
  after a re-parse;
- write order for a fetched result: result (fsynced) → settle → overlay.
"""

from __future__ import annotations

import hashlib
import logging
from collections import Counter
from dataclasses import dataclass
from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import date
from typing import Literal

from .budget import Budget, HoldEvent, SettleOutcome
from .estimate import estimate
from .handles import HandleConflict, HandleRecord, HandleStore, Intent
from .models import EscalationRequest, EscalationResult, canonical_json, requests_from_manifest
from .overlay import OverlayStore, overlay_id
from .pricing import NoValidPrice, PriceBook, UnknownModel, price_for, resolve
from .providers.base import Billing, Provider, SubmitNotAccepted
from .results import ResultStore

__all__ = ["run_escalation", "resume_escalation", "reconcile_handle", "RunResults",
           "EscalationRunError", "UnresolvedReservations", "ProviderProtocolError",
           "IncompleteFetch", "PollExhausted", "ProviderJobFailed", "UnverifiedPrice",
           "UnsupportedMode", "MAX_ERROR_ATTEMPTS", "idempotency_key", "Paper", "ALL",
           "ResumeResults", "ResumeFailed", "ResultConflict"]

log = logging.getLogger(__name__)

ProtocolReason = Literal["duplicate_ids", "unknown_ids", "identity_mismatch",
                         "duplicate_handle"]
MAX_ERROR_ATTEMPTS = 2  # an `error` result is resubmitted once, then terminal
_TOLERANCE_SHARE, _TOLERANCE_USD = 0.01, 0.01  # settle check: 1 % or one cent


class EscalationRunError(RuntimeError):
    """Base of the run errors that leave money-relevant state for an operator."""


class UnresolvedReservations(EscalationRunError):
    def __init__(self, request_ids: list[str]) -> None:
        super().__init__(
            f"requests with an open reservation, open handle or ambiguous submission: "
            f"{', '.join(request_ids)}; run resume_escalation for open handles, or "
            f"reconcile_handle with the provider; release by hand only what the provider "
            f"confirms was not billed")
        self.request_ids = request_ids


class ProviderProtocolError(EscalationRunError):
    def __init__(self, reason: ProtocolReason, provider: str) -> None:
        super().__init__(f"provider {provider} returned an invalid result list or handle "
                         f"({reason}); reservations kept on hold")
        self.reason = reason


class IncompleteFetch(EscalationRunError):
    def __init__(self, *, results: list[EscalationResult], missing: list[str]) -> None:
        super().__init__(f"{len(missing)} submitted request(s) without a result: "
                         f"{', '.join(missing)}; reservations kept on hold")
        self.results = results
        self.missing = missing


class PollExhausted(EscalationRunError):
    def __init__(self, provider: str, handle_id: str, polls: int) -> None:
        super().__init__(f"provider {provider} handle {handle_id}: not done after {polls} "
                         f"polls; reservations kept on hold, resume or reconcile the handle")
        self.handle_id = handle_id


class ProviderJobFailed(EscalationRunError):
    def __init__(self, provider: str, handle_id: str, billing: Billing) -> None:
        kept = ("reservations released" if billing == "not_billable"
                else "reservations kept on hold")
        super().__init__(f"provider {provider} handle {handle_id}: failed (billing "
                         f"{billing}); {kept}")
        self.handle_id = handle_id
        self.billing = billing
        self.released = billing == "not_billable"


class ResultConflict(EscalationRunError):
    def __init__(self, request_id: str, attempt: int) -> None:
        super().__init__(f"request {request_id} attempt {attempt}: the fetched result differs "
                         f"from the stored one; reservation held, nothing settled")
        self.request_id = request_id
        self.attempt = attempt


class ResumeFailed(EscalationRunError):
    def __init__(self, failures: list[tuple[str, str]], *,
                 results: list[EscalationResult]) -> None:
        listed = ", ".join(f"{h} ({t})" for h, t in failures)
        super().__init__(f"{len(failures)} handle(s) failed during resume and were held: "
                         f"{listed}; the other handles in scope were processed")
        self.failures = failures
        self.results = results


class UnverifiedPrice(ValueError):
    pass


class UnsupportedMode(ValueError):
    pass


class RunResults(list):
    """The newly settled results of a run, plus the requests skipped as terminal."""

    def __init__(self, results: Sequence[EscalationResult] = (),
                 skipped: Mapping[str, str] | None = None) -> None:
        super().__init__(results)
        self.skipped: dict[str, str] = dict(skipped or {})

    @property
    def skip_counts(self) -> dict[str, int]:
        return dict(Counter(self.skipped.values()))


def idempotency_key(attempts: Mapping[str, int]) -> str:
    """Key of one submission: a hash of its (request id, attempt) pairs."""
    pairs = sorted([rid, int(n)] for rid, n in attempts.items())
    return hashlib.sha256(canonical_json(pairs).encode("utf-8")).hexdigest()[:32]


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


def _hold_all(budget: Budget, ids: Sequence[str], event: HoldEvent, detail: str,
              original: BaseException) -> None:
    """Hold every id; a hold failure never masks `original` (the caller raises it).

    A failure is logged by type name only, chained as the ``__context__`` of `original`
    (if it has none) and added as a note."""
    failures: list[BaseException] = []
    for rid in ids:
        try:
            budget.hold(rid, event, detail)
        except BaseException as hold_exc:  # noqa: BLE001 - must not mask `original`
            failures.append(hold_exc)
            log.error("budget.hold(%s) failed for request %s: %s", event, rid,
                      type(hold_exc).__name__)
    if not failures:
        return
    names = sorted({type(f).__name__ for f in failures})
    original.add_note(f"budget.hold({event}) failed for {len(failures)} request(s): "
                      f"{', '.join(names)}")
    first = failures[0]
    if first.__context__ is original:
        first.__context__ = None  # no cycle original -> first -> original
    if original.__context__ is None:
        original.__context__ = first


def _open_of(budget: Budget, attempts: Mapping[str, int]) -> list[str]:
    """Request ids whose open reservation is of the given attempt."""
    open_now = budget.open_reservations()
    return [rid for rid, n in attempts.items()
            if rid in open_now and open_now[rid]["attempt"] == n]


def _default_handles(results: ResultStore) -> HandleStore:
    return HandleStore(results.path.with_name("handles.jsonl"))


def _prices(book: PriceBook, provider: str, model: str, mode: str, on: date
            ) -> tuple[float, float] | None:
    try:
        e = price_for(book, provider, model, on)
    except (UnknownModel, NoValidPrice):
        return None
    if mode == "batch":
        p_in, p_out = e.batch_in_usd_per_mtok, e.batch_out_usd_per_mtok
    else:
        p_in, p_out = e.in_usd_per_mtok, e.out_usd_per_mtok
    if p_in is None or p_out is None:
        return None
    return p_in, p_out


def _checked_amount(res: EscalationResult, book: PriceBook, price_on: date,
                    settle_on: date) -> tuple[float, list[str]]:
    """(amount to settle, flags). The amount is the larger of the billed cost and the cost
    computed from the reported tokens at the price valid on `price_on` (the submit date on
    the intent). The tolerance (1 % or one cent, whichever is larger) only sets the flag
    ``settle_mismatch``; ``price_changed_since_submit`` is set when the price valid on
    `settle_on` differs."""
    billed = res.usage.cost_usd
    prices = _prices(book, res.provider, res.model, res.mode, price_on)
    if prices is None:
        return billed, ["price_unchecked"]
    p_in, p_out = prices
    computed = (res.usage.input_tokens * p_in + res.usage.output_tokens * p_out) / 1e6
    flags: list[str] = []
    if abs(billed - computed) > max(_TOLERANCE_SHARE * computed, _TOLERANCE_USD):
        log.warning("request %s: billed %.6f USD, tokens x price %.6f USD",
                    res.request_id, billed, computed)
        flags.append("settle_mismatch")
    if settle_on != price_on:
        now_prices = _prices(book, res.provider, res.model, res.mode, settle_on)
        if now_prices is not None and now_prices != prices:
            flags.append("price_changed_since_submit")
    return max(billed, computed), flags


def _ensure_overlay(req: EscalationRequest, stored: EscalationResult,
                    overlays: OverlayStore) -> None:
    """Propose the overlay of a settled ok result unless it exists (or is stale)."""
    if stored.status != "ok" or stored.output is None or stored.stale:
        return
    oid = overlay_id(req.request_id, stored.provider, stored.model)
    if any(o.overlay_id == oid for o in overlays.all()):
        return
    overlays.propose(req, stored)


_SAME_FIELDS = ("request_id", "provider", "model", "mode", "status", "output", "error",
                "usage")


def _differs(a: EscalationResult, b: EscalationResult) -> bool:
    return any(getattr(a, f) != getattr(b, f) for f in _SAME_FIELDS)


Standing = Literal["current", "stale", "undecided"]


def _settle_stored(req: EscalationRequest, stored: EscalationResult, attempt: int, *,
                   standing: Standing, limit: int | None, budget: Budget,
                   overlays: OverlayStore, book: PriceBook, price_on: date,
                   settle_on: date) -> SettleOutcome:
    """Settle a stored result of its own attempt, then propose its overlay if current."""
    usd, flags = _checked_amount(stored, book, price_on, settle_on)
    if limit is not None and stored.usage.output_tokens > limit:
        flags.append("output_over_limit")
        log.warning("request %s billed %d output tokens above its limit %d",
                    stored.request_id, stored.usage.output_tokens, limit)
    outcome = budget.settle_attempt(stored, req.source_sha256, attempt, usd=usd,
                                    flags=flags)
    if outcome == "without_reservation":
        log.warning("request %s attempt %d: billed result had no open reservation; "
                    "settled with flag settled_without_reservation",
                    stored.request_id, attempt)
    if standing == "current":
        _ensure_overlay(req, stored, overlays)
    return outcome


def _record(req: EscalationRequest, res: EscalationResult, attempt: int, *,
            standing: Standing, limit: int | None, budget: Budget, results: ResultStore,
            overlays: OverlayStore, book: PriceBook, price_on: date, settle_on: date
            ) -> EscalationResult | None:
    """Store (once per attempt) → settle (once per attempt) → overlay, under the ledger
    lock. Returns the stored result if this call settled it, None for a duplicate.
    A stored result of the same attempt that differs from `res` raises ResultConflict
    (after holding the attempt's reservation): it is never taken for a duplicate."""
    with budget.locked():
        stored = results.get_attempt(res.request_id, res.provider, res.model, attempt)
        if stored is not None and _differs(stored, res):
            err = ResultConflict(res.request_id, attempt)
            _hold_all(budget, _open_of(budget, {res.request_id: attempt}),
                      "result_conflict", "", err)
            raise err
        if stored is None:
            stored = res.model_copy(update={"attempt": attempt,
                                            "stale": standing == "stale"})
            results.add(stored)
        outcome = _settle_stored(req, stored, attempt, standing=standing, limit=limit,
                                 budget=budget, overlays=overlays, book=book,
                                 price_on=price_on, settle_on=settle_on)
    return None if outcome == "duplicate" else stored


def _drive(rec: HandleRecord, *, provider: Provider, budget: Budget, results: ResultStore,
           overlays: OverlayStore, handles: HandleStore, book: PriceBook, settle_on: date,
           standing: Callable[[EscalationRequest], Standing], max_polls: int,
           sleep: Callable[[float], None]) -> list[EscalationResult]:
    """Poll, fetch, store, settle and propose for one persisted handle."""
    handle, intent = rec.handle, rec.intent
    ids = list(handle.request_ids)
    attempts = {rid: intent.attempts[rid] for rid in ids}
    price_on = intent.submitted_on or settle_on

    state = "pending"
    try:
        for i in range(max_polls):
            state = provider.poll(handle)
            if state != "pending":
                break
            if i + 1 < max_polls:
                sleep(1.0)
    except BaseException as exc:
        _hold_all(budget, _open_of(budget, attempts), "poll_error", type(exc).__name__, exc)
        raise

    if state == "failed":
        try:
            billing: Billing = provider.reconcile(handle)
        except Exception as exc:  # noqa: BLE001 - an unanswered reconcile is "unknown"
            log.error("reconcile of handle %s failed: %s", handle.handle_id,
                      type(exc).__name__)
            billing = "unknown"
        err = ProviderJobFailed(provider.name, handle.handle_id, billing)
        if billing == "not_billable":
            for rid, n in attempts.items():
                budget.release(rid, attempt=n)
            handles.close(handle.provider, handle.handle_id, "not_billable")
            raise err
        _hold_all(budget, _open_of(budget, attempts), "provider_failed", billing, err)
        raise err
    if state != "done":
        err = PollExhausted(provider.name, handle.handle_id, max_polls)
        _hold_all(budget, _open_of(budget, attempts), "poll_exhausted", "", err)
        raise err

    try:
        fetched = provider.fetch(handle)
    except BaseException as exc:
        _hold_all(budget, _open_of(budget, attempts), "fetch_error", type(exc).__name__, exc)
        raise
    reason = _protocol_problem(fetched, set(ids),
                               (handle.provider, handle.model, handle.mode))
    if reason is not None:
        err = ProviderProtocolError(reason, provider.name)
        _hold_all(budget, _open_of(budget, attempts), "fetch_protocol_error", reason, err)
        raise err

    processed: list[EscalationResult] = []
    for res in fetched:
        rid = res.request_id
        req = intent.requests[rid]
        out = _record(req, res, attempts[rid], standing=standing(req),
                      limit=intent.max_output_tokens.get(rid), budget=budget,
                      results=results, overlays=overlays, book=book, price_on=price_on,
                      settle_on=settle_on)
        if out is not None:
            processed.append(out)

    got = {res.request_id for res in fetched}
    missing = [rid for rid in ids if rid not in got]
    if missing:
        err = IncompleteFetch(results=processed, missing=missing)
        _hold_all(budget, _open_of(budget, {m: attempts[m] for m in missing}),
                  "fetch_missing_result", "", err)
        raise err
    handles.close(handle.provider, handle.handle_id, "settled")
    return processed


def _hold_ambiguous_intents(handles: HandleStore, budget: Budget, provider: str) -> set[str]:
    """Hold (``submit_ambiguous``) the open reservations of intents that have no handle and
    no settled result; return their request ids."""
    out: set[str] = set()
    open_now = budget.open_reservations()
    for intent in handles.ambiguous_intents(provider):
        for rid, n in intent.attempts.items():
            cur = open_now.get(rid)
            if cur is None or cur["attempt"] != n:
                continue
            out.add(rid)
            if cur["held"] is None:
                budget.hold(rid, "submit_ambiguous", "intent_without_handle")
    return out


def run_escalation(requests: Sequence[EscalationRequest], *, provider: Provider, model: str,
                   mode: Literal["batch", "sync"], book: PriceBook, budget: Budget,
                   results: ResultStore, overlays: OverlayStore, on: date,
                   max_polls: int = 100, sleep: Callable[[float], None] = lambda s: None,
                   handles: HandleStore | None = None,
                   allow_unverified_price: bool = False,
                   retry: Collection[str] = ()) -> RunResults:
    """Submit the requests that need it; return the newly settled results.

    A request is skipped when it has a stored ok result, or is terminal: a stored
    ``refused`` result, or ``error`` results of MAX_ERROR_ATTEMPTS attempts (`retry` lists
    request ids that override this). `handles` defaults to ``handles.jsonl`` next to the
    result store. `allow_unverified_price` is the explicit confirmation needed to spend on
    a price marked ``verified: false``. `on` is the price date of the submission; it is
    recorded on the intent.
    """
    prov_name, bare = resolve(book, model)
    if prov_name != provider.name:
        raise ValueError(f"model {model!r} belongs to provider {prov_name!r}, "
                         f"not {provider.name!r}")
    if mode == "batch" and not provider.supports_batch:
        raise UnsupportedMode(f"provider {provider.name} does not support batch mode")
    if handles is None:
        handles = _default_handles(results)
    retry = set(retry)

    # One locked step: settle stored-but-unsettled results of their own attempt; for each
    # request "stored ok result, open reservation, open handle or ambiguous intent — else
    # reserve"; write the intent; submit; record the handle. Two processes cannot both
    # reserve (and submit) one request, and no process sees an intent of another one
    # before its handle is written.
    with budget.locked():
        _hold_ambiguous_intents(handles, budget, provider.name)
        stored_of = {r.request_id: results.all_for(r.request_id, prov_name, bare)
                     for r in requests}
        open_before = budget.open_reservations()
        for r in requests:
            for st in stored_of[r.request_id]:
                if st.attempt is None:
                    continue  # untagged: never settles anything
                cur = open_before.get(r.request_id)
                if cur is not None and cur["attempt"] == st.attempt:
                    # stored, its own attempt's reservation still open: a crash between
                    # storing and settling
                    intent = handles.intent_of(r.request_id, st.attempt)
                    price_on = (intent.submitted_on if intent is not None
                                and intent.submitted_on is not None else on)
                    _settle_stored(r, st, st.attempt, standing="current", limit=None,
                                   budget=budget, overlays=overlays, book=book,
                                   price_on=price_on, settle_on=on)
                _ensure_overlay(r, st, overlays)
        open_now = budget.open_reservations()
        in_handle = {rid for rec in handles.open_records(provider.name)
                     for rid in rec.handle.request_ids}
        unresolved: list[str] = []
        todo: list[EscalationRequest] = []
        skipped: dict[str, str] = {}
        for r in requests:
            rid = r.request_id
            stored = stored_of[rid]
            if rid in open_now or rid in in_handle:
                unresolved.append(rid)
                continue
            if any(st.status == "ok" for st in stored):
                continue
            if rid not in retry:
                if any(st.status == "refused" for st in stored):
                    skipped[rid] = "refused"
                    continue
                n_err = len({st.attempt if st.attempt is not None else -i
                             for i, st in enumerate(stored, start=1)
                             if st.status == "error"})
                if n_err >= MAX_ERROR_ATTEMPTS:
                    skipped[rid] = "error_limit"
                    continue
            todo.append(r)
        if unresolved:
            raise UnresolvedReservations(unresolved)
        if skipped:
            log.info("skipped terminal requests: %s", dict(Counter(skipped.values())))
        if not todo:
            return RunResults([], skipped)

        est = estimate(todo, f"{prov_name}/{bare}", mode=mode, on=on, book=book)
        if not est.verified and not allow_unverified_price:
            raise UnverifiedPrice(f"the price of {prov_name}/{bare} on {on.isoformat()} is "
                                  f"marked unverified; pass allow_unverified_price=True to "
                                  f"spend on it")
        # The output-token limit sent to the provider is the one the reservation is priced at.
        limits = {re.request_id: re.output_tokens for re in est.requests}
        floors = {r.request_id: max(results.max_attempt(r.request_id),
                                    handles.max_attempt(r.request_id)) for r in todo}
        attempts = budget.reserve(todo, est, attempt_floor=floors)
        key = idempotency_key(attempts)
        ids = [r.request_id for r in todo]
        try:
            handles.add_intent(key, provider=provider.name, model=bare, mode=mode,
                               requests=todo, attempts=attempts, max_output_tokens=limits,
                               submitted_on=on)
        except BaseException as exc:
            _hold_all(budget, ids, "handle_write_failed", type(exc).__name__, exc)
            raise

        try:
            handle = provider.submit(todo, model=bare, mode=mode, max_output_tokens=limits,
                                     idempotency_key=key)
        except SubmitNotAccepted:
            for rid in ids:
                budget.release(rid, attempt=attempts[rid])
            handles.close_intent(key, "not_accepted")
            raise
        except BaseException as exc:
            # Ambiguous: the job may have been accepted. Keep the money reserved; record
            # only the exception type name (a provider message can carry request headers).
            _hold_all(budget, ids, "submit_ambiguous", type(exc).__name__, exc)
            raise

        # What was submitted is ours to record, not the adapter's to echo.
        handle = handle.model_copy(update={"provider": provider.name, "model": bare,
                                           "mode": mode, "request_ids": ids})
        try:
            handles.add(handle, intent_id=key)
        except HandleConflict as exc:
            err = ProviderProtocolError("duplicate_handle", provider.name)
            other = next(i for i in handles.intents() if i.intent_id == exc.other_intent)
            _hold_all(budget, _open_of(budget, attempts) + _open_of(budget, other.attempts),
                      "handle_conflict", "duplicate_handle", err)
            raise err from None
        except BaseException as exc:
            _hold_all(budget, ids, "handle_write_failed", type(exc).__name__, exc)
            raise
        rec = handles.record(provider.name, handle.handle_id)
        assert rec is not None

    return RunResults(_drive(rec, provider=provider, budget=budget, results=results,
                             overlays=overlays, handles=handles, book=book, settle_on=on,
                             standing=lambda req: "current", max_polls=max_polls,
                             sleep=sleep), skipped)


@dataclass(frozen=True)
class Paper:
    """One paper's COMPLETE current request set (build it from the current manifest, with
    the same options the runs use). Staleness is decided against it."""
    source_sha256: str
    requests: tuple[EscalationRequest, ...] = ()

    @classmethod
    def from_manifest(cls, paper_dir, **build_kwargs) -> Paper:
        from paperparse_ext.hardpages import load_manifest
        sha = load_manifest(paper_dir).source_sha256
        return cls(sha, tuple(requests_from_manifest(paper_dir, **build_kwargs)))

    @property
    def request_ids(self) -> frozenset[str]:
        return frozenset(r.request_id for r in self.requests)


ALL: Literal["all"] = "all"


class ResumeResults(list):
    """Results settled by a resume. `matched` counts the intents in scope; `note` says why
    nothing was done, if so."""

    def __init__(self, results: Sequence[EscalationResult] = (), *, matched: int = 0,
                 note: str = "") -> None:
        super().__init__(results)
        self.matched = matched
        self.note = note


def resume_escalation(scope: Literal["all"] | Sequence[Paper], *, provider: Provider,
                      budget: Budget, results: ResultStore, overlays: OverlayStore,
                      book: PriceBook, on: date | None = None,
                      handles: HandleStore | None = None, max_polls: int = 100,
                      sleep: Callable[[float], None] = lambda s: None) -> ResumeResults:
    """Continue persisted work of `provider` for an explicit scope; never submits.

    `scope` is ``"all"`` (every open handle and intent) or a list of `Paper` (each with
    its complete current request set). Order: (1) settle every stored result of an intent
    in scope that has no settle line of its attempt; (2) re-derive the missing overlays of
    settled ok results that are current; (3) poll and fetch every open handle in scope. A
    handle whose poll or fetch raises keeps its hold line and is skipped; at the end one
    ResumeFailed lists every failed handle.

    Standing of a request: with a Paper of its source in scope, ``current`` if the paper's
    current set contains its id, else ``stale`` (stored with ``stale``, no overlay);
    without one (scope ``"all"``, or another paper) ``undecided``: stored and settled, no
    overlay and no stale mark. `on` is the settle date (default: the budget clock's date);
    prices are taken at the submit date on the intent.
    """
    if handles is None:
        handles = _default_handles(results)
    settle_on = on if on is not None else budget.now().date()
    if scope == ALL:
        papers: dict[str, frozenset[str]] | None = None
    else:
        papers = {}
        for p in scope:
            papers[p.source_sha256] = papers.get(p.source_sha256, frozenset()) | p.request_ids

    def standing(req: EscalationRequest) -> Standing:
        if papers is None or req.source_sha256 not in papers:
            return "undecided"
        return "current" if req.request_id in papers[req.source_sha256] else "stale"

    def in_scope(intent: Intent) -> bool:
        return papers is None or any(q.source_sha256 in papers
                                     for q in intent.requests.values())

    intents = [i for i in handles.intents(provider.name) if in_scope(i) and i.closed is None]
    if not intents:
        note = "nothing to resume in scope"
        log.warning("resume_escalation: %s", note)
        return ResumeResults([], matched=0, note=note)

    out: list[EscalationResult] = []
    with budget.locked():
        _hold_ambiguous_intents(handles, budget, provider.name)
        # (1) stored with an open reservation of its attempt → settled;
        # (2) missing overlays of settled, current ok results.
        open_before = budget.open_reservations()
        for intent in intents:
            price_on = intent.submitted_on or settle_on
            for rid, n in intent.attempts.items():
                req = intent.requests[rid]
                st = results.get_attempt(rid, intent.provider, intent.model, n)
                if st is None:
                    continue
                cur = open_before.get(rid)
                if cur is not None and cur["attempt"] == n:
                    if _settle_stored(req, st, n, standing=standing(req),
                                      limit=intent.max_output_tokens.get(rid),
                                      budget=budget, overlays=overlays, book=book,
                                      price_on=price_on, settle_on=settle_on
                                      ) != "duplicate":
                        out.append(st)
                if standing(req) == "current":
                    _ensure_overlay(req, st, overlays)

    # (3) poll and fetch; one failing handle does not stop the others.
    failures: list[tuple[str, str]] = []
    for rec in handles.open_records(provider.name):
        if not in_scope(rec.intent):
            continue
        try:
            out.extend(_drive(rec, provider=provider, budget=budget, results=results,
                              overlays=overlays, handles=handles, book=book,
                              settle_on=settle_on, standing=standing, max_polls=max_polls,
                              sleep=sleep))
        except Exception as exc:  # noqa: BLE001 - held by _drive; reported below
            failures.append((rec.handle.handle_id, type(exc).__name__))
            log.error("resume: handle %s failed: %s", rec.handle.handle_id,
                      type(exc).__name__)
    if failures:
        raise ResumeFailed(failures, results=out)
    return ResumeResults(out, matched=len(intents))


def reconcile_handle(handle_id: str, *, provider: Provider, budget: Budget,
                     handles: HandleStore) -> Billing:
    """Ask the provider whether an open handle is billable. Only ``not_billable`` releases
    (the reservations of that handle's own attempts) and closes the handle; any other
    answer changes nothing."""
    rec = handles.record(provider.name, handle_id)
    if rec is None or not rec.open:
        raise KeyError(f"no open handle {handle_id} of provider {provider.name}")
    billing = provider.reconcile(rec.handle)
    if billing == "not_billable":
        for rid in rec.handle.request_ids:
            budget.release(rid, attempt=rec.intent.attempts[rid])
        handles.close(rec.handle.provider, handle_id, "not_billable")
    return billing
