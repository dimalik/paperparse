"""PKG-20261120-R4: overlay sidecar (append-only) and resolve_overlays."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from paperparse_ext.escalation import (
    BasedOn, EscalationRequest, EscalationResult, OverlayStore, Usage, resolve_overlays,
)
from paperparse_ext.escalation.overlay import overlay_id

T0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def _req(doc, rid, target, task="equation_latex", **based):
    b = dict(source_sha256=doc.source.sha256, model_tag=doc.pipeline.model_tag,
             config_hash=doc.pipeline.config_hash, local_output_sha256="0" * 64)
    b.update(based)
    return EscalationRequest(
        request_id=rid, source_sha256=doc.source.sha256, item_id=target or "page-002",
        target_id=target, task=task, prompt_version=f"escalate/{task}/v0",
        priority="normal", images=[], text_layer="", local_output={}, reasons=[],
        based_on=BasedOn(**b))


def _res(rid, status="ok", model="mock-1"):
    return EscalationResult(request_id=rid, provider="mock", model=model, mode="batch",
                            status=status, output={"latex": rid} if status == "ok" else None,
                            error=None if status == "ok" else "x",
                            usage=Usage(input_tokens=0, output_tokens=0, cost_usd=0.0),
                            received_at=T0.isoformat())


def test_propose_and_set_status_append_only(synth_doc, tmp_path):
    path = tmp_path / "ov.jsonl"
    st = OverlayStore(path, now=Clock(T0))
    rq = _req(synth_doc, "r1", "eq-002")
    ov = st.propose(rq, _res("r1"))
    assert ov.status == "proposed" and ov.target_kind == "equation"
    assert ov.overlay_id == overlay_id("r1", "mock", "mock-1") and len(ov.overlay_id) == 24
    assert ov.based_on == rq.based_on and ov.value == {"latex": "r1"}
    with pytest.raises(ValueError):
        st.propose(rq, _res("r1", status="error"))
    st.propose(_req(synth_doc, "r2", "tbl-01", task="table_grid"), _res("r2"))
    before = path.read_bytes()
    n = len(before.splitlines())
    acc = st.set_status(ov.overlay_id, "accepted", {"check": "ok"})
    after = path.read_bytes()
    assert len(after.splitlines()) == n + 1 and after.startswith(before)
    assert acc.status == "accepted" and acc.validation == {"check": "ok"}
    assert acc.created == ov.created
    allv = st.all()
    assert [o.request_id for o in allv] == ["r1", "r2"]
    assert [o.status for o in allv] == ["accepted", "proposed"]
    assert allv[1].target_kind == "table"
    with pytest.raises(KeyError):
        st.set_status("nope", "rejected", {})


def test_resolve_overlays(synth_doc, tmp_path):
    clock = Clock(T0)
    st = OverlayStore(tmp_path / "ov.jsonl", now=clock)
    old = st.propose(_req(synth_doc, "r1", "eq-002"), _res("r1"))
    clock.t = T0 + timedelta(hours=1)
    new = st.propose(_req(synth_doc, "r1", "eq-002"), _res("r1", model="mock-2"))
    clock.t = T0 + timedelta(hours=2)
    prop = st.propose(_req(synth_doc, "r3", "eq-002"), _res("r3"))  # newest, not accepted
    rej = st.propose(_req(synth_doc, "r4", "tbl-01", task="table_grid"), _res("r4"))
    page = st.propose(_req(synth_doc, "r5", None, task="page_transcribe"), _res("r5"))
    stale = st.propose(_req(synth_doc, "r6", "eq-001", config_hash="other"), _res("r6"))
    for o in (old, new, page, stale):
        st.set_status(o.overlay_id, "accepted", {})
    st.set_status(rej.overlay_id, "rejected", {})

    dump = synth_doc.model_dump_json()
    chosen, stl = resolve_overlays(synth_doc, st.all())
    assert synth_doc.model_dump_json() == dump
    assert set(chosen) == {"eq-002"}
    assert chosen["eq-002"].overlay_id == new.overlay_id
    assert [o.overlay_id for o in stl] == [stale.overlay_id]
    assert prop.overlay_id not in {o.overlay_id for o in chosen.values()}

    # tie on `created`: the later one in the input wins
    a, b = [o for o in st.all() if o.overlay_id in (old.overlay_id, new.overlay_id)]
    b2 = b.model_copy(update={"created": a.created})
    assert resolve_overlays(synth_doc, [a, b2])[0]["eq-002"] is b2
    assert resolve_overlays(synth_doc, [b2, a])[0]["eq-002"] is a

    doc2 = synth_doc.model_copy(deep=True)
    doc2.pipeline.config_hash = "changed"
    dump2 = doc2.model_dump_json()
    chosen2, stl2 = resolve_overlays(doc2, st.all())
    assert doc2.model_dump_json() == dump2
    assert len(stl2) == 6
    assert chosen2 == {}
