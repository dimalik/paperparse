"""PKG-20261127-171: S3 meta — Atom parser, snapshot reader, paced / cached / retried client, gate, adopt,
determinism and golden bytes. No test opens a socket (``_no_socket``)."""

from __future__ import annotations

import hashlib
import json
import socket
import types
import urllib.parse
from pathlib import Path

import pytest
from index_helpers import chandra, init, run, sha

from paperparse_ext.index import arxivmeta as am
from paperparse_ext.index import layout, stage_meta
from paperparse_ext.index.stages import StageError

FIX = Path(__file__).parent / "index_fixtures"
API_XML = (FIX / "arxiv-api-sample.xml").read_bytes()
SNAPSHOT = FIX / "arxiv-snapshot-sample.jsonl"
# The three fixture papers: (directory stem, sha letter).
FIXTURE_PAPERS = (("hep-th_9711200", "1"), ("1512.03385v1", "2"), ("1207.7214", "3"))

# Golden bytes of meta/arxiv-meta.jsonl for the fixture index. A change means the output bytes changed:
# bump ARXIV_META_FORMAT (shared code: index/arxivmeta.py, lit/ids.py) or it was stage_meta.py's own code
# (hashed whole); then put the new sha256 here.
GOLDEN = {"ARXIV_META_FORMAT": 1,
          "api": "ae6398094976441818116ec0df2bb87fc4ff6ee2a33318d0d9b4c02396cf4aef",
          "snapshot": "eb5e754bdc368e48e14c8c303f7d5b044043081868c633e910218c8a0231ee12"}


@pytest.fixture(autouse=True)
def _no_socket(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a test tried to open a socket")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


# --- fakes --------------------------------------------------------------------------------------

class FakeClock:
    def __init__(self):
        self.t = 1000.0
        self.sleeps: list[float] = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def entry_xml(aid: str, ver: str = "v1", title: str | None = None) -> str:
    return (f"<entry><id>http://arxiv.org/abs/{aid}{ver}</id><updated>2024-01-02T00:00:00Z</updated>"
            f"<published>2024-01-01T00:00:00Z</published><title>{title or 'Title of ' + aid}</title>"
            f"<summary>Abstract of {aid}.</summary><author><name>Ada Lovelace</name></author>"
            f"<arxiv:primary_category xmlns:arxiv=\"http://arxiv.org/schemas/atom\" term=\"cs.CL\"/>"
            f"<category term=\"cs.CL\"/></entry>")


def feed(entries: list[str]) -> bytes:
    return ('<?xml version="1.0" encoding="UTF-8"?><feed xmlns="http://www.w3.org/2005/Atom">'
            + "".join(entries) + "</feed>").encode()


ERROR_FEED = feed(["<entry><id>http://arxiv.org/api/errors#incorrect_id_format_for_1234.5678</id>"
                   "<title>Error</title><summary>incorrect id format for 1234.5678</summary></entry>"])


class FakeTransport:
    """Answers every requested id (or a scripted status / exception sequence first)."""

    def __init__(self, clock: FakeClock, *, script=(), drop=(), latency=0.5, body=None):
        self.clock, self.script, self.drop, self.latency, self.body = clock, list(script), set(drop), latency, body
        self.calls: list[dict] = []

    def __call__(self, url, headers, timeout):
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        ids = q["id_list"][0].split(",")
        self.calls.append({"start": self.clock.t, "ids": ids, "max_results": int(q["max_results"][0]),
                           "headers": dict(headers)})
        self.clock.t += self.latency
        if self.script:
            step = self.script.pop(0)
            if isinstance(step, Exception):
                raise step
            if step != 200:
                return step, b"busy"
        if self.body is not None:
            return 200, self.body
        out = []
        for i in ids:
            aid, ver = (i[:-2], i[-2:]) if i[-2] == "v" else (i, "v1")
            if aid not in self.drop:
                out.append(entry_xml(aid, ver))
        return 200, feed(out)


def use_fake(monkeypatch, transport, clock):
    def make(params, log):
        return am.Client(transport, clock=clock, sleep=clock.sleep, api_url=params["api_url"],
                         min_interval_s=params["min_interval_s"], retry_waits_s=params["retry_waits_s"],
                         timeout_s=params["timeout_s"], log=log)

    monkeypatch.setattr(stage_meta, "make_client", make)


def raising_client(monkeypatch):
    def make(params, log):
        def transport(*a, **k):
            raise AssertionError("no request may be made here")
        return am.Client(transport, sleep=lambda s: None)

    monkeypatch.setattr(stage_meta, "make_client", make)


def fake_ctx(tmp_path):
    return types.SimpleNamespace(root=tmp_path, log=lambda m: None)


def rows(n: int) -> list[dict]:
    return [{"paper_id": f"{i:016x}", "arxiv_id": f"2401.{i:05d}", "version": None} for i in range(n)]


def fixture_index(tmp_path: Path, name: str = "idx", *, papers=FIXTURE_PAPERS, gates: dict | None = None,
                  api: dict | None = None) -> Path:
    root = tmp_path / f"{name}-parsed"
    for stem, c in papers:
        chandra(root, stem, sha_=sha(c))
    idx = tmp_path / name
    init(idx, root)
    if gates or api:
        cfg = json.loads((idx / "index.json").read_text())
        cfg["gates"] = gates or {}
        if api:
            cfg["arxiv_api"] = api
        (idx / "index.json").write_text(json.dumps(cfg))
    assert run("run", "inventory", "--index", idx)[0] == 0
    return idx


def records(idx: Path) -> list[dict]:
    return [json.loads(x) for x in (idx / "meta" / "arxiv-meta.jsonl").read_text().splitlines()]


# --- parser -------------------------------------------------------------------------------------

EXPECTED = {
    "hep-th/9711200": {
        "version_returned": "v3", "title": "The Large N Limit of Superconformal field theories and supergravity",
        "abstract": "We show that the large N limit of certain conformal field theories in various dimensions "
                    "include in their Hilbert space a sector describing supergravity on the product of "
                    "Anti-deSitter spacetimes, spheres and other compact manifolds.",
        "authors": ["Juan M. Maldacena"], "primary_category": "hep-th", "categories": ["hep-th"],
        "published": "1997-11-27T19:34:02Z", "updated": "1998-01-22T23:03:19Z", "doi": None,
        "journal_ref": "Adv.Theor.Math.Phys.2:231-252,1998",
        "comment": "20 pages, harvmac, v2: section on AdS_2 corrected, references added, v3: More references and "
                   "a sign in eqns 2.8 and 2.9 corrected"},
    "1512.03385": {
        "version_returned": "v1", "title": "Deep Residual Learning for Image Recognition",
        "abstract": "Deeper neural networks are more difficult to train. We present a residual learning framework "
                    "to ease the training of networks that are substantially deeper than those used previously.",
        "authors": ["Kaiming He", "Xiangyu Zhang", "Shaoqing Ren", "Jian Sun"], "primary_category": "cs.CV",
        "categories": ["cs.CV"], "published": "2015-12-10T19:51:55Z", "updated": "2015-12-10T19:51:55Z",
        "doi": None, "journal_ref": None, "comment": "Tech report"},
    "1207.7214": {
        "version_returned": "v2",
        "title": "Observation of a new particle in the search for the Standard Model Higgs boson with the ATLAS "
                 "detector at the LHC",
        "abstract": "A search for the Standard Model Higgs boson in proton-proton collisions with the ATLAS detector "
                    "at the LHC is presented.",
        "authors": ["The ATLAS Collaboration"], "primary_category": "hep-ex", "categories": ["hep-ex"],
        "published": "2012-07-31T17:59:03Z", "updated": "2012-08-31T13:27:41Z",
        "doi": "10.1016/j.physletb.2012.08.020", "journal_ref": "Phys.Lett. B716 (2012) 1-29",
        "comment": "24 pages plus author list (38 pages total), 12 figures, 7 tables"},
}


def test_atom_fixture_gives_the_three_records():
    got = am.parse_atom(API_XML)
    assert got == EXPECTED
    rec = am.make_record("p" * 16, "1512.03385", "v1", got["1512.03385"], "api")
    assert tuple(rec) == am.RECORD_KEYS and rec["found"] is True and rec["year"] == 2015
    assert rec["version_requested"] == rec["version_returned"] == "v1"


def test_error_feeds_give_not_found_not_an_exception():
    assert am.parse_atom(ERROR_FEED) == {}
    assert am.parse_atom(feed([])) == {}
    rec = am.make_record("p" * 16, "1234.5678", None, None, "api")
    assert rec["found"] is False and rec["title"] is None and rec["authors"] == [] and rec["year"] is None
    with pytest.raises(am.AtomError):
        am.parse_atom(b"<html>busy</html>")
    with pytest.raises(am.AtomError):
        am.parse_atom(b"not xml at all")


def test_snapshot_reader_equals_the_api_fixture_for_shared_ids():
    want = set(EXPECTED) | {"9999.99999"}
    got = am.read_snapshot(SNAPSHOT, want)
    assert got == EXPECTED  # 0704.0001 and 1706.03762 are not wanted; 9999.99999 is absent
    row = {"id": "x", "authors": "A. One, B. Two and C. Three", "categories": "cs.CL cs.LG",
           "versions": [{"version": "v1", "created": "Mon, 12 Jun 2017 17:57:34 GMT"},
                        {"version": "v5", "created": "Wed, 06 Dec 2017 03:30:32 GMT"}]}
    f = am.snapshot_fields(row)
    assert f["authors"] == ["A. One", "B. Two", "C. Three"] and f["version_returned"] == "v5"
    assert f["published"] == "2017-06-12T17:57:34Z" and f["updated"] == "2017-12-06T03:30:32Z"
    assert f["primary_category"] == "cs.CL" and f["categories"] == ["cs.CL", "cs.LG"]


# --- client -------------------------------------------------------------------------------------

def test_250_ids_three_paced_requests_then_cache(tmp_path, monkeypatch):
    clock = FakeClock()
    tr = FakeTransport(clock)
    params = am.api_params({})
    use_fake(monkeypatch, tr, clock)
    found, n = stage_meta.fetch_api(fake_ctx(tmp_path), rows(250), params)
    assert len(tr.calls) == 3 and n["requests"] == 3 and len(found) == 250
    assert [c["max_results"] for c in tr.calls] == [100, 100, 100]
    assert [len(c["ids"]) for c in tr.calls] == [100, 100, 50]
    assert all(c["headers"]["User-Agent"] == "paperparse-index/1 (personal research tool)" for c in tr.calls)
    for a, b in zip(tr.calls, tr.calls[1:]):
        assert b["start"] - (a["start"] + tr.latency) >= 3.0  # from the end of the previous response
    assert sorted(p.name for p in (tmp_path / "meta" / "cache").iterdir()) == [
        f"batch-0000{i}.{x}" for i in range(3) for x in ("ids", "xml")]
    found2, n2 = stage_meta.fetch_api(fake_ctx(tmp_path), rows(250), params)
    assert len(tr.calls) == 3 and n2["requests"] == 0 and n2["batches_cached"] == 3 and found2 == found
    # another id set under the same batch number is not served from the cache
    other = rows(250)
    other[0] = {**other[0], "arxiv_id": "2402.00001"}
    stage_meta.fetch_api(fake_ctx(tmp_path), other, params)
    assert len(tr.calls) == 4 and tr.calls[-1]["ids"][0] == "2402.00001"


def test_retries_wait_30_then_60_then_succeed():
    clock = FakeClock()
    tr = FakeTransport(clock, script=[503, ConnectionResetError("reset")])
    c = am.Client(tr, clock=clock, sleep=clock.sleep)
    body, err = c.fetch(["2401.00001"], 100)
    assert err is None and "2401.00001" in am.parse_atom(body)
    assert clock.sleeps == [30.0, 60.0] and len(tr.calls) == 3
    # 4 failures: 30, 60, 120, then the request counts as failed
    clock = FakeClock()
    tr = FakeTransport(clock, script=[429, 500, OSError("down"), 502])
    c = am.Client(tr, clock=clock, sleep=clock.sleep)
    assert c.fetch(["2401.00001"], 100) == (None, "HTTP 502")
    assert clock.sleeps == [30.0, 60.0, 120.0]
    # a 400 is not retried; an HTML body with 200 is
    clock = FakeClock()
    tr = FakeTransport(clock, script=[400])
    assert am.Client(tr, clock=clock, sleep=clock.sleep).fetch(["x"], 1) == (None, "HTTP 400") and not clock.sleeps
    clock = FakeClock()
    tr = FakeTransport(clock, body=b"<html/>")
    body, err = am.Client(tr, clock=clock, sleep=clock.sleep).fetch(["x"], 1)
    assert body is None and err.startswith("HTTP 200 but") and len(tr.calls) == 4


def test_missing_ids_retried_singly_once_at_the_end(tmp_path, monkeypatch):
    clock = FakeClock()
    tr = FakeTransport(clock, drop={"2401.00003"})
    use_fake(monkeypatch, tr, clock)
    found, n = stage_meta.fetch_api(fake_ctx(tmp_path), rows(5), am.api_params({}))
    assert len(tr.calls) == 2 and tr.calls[1]["ids"] == ["2401.00003"] and tr.calls[1]["max_results"] == 1
    assert tr.calls[1]["start"] - tr.calls[0]["start"] - tr.latency >= 3.0
    assert len(found) == 4 and n["singles"] == 1
    assert (tmp_path / "meta" / "cache" / "single-2401.00003.xml").is_file()
    stage_meta.fetch_api(fake_ctx(tmp_path), rows(5), am.api_params({}))
    assert len(tr.calls) == 2  # the single answer is cached too


def test_five_failed_batches_in_a_row_exit_5(tmp_path, monkeypatch):
    idx = fixture_index(tmp_path, papers=[(f"2401.{i:05d}", "0123456"[i]) for i in range(1, 7)],
                        api={"batch_size": 1})
    clock = FakeClock()
    use_fake(monkeypatch, FakeTransport(clock, script=[503] * 100), clock)
    rc, out, err = run("run", "meta", "--index", idx)
    assert rc == 5 and out["error"]["code"] == "service_unreachable"
    assert out["error"]["next"].startswith("arXiv API not reachable")
    assert len(out["error"]["failed"]) == 5
    man = json.loads((idx / "state" / "meta.json").read_text())
    assert man["status"] == "failed" and man["error"].startswith("service_unreachable")
    assert clock.sleeps.count(120.0) == 5  # every batch went through its retries
    # the service comes back: the same command finishes
    use_fake(monkeypatch, FakeTransport(clock), clock)
    rc, out, _ = run("run", "meta", "--index", idx)
    assert rc == 0 and out["numbers"]["found"] == 6 and out["numbers"]["requests"] == 6


def test_batch_size_knob_changes_the_request_count(tmp_path, monkeypatch):
    papers = [(f"2401.{i:05d}", "0123456"[i]) for i in range(1, 6)]
    for name, api, want in (("a", None, 1), ("b", {"batch_size": 2}, 3)):
        idx = fixture_index(tmp_path, name, papers=papers, api=api)
        clock = FakeClock()
        tr = FakeTransport(clock)
        use_fake(monkeypatch, tr, clock)
        rc, out, _ = run("run", "meta", "--index", idx)
        assert rc == 0 and len(tr.calls) == want
        assert out["params"]["arxiv_api"]["batch_size"] == (api or {}).get("batch_size", 100)
        assert out["params"]["source"] == "api"


# --- the stage ----------------------------------------------------------------------------------

def _api_run(tmp_path, monkeypatch, name="idx"):
    idx = fixture_index(tmp_path, name)
    clock = FakeClock()
    use_fake(monkeypatch, FakeTransport(clock, body=API_XML), clock)
    rc, out, err = run("run", "meta", "--index", idx)
    assert rc == 0, (out, err)
    return idx, out


def test_api_stage_records_and_report(tmp_path, monkeypatch):
    idx, out = _api_run(tmp_path, monkeypatch)
    recs = records(idx)
    assert [r["paper_id"] for r in recs] == sorted(r["paper_id"] for r in recs)
    by = {r["arxiv_id"]: r for r in recs}
    assert set(by) == set(EXPECTED)
    for aid, fields in EXPECTED.items():
        assert {k: by[aid][k] for k in fields} == fields and by[aid]["source"] == "api" and by[aid]["found"]
    assert by["1512.03385"]["version_requested"] == "v1" and by["hep-th/9711200"]["version_requested"] is None
    n = out["numbers"]
    assert n["found"] == 3 and n["found_share"] == 1.0 and n["coverage_missing"] == 0
    assert n["by_year"] == {"1997": 1, "2012": 1, "2015": 1} and n["version_mismatches"] == 0
    assert n["by_primary_category"] == {"cs.CV": 1, "hep-ex": 1, "hep-th": 1}
    md = (idx / "reports" / "meta.md").read_text()
    assert "found_share ≥ 0.995: ok" in md and "coverage_missing = 0: ok" in md
    assert out["next"].startswith("continue: scripts/paperparse-index run identity")
    rc, out, _ = run("verify", "--stage", "meta", "--index", idx)
    assert rc == 0 and out["shards_ok"] == 1


def test_snapshot_stage_equals_api_and_makes_no_request(tmp_path, monkeypatch):
    a, _ = _api_run(tmp_path, monkeypatch, "a")
    b = fixture_index(tmp_path, "b")
    raising_client(monkeypatch)
    rc, out, err = run("run", "meta", "--index", b, "--snapshot", SNAPSHOT)
    assert rc == 0, (out, err)
    assert out["params"] == {"source": "snapshot", "snapshot": str(SNAPSHOT.resolve())}
    ra, rb = records(a), records(b)
    assert all(r["source"] == "snapshot" for r in rb)
    assert [{**r, "source": "api"} for r in rb] == ra
    assert not (b / "meta" / "cache").exists()


def test_found_share_below_gate_fails_and_lists_missing(tmp_path, monkeypatch):
    idx = fixture_index(tmp_path, papers=[*FIXTURE_PAPERS, ("2401.00009", "9")])
    clock = FakeClock()
    tr = FakeTransport(clock, body=API_XML)
    use_fake(monkeypatch, tr, clock)
    rc, out, _ = run("run", "meta", "--index", idx)
    assert rc == 1 and out["gate"] == "fail"
    n = out["numbers"]
    assert n["found"] == 3 and n["missing"] == 1 and n["missing_ids"] == ["2401.00009"] and n["found_share"] == 0.75
    assert len(tr.calls) == 2 and tr.calls[1]["ids"] == ["2401.00009"]  # one batch, one single retry
    md = (idx / "reports" / "meta.md").read_text()
    assert "found_share ≥ 0.995: FAIL" in md and "2401.00009" in md
    assert "stop and send the report" in out["next"]
    assert {r["arxiv_id"]: r["found"] for r in records(idx)}["2401.00009"] is False


def test_unknown_option_and_conflicting_options(tmp_path):
    idx = fixture_index(tmp_path)
    rc, out, _ = run("run", "inventory", "--index", idx, "--snapshot", SNAPSHOT)
    assert rc == 2 and "does not take --snapshot" in out["error"]["message"]
    rc, out, _ = run("run", "meta", "--index", idx, "--snapshot", SNAPSHOT, "--adopt")
    assert rc == 2 and "exclude each other" in out["error"]["message"]
    rc, out, _ = run("run", "meta", "--index", idx, "--snapshot", tmp_path / "nope.jsonl")
    assert rc == 3 and out["error"]["code"] == "not_found"


def test_adopt_validates_a_file_from_elsewhere(tmp_path, monkeypatch):
    raising_client(monkeypatch)
    a = fixture_index(tmp_path, "a")
    assert run("run", "meta", "--index", a, "--snapshot", SNAPSHOT)[0] == 0
    b = fixture_index(tmp_path, "b")
    rc, out, _ = run("run", "meta", "--index", b, "--adopt")
    assert rc == 2 and out["error"]["code"] == "adopt_missing"
    (b / "meta").mkdir()
    good = (a / "meta" / "arxiv-meta.jsonl").read_bytes()
    lines = good.decode().splitlines()
    (b / "meta" / "arxiv-meta.jsonl").write_text("\n".join(lines[:2]) + "\n")
    rc, out, _ = run("run", "meta", "--index", b, "--adopt")
    assert rc == 2 and out["error"]["code"] == "adopt_invalid" and "2 lines for 3" in out["error"]["problems"][0]
    tampered = json.loads(lines[0])
    tampered["arxiv_id"] = "2401.99999"
    (b / "meta" / "arxiv-meta.jsonl").write_text(json.dumps(tampered) + "\n" + "\n".join(lines[1:]) + "\n")
    rc, out, _ = run("run", "meta", "--index", b, "--adopt")
    assert rc == 2 and any("inventory" in p for p in out["error"]["problems"])
    assert any("canonical" in p for p in out["error"]["problems"])
    (b / "meta" / "arxiv-meta.jsonl").write_bytes(good)
    rc, out, _ = run("run", "meta", "--index", b, "--adopt")
    assert rc == 0 and out["params"] == {"source": "adopt"} and out["numbers"]["found"] == 3
    assert (b / "meta" / "arxiv-meta.jsonl").read_bytes() == good


def test_two_runs_byte_identical_and_golden(tmp_path, monkeypatch):
    a, _ = _api_run(tmp_path, monkeypatch, "a")
    b, _ = _api_run(tmp_path, monkeypatch, "b")
    rel = "meta/arxiv-meta.jsonl"
    assert (a / rel).read_bytes() == (b / rel).read_bytes()
    # a rerun on the same index (cache) rewrites the same bytes
    before = (a / rel).read_bytes()
    raising_client(monkeypatch)
    assert run("run", "meta", "--index", a)[0] == 0 and (a / rel).read_bytes() == before
    c = fixture_index(tmp_path, "c")
    assert run("run", "meta", "--index", c, "--snapshot", SNAPSHOT)[0] == 0
    assert layout.ARXIV_META_FORMAT == GOLDEN["ARXIV_META_FORMAT"], \
        "ARXIV_META_FORMAT was bumped: update GOLDEN's sha256 values and its ARXIV_META_FORMAT"
    for mode, idx in (("api", a), ("snapshot", c)):
        got = hashlib.sha256((idx / rel).read_bytes()).hexdigest()
        assert got == GOLDEN[mode], (f"output bytes changed: bump ARXIV_META_FORMAT or the stage's own code "
                                     f"(stage_meta.py); then update GOLDEN[{mode!r}] to {got}")


def test_stage_error_keeps_its_exit_code_through_run_stage(tmp_path, monkeypatch):
    idx = fixture_index(tmp_path)

    def boom(ctx, rows, params):
        raise StageError("service_unreachable", "x", 5, next="y")

    monkeypatch.setattr(stage_meta, "fetch_api", boom)
    rc, out, _ = run("run", "meta", "--index", idx)
    assert rc == 5 and out["error"] == {"code": "service_unreachable", "message": "x", "next": "y"}
