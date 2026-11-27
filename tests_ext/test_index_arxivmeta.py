"""PKG-20261127-171: S3 meta — Atom parser (on a live capture), snapshot reader, paced / id-indexed cache /
retried client (400 batches, empty feeds, truncated bodies, Retry-After), version fallback, gate, adopt,
determinism and golden bytes. No test opens a socket (``_no_socket``)."""

from __future__ import annotations

import email.utils
import hashlib
import http.client
import json
import shutil
import socket
import types
import urllib.parse
import urllib.request
from pathlib import Path

import pytest
from index_helpers import chandra, init, run, sha

from paperparse_ext.index import arxivmeta as am
from paperparse_ext.index import layout, stage_meta
from paperparse_ext.index.stages import StageError

FIX = Path(__file__).parent / "index_fixtures"
# A live capture (2026-11-27) of id_list=1706.03762,1810.04805v2,hep-th/9901001&max_results=3.
API_XML = (FIX / "arxiv-api-sample.xml").read_bytes()
SNAPSHOT = FIX / "arxiv-snapshot-sample.jsonl"
# The three fixture papers: (directory stem, sha letter).
FIXTURE_PAPERS = (("1706.03762", "1"), ("1810.04805v2", "2"), ("hep-th_9901001", "3"))

# Golden bytes of meta/arxiv-meta.jsonl for the fixture index. A change means the output bytes changed:
# bump ARXIV_META_FORMAT (shared code: index/arxivmeta.py, lit/ids.py) or it was stage_meta.py's own code
# (hashed whole); then put the new sha256 here.
GOLDEN = {"ARXIV_META_FORMAT": 1,
          "api": "c90f7afd62a540c94003db91599e9e4f9758136236f46ea8bae2a9a55132b8f0",
          "snapshot": "0a148fa9f68de69cc2aa2d93c0641e40d48225627d8be826c232cc8088b8d44a"}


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


def _split(ident: str) -> tuple[str, str | None]:
    head, _, tail = ident.rpartition("v")
    return (head, "v" + tail) if head and tail.isdigit() and (head[-1].isdigit()) else (ident, None)


class FakeTransport:
    """Answers every requested id like arXiv: a missing version (``v99``) is silently omitted, an id in
    ``bad`` makes the whole request a 400, ids in ``drop`` are omitted. ``script`` steps come first:
    a status, an exception, or ``(status, headers)``."""

    def __init__(self, clock: FakeClock, *, script=(), drop=(), bad=(), latency=0.5, body=None):
        self.clock, self.script, self.drop, self.bad = clock, list(script), set(drop), set(bad)
        self.latency, self.body = latency, body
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
            if isinstance(step, tuple):
                return step[0], b"busy", step[1]
            if isinstance(step, bytes):
                return 200, step, {}
            if step != 200:
                return step, b"busy", {}
        if self.bad & set(ids):
            return 400, b"<html>Bad Request</html>", {}
        if self.body is not None:
            return 200, self.body, {}
        out = []
        for i in ids:
            aid, ver = _split(i)
            if aid not in self.drop and ver != "v99":
                out.append(entry_xml(aid, ver or "v1"))
        return 200, feed(out), {"Content-Type": "application/atom+xml"}


def use_fake(monkeypatch, transport, clock, wall=lambda: 1_700_000_000.0):
    def make(params, log):
        return am.Client(transport, clock=clock, sleep=clock.sleep, wall=wall, api_url=params["api_url"],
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


def rows(n: int, start: int = 0) -> list[dict]:
    return [{"paper_id": f"{i:016x}", "arxiv_id": f"2401.{i:05d}", "version": None} for i in range(start, start + n)]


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


def cache_files(d: Path) -> list[str]:
    return sorted(p.name for p in d.iterdir()) if d.is_dir() else []


# --- parser -------------------------------------------------------------------------------------

EXPECTED = {
    "1706.03762": {
        "version_returned": "v7", "title": "Attention Is All You Need",
        "authors": ["Ashish Vaswani", "Noam Shazeer", "Niki Parmar", "Jakob Uszkoreit", "Llion Jones",
                    "Aidan N. Gomez", "Lukasz Kaiser", "Illia Polosukhin"],
        "primary_category": "cs.CL", "categories": ["cs.CL", "cs.LG"], "published": "2017-06-12T17:57:34Z",
        "updated": "2023-08-02T00:41:18Z", "doi": None, "journal_ref": None, "comment": "15 pages, 5 figures"},
    "1810.04805": {
        "version_returned": "v2",
        "title": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
        "authors": ["Jacob Devlin", "Ming-Wei Chang", "Kenton Lee", "Kristina Toutanova"],
        "primary_category": "cs.CL", "categories": ["cs.CL"], "published": "2018-10-11T00:50:01Z",
        "updated": "2019-05-24T20:37:26Z", "doi": None, "journal_ref": None, "comment": None},
    "hep-th/9901001": {
        "version_returned": "v3", "title": "String Junctions and Their Duals in Heterotic String Theory",
        "authors": ["Yosuke Imamura"], "primary_category": "hep-th", "categories": ["hep-th"],
        "published": "1999-01-01T01:01:10Z", "updated": "1999-05-10T04:45:54Z", "doi": "10.1143/PTP.101.1155",
        "journal_ref": "Prog.Theor.Phys.101:1155-1164,1999",
        "comment": "13 pages + 4 eps figures, PTPTeX, typographical errors corrected"},
}
# (start, end, length) of each abstract after whitespace collapsing
ABSTRACTS = {
    "1706.03762": ("The dominant sequence transduction models are based on compl",
                   "parsing both with large and limited training data.", 1136),
    "1810.04805": ("We introduce a new language representation model called BERT",
                   "Test F1 to 83.1 (5.1 point absolute improvement).", 1022),
    "hep-th/9901001": ("We explicitly give the correspondence between spectra of het",
                       "string junctions in type IIB theory compactified on $S^2$.", 165),
}


def _check_fields(got: dict) -> None:
    assert set(got) == set(EXPECTED)
    for aid, want in EXPECTED.items():
        assert {k: got[aid][k] for k in want} == want, aid
        start, end, n = ABSTRACTS[aid]
        a = got[aid]["abstract"]
        assert a.startswith(start) and a.endswith(end) and len(a) == n and "  " not in a and "\n" not in a


def test_live_atom_capture_gives_the_three_records():
    got = am.parse_atom(API_XML)
    _check_fields(got)
    # BERT's abstract has a paragraph break in the feed: collapsed to one space
    assert "modifications. BERT is conceptually simple" in got["1810.04805"]["abstract"]
    rec = am.make_record("p" * 16, "1810.04805", "v2", got["1810.04805"], "api")
    assert tuple(rec) == am.RECORD_KEYS and rec["found"] is True and rec["year"] == 2018
    assert rec["version_requested"] == rec["version_returned"] == "v2"


def test_error_feeds_give_not_found_not_an_exception():
    assert am.parse_atom(ERROR_FEED) == {}
    assert am.parse_atom(feed([])) == {}
    rec = am.make_record("p" * 16, "1234.5678", None, None, "api")
    assert rec["found"] is False and rec["title"] is None and rec["authors"] == [] and rec["year"] is None
    with pytest.raises(am.AtomError):
        am.parse_atom(b"<html>busy</html>")
    with pytest.raises(am.AtomError):
        am.parse_atom(b"not xml at all")


def test_snapshot_reader_equals_the_api_capture_for_shared_ids():
    want = set(EXPECTED) | {"9999.99999"}
    got = am.read_snapshot(SNAPSHOT, want)
    assert got == am.parse_atom(API_XML)  # 0704.0001 and 1512.03385 are not wanted; 9999.99999 is absent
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
    names = cache_files(tmp_path / "meta" / "cache")
    assert len(names) == 6 and all(x.startswith("resp-") and x.endswith((".ids", ".xml")) for x in names)
    assert f"{am.cache_name([r['arxiv_id'] for r in rows(250)[:100]])}.xml" in names
    found2, n2 = stage_meta.fetch_api(fake_ctx(tmp_path), rows(250), params)
    assert len(tr.calls) == 3 and n2["requests"] == 0 and n2["answered_from_cache"] == 250 and found2 == found
    # one changed id: only that id is asked (the cache is indexed by id, not by batch position)
    other = rows(250)
    other[0] = {**other[0], "arxiv_id": "2402.00001"}
    stage_meta.fetch_api(fake_ctx(tmp_path), other, params)
    assert len(tr.calls) == 4 and tr.calls[-1]["ids"] == ["2402.00001"]


def test_retries_wait_30_then_60_then_succeed():
    clock = FakeClock()
    tr = FakeTransport(clock, script=[503, ConnectionResetError("reset")])
    c = am.Client(tr, clock=clock, sleep=clock.sleep)
    res = c.fetch(["2401.00001"], 100)
    assert res.kind == "ok" and "2401.00001" in am.parse_atom(res.body)
    assert clock.sleeps == [30.0, 60.0] and len(tr.calls) == 3
    # 4 failures: 30, 60, 120, then the request counts as failed
    clock = FakeClock()
    tr = FakeTransport(clock, script=[429, 500, OSError("down"), 502])
    c = am.Client(tr, clock=clock, sleep=clock.sleep)
    assert tuple(c.fetch(["2401.00001"], 100)) == (None, "HTTP 502", "failed")
    assert clock.sleeps == [30.0, 60.0, 120.0]
    # HTTP 400 is rejected at once; any other 4xx is a failure, retried; an HTML body with 200 is retried
    clock = FakeClock()
    tr = FakeTransport(clock, script=[400])
    assert tuple(am.Client(tr, clock=clock, sleep=clock.sleep).fetch(["x"], 1)) == (None, "HTTP 400", "rejected")
    assert not clock.sleeps
    for status in (401, 403, 404, 407, 408):
        clock = FakeClock()
        tr = FakeTransport(clock, script=[status] * 4)
        res = am.Client(tr, clock=clock, sleep=clock.sleep).fetch(["x"], 1)
        assert tuple(res) == (None, f"HTTP {status}", "failed") and clock.sleeps == [30.0, 60.0, 120.0]
    clock = FakeClock()
    tr = FakeTransport(clock, body=b"<html/>")
    res = am.Client(tr, clock=clock, sleep=clock.sleep).fetch(["x"], 1)
    assert res.kind == "failed" and res.error.startswith("HTTP 200 but") and len(tr.calls) == 4


def test_retry_after_seconds_date_absent_malformed_and_cap():
    wall = 1_700_000_000.0
    date = email.utils.formatdate(wall + 200, usegmt=True)
    for headers, want in (({"Retry-After": "90"}, 90.0), ({"retry-after": date}, 200.0), ({}, 30.0),
                          ({"Retry-After": "soon"}, 30.0), ({"Retry-After": "5"}, 30.0),
                          ({"Retry-After": "9999"}, 600.0)):
        clock = FakeClock()
        tr = FakeTransport(clock, script=[(503, headers)])
        res = am.Client(tr, clock=clock, sleep=clock.sleep, wall=lambda: wall).fetch(["2401.00001"], 1)
        assert res.kind == "ok" and clock.sleeps == [want], headers
    assert am.retry_after({"Retry-After": "Wed, 99 Foo 2024"}, wall) is None
    assert am.retry_after(None, wall) is None


def test_truncated_body_is_a_network_error_then_success(monkeypatch):
    def urlopen(req, timeout):
        raise http.client.IncompleteRead(b"<feed", 1000)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    with pytest.raises(OSError, match="IncompleteRead"):
        am.urllib_transport("https://example.invalid/", {}, 1.0)
    clock = FakeClock()
    tr = FakeTransport(clock, script=[OSError("IncompleteRead(5 bytes read, 1000 more expected)")])
    res = am.Client(tr, clock=clock, sleep=clock.sleep).fetch(["2401.00001"], 1)
    assert res.kind == "ok" and clock.sleeps == [30.0] and len(tr.calls) == 2


def test_403_everywhere_ends_in_exit_5_without_cache(tmp_path, monkeypatch):
    idx = fixture_index(tmp_path, papers=[(f"2401.{i:05d}", "0123456"[i]) for i in range(1, 7)],
                        api={"batch_size": 1})
    clock = FakeClock()
    use_fake(monkeypatch, FakeTransport(clock, script=[403] * 100), clock)
    rc, out, _ = run("run", "meta", "--index", idx)
    assert rc == 5 and out["error"]["code"] == "service_unreachable"
    assert [f["error"] for f in out["error"]["failed"]] == ["HTTP 403"] * 5
    assert clock.sleeps.count(120.0) == 5
    assert cache_files(idx / "meta" / "cache") == []


def test_rejected_batch_goes_to_singles_and_is_not_a_failure(tmp_path, monkeypatch):
    clock = FakeClock()
    tr = FakeTransport(clock, bad={"foo/0301001"})
    use_fake(monkeypatch, tr, clock)
    rs = rows(5) + [{"paper_id": "f" * 16, "arxiv_id": "foo/0301001", "version": None}]
    params = {**am.api_params({}), "max_failed_in_a_row": 1}  # one counted failure would stop the stage
    found, n = stage_meta.fetch_api(fake_ctx(tmp_path), rs, params)
    assert n["batches_rejected"] == 1 and n["failed_requests"] == 0 and n["singles"] == 6
    assert len(tr.calls) == 7 and [c["ids"] for c in tr.calls[1:]] == [[r["arxiv_id"]] for r in rs]
    assert len(found) == 5 and "f" * 16 not in found
    assert all(s <= 3.0 for s in clock.sleeps)  # pacing only, no retry waits
    # the refused (400) single is cached as a negative answer: a rerun asks nothing
    neg = tmp_path / "meta" / "cache" / f"{am.cache_name(['foo/0301001'])}.xml"
    assert neg.read_bytes() == am.NEGATIVE_BODY
    assert "foo/0301001" in am.Cache(tmp_path / "meta" / "cache").negative
    stage_meta.fetch_api(fake_ctx(tmp_path), rs, params)
    assert len(tr.calls) == 7


def test_multi_id_feed_answering_none_is_retried_and_not_cached(tmp_path, monkeypatch):
    clock = FakeClock()
    tr = FakeTransport(clock, script=[feed([])])
    use_fake(monkeypatch, tr, clock)
    found, n = stage_meta.fetch_api(fake_ctx(tmp_path), rows(3), am.api_params({}))
    assert len(found) == 3 and clock.sleeps[0] == 30.0 and len(tr.calls) == 2
    assert len(cache_files(tmp_path / "meta" / "cache")) == 2  # only the good answer
    # persistently empty: after all retries the batch is rejected (not cached, not a failure) and its
    # ids are asked singly; the single answers (also empty) are cached as negatives
    clock = FakeClock()
    tr = FakeTransport(clock, body=feed([]))
    use_fake(monkeypatch, tr, clock)
    d = tmp_path / "other"
    found, n = stage_meta.fetch_api(fake_ctx(d), rows(3), {**am.api_params({}), "max_failed_in_a_row": 1})
    assert found == {} and n["failed_requests"] == 0 and n["batches_rejected"] == 1 and n["singles"] == 3
    assert clock.sleeps.count(30.0) == 1 and len(tr.calls) == 4 + 3
    assert [c["ids"] for c in tr.calls[4:]] == [[r["arxiv_id"]] for r in rows(3)]
    assert sorted(cache_files(d / "meta" / "cache")) == sorted(
        f"{am.cache_name([r['arxiv_id']])}.{x}" for r in rows(3) for x in ("ids", "xml"))


def test_missing_ids_retried_singly_once_at_the_end(tmp_path, monkeypatch):
    clock = FakeClock()
    tr = FakeTransport(clock, drop={"2401.00003"})
    use_fake(monkeypatch, tr, clock)
    found, n = stage_meta.fetch_api(fake_ctx(tmp_path), rows(5), am.api_params({}))
    assert len(tr.calls) == 2 and tr.calls[1]["ids"] == ["2401.00003"] and tr.calls[1]["max_results"] == 1
    assert tr.calls[1]["start"] - tr.calls[0]["start"] - tr.latency >= 3.0
    assert len(found) == 4 and n["singles"] == 1
    assert (tmp_path / "meta" / "cache" / f"{am.cache_name(['2401.00003'])}.xml").is_file()
    stage_meta.fetch_api(fake_ctx(tmp_path), rows(5), am.api_params({}))
    assert len(tr.calls) == 2  # the negative single answer is cached too
    stage_meta.fetch_api(fake_ctx(tmp_path), rows(5), am.api_params({}), refetch_missing=True)
    assert len(tr.calls) == 3 and tr.calls[-1]["ids"] == ["2401.00003"]


def test_nonexistent_version_falls_back_to_the_unversioned_id(tmp_path, monkeypatch):
    idx = fixture_index(tmp_path, papers=[("2401.00001", "1"), ("2401.00002v99", "2")])
    clock = FakeClock()
    tr = FakeTransport(clock)
    use_fake(monkeypatch, tr, clock)
    rc, out, _ = run("run", "meta", "--index", idx)
    assert rc == 0 and [c["ids"] for c in tr.calls] == [["2401.00001", "2401.00002v99"], ["2401.00002v99"],
                                                       ["2401.00002"]]
    by = {r["arxiv_id"]: r for r in records(idx)}
    assert by["2401.00002"]["found"] and by["2401.00002"]["version_requested"] == "v99"
    assert by["2401.00002"]["version_returned"] == "v1"
    assert out["numbers"]["version_mismatches"] == 1 and out["numbers"]["fallbacks"] == 1
    assert out["numbers"]["version_mismatch_ids"] == ["2401.00002 v99→v1"]
    before = (idx / "meta" / "arxiv-meta.jsonl").read_bytes()
    rc, out, _ = run("run", "meta", "--index", idx)  # from the cache alone: same bytes, no request
    assert rc == 0 and len(tr.calls) == 3 and (idx / "meta" / "arxiv-meta.jsonl").read_bytes() == before


def test_refetch_missing_option(tmp_path, monkeypatch):
    idx = fixture_index(tmp_path, papers=[("2401.00001", "1"), ("2401.00002", "2")], gates={"found_share": 0.5})
    clock = FakeClock()
    use_fake(monkeypatch, FakeTransport(clock, drop={"2401.00002"}), clock)
    rc, out, _ = run("run", "meta", "--index", idx)
    assert rc == 0 and out["numbers"]["found"] == 1 and out["numbers"]["requests"] == 2
    tr = FakeTransport(clock)  # arXiv has it now
    use_fake(monkeypatch, tr, clock)
    rc, out, _ = run("run", "meta", "--index", idx)
    assert rc == 0 and out["numbers"]["requests"] == 0 and out["numbers"]["found"] == 1
    rc, out, _ = run("run", "meta", "--index", idx, "--refetch-missing")
    assert rc == 0 and out["numbers"]["requests"] == 1 and out["numbers"]["found"] == 2
    assert out["params"]["refetch_missing"] is True and tr.calls[0]["ids"] == ["2401.00002"]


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


def test_one_added_paper_costs_one_request_and_the_cache_is_portable(tmp_path, monkeypatch):
    papers = [(f"2401.{i:05d}", "0123456789"[i]) for i in range(1, 8)]
    idx = fixture_index(tmp_path, papers=papers)
    clock = FakeClock()
    tr = FakeTransport(clock)
    use_fake(monkeypatch, tr, clock)
    assert run("run", "meta", "--index", idx)[0] == 0 and len(tr.calls) == 1
    # a paper that sorts first (paper_id 0…) shifts every batch position: still one request
    chandra(tmp_path / "idx-parsed", "2402.00001", sha_=sha("0"))
    assert run("run", "inventory", "--index", idx, "--redo")[0] == 0
    rc, out, _ = run("run", "meta", "--index", idx, "--redo")
    assert rc == 0 and out["numbers"]["requests"] == 1 and tr.calls[-1]["ids"] == ["2402.00001"]
    assert out["numbers"]["found"] == 8
    # another index directory with the copied cache asks nothing and writes the same bytes
    other = fixture_index(tmp_path, "other", papers=[*papers, ("2402.00001", "0")])
    shutil.copytree(idx / "meta" / "cache", other / "meta" / "cache")
    raising_client(monkeypatch)
    rc, out, _ = run("run", "meta", "--index", other)
    assert rc == 0 and out["numbers"]["requests"] == 0
    assert (other / "meta" / "arxiv-meta.jsonl").read_bytes() == (idx / "meta" / "arxiv-meta.jsonl").read_bytes()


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
    _check_fields({k: {f: v for f, v in r.items()} for k, r in by.items()})
    assert all(r["source"] == "api" and r["found"] for r in recs)
    assert by["1810.04805"]["version_requested"] == "v2" and by["hep-th/9901001"]["version_requested"] is None
    n = out["numbers"]
    assert n["found"] == 3 and n["found_share"] == 1.0 and n["coverage_missing"] == 0
    assert n["by_year"] == {"1999": 1, "2017": 1, "2018": 1} and n["version_mismatches"] == 0
    assert n["by_primary_category"] == {"cs.CL": 2, "hep-th": 1}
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


def test_options_are_validated_before_the_manifest_is_touched(tmp_path):
    idx = fixture_index(tmp_path)
    for args, rc_want, text in ((("--snapshot", SNAPSHOT, "--adopt"), 2, "exclude each other"),
                                (("--snapshot", tmp_path / "nope.jsonl"), 3, "no file"),
                                (("--adopt", "--refetch-missing"), 2, "API only")):
        rc, out, _ = run("run", "meta", "--index", idx, *args)
        assert rc == rc_want and text in out["error"]["message"], args
        assert not (idx / "state" / "meta.json").exists() and not (idx / "logs" / "meta.log").exists()
    rc, out, _ = run("run", "inventory", "--index", idx, "--snapshot", SNAPSHOT)
    assert rc == 2 and "does not take --snapshot" in out["error"]["message"]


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
    target = b / "meta" / "arxiv-meta.jsonl"
    target.write_text("\n".join(lines[:2]) + "\n")
    rc, out, _ = run("run", "meta", "--index", b, "--adopt")
    assert rc == 2 and out["error"]["code"] == "adopt_invalid" and "2 lines for 3" in out["error"]["problems"][0]
    tampered = json.loads(lines[0])
    tampered["arxiv_id"] = "2401.99999"
    target.write_text(json.dumps(tampered) + "\n" + "\n".join(lines[1:]) + "\n")
    rc, out, _ = run("run", "meta", "--index", b, "--adopt")
    assert rc == 2 and any("inventory" in p for p in out["error"]["problems"])
    assert any("canonical" in p for p in out["error"]["problems"])
    from paperparse_ext.index.layout import dumps_line
    for key, bad, msg in (("authors", "Ada", "authors is not a list of strings"), ("year", "2017", "year"),
                          ("found", 1, "found is not a boolean"), ("title", 5, "title is not a string"),
                          ("source", "web", "source")):
        rec = json.loads(lines[0])
        rec[key] = bad
        target.write_text(dumps_line(rec) + "\n" + "\n".join(lines[1:]) + "\n")
        rc, out, _ = run("run", "meta", "--index", b, "--adopt")
        assert rc == 2 and any(msg in p for p in out["error"]["problems"]), key
    target.write_bytes(good)
    rc, out, _ = run("run", "meta", "--index", b, "--adopt")
    assert rc == 0 and out["params"] == {"source": "adopt"} and out["numbers"]["found"] == 3
    assert target.read_bytes() == good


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

    def boom(ctx, rows, params, **kw):
        raise StageError("service_unreachable", "x", 5, next="y")

    monkeypatch.setattr(stage_meta, "fetch_api", boom)
    rc, out, _ = run("run", "meta", "--index", idx)
    assert rc == 5 and out["error"] == {"code": "service_unreachable", "message": "x", "next": "y"}
