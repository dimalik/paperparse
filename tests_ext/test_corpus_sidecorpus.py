"""PKG-20261128-187: the session corpus — fetch books (interrupt, torn line, bounded attempts, --retry),
the Chandra server handling (R11), the wrong-paper guard (R13). Offline: fake downloads, an injected
runner that writes a parser output directory; the add into SIDE is the real ``corpus add``."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from corpus_helpers import make_doc, write_parse_dir
from lit_fakes import FakeClock, FakeDownloads, fake_resolver, pdf_bytes
from paperparse_ext.corpus import sidecorpus as SC
from paperparse_ext.lit.config import Credentials
from paperparse_ext.lit.resolve import upsert
from paperparse_ext.lit.transport import Client, ProviderState

PDF = pdf_bytes(3, "Pangolin widgets")
SHA = hashlib.sha256(PDF).hexdigest()
ARXIV_URL = "https://arxiv.org/pdf/2501.00001"
OA_URL = "https://repo.example.org/one.pdf"


class FakeRunner:
    """``paperparse-chandra status`` → up / down; ``chandra-up.sh`` → starts it; ``paperparse-chandra parse
    PDF -o OUT`` → a parser output directory whose title is ``title`` (``fail`` failures first;
    ``interrupt``: a partial directory, then KeyboardInterrupt)."""

    def __init__(self, title: str, up: bool = True, fail: int = 0, interrupt: bool = False, up_ok: bool = True):
        self.title, self.up, self.fail, self.interrupt, self.up_ok = title, up, fail, interrupt, up_ok
        self.calls: list[list[str]] = []

    def names(self):
        return [Path(c[0]).name + (f" {c[1]}" if len(c) > 1 else "") for c in self.calls]

    def __call__(self, argv, timeout):
        assert isinstance(argv, list) and all(isinstance(a, str) for a in argv)
        self.calls.append(list(argv))
        name = Path(argv[0]).name
        if name == "paperparse-chandra" and argv[1] == "status":
            return (0 if self.up else 1), ""
        if name == "chandra-up.sh":
            self.up = self.up_ok
            return (0 if self.up_ok else 1), ""
        if name == "paperparse-chandra" and argv[1] == "parse":
            assert argv[3] == "-o" and "--escalate" not in argv
            pdf, out = Path(argv[2]), Path(argv[4])
            if self.interrupt:
                self.interrupt = False
                out.mkdir(parents=True)
                (out / f"{pdf.stem}.json").write_text('{"schema": "paperparse-chandra/1", "blo')
                raise KeyboardInterrupt
            if self.fail:
                self.fail -= 1
                return 1, "boom"
            doc = parse_doc(self.title)
            write_parse_dir(out, stem=pdf.stem, doc=doc, sha=hashlib.sha256(pdf.read_bytes()).hexdigest())
            return 0, ""
        raise AssertionError(f"unexpected command {argv}")


def parse_doc(title: str) -> dict:
    doc = copy.deepcopy(make_doc())
    for b in doc["blocks"]:
        if b["role"] == "title":
            b["text"] = b["md"] = title
        if b["id"] == "p000-b005":
            b["text"] = b["md"] = "PANGOLINWORD widgets are discussed in this fetched paper."
    return doc


@pytest.fixture()
def env(tmp_path):
    side = SC.Side(tmp_path / "corpus", tmp_path / "side")
    cat = side.catalog()
    clock = FakeClock()
    dl = FakeDownloads({ARXIV_URL: (200, {}, PDF), OA_URL: (200, {}, PDF)})
    st = ProviderState(side.state_path)
    clients = {n: Client(n, cat, st, dl, clock, Credentials(), resolver=fake_resolver)
               for n in ("arxiv", "acl", "download")}
    yield {"side": side, "cat": cat, "dl": dl, "clients": clients, "clock": clock, "tmp": tmp_path}
    side.close()


def _work(env, ids, title="External widgets one", oa=None):
    return upsert(env["cat"], {"source": "s2", "ids": ids, "title": title, "year": 2025, "oa": oa or []}).work_id


def _fetch(env, wid, runner, chandra=None, **kw):
    with env["side"].fetch_lock():
        return SC.fetch_work(env["side"], wid, runner=runner, chandra=chandra or SC.Chandra(runner),
                             clients=env["clients"], clock=env["clock"], **kw)


def test_parse_and_add_then_have(env):
    side = env["side"]
    wid = _work(env, {"arxiv": "2501.00001"})
    run = FakeRunner("External widgets one")
    res = _fetch(env, wid, run)
    assert res["status"] == "parsed" and res["paper_id"] == SHA[:16] and res["n_pages"] == 3
    assert res["read"] == {"corpus": str(side.root), "paper_id": SHA[:16]}
    assert res["source"] == {"host": "arxiv.org", "license": None}
    assert side.pdf_path(SHA).read_bytes() == PDF
    assert run.calls[1] == [str(SC.scripts_dir() / "paperparse-chandra"), "parse", str(side.pdf_path(SHA)), "-o",
                            str(side.parse_path(SHA))]
    assert SHA[:16] in side.paper_ids() and side.paper_of_work(wid) == SHA[:16]
    v = [x for x in env["cat"].versions(wid) if x["paper_id"]][0]
    assert (v["kind"], v["pdf_sha256"], v["fidelity"], v["source_url"], v["n_pages"]) == \
        ("arxiv", SHA, "chandra", ARXIV_URL, 3)
    assert env["cat"].idents(wid)["sha256"] == [SHA]
    assert [b["state"] for b in side.books()] == ["downloaded", "parsed", "added"]
    again = _fetch(env, wid, run)
    assert again["status"] == "have" and len(run.calls) == 2 and len(env["dl"].calls) == 1


def test_interrupt_mid_parse_then_rerun_parses_once_and_adds_once(env):
    side = env["side"]
    wid = _work(env, {"arxiv": "2501.00001"})
    run = FakeRunner("External widgets one", interrupt=True)
    with pytest.raises(KeyboardInterrupt):
        _fetch(env, wid, run)
    assert [b["state"] for b in side.books()] == ["downloaded"] and not side.paper_ids()
    res = _fetch(env, wid, run)
    assert res["status"] == "parsed"
    assert run.names().count("paperparse-chandra parse") == 2  # the interrupted one and one more
    assert len(env["dl"].calls) == 1  # the held PDF is not downloaded again
    assert [b["state"] for b in side.books()] == ["downloaded", "parsed", "added"]
    with SC.Side(env["tmp"] / "corpus", side.root).fetch_lock():  # the lock was released by the interrupt
        pass


def test_torn_last_line_is_skipped(env):
    side = env["side"]
    wid = _work(env, {"arxiv": "2501.00001"})
    _fetch(env, wid, FakeRunner("External widgets one"), no_parse=True)
    with open(side.books_path, "ab") as f:
        f.write(b'{"work_id": "' + wid.encode() + b'", "state": "fai')
    assert [b["state"] for b in side.books()] == ["downloaded"]
    assert _fetch(env, wid, FakeRunner("External widgets one"))["status"] == "parsed"


def test_parse_attempts_are_bounded_and_retry_resets(env):
    side = env["side"]
    wid = _work(env, {"arxiv": "2501.00001"})
    run = FakeRunner("External widgets one", fail=2)
    for n in (1, 2):
        res = _fetch(env, wid, run)
        assert res["status"] == "failed" and res["error_code"] == "parse_failed"
    calls = len(run.calls)
    res = _fetch(env, wid, run)
    assert (res["status"], res["error_code"], res["stage"]) == ("failed", "attempts_exhausted", "parse")
    assert len(run.calls) == calls  # no runner call at all
    side.book(wid, "reset")  # what --retry writes
    assert _fetch(env, wid, run)["status"] == "parsed"
    fails = [b for b in side.books() if b["state"] == "failed"]
    assert [(b["error_code"], b["attempt"]) for b in fails] == [("parse_failed", 1), ("parse_failed", 2)]


def test_chandra_up_or_started_once(env):
    w1 = _work(env, {"arxiv": "2501.00001"})
    run = FakeRunner("External widgets one", up=True)
    ch = SC.Chandra(run)
    _fetch(env, w1, run, ch)
    assert "chandra-up.sh" not in run.names() and ch.echo() == {"was_up": True, "started": False, "note": None}
    env["dl"].routes["https://arxiv.org/pdf/2501.00002"] = (200, {}, pdf_bytes(2, "Second"))
    w2 = _work(env, {"arxiv": "2501.00002"}, title="External widgets one")
    down = FakeRunner("External widgets one", up=False)
    ch = SC.Chandra(down)
    assert _fetch(env, w2, down, ch)["status"] == "parsed"
    assert down.names() == ["paperparse-chandra status", "chandra-up.sh", "paperparse-chandra parse"]
    e = ch.echo()
    assert e["was_up"] is False and e["started"] is True and "scripts/chandra-down.sh" in e["note"]
    assert not any("chandra-down" in n for n in down.names())


def test_chandra_unavailable_is_a_failure_not_an_attempt(env):
    wid = _work(env, {"arxiv": "2501.00001"})
    run = FakeRunner("External widgets one", up=False, up_ok=False)
    res = _fetch(env, wid, run)
    assert res["error_code"] == "chandra_unavailable" and res["chandra"]["note"].startswith("Chandra could not")
    assert env["side"].work_state([wid])["failures"]["parse"] == 0


def test_title_mismatch_on_an_oa_download_is_not_added(env):
    side = env["side"]
    wid = _work(env, {"doi": "10.1000/one"}, title="A completely different work about gadgets",
                oa=[{"url": OA_URL, "license": "cc-by"}])
    res = _fetch(env, wid, FakeRunner("Synthetic Paper on Widgets"))
    assert res["status"] == "failed" and res["error_code"] == "title_mismatch"
    tc = res["title_check"]
    assert tc["parsed_title"] == "Synthetic Paper on Widgets"
    assert tc["work_title"] == "A completely different work about gadgets" and tc["similarity"] < 0.9
    assert not side.paper_ids() and side.paper_of_work(wid) is None
    # an arXiv download of that exact id: advisory only
    w2 = _work(env, {"arxiv": "2501.00001"}, title="A completely different work about gadgets")
    res = _fetch(env, w2, FakeRunner("Synthetic Paper on Widgets"))
    assert res["status"] == "parsed" and res["title_check"]["advisory"] is True and res["title_check"]["ok"] is False


def test_no_open_pdf_is_booked_as_a_download_attempt(env):
    side = env["side"]
    env["dl"].routes[ARXIV_URL] = (200, {}, pdf_bytes(70))
    wid = _work(env, {"arxiv": "2501.00001"})
    res = _fetch(env, wid, FakeRunner("x"))
    assert res["status"] == "no_open_pdf" and res["tried"] == [{"url_host": "arxiv.org", "reason": "too_many_pages",
                                                                  "n_pages": 70}]
    assert side.books()[-1]["error_code"] == "too_many_pages"
    assert _fetch(env, wid, FakeRunner("External widgets one"), force=True)["status"] == "parsed"
    assert json.loads(side.books_path.read_text().splitlines()[-1])["state"] == "added"
