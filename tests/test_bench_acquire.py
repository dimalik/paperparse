"""Tests for paperparse.bench.acquire (PKG-20261116-09).

Unit tests run against a local ``http.server`` that mimics the arXiv API,
arxiv.org (pdf / e-print / html), ar5iv and a venue host. No network.
"""

from __future__ import annotations

import gzip
import io
import json
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pymupdf
import pytest

from paperparse.bench import acquire as acq_mod
from paperparse.bench.acquire import (
    USER_AGENT,
    Acquirer,
    Fetcher,
    extract_eprint,
    run_all,
    select_reserve,
    squash,
)
from paperparse.bench.manifest import Manifest, PaperEntry, load_manifest

ARXIV_ID = "2101.00001"
TITLE = "A Tiny Paper About Things"


# --------------------------------------------------------------------------- fixtures


def make_pdf(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=12)
    data = doc.tobytes()
    doc.close()
    return data


def atom(title: str, arxiv_id: str = ARXIV_ID, version: int = 2) -> bytes:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>arXiv Query</title>
  <entry>
    <id>http://arxiv.org/abs/{arxiv_id}v{version}</id>
    <title>{title}</title>
  </entry>
</feed>""".encode()


def tar_gz(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


LTX_HTML = (
    b'<html><body><article class="ltx_document ltx_authors_1line">'
    b'<h1 class="ltx_title ltx_title_document">A Tiny Paper About Things</h1>'
    b'<section class="ltx_section" id="S1"><p class="ltx_p">Hi <span class="ltx_ERROR undefined">\\foo</span></p></section>'
    b'<section class="ltx_section" id="S2"><p class="ltx_p">Bye</p></section>'
    b"</article></body></html>"
)
NO_HTML = b"<html><body><h1>No HTML for this paper</h1></body></html>"


class Server:
    """Route table: path -> list of (status, headers, body); last item repeats."""

    def __init__(self) -> None:
        self.routes: dict[str, list[tuple[int, dict[str, str], bytes]]] = {}
        self.log: list[tuple[str, str]] = []  # (path, user-agent)
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                outer.log.append((self.path, self.headers.get("User-Agent", "")))
                seq = outer.routes.get(self.path)
                if not seq:
                    status, headers, body = 404, {}, b"not found"
                else:
                    status, headers, body = seq.pop(0) if len(seq) > 1 else seq[0]
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def set(self, path: str, body: bytes, status: int = 200, headers: dict[str, str] | None = None) -> None:
        self.routes[path] = [(status, headers or {}, body)]

    def paths(self) -> list[str]:
        return [p for p, _ in self.log]

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server():
    s = Server()
    yield s
    s.close()


def happy_routes(s: Server, *, html_arxiv: bool = True, venue: bool = True) -> None:
    s.set(f"/api/query?id_list={ARXIV_ID}", atom(TITLE))
    s.set(f"/pdf/{ARXIV_ID}v2", make_pdf(TITLE))
    s.set(f"/e-print/{ARXIV_ID}v2", tar_gz({"main.tex": b"\\documentclass{article}", "main.bbl": b"\\bibitem{x}"}))
    if html_arxiv:
        s.set(f"/html/{ARXIV_ID}v2", LTX_HTML)
    if venue:
        s.set("/venue/paper.pdf", make_pdf("Proceedings\n" + TITLE))


def entry(s: Server | None = None, **kw) -> PaperEntry:
    d = dict(paper_id="tiny2021-paper", arxiv_id=ARXIV_ID, expected_title="tiny paper about",
             style="acl", columns=2, split="dev", tags=[], core=True,
             venue_pdf_url=(s.base + "/venue/paper.pdf") if s else None)
    d.update(kw)
    return PaperEntry(**d)


def make_acquirer(s: Server, root: Path) -> Acquirer:
    fetcher = Fetcher(arxiv_interval=0, other_interval=0, backoff=0.01, timeout=10)
    return Acquirer(papers_root=root, api_base=s.base + "/api/query", arxiv_base=s.base,
                    ar5iv_base=s.base + "/ar5iv", fetcher=fetcher, log=lambda m: None)


# --------------------------------------------------------------------------- tests


def test_squash():
    assert squash("BERT: Pre-training of Deep") == "bertpretrainingofdeep"
    assert squash("Ef\ufb01cient") == "efficient"  # ligature via NFKC


def test_happy_path(server, tmp_path):
    happy_routes(server)
    r = make_acquirer(server, tmp_path).acquire(entry(server))
    assert r.usable
    assert {a: r.status(a) for a in acq_mod.ARTIFACTS} == dict.fromkeys(acq_mod.ARTIFACTS, "ok")
    assert r.version == 2 and r.arxiv_title == TITLE
    d = tmp_path / "tiny2021-paper"
    assert (d / "arxiv.pdf").is_file() and (d / "venue.pdf").is_file()
    assert (d / "source" / "main.tex").is_file()
    assert (d / "html" / "index.html").is_file()
    assert r.artifacts["source"].extra["has_bbl"] is True
    assert r.artifacts["html"].extra["html_source"] == "arxiv"
    assert r.artifacts["html"].extra["n_ltx_error"] == 1
    assert r.artifacts["html"].extra["n_sections"] == 2
    meta = json.loads((d / "meta.json").read_text())
    assert meta["version"] == 2
    assert len(meta["artifacts"]["arxiv_pdf"]["sha256"]) == 64
    assert meta["artifacts"]["arxiv_pdf"]["url"].endswith(f"/pdf/{ARXIV_ID}v2")


def test_user_agent_is_generic(server, tmp_path):
    happy_routes(server)
    make_acquirer(server, tmp_path).acquire(entry(server))
    assert server.log and all(ua == USER_AGENT == "paperparse-bench/0.1" for _, ua in server.log)


def test_title_mismatch_marks_whole_paper(server, tmp_path):
    happy_routes(server)
    server.set(f"/api/query?id_list={ARXIV_ID}", atom("Something Else Entirely"))
    r = make_acquirer(server, tmp_path).acquire(entry(server))
    assert not r.usable
    assert all(r.status(a) == "mismatch" for a in acq_mod.ARTIFACTS)
    assert server.paths() == [f"/api/query?id_list={ARXIV_ID}"]  # nothing else downloaded


def test_html_fallback_to_ar5iv(server, tmp_path):
    happy_routes(server, html_arxiv=False)
    server.set(f"/html/{ARXIV_ID}v2", NO_HTML)  # 200 but not LaTeXML
    server.set(f"/ar5iv/html/{ARXIV_ID}", LTX_HTML)
    r = make_acquirer(server, tmp_path).acquire(entry(server))
    assert r.status("html") == "ok" and r.usable
    assert r.artifacts["html"].extra["html_source"] == "ar5iv"
    assert r.artifacts["html"].url.endswith(f"/ar5iv/html/{ARXIV_ID}")


def test_ar5iv_redirect_to_abs_means_unavailable(server, tmp_path):
    happy_routes(server, html_arxiv=False)  # arxiv html -> 404
    server.set(f"/ar5iv/html/{ARXIV_ID}", b"", status=302, headers={"Location": f"/abs/{ARXIV_ID}"})
    r = make_acquirer(server, tmp_path).acquire(entry(server))
    assert r.status("html") == "unavailable" and not r.usable
    assert f"/abs/{ARXIV_ID}" not in server.paths()  # redirect target not fetched


def test_tar_path_traversal_rejected(tmp_path):
    data = tar_gz({"../evil.tex": b"x", "/abs.tex": b"y", "ok/main.tex": b"\\documentclass{x}"})
    rep = extract_eprint(data, tmp_path / "src")
    assert set(rep.rejected) == {"../evil.tex", "/abs.tex"}
    assert list(rep.files) == ["ok/main.tex"]
    assert not (tmp_path / "evil.tex").exists()
    assert (tmp_path / "src" / "ok" / "main.tex").is_file()


def test_tar_symlink_rejected(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        info = tarfile.TarInfo("link.tex")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    rep = extract_eprint(buf.getvalue(), tmp_path / "src")
    assert rep.rejected == ["link.tex"] and not rep.files


def test_single_gzipped_tex(tmp_path):
    rep = extract_eprint(gzip.compress(b"\\documentclass{article}\n"), tmp_path / "src")
    assert rep.kind == "gz-single" and (tmp_path / "src" / "main.tex").is_file()


def test_pdf_only_eprint_is_unavailable(server, tmp_path):
    happy_routes(server)
    server.set(f"/e-print/{ARXIV_ID}v2", make_pdf(TITLE))
    r = make_acquirer(server, tmp_path).acquire(entry(server))
    assert r.status("source") == "unavailable" and not r.usable


def test_existing_files_skipped_without_force(server, tmp_path):
    happy_routes(server)
    a = make_acquirer(server, tmp_path)
    a.acquire(entry(server))
    n = len(server.log)
    r2 = a.acquire(entry(server))
    assert r2.usable and len(server.log) == n  # no new requests
    a.acquire(entry(server), force=True)
    assert len(server.log) > n


def test_429_is_retried(server, tmp_path):
    happy_routes(server)
    server.routes[f"/pdf/{ARXIV_ID}v2"] = [
        (429, {"Retry-After": "0"}, b"slow down"),
        (503, {}, b"busy"),
        (200, {}, make_pdf(TITLE)),
    ]
    r = make_acquirer(server, tmp_path).acquire(entry(server))
    assert r.status("arxiv_pdf") == "ok"
    assert server.paths().count(f"/pdf/{ARXIV_ID}v2") == 3


def test_venue_mismatch_deleted_and_not_blocking(server, tmp_path):
    happy_routes(server)
    server.set("/venue/paper.pdf", make_pdf("A completely different paper"))
    r = make_acquirer(server, tmp_path).acquire(entry(server))
    assert r.status("venue_pdf") == "mismatch" and r.usable
    assert not (tmp_path / "tiny2021-paper" / "venue.pdf").exists()


def test_venue_404_unavailable(server, tmp_path):
    happy_routes(server, venue=False)
    r = make_acquirer(server, tmp_path).acquire(entry(server))
    assert r.status("venue_pdf") == "unavailable" and r.usable


def test_throttle_spaces_arxiv_requests():
    sleeps: list[float] = []
    clock = iter([0.0, 1.0, 3.0]).__next__
    f = Fetcher(arxiv_interval=3.0, sleep=sleeps.append, clock=clock)
    f._throttle("https://arxiv.org/pdf/x")
    f._throttle("https://export.arxiv.org/api/query")  # same group, 1 s later
    assert sleeps == [pytest.approx(2.0)]


def _p(pid: str, style: str, core: bool) -> PaperEntry:
    return PaperEntry(paper_id=pid, arxiv_id=f"2001.{abs(hash(pid)) % 90000 + 10000}", expected_title="t",
                      style=style, columns=1, split="test" if core else "dev", core=core)


def test_select_reserve_same_style_first():
    reserves = [_p("r1", "neurips", False), _p("r2", "acl", False), _p("r3", "acl", False)]
    core = _p("c1", "acl", True)
    assert select_reserve(core, reserves, set()).paper_id == "r2"
    assert select_reserve(core, reserves, {"r2", "r3"}).paper_id == "r1"
    assert select_reserve(core, reserves, {"r1", "r2", "r3"}) is None


def test_run_all_substitutes_unusable_core(server, tmp_path):
    happy_routes(server)
    m = Manifest(papers=[entry(server), entry(paper_id="bad2021-x", arxiv_id="2101.00002", split="test"),
                         entry(paper_id="res2021-y", arxiv_id="2101.00003", core=False, venue_pdf_url=None)])
    for aid in ("2101.00002", "2101.00003"):
        # bad: API title mismatch; reserve: everything ok
        title = "Wrong" if aid == "2101.00002" else TITLE
        server.set(f"/api/query?id_list={aid}", atom(title, aid))
        server.set(f"/pdf/{aid}v2", make_pdf(TITLE))
        server.set(f"/e-print/{aid}v2", tar_gz({"a.tex": b"\\x"}))
        server.set(f"/html/{aid}v2", LTX_HTML)
    a = make_acquirer(server, tmp_path)
    results, subs = run_all(m, lambda e: a.acquire(e))
    assert len(subs) == 1 and subs[0].core_id == "bad2021-x" and subs[0].reserve_id == "res2021-y"
    assert subs[0].split == "test"
    out = tmp_path / "STATUS.md"
    acq_mod.write_status(out, m, results, subs)
    text = out.read_text()
    assert "res2021-y" in text and "sub for bad2021-x" in text


# --------------------------------------------------------------------------- network


@pytest.mark.network
def test_network_vaswani(tmp_path):
    m = load_manifest()
    r = Acquirer(papers_root=tmp_path).acquire(m.get("vaswani2017-attention"))
    assert r.usable, r.artifacts
    assert r.status("venue_pdf") in ("ok", "unavailable")
    d = tmp_path / "vaswani2017-attention"
    assert (d / "arxiv.pdf").is_file() and (d / "html" / "index.html").is_file()
    assert any((d / "source").rglob("*.tex"))


# --------------------------------------------------------------------------- PKG-20261116-39


def test_extraction_oserror_is_recorded_not_raised(tmp_path):
    # a regular file "a" followed by "a/b.tex" (needs "a" to be a directory)
    data = tar_gz({"main.tex": b"\\documentclass{article}", "a": b"x", "a/b.tex": b"y"})
    rep = extract_eprint(data, tmp_path / "src")
    assert rep.failed and rep.error.startswith("extraction failed")


def test_source_extraction_failure_marks_artifact_failed(server, tmp_path):
    happy_routes(server)
    server.set(f"/e-print/{ARXIV_ID}v2",
               tar_gz({"main.tex": b"\\documentclass{article}", "a": b"x", "a/b.tex": b"y"}))
    r = make_acquirer(server, tmp_path).acquire(entry(server))
    assert r.status("source") == "failed" and not r.usable
    assert "extraction failed" in r.artifacts["source"].detail
    meta = json.loads((tmp_path / "tiny2021-paper" / "meta.json").read_text())
    assert meta["artifacts"]["source"]["status"] == "failed"


# --------------------------------------------------------------------------- PKG-20261116-33


def _tar(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _tree(d: Path) -> dict[str, bytes]:
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


def _routes_v(s: Server, version: int, aid: str = ARXIV_ID, pdf_text: str = TITLE) -> None:
    s.set(f"/pdf/{aid}v{version}", make_pdf(pdf_text + f" v{version}"))
    s.set(f"/e-print/{aid}v{version}", tar_gz({"main.tex": f"\\documentclass{{article}}%v{version}".encode()}))
    s.set(f"/html/{aid}v{version}", LTX_HTML)


def test_truncated_tar_member_after_valid_main_tex_is_failed(tmp_path):
    raw = _tar({"main.tex": b"\\documentclass{article}", "big.tex": b"x" * 5000})
    cut = raw[: 512 + 512 + 512 + 100]  # main.tex complete, big.tex truncated
    rep = extract_eprint(gzip.compress(cut), tmp_path / "src")
    assert rep.failed and rep.error.startswith("incomplete extraction")
    assert not (tmp_path / "src").exists() and rep.files == {}  # partial files deleted


def test_truncated_tar_header_is_failed(tmp_path):
    raw = _tar({"main.tex": b"\\documentclass{article}", "b.tex": b"y" * 100})
    rep = extract_eprint(raw[: 1024 + 300], tmp_path / "src")  # partial second header
    assert rep.failed and not (tmp_path / "src").exists()


def test_truncated_gzip_is_failed(tmp_path):
    data = tar_gz({"main.tex": b"\\documentclass{article}" * 50, "b.tex": bytes(range(256)) * 40})
    rep = extract_eprint(data[: len(data) // 2], tmp_path / "src")
    assert rep.failed and "gzip" in rep.error
    assert not (tmp_path / "src").exists()


def test_gzip_trailing_garbage_is_failed_and_multi_member_ok(tmp_path):
    good = gzip.compress(b"\\documentclass{article}\n")
    assert extract_eprint(good + b"garbage", tmp_path / "a").failed
    rep = extract_eprint(good + gzip.compress(b"% more\n"), tmp_path / "b")
    assert not rep.failed
    assert (tmp_path / "b" / "main.tex").read_bytes() == b"\\documentclass{article}\n% more\n"


def test_member_count_limit_is_failed(tmp_path, monkeypatch):
    monkeypatch.setattr(acq_mod, "MAX_TAR_MEMBERS", 2)
    rep = extract_eprint(tar_gz({"main.tex": b"\\x", "a.tex": b"a", "b.tex": b"b"}), tmp_path / "src")
    assert rep.failed and not (tmp_path / "src").exists()


def test_truncated_source_marks_artifact_failed(server, tmp_path):
    happy_routes(server)
    raw = _tar({"main.tex": b"\\documentclass{article}", "big.tex": b"x" * 5000})
    server.set(f"/e-print/{ARXIV_ID}v2", gzip.compress(raw[:1636]))
    r = make_acquirer(server, tmp_path).acquire(entry(server))
    assert r.status("source") == "failed" and not r.usable
    d = tmp_path / "tiny2021-paper"
    assert sorted(p.name for p in d.iterdir()) == ["meta.json"]  # no partial artifacts
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]  # staging removed


def test_meta_records_html_source_and_version(server, tmp_path):
    happy_routes(server)
    r = make_acquirer(server, tmp_path).acquire(entry(server))
    meta = json.loads((tmp_path / "tiny2021-paper" / "meta.json").read_text())
    assert (r.html_source, r.html_version) == ("arxiv_html", 2)
    assert (meta["html_source"], meta["html_version"]) == ("arxiv_html", 2)


def test_meta_records_ar5iv_version_unknown(server, tmp_path):
    happy_routes(server, html_arxiv=False)
    server.set(f"/ar5iv/html/{ARXIV_ID}", LTX_HTML)
    make_acquirer(server, tmp_path).acquire(entry(server))
    meta = json.loads((tmp_path / "tiny2021-paper" / "meta.json").read_text())
    assert (meta["html_source"], meta["html_version"]) == ("ar5iv", "unknown")


def test_changing_pinned_version_refetches(server, tmp_path):
    happy_routes(server)
    a = make_acquirer(server, tmp_path)
    assert a.acquire(entry(server)).version == 2
    _routes_v(server, 1)
    n = len(server.log)
    r = a.acquire(entry(server, arxiv_version=1))
    assert r.usable and r.version == 1 and r.html_version == 1
    new = server.paths()[n:]
    assert f"/api/query?id_list={ARXIV_ID}" in new  # cached metadata invalidated
    assert {f"/pdf/{ARXIV_ID}v1", f"/e-print/{ARXIV_ID}v1", f"/html/{ARXIV_ID}v1"} <= set(new)
    d = tmp_path / "tiny2021-paper"
    assert b"%v1" in (d / "source" / "main.tex").read_bytes()
    meta = json.loads((d / "meta.json").read_text())
    assert meta["version"] == 1
    assert all(meta["artifacts"][a_]["extra"]["version"] == 1 for a_ in ("arxiv_pdf", "source", "html"))
    # unchanged pin -> nothing refetched
    n = len(server.log)
    a.acquire(entry(server, arxiv_version=1))
    assert len(server.log) == n


def test_pin_above_latest_is_unavailable(server, tmp_path):
    happy_routes(server)
    r = make_acquirer(server, tmp_path).acquire(entry(server, arxiv_version=5))
    assert r.status("arxiv_title") == "unavailable" and not r.usable


@pytest.mark.parametrize("change", [{"expected_title": "A Tiny Paper"}, {"arxiv_id": "2101.00009"}])
def test_manifest_identity_change_invalidates_cached_metadata(server, tmp_path, change):
    happy_routes(server)
    a = make_acquirer(server, tmp_path)
    a.acquire(entry(server))
    aid = change.get("arxiv_id", ARXIV_ID)
    if aid != ARXIV_ID:
        server.set(f"/api/query?id_list={aid}", atom(TITLE, aid))
        _routes_v(server, 2, aid)
    n = len(server.log)
    r = a.acquire(entry(server, **change))
    assert r.usable
    assert f"/api/query?id_list={aid}" in server.paths()[n:]
    if aid != ARXIV_ID:  # artifacts of another arXiv id are never reused
        assert f"/pdf/{aid}v2" in server.paths()[n:]
    else:  # same id and version: artifacts reused, only the metadata refetched
        assert server.paths()[n:] == [f"/api/query?id_list={ARXIV_ID}"]


def test_tampered_cached_pdf_is_refetched(server, tmp_path):
    happy_routes(server)
    a = make_acquirer(server, tmp_path)
    a.acquire(entry(server))
    pdf = tmp_path / "tiny2021-paper" / "arxiv.pdf"
    good = pdf.read_bytes()
    pdf.write_bytes(good + b"tampered")
    n = len(server.log)
    r = a.acquire(entry(server))
    assert server.paths()[n:] == [f"/pdf/{ARXIV_ID}v2"]
    assert r.usable and pdf.read_bytes() == good


def test_tampered_source_and_html_are_refetched(server, tmp_path):
    happy_routes(server)
    a = make_acquirer(server, tmp_path)
    a.acquire(entry(server))
    d = tmp_path / "tiny2021-paper"
    (d / "source" / "extra.tex").write_text("planted")
    (d / "html" / "index.html").write_bytes(b"changed")
    n = len(server.log)
    a.acquire(entry(server))
    assert set(server.paths()[n:]) == {f"/e-print/{ARXIV_ID}v2", f"/html/{ARXIV_ID}v2"}
    assert not (d / "source" / "extra.tex").exists()


def test_failed_forced_refresh_leaves_previous_directory_identical(server, tmp_path):
    happy_routes(server)
    a = make_acquirer(server, tmp_path)
    a.acquire(entry(server))
    d = tmp_path / "tiny2021-paper"
    before = _tree(d)
    # the refresh fails midway: pdf ok, then a truncated e-print and no HTML
    raw = _tar({"main.tex": b"\\documentclass{article}", "big.tex": b"x" * 5000})
    server.set(f"/e-print/{ARXIV_ID}v2", gzip.compress(raw[:1636]))
    server.set(f"/html/{ARXIV_ID}v2", b"gone", status=404)
    r = a.acquire(entry(server), force=True)
    assert _tree(d) == before
    assert r.refresh_error and "refresh failed" in r.refresh_error
    assert r.usable  # the previous acquisition still matches the manifest and is kept
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]


def test_forced_refresh_venue_regression_not_committed(server, tmp_path):
    happy_routes(server)
    a = make_acquirer(server, tmp_path)
    a.acquire(entry(server))
    d = tmp_path / "tiny2021-paper"
    before = _tree(d)
    server.set("/venue/paper.pdf", b"busy", status=404)
    r = a.acquire(entry(server), force=True)
    assert _tree(d) == before and "venue_pdf" in (r.refresh_error or "")


def test_successful_forced_refresh_replaces_directory(server, tmp_path):
    happy_routes(server)
    a = make_acquirer(server, tmp_path)
    a.acquire(entry(server))
    d = tmp_path / "tiny2021-paper"
    server.set(f"/e-print/{ARXIV_ID}v2", tar_gz({"new.tex": b"\\documentclass{book}"}))
    r = a.acquire(entry(server), force=True)
    assert r.usable and r.refresh_error is None
    assert sorted(p.name for p in (d / "source").iterdir()) == ["new.tex"]


def _gen_manifest(s: Server) -> Manifest:
    return Manifest(papers=[
        entry(s, paper_id="dev2021-a", arxiv_id="2101.00011", split="dev"),
        entry(s, paper_id="tst2021-b", arxiv_id="2101.00012", split="test"),
        entry(s, paper_id="gen2021-c", arxiv_id="2101.00013", split="gen", style="journal"),
        entry(s, paper_id="resd2021-r", arxiv_id="2101.00014", split="dev", core=False, venue_pdf_url=None),
        entry(s, paper_id="resg2021-r", arxiv_id="2101.00015", split="gen", style="revtex", core=False, venue_pdf_url=None),
    ])


def _all_ok(s: Server, aids: list[str], bad: tuple[str, ...] = ()) -> None:
    for aid in aids:
        s.set(f"/api/query?id_list={aid}", atom("Wrong" if aid in bad else TITLE, aid))
        _routes_v(s, 2, aid)


def test_reserves_replace_within_their_group_and_active_set_inherits_split(server, tmp_path):
    happy_routes(server)
    m = _gen_manifest(server)
    _all_ok(server, [f"2101.000{i}" for i in range(11, 16)], bad=("2101.00012", "2101.00013"))
    a = make_acquirer(server, tmp_path)
    results, subs = run_all(m, lambda e: a.acquire(e))
    assert [(s.core_id, s.reserve_id, s.split) for s in subs] == [
        ("tst2021-b", "resd2021-r", "test"), ("gen2021-c", "resg2021-r", "gen")]
    active = acq_mod.active_set(m, results, subs)
    assert [(e.paper_id, e.split, e.substituted_for) for e in active] == [
        ("dev2021-a", "dev", None), ("resd2021-r", "test", "tst2021-b"),
        ("resg2021-r", "gen", "gen2021-c")]
    out = tmp_path / "STATUS.md"
    acq_mod.write_status(out, m, results, subs)
    text = out.read_text()
    assert "## gen" in text and "sub for gen2021-c" in text
    gen_part = text.split("## gen", 1)[1]
    assert "resd2021-r" not in gen_part and "dev2021-a" not in gen_part


def test_gen_paper_never_replaced_by_dev_reserve(server, tmp_path):
    happy_routes(server)
    m = Manifest(papers=[
        entry(server, paper_id="gen2021-c", arxiv_id="2101.00013", split="gen"),
        entry(server, paper_id="resd2021-r", arxiv_id="2101.00014", split="dev", core=False)])
    _all_ok(server, ["2101.00013", "2101.00014"], bad=("2101.00013",))
    a = make_acquirer(server, tmp_path)
    results, subs = run_all(m, lambda e: a.acquire(e))
    assert subs[0].reserve_id is None and subs[0].attempts == []


def test_cli_all_writes_active_yaml(server, tmp_path, monkeypatch):
    import yaml

    happy_routes(server)
    m = _gen_manifest(server)
    _all_ok(server, [f"2101.000{i}" for i in range(11, 16)], bad=("2101.00012",))
    mp = tmp_path / "bench" / "papers.yaml"
    mp.parent.mkdir()
    mp.write_text(yaml.safe_dump(m.model_dump(mode="json")))
    real = acq_mod.Acquirer

    def fake(**kw):
        return real(papers_root=kw["papers_root"], api_base=server.base + "/api/query",
                    arxiv_base=server.base, ar5iv_base=server.base + "/ar5iv",
                    fetcher=Fetcher(arxiv_interval=0, other_interval=0, backoff=0.01, timeout=10),
                    log=lambda _m: None)

    monkeypatch.setattr(acq_mod, "Acquirer", fake)
    rc = acq_mod.main(["--all", "--manifest", str(mp), "--papers-root", str(tmp_path / "papers"),
                       "--status-file", str(tmp_path / "bench" / "ACQUIRE-STATUS.md")])
    assert rc == 0
    from paperparse.bench.manifest import active_entries

    act = active_entries(mp)
    assert [(e.paper_id, e.split, e.substituted_for) for e in act] == [
        ("dev2021-a", "dev", None), ("gen2021-c", "gen", None), ("resd2021-r", "test", "tst2021-b")]


def test_dev2_paper_replaced_only_by_dev2_reserve(server, tmp_path):
    """PKG-20261117-57: the open fold dev2 has its own reserve pool (folds stay disjoint)
    and its own group in the status file."""
    happy_routes(server)
    m = Manifest(papers=[
        entry(server, paper_id="dva2021-a", arxiv_id="2101.00021", split="dev2"),
        entry(server, paper_id="resd2021-r", arxiv_id="2101.00022", split="dev", core=False,
              venue_pdf_url=None),
        entry(server, paper_id="resv2021-r", arxiv_id="2101.00023", split="dev2", core=False,
              venue_pdf_url=None)])
    _all_ok(server, ["2101.00021", "2101.00022", "2101.00023"], bad=("2101.00021",))
    a = make_acquirer(server, tmp_path)
    results, subs = run_all(m, lambda e: a.acquire(e))
    assert [(s.core_id, s.reserve_id, s.attempts, s.split) for s in subs] == [
        ("dva2021-a", "resv2021-r", ["resv2021-r"], "dev2")]
    active = acq_mod.active_set(m, results, subs)
    assert [(e.paper_id, e.split) for e in active] == [("resv2021-r", "dev2")]
    out = tmp_path / "STATUS.md"
    acq_mod.write_status(out, m, results, subs)
    text = out.read_text()
    assert "## dev2" in text
    assert "dva2021-a" not in text.split("## dev2", 1)[0]


def test_dev_and_test_reserves_never_replace_with_dev2_reserve(server, tmp_path):
    happy_routes(server)
    m = Manifest(papers=[
        entry(server, paper_id="tst2021-b", arxiv_id="2101.00012", split="test"),
        entry(server, paper_id="resv2021-r", arxiv_id="2101.00023", split="dev2", core=False,
              venue_pdf_url=None)])
    _all_ok(server, ["2101.00012", "2101.00023"], bad=("2101.00012",))
    a = make_acquirer(server, tmp_path)
    results, subs = run_all(m, lambda e: a.acquire(e))
    assert subs[0].reserve_id is None and subs[0].attempts == []
