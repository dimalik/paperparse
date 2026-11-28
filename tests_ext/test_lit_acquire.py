"""PKG-20261128-187: open-access PDF resolution and download for one work — the order held → arXiv → ACL
→ oa → Unpaywall → no_open_pdf, and each rejection with its reason. Offline (fake transports)."""

from __future__ import annotations

import pytest

from lit_fakes import FakeClock, FakeDownloads, FakeTransport, fake_resolver, pdf_bytes
from paperparse_ext.lit import acquire
from paperparse_ext.lit.catalog import open_catalog
from paperparse_ext.lit.config import Credentials
from paperparse_ext.lit.sources import Unpaywall
from paperparse_ext.lit.transport import Client, ProviderState

MAIL = Credentials({"UNPAYWALL_EMAIL": "x@example.invalid"})
PDF = pdf_bytes(2)
HTML = b"<!doctype html><html><body>Landing page</body></html>"


@pytest.fixture()
def env(tmp_path):
    cat = open_catalog(tmp_path / "catalog.sqlite")
    clock = FakeClock()
    yield {"cat": cat, "clock": clock, "state": ProviderState(tmp_path / "state.json"), "tmp": tmp_path,
           "api": FakeTransport(clock)}
    cat.close()


def _clients(env, dl):
    return {n: Client(n, env["cat"], env["state"], dl, env["clock"], Credentials(), resolver=fake_resolver)
            for n in ("arxiv", "acl", "download")}


def _up(env, creds=MAIL):
    return Unpaywall(Client("unpaywall", env["cat"], env["state"], env["api"], env["clock"], creds))


WORK = {"ids": {"arxiv": ["2301.01234"], "acl": ["p19-1001"], "doi": ["10.1000/old"]},
        "oa": [{"url": "https://example.org/old.pdf", "license": "cc-by", "source": "openalex"},
               {"url": "https://sci-hub.example/old.pdf", "license": None, "source": "openalex"}]}
ORDER = ["https://arxiv.org/pdf/2301.01234", "https://aclanthology.org/P19-1001.pdf", "https://example.org/old.pdf",
         "https://repo.example.org/old.pdf", "https://mirror.example.net/old-copy.pdf"]


def test_order_and_no_open_pdf(env):
    dl = FakeDownloads({ORDER[0]: (404, {}, b""), ORDER[1]: (200, {}, HTML), ORDER[2]: (403, {}, b""),
                        ORDER[3]: (200, {}, HTML), ORDER[4]: OSError("reset")})
    got = acquire.get(WORK, _clients(env, dl), _up(env))
    assert isinstance(got, acquire.NoOpenPdf) and got.landing == "https://doi.org/10.1000/old"
    assert dl.urls()[:4] == ORDER[:4] and set(dl.urls()) == set(ORDER)  # the shadow host is never requested
    assert [t["reason"] for t in got.tried] == ["http_404", "not_pdf", "http_403", "refused: shadow_host", "not_pdf",
                                                "degraded: network"]
    assert [t["url_host"] for t in got.tried][:2] == ["arxiv.org", "aclanthology.org"]
    assert [c["host"] for c in env["api"].calls] == ["api.unpaywall.org"]


@pytest.mark.parametrize("winner", range(5))
def test_first_accepted_source_wins(env, winner):
    routes = {u: (404, {}, b"") for u in ORDER}
    routes[ORDER[winner]] = (200, {}, PDF)
    dl = FakeDownloads(routes)
    got = acquire.get(WORK, _clients(env, dl), _up(env))
    assert isinstance(got, acquire.Accepted) and got.url == ORDER[winner] and got.n_pages == 2
    assert got.via == ["arxiv", "acl", "oa", "unpaywall", "unpaywall"][winner]
    assert dl.urls()[-1] == ORDER[winner]
    if winner < 3:
        assert env["api"].calls == []  # Unpaywall only after the direct sources


def test_held_pdf_needs_no_request(env, tmp_path):
    held = tmp_path / "held.pdf"
    held.write_bytes(PDF)
    dl = FakeDownloads({})
    got = acquire.get(WORK, _clients(env, dl), _up(env), held=held, held_pages=2)
    assert got.via == "held" and got.path == held and dl.calls == [] and env["api"].calls == []


def test_rejections_and_force(env):
    big = b"%PDF-1.4\n" + b"0" * (acquire.MAX_BYTES + 10)
    pdf100 = pdf_bytes(100)
    w = {"ids": {}, "oa": [{"url": "https://a.example.org/x.html"}, {"url": "https://b.example.org/big.pdf"},
                           {"url": "https://c.example.org/long.pdf"}]}
    dl = FakeDownloads({"https://a.example.org/x.html": (200, {}, HTML),
                        "https://b.example.org/big.pdf": (200, {}, big),
                        "https://c.example.org/long.pdf": (200, {}, pdf100)})
    got = acquire.get(w, _clients(env, dl), None)
    assert [t["reason"] for t in got.tried] == ["not_pdf", "too_large", "too_many_pages"]
    forced = acquire.get(w, _clients(env, dl), None, max_pages=acquire.MAX_PAGES_FORCE)
    assert isinstance(forced, acquire.Accepted) and forced.n_pages == 100 and forced.url.endswith("long.pdf")


def test_unpaywall_needs_the_email_and_a_doi(env):
    w = {"ids": {"doi": ["10.1000/old"]}, "oa": []}
    dl = FakeDownloads({})
    got = acquire.get(w, _clients(env, dl), _up(env, Credentials()))
    assert isinstance(got, acquire.NoOpenPdf) and got.tried == [] and env["api"].calls == [] and dl.calls == []
    got = acquire.get({"ids": {}, "oa": []}, _clients(env, dl), _up(env))
    assert got.landing is None and env["api"].calls == []
