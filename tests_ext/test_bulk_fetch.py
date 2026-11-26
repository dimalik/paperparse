"""Paced HTTP client and the PDF downloader with fake transports and an injected clock (PKG-161)."""

import hashlib
import json
import threading
from collections import namedtuple
from pathlib import Path

import pymupdf
import pytest

from paperparse_ext.bulk import fetch as fetch_mod
from paperparse_ext.bulk.cli import main, status_report
from paperparse_ext.bulk.net import Client, NetError
from paperparse_ext.bulk.state import State, state_path

MB = 1024 * 1024
Disk = namedtuple("Disk", "total used free")
PLENTY = lambda p: Disk(10 ** 13, 0, 10 ** 13)  # noqa: E731


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t
        self.sleeps = []
        self.lock = threading.Lock()

    def now(self):
        with self.lock:
            return self.t

    def sleep(self, s):
        with self.lock:
            self.sleeps.append(s)
            self.t += s


def make_pdf(pages: int, tag: str) -> bytes:
    doc = pymupdf.open()
    for i in range(pages):
        doc.new_page().insert_text((72, 72), f"{tag} page {i + 1}")
    data = doc.tobytes()
    doc.close()
    return data


class Fake:
    """``routes[url]`` = (status, headers, body) or a list of them (served in turn) or an exception."""

    def __init__(self, clock, routes=None, default=None):
        self.clock, self.routes, self.default = clock, dict(routes or {}), default
        self.calls = []
        self.lock = threading.Lock()

    def __call__(self, url, headers):
        with self.lock:
            self.calls.append((self.clock.now(), url, headers.get("User-Agent")))
            r = self.routes.get(url, self.default)
            if isinstance(r, list):
                r = r.pop(0) if len(r) > 1 else r[0]
        if callable(r):
            r = r(url)
        if isinstance(r, Exception):
            raise r
        status, hdrs, body = r
        return status, hdrs, body if isinstance(body, (list, tuple)) or hasattr(body, "__next__") else [body]

    def times(self, host):
        return [t for t, u, _ in self.calls if f"//{host}/" in u]


def client(clock, fake, tmp_path):
    return Client(fake, sleep=clock.sleep, now=clock.now, stamp_dir=tmp_path / "pace")


# ---- net -----------------------------------------------------------------------------------------
def test_pace_per_host_and_across_clients(tmp_path):
    clock = Clock()
    fake = Fake(clock, default=(200, {}, b"ok"))
    a = client(clock, fake, tmp_path)
    for i in range(3):
        a.get(f"https://arxiv.org/abs/{i}")
        a.get(f"https://aclanthology.org/{i}")
    b = client(clock, fake, tmp_path)  # a second client (process) on the same stamp directory
    b.get("https://arxiv.org/abs/9")
    ax, an = fake.times("arxiv.org"), fake.times("aclanthology.org")
    assert all(y - x >= 3.0 - 1e-9 for x, y in zip(ax, ax[1:])) and len(ax) == 4
    assert all(y - x >= 1.0 - 1e-9 for x, y in zip(an, an[1:]))
    assert all(ua == "paperparse-bulk/0.1" for _, _, ua in fake.calls)


def test_second_client_honours_stamp(tmp_path):
    clock = Clock()
    fake = Fake(clock, default=(200, {}, b"ok"))
    client(clock, fake, tmp_path).get("https://arxiv.org/pdf/1")
    clock.sleeps.clear()
    client(clock, fake, tmp_path).get("https://arxiv.org/pdf/2")
    assert clock.sleeps == [pytest.approx(3.0)]
    t = fake.times("arxiv.org")
    assert t[1] - t[0] == pytest.approx(3.0)


def test_retry_after_and_backoff(tmp_path):
    clock = Clock()
    url = "https://example.org/x"
    fake = Fake(clock, {url: [(429, {"Retry-After": "7"}, b""), (200, {}, b"done")]})
    c = client(clock, fake, tmp_path)
    assert c.get(url)[2] == b"done"
    assert 7.0 in clock.sleeps
    assert fake.calls[1][0] - fake.calls[0][0] == pytest.approx(7.0)
    clock2 = Clock()
    fake2 = Fake(clock2, {url: (503, {}, b"")})
    c2 = Client(fake2, sleep=clock2.sleep, now=clock2.now, stamp_dir=tmp_path / "pace2")
    with pytest.raises(NetError, match="http_503"):
        c2.get(url)
    assert len(fake2.calls) == 3
    assert [s for s in clock2.sleeps if s in (2.0, 4.0, 8.0)] == [2.0, 4.0, 8.0]
    clock3 = Clock()
    fake3 = Fake(clock3, {url: (503, {"Retry-After": "999"}, b"")})
    with pytest.raises(NetError):
        Client(fake3, sleep=clock3.sleep, now=clock3.now, stamp_dir=tmp_path / "pace3").get(url)
    assert max(clock3.sleeps) == 120.0


def test_redirects_and_schemes(tmp_path):
    clock = Clock()
    fake = Fake(clock, {f"https://a.org/{i}": (302, {"Location": f"/{i + 1}"}, b"") for i in range(10)})
    with pytest.raises(NetError, match="too_many_redirects"):
        client(clock, fake, tmp_path).get("https://a.org/0")
    assert len(fake.calls) == 6
    fake = Fake(clock, {"https://a.org/x": (301, {"Location": "ftp://a.org/x"}, b"")})
    with pytest.raises(NetError, match="bad_url"):
        client(clock, fake, tmp_path).get("https://a.org/x")
    with pytest.raises(NetError, match="bad_url"):
        client(clock, fake, tmp_path).get("file:///etc/passwd")


def test_download_too_large_streams_and_cleans(tmp_path):
    clock = Clock()
    chunk = b"x" * MB
    fake = Fake(clock, {"https://a.org/big": (200, {}, iter([chunk] * 60))})
    part = tmp_path / ".part-1"
    assert client(clock, fake, tmp_path).download("https://a.org/big", part, 50 * MB)[0] == "too_large"
    assert not part.exists()


# ---- fetch ---------------------------------------------------------------------------------------
def _seed(corpus: Path, specs: list[tuple], clock: Clock) -> State:
    """specs: (item_id, pdf_url, priority, year)."""
    st = State(state_path(corpus), now=clock.now)
    st.upsert_metadata([{"item_id": iid, "source": iid.split(":")[0], "source_id": iid.split(":")[1],
                         "pdf_url": url, "year": year, "title": iid} for iid, url, _, year in specs], "acl")
    st.apply_plan([(iid, "planned", "r", prio, None) for iid, _, prio, _ in specs])
    return st


def _fetch(st, corpus, clock, fake, tmp_path, **kw):
    kw.setdefault("disk_usage", PLENTY)
    return fetch_mod.fetch(st, corpus, client(clock, fake, tmp_path), now=clock.now, sleep=clock.sleep,
                           join_poll=0.05, **kw)


def acl_url(n):
    return f"https://aclanthology.org/X{n}.pdf"


def test_fetch_results(tmp_path):
    clock = Clock()
    c = tmp_path / "c"
    good, dup_bundle = make_pdf(3, "good"), make_pdf(2, "bundle")
    sha_b = hashlib.sha256(dup_bundle).hexdigest()
    (c / "papers" / sha_b[:16]).mkdir(parents=True)
    (c / "papers" / sha_b[:16] / "paper.json").write_text("{}", encoding="utf-8")
    routes = {
        acl_url(1): (200, {"content-type": "application/pdf"}, good),
        acl_url(2): (200, {}, b"<!DOCTYPE html><html>login</html>"),
        acl_url(3): (200, {}, iter([b"%PDF" + b"x" * (MB - 4)] + [b"x" * MB] * 59)),
        acl_url(4): (200, {}, make_pdf(120, "long")),
        acl_url(5): (404, {}, b"not found"),
        acl_url(6): (200, {}, dup_bundle),
        acl_url(7): (200, {}, b"%PDF-1.4 garbage that is not a pdf"),
    }
    st = _seed(c, [(f"acl:X{i}", acl_url(i), 50, 2020) for i in range(1, 8)], clock)
    out = _fetch(st, c, clock, Fake(clock, routes), tmp_path)
    rows = {i["item_id"]: i for i in st.items()}
    sha = hashlib.sha256(good).hexdigest()
    r1 = rows["acl:X1"]
    assert (r1["state"], r1["n_pages"], r1["bytes"], r1["paper_id"], r1["pdf_sha256"]) == \
        ("fetched", 3, len(good), sha[:16], sha)
    assert (c / "pdfs" / f"{sha}.pdf").read_bytes() == good
    assert [(rows[f"acl:X{i}"]["state"], rows[f"acl:X{i}"]["detail"]) for i in (2, 3, 4, 5, 7)] == [
        ("skipped", "not_pdf"), ("skipped", "too_large"), ("skipped", "too_long"), ("skipped", "no_pdf"),
        ("skipped", "unreadable")]
    assert rows["acl:X6"]["state"] == "added" and rows["acl:X6"]["paper_id"] == sha_b[:16]
    assert sorted(p.name for p in (c / "pdfs").iterdir()) == sorted([f"{sha}.pdf", f"{sha_b}.pdf"])
    assert out["counts"] == {"added": 1, "fetched": 1, "skipped:no_pdf": 1, "skipped:not_pdf": 1,
                             "skipped:too_large": 1, "skipped:too_long": 1, "skipped:unreadable": 1}
    assert out["stopped_because"] == "done" and out["bytes"] == len(good) + len(dup_bundle)
    st.close()


def test_same_file_twice_keeps_one(tmp_path):
    clock = Clock()
    c = tmp_path / "c"
    pdf = make_pdf(1, "same")
    st = _seed(c, [("acl:A1", acl_url(1), 50, 2020), ("arxiv:2301.00001", "https://arxiv.org/pdf/2301.00001", 50,
                                                          2020)], clock)
    _fetch(st, c, clock, Fake(clock, default=(200, {}, pdf)), tmp_path)
    assert len(list((c / "pdfs").iterdir())) == 1
    assert {i["state"] for i in st.items()} == {"fetched"}
    st.close()


def test_order_priority_then_year(tmp_path):
    clock = Clock()
    c = tmp_path / "c"
    specs = [("acl:A", acl_url(1), 50, 2019), ("acl:B", acl_url(2), 90, 2015), ("acl:C", acl_url(3), 50, 2023),
             ("acl:D", acl_url(4), 90, 2021), ("acl:E", acl_url(5), 10, None), ("acl:F", acl_url(6), 50, None)]
    st = _seed(c, specs, clock)
    assert [i["item_id"] for i in st.planned()] == ["acl:D", "acl:B", "acl:C", "acl:A", "acl:F", "acl:E"]
    fake = Fake(clock, default=(404, {}, b""))
    _fetch(st, c, clock, fake, tmp_path)
    assert [u for _, u, _ in fake.calls] == [acl_url(i) for i in (4, 2, 3, 1, 6, 5)]
    st.close()


def test_rule_filter(tmp_path):
    clock = Clock()
    c = tmp_path / "c"
    st = _seed(c, [("acl:A", acl_url(1), 50, 2020), ("acl:B", acl_url(2), 50, 2020)], clock)
    st.apply_plan([("acl:B", "planned", "other", 50, None)])
    fake = Fake(clock, default=(404, {}, b""))
    _fetch(st, c, clock, fake, tmp_path, rules=["other"])
    assert [u for _, u, _ in fake.calls] == [acl_url(2)]
    st.close()


def test_resumable_with_limit(tmp_path):
    clock = Clock()
    c = tmp_path / "c"
    routes = {acl_url(i): (200, {}, make_pdf(1, f"p{i}")) for i in range(5)}
    st = _seed(c, [(f"acl:X{i}", acl_url(i), 50, 2020) for i in range(5)], clock)
    fake = Fake(clock, routes)
    out = _fetch(st, c, clock, fake, tmp_path, limit=2)
    assert out["stopped_because"] == "limit" and out["counts"] == {"fetched": 2} and len(fake.calls) == 2
    fake2 = Fake(clock, routes)
    out = _fetch(st, c, clock, fake2, tmp_path)
    assert out["counts"] == {"fetched": 3} and out["stopped_because"] == "done"
    assert sorted(u for _, u, _ in fake2.calls) == sorted(acl_url(i) for i in range(2, 5))
    assert {i["state"] for i in st.items()} == {"fetched"}
    assert not list((c / "pdfs").glob(".part-*"))
    st.close()


def test_max_gb(tmp_path):
    clock = Clock()
    c = tmp_path / "c"
    st = _seed(c, [(f"acl:X{i}", acl_url(i), 50, 2020) for i in range(3)], clock)
    fake = Fake(clock, {acl_url(i): (200, {}, make_pdf(1, f"g{i}")) for i in range(3)})
    out = _fetch(st, c, clock, fake, tmp_path, max_gb=1e-9)
    assert out["stopped_because"] == "max_gb" and len(fake.calls) == 1
    st.close()


def test_low_disk_stops_before_first_request(tmp_path):
    clock = Clock()
    c = tmp_path / "c"
    st = _seed(c, [("acl:X1", acl_url(1), 50, 2020)], clock)
    fake = Fake(clock, default=(200, {}, b"%PDF"))
    out = _fetch(st, c, clock, fake, tmp_path, min_free_gb=20, disk_usage=lambda p: Disk(100, 90, 5 * 1024 ** 3))
    assert out["stopped_because"] == "low_disk" and fake.calls == [] and out["attempted"] == 0
    assert st.get("acl:X1")["state"] == "planned"
    st.close()


def test_stop_event(tmp_path):
    clock = Clock()
    c = tmp_path / "c"
    st = _seed(c, [("acl:X1", acl_url(1), 50, 2020)], clock)
    ev = threading.Event()
    ev.set()
    fake = Fake(clock, default=(404, {}, b""))
    out = _fetch(st, c, clock, fake, tmp_path, stop_event=ev)
    assert out["stopped_because"] == "signal" and fake.calls == []
    st.close()


def test_failures_attempts(tmp_path):
    clock = Clock()
    c = tmp_path / "c"
    st = _seed(c, [("acl:X1", acl_url(1), 50, 2020)], clock)
    fake = Fake(clock, default=NetError("network: refused"))
    for n, want in ((1, "planned"), (2, "planned"), (3, "failed")):
        out = _fetch(st, c, clock, fake, tmp_path)
        it = st.get("acl:X1")
        assert (it["attempts"], it["state"]) == (n, want)
    assert out["counts"] == {"failed": 1}
    st.close()


def test_host_protection(tmp_path):
    clock = Clock()
    c = tmp_path / "c"
    specs = [(f"acl:X{i:02d}", acl_url(i), 50, 2020) for i in range(17)]
    specs += [(f"arxiv:2301.0000{i}", f"https://arxiv.org/pdf/2301.0000{i}", 50, 2020) for i in range(3)]
    st = _seed(c, specs, clock)
    routes = {f"https://arxiv.org/pdf/2301.0000{i}": (200, {}, make_pdf(1, f"ax{i}")) for i in range(3)}
    fake = Fake(clock, routes, default=NetError("network: reset"))
    out = _fetch(st, c, clock, fake, tmp_path)
    acl_times = fake.times("aclanthology.org")
    assert len(acl_times) == 15  # 3 pauses × 5 failures, then halted
    gaps = [y - x for x, y in zip(acl_times, acl_times[1:])]
    assert gaps[4] >= 900 and gaps[9] >= 900  # no request during a pause
    assert all(g < 900 for i, g in enumerate(gaps) if i not in (4, 9))
    assert out["halted_hosts"] == ["aclanthology.org"]
    assert out["counts"]["fetched"] == 3  # the other host kept downloading
    h = st.host("aclanthology.org")
    assert h["halted"] and h["pauses"] == 3
    # a later run without --resume-host makes no request to the halted host
    fake2 = Fake(clock, default=(200, {}, make_pdf(1, "later")))
    out = _fetch(st, c, clock, fake2, tmp_path)
    assert fake2.calls == [] and out["halted_hosts"] == ["aclanthology.org"]
    # --resume-host clears the halt
    fake3 = Fake(clock, {acl_url(i): (200, {}, make_pdf(1, f"r{i}")) for i in range(17)})
    out = _fetch(st, c, clock, fake3, tmp_path, resume_hosts=["aclanthology.org"])
    assert out["halted_hosts"] == [] and out["counts"]["fetched"] == 17
    assert not st.host("aclanthology.org")["halted"]
    rep = status_report(st)
    assert rep["by_state"] == {"fetched": 20} and rep["mean_n_pages"] == 1.0
    st.close()


def test_pause_persists_across_runs(tmp_path):
    clock = Clock()
    c = tmp_path / "c"
    st = _seed(c, [(f"acl:X{i}", acl_url(i), 50, 2020) for i in range(6)], clock)
    fake = Fake(clock, default=NetError("network: reset"))
    _fetch(st, c, clock, fake, tmp_path, limit=5)
    h = st.host("aclanthology.org")
    assert h["pauses"] == 1 and h["paused_until"] == pytest.approx(fake.calls[-1][0] + 900, abs=1)
    fake2 = Fake(clock, default=(404, {}, b""))
    _fetch(st, c, clock, fake2, tmp_path, limit=1)
    assert fake2.calls[0][0] >= h["paused_until"]
    st.close()


def test_cli_status_and_fetch_usage(tmp_path, capsys):
    clock = Clock()
    c = tmp_path / "c"
    st = _seed(c, [("acl:X1", acl_url(1), 50, 2020), ("arxiv:2301.00001", "https://arxiv.org/pdf/2301.00001", 50,
                                                          2020)], clock)
    st.close()
    assert main(["--corpus", str(c), "status"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["by_state"] == {"planned": 2}
    assert out["by_host"]["arxiv.org"]["remaining_download_seconds"] == 3.0
    assert out["by_host"]["aclanthology.org"]["remaining_download_seconds"] == 1.0
    assert out["remaining_download_seconds"] == 3.0 and out["by_rule"] == {"r": {"planned": 2}}
    assert main(["--corpus", str(tmp_path / "none"), "status"]) == 3
    capsys.readouterr()
    assert main(["--corpus", str(c), "fetch", "--limit", "x"]) == 2


def test_limit_reached_does_not_wait_out_a_pause(tmp_path):
    clock = Clock()
    c = tmp_path / "c"
    st = _seed(c, [(f"acl:X{i}", acl_url(i), 50, 2020) for i in range(6)], clock)
    fake = Fake(clock, default=NetError("network: reset"))
    out = _fetch(st, c, clock, fake, tmp_path, limit=5)
    assert out["stopped_because"] == "limit" and out["attempted"] == 5
    assert max(clock.sleeps) < 900  # stopped at the limit instead of sleeping through the pause
    st.close()
