"""PKG-20261128-187 / -190: the provider transport — spacing across clients, S2 backoff (keyed and
keyless) and the 403 key fallback, waiting, the cache (positive and negative, POST bodies), the OpenAlex
allowance (server headers, units, daily_budget 429, the /rate-limit sync, the local fallback), network
errors and credential hygiene; the download client's guards with a real loopback server. Offline (fake
transports, injected clock)."""

from __future__ import annotations

import http.client
import http.server
import json
import threading

import pytest

from lit_fakes import FakeClock, FakeDownloads, FakeTransport, fake_resolver
from paperparse_ext.lit import transport as T
from paperparse_ext.lit.catalog import open_catalog
from paperparse_ext.lit.config import Credentials
from paperparse_ext.lit.sources import S2, OpenAlex, Unpaywall
from paperparse_ext.lit.transport import (AllowanceExhausted, Client, DownloadRefused, ProviderDegraded,
                                          ProviderState, ProviderWaiting, WaitBudget)

FAKE_S2, FAKE_OA, FAKE_MAIL = "s2-secret-AAAA1111", "oa-secret-BBBB2222", "someone.secret@example.invalid"
CREDS = Credentials({"S2_API_KEY": FAKE_S2, "OPENALEX_API_KEY": FAKE_OA, "UNPAYWALL_EMAIL": FAKE_MAIL})
NONE = Credentials()
OAW = "https://api.openalex.org/works"
S2G = "https://api.semanticscholar.org/graph/v1/paper"


@pytest.fixture()
def env(tmp_path):
    cat = open_catalog(tmp_path / "catalog.sqlite")
    clock = FakeClock()
    tr = FakeTransport(clock)
    yield {"cat": cat, "clock": clock, "tr": tr, "state": ProviderState(tmp_path / "provider-state.json"),
           "dir": tmp_path}
    cat.close()


def client(env, provider, creds=CREDS, **kw):
    return Client(provider, env["cat"], env["state"], kw.pop("transport", env["tr"]), env["clock"], creds, **kw)


def gaps(calls):
    t = [c["t"] for c in calls]
    return [round(b - a, 6) for a, b in zip(t, t[1:])]


def test_spacing_keyless_keyed_openalex_and_across_clients(env):
    tr = env["tr"]
    s2 = S2(client(env, "s2", NONE))
    s2.search("widgets one")
    s2.citing("arxiv", "2402.00001")
    assert all("x-api-key" not in c["headers"] for c in tr.calls)
    assert gaps(tr.calls) == [3.0]  # keyless: 3.0 s
    tr.calls.clear()
    keyed = S2(client(env, "s2", CREDS))
    keyed.search("widgets two")
    keyed.search("widgets three")
    assert all(c["headers"]["x-api-key"] == FAKE_S2 for c in tr.calls)
    assert gaps(tr.calls)[-1] == 1.1  # keyed: 1.1 s
    tr.calls.clear()
    a, b = client(env, "openalex"), client(env, "openalex")  # two processes' worth: one state file
    a.get(f"{OAW}/W100")
    b.get(f"{OAW}/W200")
    a.get(f"{OAW}/W300")
    assert gaps(tr.calls) == [0.05, 0.05]  # keyed OpenAlex: 0.05 s
    tr.calls.clear()
    k = client(env, "openalex", NONE)
    k.get(f"{OAW}/W100", {"n": 1})
    k.get(f"{OAW}/W100", {"n": 2})
    assert gaps(tr.calls) == [0.12]  # keyless OpenAlex: 0.12 s
    st = json.loads((env["dir"] / "provider-state.json").read_text())
    assert set(st) == {"s2", "openalex"} and "last_request_at" in st["openalex"]


class _Rng:
    def __init__(self, v):
        self.v = v

    def random(self):
        return self.v


def test_keyed_429_keeps_the_key_and_backs_off_exponentially(env):
    tr, clock = env["tr"], env["clock"]
    tr.fail["api.semanticscholar.org"] = [429, 429, 429]
    c = client(env, "s2", rng=_Rng(0.0))
    assert c.auth == "key" and c.tries == T.S2_TRIES_KEY == 6
    recs = S2(c).search("widgets")
    assert recs and c.auth == "key" and len(tr.calls) == 4 and c.notes == []
    assert all(x["headers"]["x-api-key"] == FAKE_S2 for x in tr.calls)  # no keyless fallback after a 429
    assert len({x["url"] for x in tr.calls}) == 1
    assert [round(b - a, 6) for a, b in zip([x["t"] for x in tr.calls], [x["t"] for x in tr.calls][1:])] == \
        [1.1, 2.0, 4.0]  # backoff 1, 2, 4 s; the first stretched to the 1.1 s spacing
    st = json.loads((env["dir"] / "provider-state.json").read_text())
    assert "s2_key_blocked_until" not in st["s2"] and FAKE_S2 not in json.dumps(st)
    c2 = client(env, "s2")  # a later command: still keyed (no stored key block)
    S2(c2).search("gadgets")
    assert c2.auth == "key" and tr.calls[-1]["headers"]["x-api-key"] == FAKE_S2


def test_s2_tries_jitter_and_budget_cap(env):
    tr, clock = env["tr"], env["clock"]
    tr.fail["api.semanticscholar.org"] = [429] * 6
    c = client(env, "s2", rng=_Rng(1.0))
    with pytest.raises(ProviderDegraded) as e:
        S2(c).search("q1")
    assert e.value.status == 429 and len(tr.calls) == 6
    assert clock.sleeps == [1.25, 2.5, 5.0, 10.0, 20.0]  # 1, 2, 4, 8, 16 s × (1 + 0.25 jitter); all > spacing
    assert c.budget.left == pytest.approx(60 - 38.75)
    clock.advance(T.COOLDOWN_429 + 1)
    tr.calls.clear()
    tr.fail["api.semanticscholar.org"] = [500] * 5
    k = client(env, "s2", NONE, rng=_Rng(0.5))
    with pytest.raises(ProviderDegraded):
        S2(k).search("q2")
    assert len(tr.calls) == T.S2_TRIES_KEYLESS == 5 and all("x-api-key" not in x["headers"] for x in tr.calls)
    assert gaps(tr.calls) == [3.0, 3.0, 4.5, 9.0]  # keyless: the 3 s spacing, then 4 × 1.125, 8 × 1.125
    tr.calls.clear()
    clock.sleeps.clear()
    tr.fail["api.semanticscholar.org"] = [503] * 6
    capped = client(env, "s2", rng=_Rng(0.0), budget=WaitBudget(2.5))
    with pytest.raises(ProviderDegraded) as e:
        S2(capped).search("q3")
    assert "budget" in str(e.value) and len(tr.calls) == 3 and capped.budget.left == 0
    assert [x for x in clock.sleeps if x not in (0.1, 1.1)] == [1.0, 1.5]  # 2 s capped to the 1.5 s left


def test_keyed_403_falls_back_to_keyless_for_the_command(env):
    tr = env["tr"]
    tr.fail["api.semanticscholar.org"] = [403]
    c = client(env, "s2")
    recs = S2(c).search("widgets")
    assert recs and c.auth == "keyless_after_403" and len(tr.calls) == 2
    assert tr.calls[0]["headers"]["x-api-key"] == FAKE_S2 and "x-api-key" not in tr.calls[1]["headers"]
    assert c.notes and "403" in c.notes[0] and FAKE_S2 not in c.notes[0]
    S2(c).search("gadgets")  # the rest of the command: keyless, 3 s apart
    assert "x-api-key" not in tr.calls[-1]["headers"] and gaps(tr.calls)[-1] == 3.0 and c.tries == 5
    c2 = client(env, "s2")  # the next command tries the key again
    S2(c2).search("more gadgets")
    assert c2.auth == "key" and tr.calls[-1]["headers"]["x-api-key"] == FAKE_S2
    tr.fail["api.semanticscholar.org"] = [403, 403]
    with pytest.raises(T.ProviderError) as e:  # keyless answered 403 too: a plain failure
        S2(client(env, "s2")).search("refused")
    assert T.status_text(e.value) == "failed: 403"


def test_retry_after_waited_or_stored(env):
    tr, clock = env["tr"], env["clock"]
    tr.fail["api.openalex.org"] = [(429, {"Retry-After": "3"}, b"{}")]
    c = client(env, "openalex")
    assert c.get(f"{OAW}/W100").status == 200 and 3.0 in clock.sleeps and len(tr.calls) == 2
    tr.fail["api.openalex.org"] = [(429, {"Retry-After": "900"}, b"{}")]
    with pytest.raises(ProviderWaiting) as e:
        client(env, "openalex").get(f"{OAW}/W200")
    assert T.status_text(e.value).startswith("waiting_until: ")
    st = json.loads((env["dir"] / "provider-state.json").read_text())
    assert st["openalex"]["retry_at"] == pytest.approx(clock.time() + 900)
    n = len(tr.calls)
    with pytest.raises(ProviderWaiting):  # a second command before retry_at sends nothing
        client(env, "openalex").get(f"{OAW}/W300")
    assert len(tr.calls) == n
    clock.advance(901)
    assert client(env, "openalex").get(f"{OAW}/W300").status == 200


def test_wait_budget_is_shared_and_bounded(env):
    tr = env["tr"]
    budget = WaitBudget(5.0)
    tr.fail["api.openalex.org"] = [(503, {"Retry-After": "4"}, b"{}"), (503, {"Retry-After": "4"}, b"{}")]
    with pytest.raises(ProviderWaiting):  # 4 s waited, the next 4 s no longer fits
        client(env, "openalex", budget=budget).get(f"{OAW}/W100")
    assert budget.left == pytest.approx(1.0)


def test_cache_positive_fresh_and_negative(env):
    tr, clock = env["tr"], env["clock"]
    oa = client(env, "openalex")
    a = oa.get(OAW, {"search": "widgets", "per_page": 20}, kind="search", cost_units=0.001)
    b = oa.get(OAW, {"per_page": 20, "search": "widgets"}, kind="search", cost_units=0.001)
    assert len(tr.calls) == 1 and not a.cached and b.cached and a.body == b.body and oa.cached == 1
    client(env, "openalex", fresh=True).get(OAW, {"search": "widgets", "per_page": 20}, kind="search",
                                             cost_units=0.001)
    assert len(tr.calls) == 2
    tr.fail["api.openalex.org"] = [400]
    src = OpenAlex(oa)
    with pytest.raises(T.ProviderError) as e:
        src.search("a phrasing the provider rejects")
    assert e.value.status == 400
    n = len(tr.calls)
    with pytest.raises(T.ProviderError) as e:  # the same error from the negative cache, no request
        src.search("a phrasing the provider rejects")
    assert e.value.status == 400 and len(tr.calls) == n
    clock.advance(86401)
    assert src.search("a phrasing the provider rejects")  # a day later: asked again
    assert len(tr.calls) == n + 1
    for st in (404, 403, 500):
        tr.fail["api.openalex.org"] = [st]
        try:
            client(env, "openalex", tries=1).get(f"{OAW}/W200", {"x": str(st)})
        except ProviderDegraded:
            pass
        n = len(tr.calls)
        client(env, "openalex", tries=1).get(f"{OAW}/W200", {"x": str(st)})
        assert len(tr.calls) == n + 1, st  # never cached
    rows = env["cat"].conn.execute("SELECT status FROM provider_cache").fetchall()
    assert {r[0] for r in rows} == {200}  # the 400 row was replaced by the later 200; no 403 / 404 / 500 row


def test_allowance_and_cap_echo(env):
    cat, clock, tr = env["cat"], env["clock"], env["tr"]
    keyless = client(env, "openalex", NONE)
    assert keyless.cap_usd() == 0.1 and client(env, "openalex").cap_usd() == 1.0
    cat.add_usage("openalex", T.utc_day(clock.time()), 50, 0.0795)
    with pytest.raises(AllowanceExhausted) as e:
        OpenAlex(keyless).search("widgets")
    assert T.status_text(e.value) == "allowance_exhausted" and tr.calls == []
    assert OpenAlex(keyless).lookup("openalex", "W100")["ids"]["openalex"] == "W100"  # cost 0: still sent
    assert len(tr.calls) == 1
    tr.oa_cost = "50"
    tr.oa_headers = {"X-RateLimit-Limit": "100000", "X-RateLimit-Remaining": "99950"}
    keyed = client(env, "openalex")
    OpenAlex(keyed).search("gadgets")  # keyed: cap 1.0; 50 credits counted as 0.0005 USD
    assert cat.usage("openalex", T.utc_day(clock.time()))["cost_units"] == pytest.approx(0.08)
    assert keyed.allowance() == {"used_usd": 0.0005, "cap_usd": 1.0, "from": "server", "unit": "credits"}
    assert keyless.allowance()["from"] == "estimate"  # the snapshot is a keyed one


def test_incomplete_read_is_a_network_error(env):
    tr = env["tr"]
    tr.fail["api.semanticscholar.org"] = [http.client.IncompleteRead(b"x"), "network", http.client.IncompleteRead(b""),
                                          "network", http.client.IncompleteRead(b"y")]
    c = client(env, "s2", NONE)
    with pytest.raises(ProviderDegraded) as e:
        S2(c).search("widgets")
    assert e.value.status == "network" and len(tr.calls) == 5 and T.status_text(e.value) == "degraded: network"


def test_credentials_only_to_their_hosts_and_never_stored(env, capsys):
    tr = env["tr"]
    S2(client(env, "s2")).search("widgets")
    OpenAlex(client(env, "openalex")).search("widgets")
    up = Unpaywall(client(env, "unpaywall"))
    assert [x["url"] for x in up.locations("10.1000/old")] == ["https://repo.example.org/old.pdf",
                                                               "https://mirror.example.net/old-copy.pdf"]
    assert up.locations("10.1000/odd") == []  # another shape: nothing guessed
    for c in tr.calls:
        blob = json.dumps(c)
        assert (FAKE_S2 in blob) == (c["host"] == "api.semanticscholar.org")
        assert (FAKE_OA in blob) == (c["host"] == "api.openalex.org")
        assert (FAKE_MAIL in blob) == (c["host"] == "api.unpaywall.org")
        assert c["headers"]["User-Agent"] == "paperparse-lit/0.1" and "mailto" not in c["params"]
    tr.fail["api.openalex.org"] = ["network"] * 3  # the error text carries the URL with the key
    with pytest.raises(ProviderDegraded) as e:
        OpenAlex(client(env, "openalex")).search("x")
    tr.fail["api.unpaywall.org"] = ["network"] * 3
    with pytest.raises(ProviderDegraded) as e2:
        Unpaywall(client(env, "unpaywall")).locations("10.1000/old-other")
    text = str(e.value) + repr(e.value) + str(e2.value) + repr(client(env, "s2")) + repr(client(env, "unpaywall"))
    rows = json.dumps([dict(r) for r in env["cat"].conn.execute("SELECT * FROM provider_cache")])
    state = (env["dir"] / "provider-state.json").read_text()
    out = capsys.readouterr()
    for secret in (FAKE_S2, FAKE_OA, FAKE_MAIL):
        for blob in (text, rows, state, out.out, out.err):
            assert secret not in blob
    n = len(tr.calls)
    assert Unpaywall(client(env, "unpaywall", NONE)).locations("10.1000/old") == []  # no e-mail: no request
    assert len(tr.calls) == n


# --- downloads ------------------------------------------------------------------------------------

class _Handler(http.server.BaseHTTPRequestHandler):
    hits: list = []

    def do_GET(self):  # noqa: N802
        _Handler.hits.append((self.path, self.headers.get("Cookie")))
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/doc.pdf")
            self.send_header("Set-Cookie", "a=b")
            self.end_headers()
            return
        body = b"%PDF-1.4 " + b"x" * 5000
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture()
def loopback():
    _Handler.hits = []
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def test_download_guards_with_a_real_loopback_server(env, loopback):
    base, port = loopback
    real = client(env, "download", NONE, transport=None)  # the real transport and the real resolver
    with pytest.raises(DownloadRefused) as e:
        real.stream(f"{base}/doc.pdf", 1000)
    assert e.value.reason == "not_public_address"
    with pytest.raises(DownloadRefused) as e:
        real.stream(f"http://localhost:{port}/doc.pdf", 1000)
    assert e.value.reason == "not_public_address" and _Handler.hits == []
    fake = FakeDownloads({"http://mirror.example.org/paper.pdf": (302, {"location": f"{base}/doc.pdf"}, b""),
                          "https://secure.example.org/paper.pdf": (302, {"location": f"{base}/doc.pdf"}, b"")})
    via = client(env, "download", NONE, transport=fake, resolver=fake_resolver)
    with pytest.raises(DownloadRefused) as e:  # a public host redirecting to loopback
        via.stream("http://mirror.example.org/paper.pdf", 1000)
    assert e.value.reason == "not_public_address" and _Handler.hits == []
    with pytest.raises(DownloadRefused) as e:  # https -> http is refused before resolving
        via.stream("https://secure.example.org/paper.pdf", 1000)
    assert e.value.reason == "downgrade" and _Handler.hits == []
    mapped = client(env, "download", NONE, transport=fake, resolver=lambda h, p: ["::ffff:127.0.0.1"])
    with pytest.raises(DownloadRefused):
        mapped.stream("http://mirror.example.org/paper.pdf", 1000)
    for url, why in (("ftp://example.org/x.pdf", "bad_scheme"), ("https://user:pw@example.org/x.pdf", "userinfo"),
                     ("https://sci-hub.example/x.pdf", "shadow_host"), ("https://www.libgen.rs/x.pdf", "shadow_host"),
                     ("https://annas-archive.org/x.pdf", "shadow_host")):
        with pytest.raises(DownloadRefused) as e:
            via.stream(url, 1000)
        assert e.value.reason == why
    assert [c["url"] for c in fake.calls] == ["http://mirror.example.org/paper.pdf",
                                              "https://secure.example.org/paper.pdf"]
    # the real transport itself: no automatic redirect, no cookie, reading stops after max_bytes + 1
    st, h, body = T.download_transport(f"{base}/redirect", {"User-Agent": T.USER_AGENT}, 5, 100, "127.0.0.1")
    assert st == 302 and h["location"] == "/doc.pdf"
    st, h, body = T.download_transport(f"{base}/doc.pdf", {"User-Agent": T.USER_AGENT}, 5, 100, "127.0.0.1")
    assert st == 200 and len(body) == 101 and body.startswith(b"%PDF")
    assert all(cookie is None for _, cookie in _Handler.hits)


def test_download_redirect_limit_and_truncation(env):
    routes = {f"https://h{i}.example.org/x.pdf": (302, {"location": f"https://h{i + 1}.example.org/x.pdf"}, b"")
              for i in range(7)}
    routes["https://big.example.org/x.pdf"] = (200, {}, b"%PDF" + b"0" * 2000)
    fake = FakeDownloads(routes)
    c = client(env, "download", NONE, transport=fake, resolver=fake_resolver)
    with pytest.raises(DownloadRefused) as e:
        c.stream("https://h0.example.org/x.pdf", 1000)
    assert e.value.reason == "too_many_redirects" and len(fake.calls) == 6
    d = c.stream("https://big.example.org/x.pdf", 1000)
    assert d.status == 200 and d.truncated and len(d.body) == 1000
    assert all("x-api-key" not in x["headers"] and "Cookie" not in x["headers"] for x in fake.calls)
    assert T.host_spacing("arxiv.org") == 3.0 and T.host_spacing("aclanthology.org") == 1.0


# --- review fixes ---------------------------------------------------------------------------------

def _servers(handler_a, handler_b):
    sb = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_b)
    sa = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_a(sb.server_address[1]))
    for s in (sa, sb):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    return sa, sb


def test_api_redirect_is_refused_and_no_credential_reaches_another_host(env):
    seen_b = []

    class B(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            seen_b.append((self.path, dict(self.headers)))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *a):
            pass

    def make_a(port_b):
        class A(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                self.send_response(302)
                self.send_header("Location", f"http://localhost:{port_b}/elsewhere?{self.path.split('?', 1)[-1]}")
                self.end_headers()

            def log_message(self, *a):
                pass
        return A

    sa, sb = _servers(make_a, B)
    try:
        url = f"http://127.0.0.1:{sa.server_address[1]}/graph?api_key={FAKE_OA}&email={FAKE_MAIL}"
        st, h, body = T.http_transport("GET", url, {"x-api-key": FAKE_S2, "User-Agent": "t"}, None, 5)
    finally:
        sa.shutdown()
        sb.shutdown()
        sa.server_close()
        sb.server_close()
    assert st == 302 and seen_b == []  # the second host saw nothing: no x-api-key, api_key or email
    env["tr"].fail["api.semanticscholar.org"] = [(302, {"location": "https://elsewhere.example.org/"}, b"")]
    with pytest.raises(T.ProviderError) as e:
        S2(client(env, "s2")).search("widgets")
    assert e.value.status == 302 and T.status_text(e.value) == "failed: 302"


def test_429_stores_retry_at_also_on_the_last_try_and_a_cooldown_without_retry_after(env):
    tr, clock = env["tr"], env["clock"]
    tr.fail["api.semanticscholar.org"] = [429, 429, 429, 429, (429, {"retry-after": "900"}, b"")]
    with pytest.raises(ProviderDegraded):
        S2(client(env, "s2", NONE)).search("q1")
    st = json.loads((env["dir"] / "provider-state.json").read_text())
    assert st["s2"]["retry_at"] == pytest.approx(clock.time() + 900)
    clock.advance(901)
    tr.fail["api.semanticscholar.org"] = [429] * 5
    with pytest.raises(ProviderDegraded):
        S2(client(env, "s2", NONE)).search("q2")
    st = json.loads((env["dir"] / "provider-state.json").read_text())
    assert st["s2"]["retry_at"] == pytest.approx(clock.time() + T.COOLDOWN_429)
    n = len(tr.calls)
    with pytest.raises(ProviderWaiting):  # the next command within the cooldown sends nothing
        S2(client(env, "s2", NONE)).search("q3")
    assert len(tr.calls) == n
    clock.advance(T.COOLDOWN_429 + 1)
    tr.fail["api.semanticscholar.org"] = [(429, {"retry-after": "2"}, b"")]
    assert S2(client(env, "s2", NONE)).search("q4")  # a short Retry-After is waited (and stored)
    assert json.loads((env["dir"] / "provider-state.json").read_text())["s2"]["retry_at"] <= clock.time()


@pytest.mark.parametrize("header, limit, counted", [
    ("nan", "0.1", 0.001), ("inf", "0.1", 0.001), ("-0.5", "0.1", 0.001), ("2", "0.1", 0.001), ("abc", "0.1", 0.001),
    ("0.0005", "0.1", 0.0005),            # USD: Limit 0.10 = the keyless allowance
    ("50", "10000", 0.0005),              # credits: Limit 10 000 credits = $0.10
    ("200000", "10000", 0.001),           # credits worth more than $1: the estimate
    ("0.0005", None, 0.001),              # no Limit and no stored unit: the estimate
    ("0.0005", "10", 0.001),              # Limit 10 (a per-second limit, not a budget): not used
])
def test_credits_used_header_units(env, header, limit, counted):
    env["tr"].oa_cost = header
    if limit is not None:
        env["tr"].oa_headers = {"X-RateLimit-Limit": limit}
    OpenAlex(client(env, "openalex", NONE)).search("widgets")
    assert env["cat"].usage("openalex", T.utc_day(env["clock"].time()))["cost_units"] == pytest.approx(counted)
    st = json.loads((env["dir"] / "provider-state.json").read_text())["openalex"]
    assert st.get("budget_unit") == {"0.1": "usd", "10000": "credits"}.get(limit)
    assert "budget" not in st  # no Remaining header: no snapshot


def test_credits_used_unit_remembered_from_an_earlier_limit(env):
    tr, cat, clock = env["tr"], env["cat"], env["clock"]
    tr.oa_headers = {"X-RateLimit-Limit": "100000", "X-RateLimit-Remaining": "90000"}
    OpenAlex(client(env, "openalex")).lookup("openalex", "W100")
    tr.oa_headers, tr.oa_cost = {}, "100"
    OpenAlex(client(env, "openalex")).search("widgets")  # only Credits-Used: the stored unit (credits)
    assert cat.usage("openalex", T.utc_day(clock.time()))["cost_units"] == pytest.approx(0.001)


def test_server_budget_stops_below_20_percent_and_wins_over_the_estimate(env):
    tr, cat, clock = env["tr"], env["cat"], env["clock"]
    cat.add_usage("openalex", T.utc_day(clock.time()), 50, 0.95)  # the local estimate is past 80 %
    tr.oa_headers = {"X-RateLimit-Limit": "100000", "X-RateLimit-Remaining": "20150", "X-RateLimit-Reset": "43200"}
    tr.oa_cost = "100"
    c = client(env, "openalex")
    with pytest.raises(AllowanceExhausted):  # no snapshot yet: the local estimate decides
        OpenAlex(c).search("widgets")
    assert tr.calls == []
    OpenAlex(c).lookup("openalex", "W100")  # free: sent; its headers give the snapshot
    st = json.loads((env["dir"] / "provider-state.json").read_text())["openalex"]
    assert st["budget"] == {"limit": 100000.0, "remaining": 20150.0, "unit": "credits", "day": "2026-11-28",
                            "keyed": True, "at": pytest.approx(clock.time()), "reset_at": pytest.approx(clock.time()
                                                                                                        + 43200)}
    assert c.allowance() == {"used_usd": 0.7985, "cap_usd": 1.0, "from": "server", "unit": "credits"}
    assert OpenAlex(c).search("widgets")  # 20150 − 100 ≥ 20 000: sent although the estimate is past 80 %
    tr.oa_headers["X-RateLimit-Remaining"] = "20050"
    OpenAlex(c).citing("W100")  # 10 credits: 20 150 − 10 ≥ 20 000; the answer says 20 050 are left
    n = len(tr.calls)
    with pytest.raises(AllowanceExhausted) as e:  # 20 050 − 100 < 20 000
        OpenAlex(c).search("gadgets")
    assert len(tr.calls) == n and T.status_text(e.value) == "allowance_exhausted"
    assert e.value.cap == 1.0 and e.value.used == pytest.approx(0.7995)
    assert OpenAlex(c).citing("W100", limit=3)  # a cheaper call still fits (20 050 − 10)
    clock.advance(43201)  # past the reset (and the UTC day): the snapshot no longer holds
    assert c.allowance()["from"] == "estimate"


def test_daily_budget_429_holds_until_the_reset_without_retries(env):
    tr, clock = env["tr"], env["clock"]
    tr.fail["api.openalex.org"] = [(429, {"X-RateLimit-Reset": "3600"}, b'{"reason": "daily_budget"}')]
    c = client(env, "openalex")
    with pytest.raises(AllowanceExhausted) as e:
        OpenAlex(c).search("widgets")
    assert len(tr.calls) == 1 and clock.sleeps == [] and T.status_text(e.value) == "allowance_exhausted"
    st = json.loads((env["dir"] / "provider-state.json").read_text())["openalex"]
    assert st["retry_at"] == pytest.approx(clock.time() + 3600) and st["retry_reason"] == "daily_budget"
    with pytest.raises(AllowanceExhausted):  # a later command, even a free lookup: nothing sent
        OpenAlex(client(env, "openalex")).lookup("openalex", "W100")
    assert len(tr.calls) == 1
    clock.advance(3601)
    assert OpenAlex(client(env, "openalex")).lookup("openalex", "W100")
    tr.fail["api.openalex.org"] = [(429, {}, b'{"reason": "daily_budget", "message": "x"}')]
    with pytest.raises(AllowanceExhausted):
        OpenAlex(client(env, "openalex")).search("gadgets")
    st = json.loads((env["dir"] / "provider-state.json").read_text())["openalex"]
    assert st["retry_at"] == pytest.approx(T.next_utc_midnight(clock.time()))
    assert T.utc_day(st["retry_at"]) == "2026-11-29" and T.utc_day(st["retry_at"] - 1) == "2026-11-28"


@pytest.mark.parametrize("reason", ["requests_per_second", "broad_boolean_query", "wide_or_filter", "semantic_search",
                                    None])
def test_per_second_429_reasons_honour_retry_after_and_retry(env, reason):
    tr, clock = env["tr"], env["clock"]
    body = json.dumps({"reason": reason}).encode() if reason else b"not json"
    tr.fail["api.openalex.org"] = [(429, {"Retry-After": "1"}, body)]
    assert OpenAlex(client(env, "openalex")).search("widgets")
    assert len(tr.calls) == 2 and 1.0 in clock.sleeps
    st = json.loads((env["dir"] / "provider-state.json").read_text())["openalex"]
    assert st.get("retry_reason") is None


def test_rate_limit_sync_once_per_client_before_the_first_paid_call(env):
    tr = env["tr"]
    tr.oa_headers = {"X-RateLimit-Limit": "100000", "X-RateLimit-Remaining": "19000"}
    c = client(env, "openalex", rate_limit_sync=True)
    assert OpenAlex(c).lookup("openalex", "W100")  # free: no sync
    assert [x["path"] for x in tr.calls] == ["/works/W100"]
    tr.calls.clear()
    with pytest.raises(AllowanceExhausted):  # the sync's headers say 19 %: the search is not sent
        OpenAlex(c).search("widgets")
    assert [x["path"] for x in tr.calls] == ["/rate-limit"] and c.requests == 2
    assert tr.calls[0]["headers"]["Authorization"] == f"Bearer {FAKE_OA}"
    tr.oa_headers["X-RateLimit-Remaining"] = "90000"
    OpenAlex(c).lookup("openalex", "W200")  # any answer refreshes the snapshot
    OpenAlex(c).search("widgets")
    OpenAlex(c).search("gadgets")
    assert [x["path"] for x in tr.calls].count("/rate-limit") == 1  # once per client (one command)
    tr.calls.clear()
    tr.fail["api.openalex.org"] = [429]  # a failed sync is ignored and stores no cooldown
    c2 = client(env, "openalex", rate_limit_sync=True)
    assert OpenAlex(c2).search("more widgets")
    assert [x["path"] for x in tr.calls] == ["/rate-limit", "/works"]
    tr.calls.clear()
    c3 = client(env, "openalex", rate_limit_sync=True)
    OpenAlex(c3).search("more widgets")  # cached: nothing sent, no sync
    assert tr.calls == [] and c3.cached == 1
    assert env["cat"].conn.execute("SELECT count(*) FROM provider_cache WHERE request LIKE '%rate-limit%'"
                                   ).fetchone()[0] == 0


def test_openalex_key_in_the_authorization_header_only(env):
    tr = env["tr"]
    OpenAlex(client(env, "openalex")).search("widgets")
    call = tr.calls[0]
    assert call["headers"]["Authorization"] == f"Bearer {FAKE_OA}" and "api_key" not in call["params"]
    assert FAKE_OA not in call["url"]
    OpenAlex(client(env, "openalex", NONE)).search("gadgets")
    assert "Authorization" not in tr.calls[-1]["headers"]


def test_post_body_in_the_cache_key(env):
    tr = env["tr"]
    s2 = client(env, "s2", NONE)
    url = f"{S2G}/batch"
    a = s2.post(url, {"fields": "title"}, {"ids": ["a" * 40]})
    b = s2.post(url, {"fields": "title"}, {"ids": ["b" * 40]})
    c = s2.post(url, {"fields": "title"}, {"ids": ["a" * 40]})
    assert [x["method"] for x in tr.calls] == ["POST", "POST"] and not a.cached and not b.cached and c.cached
    assert tr.calls[0]["headers"]["Content-Type"] == "application/json" and tr.calls[0]["body"] == {"ids": ["a" * 40]}
    assert a.body[0]["paperId"] == "a" * 40 and b.body[0]["paperId"] == "b" * 40
    g = s2.get(f"{S2G}/{'a' * 40}", {"fields": "title"})
    assert not g.cached  # GET and POST never share a key
    rows = [json.loads(r[0]) for r in env["cat"].conn.execute("SELECT request FROM provider_cache")]
    posts = [r for r in rows if r["method"] == "POST"]
    assert len(posts) == 2 and all(len(r["body"]) == 64 for r in posts)  # the body's sha256, not the body


def test_spacing_sleep_is_clamped_when_the_clock_moved_back(env):
    (env["dir"] / "provider-state.json").write_text(json.dumps({"openalex": {"last_request_at": env["clock"].time()
                                                                              + 3 * 86400}}))
    OpenAlex(client(env, "openalex", NONE)).search("widgets")
    assert env["clock"].sleeps == [0.12]


def test_api_body_is_bounded(env, monkeypatch):
    monkeypatch.setattr(T, "MAX_API_BYTES", 100)
    env["tr"].fail["api.openalex.org"] = [(200, {}, b'{"results": [' + b" " * 200 + b"]}")]
    with pytest.raises(T.ProviderError) as e:
        OpenAlex(client(env, "openalex", NONE)).search("widgets")
    assert e.value.status == "response_too_large"


@pytest.mark.parametrize("url, reason", [
    ("http://example.org:abc/x.pdf", "bad_url"), ("http://[bad/x.pdf", "bad_url"),
    ("https://example.org:99999/x", "bad_url"), ("https://exa mple.org/x", "bad_url"),
    ("https://☃.example.org/x", "bad_url"), ("https://64:ff9b::7f00:1/x", "bad_url"), ("", "bad_url"),
    ("HTTPS://Sci-Hub.se./x", "shadow_host"), ("https://scihub.se/x", "shadow_host"),
    ("https://zlibrary.to/x", "shadow_host"), ("https://www.z-lib.io/x", "shadow_host"),
    ("http://[64:ff9b::7f00:1]/x", "not_public_address"), ("http://[64:ff9b::a00:1]/x", "not_public_address"),
    ("http://[::ffff:10.0.0.1]/x", "not_public_address"), ("http://[2002:7f00:1::]/x", "not_public_address"),
])
def test_bad_urls_are_refused_before_any_request(env, url, reason):
    dl = FakeDownloads({})
    c = client(env, "download", NONE, transport=dl, resolver=fake_resolver)
    with pytest.raises(DownloadRefused) as e:
        c.stream(url, 10)
    assert e.value.reason == reason and dl.calls == []
    assert T.url_ok(url) is (reason == "not_public_address")


def test_hex_ip_resolves_to_loopback_and_is_refused(env):
    dl = FakeDownloads({})
    c = client(env, "download", NONE, transport=dl, resolver=T.resolve_host)
    with pytest.raises(DownloadRefused) as e:
        c.stream("http://0x7f000001/x", 10)
    assert e.value.reason == "not_public_address" and dl.calls == []


def test_download_deadline_over_all_hops(env, monkeypatch):
    monkeypatch.setattr(T, "DOWNLOAD_DEADLINE", 5.0)
    clock, seen = env["clock"], []

    def slow(url, headers, timeout, max_bytes, address):
        seen.append((url, timeout))
        clock.advance(4.0)
        return 302, {"location": f"https://h{len(seen)}.example.org/x.pdf"}, b""

    c = client(env, "download", NONE, transport=slow, resolver=fake_resolver)
    with pytest.raises(DownloadRefused) as e:
        c.stream("https://h0.example.org/x.pdf", 10)
    assert e.value.reason == "deadline" and len(seen) == 2 and seen[0][1] == 5.0 and seen[1][1] == pytest.approx(1.0)


def test_api_same_origin_redirect_is_followed_with_its_headers():
    seen = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            seen.append((self.path, self.headers.get("x-api-key")))
            if self.path.startswith("/old"):
                self.send_response(302)
                self.send_header("Location", "/new?x=1")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", "11")
            self.end_headers()
            self.wfile.write(b'{"ok": true}'[:11])

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        st, h, body = T.http_transport("GET", f"http://127.0.0.1:{port}/old", {"x-api-key": FAKE_S2}, None, 5)
        assert st == 200 and seen == [("/old", FAKE_S2), ("/new?x=1", FAKE_S2)]
        seen.clear()  # same host name, another port: another origin, refused
        class R(H):
            def do_GET(self):  # noqa: N802
                seen.append((self.path, self.headers.get("x-api-key")))
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{port + 1 if port < 65535 else port - 1}/x")
                self.end_headers()
        srv2 = http.server.ThreadingHTTPServer(("127.0.0.1", 0), R)
        threading.Thread(target=srv2.serve_forever, daemon=True).start()
        try:
            st, h, body = T.http_transport("GET", f"http://127.0.0.1:{srv2.server_address[1]}/a",
                                           {"x-api-key": FAKE_S2}, None, 5)
        finally:
            srv2.shutdown()
            srv2.server_close()
        assert st == 302 and len(seen) == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_api_post_cross_origin_redirect_is_refused():
    seen_b = []

    class B(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            seen_b.append(self.path)
            self.send_response(200)
            self.end_headers()

        do_GET = do_POST

        def log_message(self, *a):
            pass

    def make_a(port_b):
        class A(http.server.BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                n = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(n)
                self.send_response(int(self.path.rsplit("/", 1)[-1]))
                self.send_header("Location", f"http://localhost:{port_b}/elsewhere")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *a):
                pass
        return A

    sa, sb = _servers(make_a, B)
    try:
        for code in (302, 307, 308):
            st, h, body = T.http_transport("POST", f"http://127.0.0.1:{sa.server_address[1]}/batch/{code}",
                                           {"x-api-key": FAKE_S2, "Content-Type": "application/json"},
                                           b'{"ids": []}', 5)
            assert st == code
    finally:
        for s_ in (sa, sb):
            s_.shutdown()
            s_.server_close()
    assert seen_b == []


def test_redirect_origin_rule():
    import urllib.request

    class Req:
        def __init__(self, url):
            self.full_url = url
    assert T._origin("https://api.semanticscholar.org/a") == ("https", "api.semanticscholar.org", 443)
    h = T._NoRedirect()
    for new in ("http://api.semanticscholar.org/b", "https://evil.example.org/b", "https://api.semanticscholar.org:8443/b"):
        assert h.redirect_request(Req("https://api.semanticscholar.org/a"), None, 302, "", {}, new) is None
    r = urllib.request.Request("https://api.semanticscholar.org/a", headers={"x-api-key": "k"})
    out = h.redirect_request(r, None, 302, "", {}, "https://api.semanticscholar.org/b")  # urllib passes it absolute
    assert out.full_url == "https://api.semanticscholar.org/b" and out.get_header("X-api-key") == "k"


def test_vet_url_strips_once():
    assert T.vet_url("  https://example.org/x.pdf \n")[3] == "https://example.org/x.pdf"
