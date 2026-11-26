"""PKG-20261126-156: the provider transport (spacing, retries, cache, allowance, credentials). Offline."""

from __future__ import annotations

import copy
import json
import pickle

import pytest

from lit_fakes import FakeClock, FakeTransport
from paperparse_ext.lit import transport as http
from paperparse_ext.lit.catalog import open_catalog
from paperparse_ext.lit.config import Credentials
from paperparse_ext.lit.transport import AllowanceExhausted, Client, ProviderDegraded

FAKE_S2, FAKE_OA = "s2-secret-AAAA1111", "oa-secret-BBBB2222"
CREDS = Credentials({"S2_API_KEY": FAKE_S2, "OPENALEX_API_KEY": FAKE_OA})
OA = "https://api.openalex.org/works"
S2 = "https://api.semanticscholar.org/graph/v1/paper"


@pytest.fixture()
def env():
    cat = open_catalog(":memory:")
    clock = FakeClock()
    tr = FakeTransport(clock)
    yield cat, clock, tr
    cat.close()


def client(env, provider, creds=CREDS, **kw):
    cat, clock, tr = env
    return Client(provider, cat, tr, clock, creds, **kw)


def test_spacing_per_provider(env):
    _, clock, tr = env
    s2 = client(env, "s2")
    s2.get(f"{S2}/DOI:10.1000/widgets", {"fields": "title"})
    s2.get(f"{S2}/DOI:10.1000/gadget", {"fields": "title"})
    oa = client(env, "openalex")
    oa.get(f"{OA}/W100")
    oa.get(f"{OA}/W200")
    oa.get(OA, {"search.semantic": "widgets"}, kind="semantic", cost_units=0.001)
    t = [c["t"] for c in tr.calls]
    assert t[1] - t[0] >= 1.1 - 1e-9
    assert t[3] - t[2] >= 0.2 - 1e-9
    assert t[4] - t[3] >= 1.0 - 1e-9
    assert clock.sleeps == [1.1, 0.2, 1.0]


def test_retry_after_and_backoff_then_degraded(env):
    cat, clock, tr = env
    s2 = client(env, "s2")
    tr.fail["api.semanticscholar.org"] = [(429, {"Retry-After": "3"}, b"{}")]
    r = s2.get(f"{S2}/DOI:10.1000/widgets")
    assert r.status == 200 and clock.sleeps == [3.0] and len(tr.calls) == 2
    clock.sleeps.clear()
    tr.fail["api.semanticscholar.org"] = [429, 503, 500]
    with pytest.raises(ProviderDegraded) as ei:
        s2.get(f"{S2}/DOI:10.1000/gadget")
    assert ei.value.status == 500 and ei.value.provider == "s2"
    assert len(tr.calls) == 5 and clock.sleeps == [1.1, 2.0, 4.0]  # spacing, then backoff; none after the last
    assert cat.usage("s2", http.utc_day(clock.time()))["requests"] == 5


def test_cache_fresh_and_ttl(env):
    _, clock, tr = env
    oa = client(env, "openalex")
    a = oa.get(OA, {"search": "widgets", "per_page": 20}, kind="search", cost_units=0.001)
    b = oa.get(OA, {"per_page": 20, "search": "widgets"}, kind="search", cost_units=0.001)
    assert len(tr.calls) == 1 and not a.cached and b.cached and a.body == b.body
    fresh = client(env, "openalex", fresh=True)
    fresh.get(OA, {"search": "widgets", "per_page": 20}, kind="search", cost_units=0.001)
    assert len(tr.calls) == 2
    clock.advance(6 * 86400)
    oa.get(OA, {"search": "widgets", "per_page": 20}, kind="search", cost_units=0.001)
    assert len(tr.calls) == 2  # within 7 days (fresh wrote the entry again)
    clock.advance(2 * 86400)
    oa.get(OA, {"search": "widgets", "per_page": 20}, kind="search", cost_units=0.001)
    assert len(tr.calls) == 3
    oa.get(f"{OA}/W999")  # 404: not cached
    oa.get(f"{OA}/W999")
    assert len(tr.calls) == 5


def test_allowance_stops_paid_calls_only(env):
    cat, clock, tr = env
    oa = client(env, "openalex")
    day = http.utc_day(clock.time())
    assert oa.cap_usd() == 0.8 and client(env, "openalex", creds=Credentials()).cap_usd() == 0.08
    cat.add_usage("openalex", day, 100, 0.7995)
    with pytest.raises(AllowanceExhausted):
        oa.get(OA, {"search": "widgets"}, kind="search", cost_units=0.001)
    assert tr.calls == []
    r = oa.get(f"{OA}/W100")  # a lookup costs nothing and is still sent
    assert r.status == 200 and len(tr.calls) == 1
    assert cat.usage("openalex", day) == {"requests": 101, "cost_units": pytest.approx(0.7995)}


def test_cost_header_overrides_estimate(env):
    cat, clock, tr = env
    tr.oa_cost = "0.0005"
    oa = client(env, "openalex", creds=Credentials())
    oa.get(OA, {"search": "widgets"}, kind="search", cost_units=0.001)
    assert cat.usage("openalex", http.utc_day(clock.time()))["cost_units"] == pytest.approx(0.0005)


def test_credentials_only_to_their_host_and_never_stored(env):
    cat, clock, tr = env
    s2, oa = client(env, "s2"), client(env, "openalex")
    s2.get(f"{S2}/search", {"query": "widgets"}, kind="search")
    s2.post("https://api.semanticscholar.org/recommendations/v1/papers", {"limit": 5}, kind="search",
            body={"positivePaperIds": ["a" * 40], "negativePaperIds": []})
    oa.get(OA, {"search": "widgets", "api_key": "caller-supplied"}, kind="search", cost_units=0.001)
    c_s2, c_post, c_oa = tr.calls
    assert c_s2["headers"]["x-api-key"] == FAKE_S2 and "api_key" not in c_s2["params"]
    assert c_post["headers"]["x-api-key"] == FAKE_S2
    assert c_oa["params"]["api_key"] == FAKE_OA and "x-api-key" not in c_oa["headers"]
    assert all(c["headers"]["User-Agent"] == "paperparse-lit/0.1" for c in tr.calls)
    assert not any("mailto" in c["params"] for c in tr.calls)
    # a key never goes to another host, even through a client of its provider
    with pytest.raises(AssertionError):
        oa.get("https://example.org/works", {"q": "x"})
    assert "api_key" not in tr.calls[-1]["params"] and FAKE_OA not in tr.calls[-1]["url"]
    rows = [dict(r) for r in cat.conn.execute("SELECT * FROM provider_cache")]
    assert len(rows) == 3
    blob = json.dumps(rows)
    assert FAKE_S2 not in blob and FAKE_OA not in blob and "caller-supplied" not in blob


def test_exception_texts_carry_no_credentials(env):
    _, clock, tr = env
    oa = client(env, "openalex")
    tr.fail["api.openalex.org"] = ["network"] * 3  # the fake's error text contains the full URL with the key
    with pytest.raises(ProviderDegraded) as ei:
        oa.get(OA, {"search": "widgets"}, kind="search", cost_units=0.001)
    text = str(ei.value) + repr(ei.value) + repr(oa)
    assert "api_key=***" in text and FAKE_OA not in text
    tr.fail["api.semanticscholar.org"] = [400]
    s2 = client(env, "s2")
    r = s2.get(f"{S2}/search", {"query": "x"}, kind="search")
    assert r.status == 400
    for exc in (http.ProviderError("s2", 400), AllowanceExhausted("openalex", 0.8, 0.8)):
        assert FAKE_S2 not in str(exc) and FAKE_OA not in str(exc)


def test_credentials_cannot_be_serialised():
    c = Credentials({"S2_API_KEY": FAKE_S2, "OPENALEX_API_KEY": FAKE_OA})
    for f in (json.dumps, pickle.dumps, copy.copy, copy.deepcopy, dict, list, vars):
        with pytest.raises(TypeError):
            f(c)
    with pytest.raises(TypeError):
        json.dumps({"creds": c})
    assert json.dumps({"creds": c}, default=str).count("secret") == 0  # str() names keys only
    for text in (repr(c), str(c), f"{c}", f"{c!s:>80}", "%s" % (c,)):
        assert FAKE_S2 not in text and FAKE_OA not in text
    with pytest.raises(AttributeError):
        c.extra = 1
    assert c["S2_API_KEY"] == FAKE_S2 and c.get("UNPAYWALL_EMAIL") is None and "S2_API_KEY" in c
    assert c.present() == {"S2_API_KEY": True, "OPENALEX_API_KEY": True, "UNPAYWALL_EMAIL": False}
