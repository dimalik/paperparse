"""PKG-179: ``EndpointReranker`` (local vLLM rerank / score / classify shapes), the local-only guard
with a real loopback server, retries across endpoints, no spend, and ``parity``. No GPU, no network."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from paperparse_ext.corpus import spend
from paperparse_ext.corpus.rerank import EndpointReranker, RerankError, RerankInputError, parity
from paperparse_ext.enrich.llm import NotLocal


class Fake:
    """``(url, body, key) -> (status, json)``; ``plan``: per base URL a list of answers ("ok" scores by
    the length of each document, an int = that HTTP status, an Exception = raised); ``shuffle`` returns
    results in reverse order."""

    def __init__(self, plan=None, *, shuffle=True, drop=None):
        self.plan = {k: list(v) for k, v in (plan or {}).items()}
        self.calls: list[tuple[str, dict, object]] = []
        self.shuffle = shuffle
        self.drop = drop

    def __call__(self, url, body, key):
        self.calls.append((url, body, key))
        base = url.rsplit("/", 1)[0]
        todo = self.plan.get(base)
        step = todo.pop(0) if todo else "ok"
        if isinstance(step, Exception):
            raise step
        if isinstance(step, int):
            return step, {"error": {"message": f"status {step}"}}
        if url.endswith("/classify"):
            doc = body["messages"][1]["content"][0]["text"]
            return 200, {"data": [{"index": 0, "probs": [float(len(doc))]}]}
        docs = body["documents"] if "documents" in body else body["text_2"]
        rows = [{"index": i, "s": float(len(d))} for i, d in enumerate(docs) if i != self.drop]
        if self.shuffle:
            rows = rows[::-1]
        if "documents" in body:
            return 200, {"results": [{"index": r["index"], "relevance_score": r["s"]} for r in rows]}
        return 200, {"data": [{"index": r["index"], "score": r["s"]} for r in rows]}


DOCS = ["a", "bbb", "cc", "dddd", "e"]
A, B = "http://127.0.0.1:8500/v1", "http://127.0.0.1:8501/v1"


@pytest.mark.parametrize("api", ["rerank", "score"])
def test_both_shapes_parse_and_order_is_restored(api):
    f = Fake()
    rr = EndpointReranker(A, "qwen3-reranker-0.6b", api=api, transport=f, batch=2)
    assert rr.rerank("q", DOCS) == [1.0, 3.0, 2.0, 4.0, 1.0]  # input order from reversed results
    assert len(f.calls) == 3 and all(k is None for _, _, k in f.calls)  # batches of 2; never a key
    url, body, _ = f.calls[0]
    if api == "rerank":
        assert url == f"{A}/rerank" and body == {"model": "Qwen/Qwen3-Reranker-0.6B", "query": "q",
                                                 "documents": ["a", "bbb"], "top_n": 2}
    else:
        assert url == f"{A}/score" and body == {"model": "Qwen/Qwen3-Reranker-0.6B", "text_1": "q",
                                                "text_2": ["a", "bbb"]}


def test_classify_shape_posts_one_pair_per_request_to_the_root_path():
    f = Fake()
    rr = EndpointReranker(A, "nemotron-3.5-rerank-8b", api="classify", transport=f, concurrency=2)
    assert rr.rerank("q", DOCS) == [1.0, 3.0, 2.0, 4.0, 1.0]
    assert {u for u, _, _ in f.calls} == {"http://127.0.0.1:8500/classify"} and len(f.calls) == 5
    body = f.calls[0][1]
    assert body["add_special_tokens"] is False and body["use_activation"] is False
    assert [m["role"] for m in body["messages"]] == ["query", "document"]


def test_indices_must_be_exactly_range_n():
    with pytest.raises(RerankError, match="4 of 5 indices"):  # a missing index is an error, never -inf
        EndpointReranker(A, "x", transport=Fake(drop=1)).rerank("q", DOCS)

    def dup(url, body, key):
        return 200, {"results": [{"index": 0, "relevance_score": 1.0}, {"index": 0, "relevance_score": 2.0}]}

    def out_of_range(url, body, key):
        return 200, {"results": [{"index": 7, "relevance_score": 1.0}]}

    def nan(url, body, key):
        return 200, {"results": [{"index": 0, "relevance_score": float("nan")}]}

    for t in (dup, out_of_range, nan):
        with pytest.raises(RerankError):
            EndpointReranker(A, "x", transport=t).rerank("q", ["a", "b"])


def test_a_failing_endpoint_is_retried_on_the_next():
    f = Fake({A: [503]})
    rr = EndpointReranker([A, B], "x", transport=f)
    assert rr.rerank("q", ["aa", "b"]) == [2.0, 1.0]
    assert [u.rsplit("/", 1)[0] for u, _, _ in f.calls] == [A, B] and rr.stats["retries"] == 1
    f2 = Fake({B: [OSError("refused")]})
    rr2 = EndpointReranker([A, B], "x", transport=f2)
    rr2.rerank("q", ["a"])          # A
    assert rr2.rerank("q", ["a"]) == [1.0]  # B fails, A answers
    assert [u.rsplit("/", 1)[0] for u, _, _ in f2.calls] == [A, B, A]


def test_all_failing_raises_the_error_search_catches():
    f = Fake({A: [500, 500], B: [OSError("x"), OSError("x")]})
    rr = EndpointReranker([A, B], "x", transport=f)
    with pytest.raises(RerankError):
        rr.rerank("q", ["a"])
    assert len(f.calls) == 2  # one try and one retry, no more
    from lex_helpers import fixture_docs
    from paperparse_ext.corpus.chunker import chunk_paper
    from paperparse_ext.corpus.db import open_db
    from paperparse_ext.corpus.search import search
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        s = open_db(Path(d) / "c.sqlite")
        for doc in fixture_docs(3):
            s.replace_paper(chunk_paper(doc))
        out = search(s, "widgets", mode="bm25", reranker=EndpointReranker(A, "x", transport=Fake({A: [500, 500]})))
        s.close()
    assert out["mode"] == "bm25" and out["degraded"][0].startswith("rerank unavailable: RerankError")


def test_http_400_is_an_input_error_and_not_retried():
    f = Fake({A: [400]})
    rr = EndpointReranker([A, B], "x", transport=f)
    with pytest.raises(RerankInputError):
        rr.rerank("q", ["a"])
    assert len(f.calls) == 1


@pytest.mark.parametrize("url", ["http://example.org/v1", "https://8.8.8.8/v1", "http://[::ffff:8.8.8.8]:80/v1",
                                 "http://user@127.0.0.1:1/v1", "ftp://127.0.0.1/v1", "http://127.0.0.1:1/v1?x=1",
                                 "http://localhost.evil.org/v1", ""])
def test_a_non_local_base_url_raises_at_construction(url):
    f = Fake()
    with pytest.raises(ValueError):  # NotLocal is a ValueError
        EndpointReranker([A, url], "x", transport=f)
    assert not f.calls


def test_local_rerank_writes_no_ledger_line(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise AssertionError("a local reranker never books spend")
    monkeypatch.setattr(spend.Budget, "reserve", boom)
    monkeypatch.setattr(spend.Budget, "record", boom)
    rr = EndpointReranker(A, "x", transport=Fake())
    assert rr.rerank("q", ["a"]) == [1.0] and rr.cost_usd == 0.0
    assert not (tmp_path / "ledger.jsonl").exists()


def test_doc_chars_per_call_changes_no_shared_state():
    f = Fake(shuffle=False)
    rr = EndpointReranker(A, "x", transport=f, doc_chars=3)
    assert rr.rerank("q", ["abcdef", "ab"]) == [3.0, 2.0]
    assert rr.rerank("q", ["abcdef"], doc_chars=5) == [5.0]
    assert rr.doc_chars == 3 and rr.rerank("q", ["abcdef"]) == [3.0]
    with pytest.raises(ValueError):
        EndpointReranker(A, "x", transport=f, doc_chars=0)
    with pytest.raises(ValueError):
        rr.rerank("q", ["a"], doc_chars=0)


def test_concurrent_calls_with_different_doc_chars_do_not_mix():
    """Two searches on one reranker at once, each with its own cut (review PKG-179: no shared mutation)."""
    barrier = threading.Barrier(2)

    def slow(url, body, key):
        barrier.wait(timeout=5)  # both requests are in flight together
        return 200, {"results": [{"index": i, "relevance_score": float(len(d))} for i, d in enumerate(body["documents"])]}

    rr = EndpointReranker(A, "x", transport=slow)
    got = {}

    def run(n):
        got[n] = rr.rerank("q", ["x" * 500], doc_chars=n)

    ts = [threading.Thread(target=run, args=(n,)) for n in (40, 100)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(10)
    assert got == {40: [40.0], 100: [100.0]} and rr.doc_chars == 2000


def test_input_form_wrapper_forwards_doc_chars():
    from paperparse_ext.findbench.rerank_input import InputFormReranker
    rr = InputFormReranker(EndpointReranker(A, "x", transport=Fake(shuffle=False)), "labelled")
    assert rr.rerank("q", ["abcdefgh"], doc_chars=4) == [4.0]


# --- a real loopback server (C-rule PKG-177: own opener, no proxy, no redirect) ------------------------

class _Handler(BaseHTTPRequestHandler):
    mode = "ok"

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append((self.path, dict(self.headers), body))
        if type(self).mode == "redirect":
            self.send_response(307)
            self.send_header("Location", "http://example.org/v1/rerank")
            self.end_headers()
            return
        out = json.dumps({"results": [{"index": i, "relevance_score": float(len(d))}
                                      for i, d in enumerate(body["documents"])]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


@pytest.fixture
def server():
    _Handler.seen = []
    _Handler.mode = "ok"
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv
    srv.shutdown()
    srv.server_close()


def test_real_loopback_server_ignores_proxies_and_refuses_redirects(server, monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")  # a proxy would break the request
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    base = f"http://127.0.0.1:{server.server_port}/v1"
    rr = EndpointReranker(base, "qwen3-reranker-0.6b")
    assert rr.rerank("q", ["ab", "abcd"]) == [2.0, 4.0]
    path, headers, body = _Handler.seen[0]
    assert path == "/v1/rerank" and "Authorization" not in headers and body["documents"] == ["ab", "abcd"]
    _Handler.mode = "redirect"
    with pytest.raises(RerankError, match="redirect"):
        rr.rerank("q", ["ab"])


def test_not_local_is_a_value_error():
    assert issubclass(NotLocal, ValueError)


# --- parity -------------------------------------------------------------------------------------------

def test_parity_identical_perturbed_and_reversed():
    a = [float(x) for x in range(50, 0, -1)]
    assert parity(a, list(a)) == {"kendall_tau": 1.0, "top10_overlap": 1.0, "n": 50}
    b = list(a)
    b[0], b[15] = b[15], b[0]  # a top-10 document drops out, another comes in
    p = parity(a, b)
    assert p["kendall_tau"] < 1.0 and p["top10_overlap"] == 0.9
    r = parity(a, a[::-1])
    assert r["kendall_tau"] == -1.0 and r["top10_overlap"] == 0.0
    with pytest.raises(ValueError):
        parity([1.0], [1.0, 2.0])


def test_parity_ties_are_never_broken_by_input_order():
    a = [float(x) for x in range(50, 0, -1)]  # input order = local order
    const = parity(a, [0.5] * 50)
    assert const["kendall_tau"] is None and const["top10_overlap"] == pytest.approx(10 / 50)
    half = [1.0] * 20 + [0.0] * 30  # the hosted model ties the local top 20
    assert parity(a, half)["top10_overlap"] == pytest.approx(0.5)
    for bad in (float("-inf"), float("nan")):
        with pytest.raises(ValueError):
            parity(a, [bad] + a[1:])


def test_alex_form_cuts_at_the_call_s_doc_chars():
    """N1: the alex form appends its instruction inside the cut the call asks for (4 000 here, not 2 000)."""
    from paperparse_ext.corpus.search import _run_rerank
    from paperparse_ext.findbench.rerank_input import DOCUMENT_SUFFIX, InputFormReranker

    class Inner:
        model_id, doc_chars = "inner", 2000

        def rerank(self, q, docs, *, doc_chars=None):
            self.seen = ([len(d) for d in docs], doc_chars)
            return [0.0] * len(docs)

    inner = Inner()
    scores, eff = _run_rerank(InputFormReranker(inner, "alex"), "q", ["Title › Sec\n" + "x" * 9000] * 2, 4000)
    assert inner.seen == ([4000, 4000], 4000) and eff == 4000
    _run_rerank(InputFormReranker(inner, "alex"), "q", ["Title › Sec\n" + "x" * 9000], None)
    assert inner.seen[0] == [2000]  # without the knob: today's DOC_LIMIT
    q, d = InputFormReranker(inner, "alex").transform("q", ["T\n" + "y" * 9000], 4000)
    assert d[0].endswith(DOCUMENT_SUFFIX) and len(d[0]) == 4000


def test_accepts_doc_chars_walks_the_inner_chain():
    """N4: a wrapper forwarding **kwargs around an old-style reranker does not take doc_chars."""
    from paperparse_ext.corpus.rerank import accepts_doc_chars
    from paperparse_ext.corpus.search import _run_rerank
    from paperparse_ext.findbench.rerank_input import InputFormReranker

    class Old:
        model_id = "old"

        def rerank(self, q, docs):
            self.seen = [len(d) for d in docs]
            return [float(len(d)) for d in docs]

    old = Old()
    w = InputFormReranker(old, "labelled")
    assert not accepts_doc_chars(w) and not accepts_doc_chars(old)
    assert accepts_doc_chars(InputFormReranker(EndpointReranker(A, "x", transport=Fake()), "plain"))
    scores, eff = _run_rerank(w, "q", ["T\n" + "x" * 5000] * 3, 4000)  # no TypeError: cut here instead
    from paperparse_ext.findbench.rerank_input import labelled_doc
    assert old.seen == [len(labelled_doc(("T\n" + "x" * 5000)[:4000]))] * 3  # cut by search, then labelled
    assert eff == 4000


def test_parity_overlap_sums_the_smaller_weight():
    """N3: identical lists give 1.0, also constant ones; constant against ranked gives k / n."""
    a = [float(x) for x in range(50, 0, -1)]
    assert parity([0.5] * 50, [0.5] * 50)["top10_overlap"] == 1.0
    assert parity(a, [0.5] * 50)["top10_overlap"] == pytest.approx(0.2)
    tied = [1.0] * 12 + [0.0] * 38
    assert parity(tied, list(tied))["top10_overlap"] == 1.0
