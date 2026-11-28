"""PKG-177: ``enrich.llm`` — local-only base URLs, request shape (model card's non-thinking mode, JSON
schema), response validation, error classes, the endpoint pool. No network."""

from __future__ import annotations

import pytest
from llm_helpers import FakeChat

from paperparse_ext.enrich import llm


class Spy:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def __call__(self, url, body, key):
        self.calls.append((url, body, key))
        a = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        return a


def _ok(content, finish="stop"):
    return 200, {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}],
                 "usage": {"prompt_tokens": 11, "completion_tokens": 3}}


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm, "_sleep", lambda s: None)


@pytest.mark.parametrize("url", ["https://openrouter.ai/api/v1", "http://8.8.8.8:80/v1", "http://example.com/v1",
                                 "http://127.0.0.1.nip.io/v1", "http://169.254.169.254/v1", "ftp://127.0.0.1/v1",
                                 "http://0.0.0.0:9931/v1", "127.0.0.1:9931", ""])
def test_non_local_urls_raise_before_any_request(url):
    spy = Spy([_ok("{}")])
    with pytest.raises(llm.NotLocal):
        llm.ChatClient(url, transport=spy)
    assert spy.calls == []


@pytest.mark.parametrize("url", ["http://127.0.0.1:9931/v1", "http://localhost:8400/v1/", "http://10.1.2.3/v1",
                                 "http://192.168.0.7:8000/v1", "http://172.16.5.5/v1", "http://[::1]:9931/v1"])
def test_local_urls_accepted(url):
    c = llm.ChatClient(url, transport=Spy([_ok("{}")]))
    assert not c.base.endswith("/")


def test_request_shape_follows_the_card_and_sends_no_key():
    spy = Spy([_ok('{"a": 1}')])
    c = llm.ChatClient("http://127.0.0.1:9931/v1", model="Qwen/Qwen3.8-27B", transport=spy)
    obj, usage = c.complete_json([{"role": "user", "content": "x"}], {"type": "object"}, 100, 7)
    assert obj == {"a": 1} and usage == {"tokens_in": 11, "tokens_out": 3}
    url, body, key = spy.calls[0]
    assert url == "http://127.0.0.1:9931/v1/chat/completions" and key is None
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["temperature"] == 0.0 and body["seed"] == 7 and body["max_tokens"] == 100
    assert body["model"] == "Qwen/Qwen3.8-27B"
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"] == {"type": "object"}


@pytest.mark.parametrize("content,finish,why", [("not json", "stop", "not a JSON object"),
                                                ('["a"]', "stop", "not an object"),
                                                ('{"a": 1', "length", "cut at max_tokens"),
                                                ("", "stop", "empty answer")])
def test_bad_output_carries_the_raw_answer(content, finish, why):
    c = llm.ChatClient("http://127.0.0.1:1/v1", transport=Spy([_ok(content, finish)]))
    with pytest.raises(llm.BadOutput) as e:
        c.complete_json([], {}, 10, 1)
    assert why in e.value.reason and e.value.raw == content and e.value.usage["tokens_in"] == 11


def test_code_fence_is_removed():
    c = llm.ChatClient("http://127.0.0.1:1/v1", transport=Spy([_ok('```json\n{"k": [1]}\n```')]))
    assert c.complete_json([], {}, 10, 1)[0] == {"k": [1]}


@pytest.mark.parametrize("resp", [(200, {}), (200, {"choices": []}), (200, {"choices": [{"message": {"content": 5}}]}),
                                  (200, {"_not_an_object": [1]})])
def test_malformed_responses_are_endpoint_errors(resp):
    c = llm.ChatClient("http://127.0.0.1:1/v1", transport=Spy([resp]))
    with pytest.raises(llm.LLMError):
        c.complete([], max_tokens=1, seed=1)


def test_http_400_is_an_input_error_not_retried():
    spy = Spy([(400, {"error": {"message": "too long"}})])
    c = llm.ChatClient("http://127.0.0.1:1/v1", transport=spy)
    with pytest.raises(llm.InputRejected) as e:
        c.complete([], max_tokens=1, seed=1)
    assert e.value.status == 400 and len(spy.calls) == 1


def test_503_and_broken_connections_are_retried_then_raised():
    spy = Spy([(503, {"error": {"message": "busy"}}), (503, {}), _ok("hi")])
    c = llm.ChatClient("http://127.0.0.1:1/v1", transport=spy, retries=2)
    assert c.complete([], max_tokens=1, seed=1)[0] == "hi" and len(spy.calls) == 3

    def broken(url, body, key):
        raise ConnectionRefusedError("refused")
    c = llm.ChatClient("http://127.0.0.1:1/v1", transport=broken, retries=1)
    with pytest.raises(llm.LLMError) as e:
        c.complete([], max_tokens=1, seed=1)
    assert not isinstance(e.value, llm.InputRejected)
    spy = Spy([(404, {})])
    with pytest.raises(llm.LLMError):
        llm.ChatClient("http://127.0.0.1:1/v1", transport=spy).complete([], max_tokens=1, seed=1)
    assert len(spy.calls) == 1  # another 4xx is not retried


def test_retry_after_is_honoured(monkeypatch):
    waits = []
    monkeypatch.setattr(llm, "_sleep", waits.append)
    from paperparse_ext.corpus.embed import RETRY_AFTER_KEY
    spy = Spy([(429, {RETRY_AFTER_KEY: "7"}), (429, {RETRY_AFTER_KEY: "9999"}), _ok("x")])
    llm.ChatClient("http://127.0.0.1:1/v1", transport=spy).complete([], max_tokens=1, seed=1)
    assert waits == [7.0, 600.0]


def test_models_lists_served_ids():
    assert llm.ChatClient("http://127.0.0.1:1/v1", transport=FakeChat()).models() == ["Qwen/Qwen3.8-27B"]


# --- pool ---------------------------------------------------------------------------------------

def _eps(*transports):
    return [llm.Endpoint(llm.ChatClient(f"http://127.0.0.1:{9000 + i}/v1", transport=t, retries=0))
            for i, t in enumerate(transports)]


def test_pool_drops_a_failing_endpoint_and_finishes_on_the_other():
    eps = _eps(Spy([(503, {})]), Spy([_ok("fine")]))
    got = {}
    llm.run_pool(eps, list(range(20)), 2, lambda c, it: c.complete([], max_tokens=1, seed=it)[0],
                 lambda it, res, ep: got.__setitem__(it, (res, ep.url)))
    assert sorted(got) == list(range(20)) and all(v[0] == "fine" for v in got.values())
    assert eps[0].dropped and not eps[1].dropped and eps[1].items == 20


@pytest.mark.parametrize("items,threads", [([1], 1), ([1, 2], 2), ([1, 2, 3], 2), (list(range(10)), 3)])
def test_pool_every_endpoint_down_is_service_down(items, threads):
    """Deterministic whatever the thread order: an item's last attempt is settled only after a probe of
    the endpoint, so dead endpoints never use the items up (fewer than 3 items included); every
    endpoint ends dropped."""
    for _ in range(20):
        eps = _eps(Spy([(503, {})]), Spy([(500, {})]))
        fails = []
        with pytest.raises(llm.ServiceDown):
            llm.run_pool(eps, items, threads, lambda c, it: c.complete([], max_tokens=1, seed=it), lambda *a: None,
                         on_fail=lambda *a: fails.append(a), key=lambda x: x)
        assert fails == [] and all(ep.dropped for ep in eps)


class Boom(BaseException):
    pass


def test_pool_worker_catches_base_exception_and_main_reraises():
    def fn(c, it):
        if it == 3:
            raise Boom("worker died")
        return it

    with pytest.raises(Boom):
        llm.run_pool(_eps(Spy([_ok("x")])), list(range(10)), 3, fn, lambda *a: None)


def test_pool_with_no_items_does_nothing():
    llm.run_pool(_eps(Spy([_ok("x")])), [], 4, lambda c, it: 1 / 0, lambda *a: None)


# --- PKG-177 review: the local-only guard -------------------------------------------------------

ADDRESS_TABLE = [
    ("http://127.0.0.1:9931/v1", True), ("http://localhost:1/v1", True), ("http://LOCALHOST/v1", True),
    ("http://[::1]:1/v1", True), ("http://[::ffff:127.0.0.1]/v1", True), ("http://10.0.0.5:8400/v1", True),
    ("http://172.31.255.1/v1", True), ("http://192.168.1.2/v1", True), ("http://[fc00::1]/v1", True),
    ("http://[fd12::5]/v1", True), ("  http://127.0.0.1/v1  ", True),
    ("http://[::ffff:8.8.8.8]:1/v1", False), ("http://[::ffff:169.254.169.254]/v1", False),
    ("http://[::ffff:0.0.0.0]/v1", False), ("http://[64:ff9b::808:808]/v1", False), ("http://[2002:0808:0808::1]/v1", False),
    ("http://127.0.0.1@evil.com/v1", False), ("http://evil.com#@127.0.0.1/", False), ("http://127.0.0.1\\@evil.com/v1", False),
    ("http://2130706433/v1", False), ("http://0x7f.1/v1", False), ("http://127.1/v1", False), ("http://0.0.0.0:1/v1", False),
    ("http://169.254.169.254/latest", False), ("http://100.64.0.1/v1", False), ("http://192.0.2.1/v1", False),
    ("http://198.18.0.1/v1", False), ("http://240.0.0.1/v1", False), ("http://[fe80::1]/v1", False),
    ("http://[fec0::1]/v1", False), ("http://[::]/v1", False), ("http://[2001:db8::1]/v1", False),
    ("http://[100::1]/v1", False), ("http://localhost.evil.com/v1", False), ("http://localhost./v1", False),
    ("http://127.0.0.1 .evil.com/v1", False), ("http://127.0.0.1%2eevil.com/", False), ("ftp://127.0.0.1/", False),
    ("http://127.0.0.1:9931/v1?x=http://evil", False), ("http://127.0.0.1:9931/v1#frag", False),
    ("https://openrouter.ai/api/v1", False), ("http://11.0.0.1/v1", False), ("http://172.32.0.1/v1", False)]


@pytest.mark.parametrize("url,ok", ADDRESS_TABLE)
def test_address_table(url, ok):
    if ok:
        assert llm.check_local(url) == url.strip().rstrip("/")
    else:
        with pytest.raises(llm.NotLocal):
            llm.check_local(url)


class _Server:
    """A real loopback HTTP server: answers chat completions, or redirects (``code``)."""

    def __init__(self, tag, code=None, target=None):
        import http.server
        import json
        import threading
        seen = self.seen = []

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _do(self):
                n = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(n)
                seen.append((self.command, self.path))
                if code:
                    self.send_response(code)
                    self.send_header("Location", f"http://127.0.0.1:{target}/stolen")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                out = json.dumps({"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                                  "data": [{"id": "m"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            do_GET = do_POST = _do

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture
def servers():
    made = []

    def make(*a, **kw):
        s = _Server(*a, **kw)
        made.append(s)
        return s
    yield make
    for s in made:
        s.close()


def test_real_server_proxy_environment_is_ignored(servers, monkeypatch):
    target, proxy = servers("target"), servers("proxy")
    for var in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(var, f"http://127.0.0.1:{proxy.port}")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    c = llm.ChatClient(f"http://127.0.0.1:{target.port}/v1", retries=0, timeout=5)
    assert c.complete([{"role": "user", "content": "PAPER TEXT"}], max_tokens=5, seed=1)[0] == "{}"
    assert c.models() == ["m"]
    assert proxy.seen == [] and target.seen == [("POST", "/v1/chat/completions"), ("GET", "/v1/models")]
    # the embed client's local path (no key) has the same guard
    from paperparse_ext.corpus.embed import EndpointClient
    status, _ = EndpointClient(f"http://127.0.0.1:{target.port}/v1").get("models")
    assert status == 200 and proxy.seen == []


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_real_server_redirects_are_refused(servers, code):
    target = servers("target")
    redir = servers("redir", code=code, target=target.port)
    c = llm.ChatClient(f"http://127.0.0.1:{redir.port}/v1", retries=0, timeout=5)
    with pytest.raises(llm.LLMError) as e:
        c.complete([{"role": "user", "content": "x"}], max_tokens=5, seed=1)
    assert not isinstance(e.value, llm.InputRejected)
    with pytest.raises(llm.LLMError):
        c.models()
    assert target.seen == [] and len(redir.seen) == 2
    from paperparse_ext.corpus.embed import EmbedError, EndpointClient
    with pytest.raises(EmbedError):
        EndpointClient(f"http://127.0.0.1:{redir.port}/v1").post("embeddings", {"input": ["x"]})
    assert target.seen == []


def test_think_tags_are_bad_output():
    c = llm.ChatClient("http://127.0.0.1:1/v1", transport=Spy([_ok('<think>hmm</think>{"a": 1}')]))
    with pytest.raises(llm.BadOutput) as e:
        c.complete_json([], {}, 10, 1)
    assert "think" in e.value.reason


def test_sampling_is_sent_as_given():
    spy = Spy([_ok("{}")])
    llm.ChatClient("http://127.0.0.1:1/v1", transport=spy).complete_json(
        [], {}, 10, 2, temperature=0.7, sampling={"top_p": 0.8, "top_k": 20})
    b = spy.calls[0][1]
    assert b["temperature"] == 0.7 and b["top_p"] == 0.8 and b["top_k"] == 20 and b["seed"] == 2
    assert "presence_penalty" not in b


# --- the pool: bounded attempts, re-probe, interrupts --------------------------------------------

def test_pool_item_gets_at_most_three_attempts_then_fails():
    fails, calls = [], []
    eps = _eps(_poison_transport({1}, calls))  # the endpoint answers its probe: the item is poisoned

    def fn(c, it):
        if it == "poison":
            return c.complete([], max_tokens=1, seed=1)
        return it

    got = []
    llm.run_pool(eps, ["a", "poison", "b", "c", "d"], 1, fn, lambda it, r, ep: got.append(it),
                 on_fail=lambda it, code, msg: fails.append((it, code)), key=lambda x: x)
    assert sorted(got) == ["a", "b", "c", "d"] and fails == [("poison", "endpoint_error")]
    poisoned = [b for b in calls if b is not None and b["seed"] == 1]
    assert eps[0].dropped is False and len(poisoned) == 3 and eps[0].probes_kept == 1  # probed before the 3rd fails


def test_pool_reprobes_a_dropped_endpoint(monkeypatch):
    monkeypatch.setattr(llm, "REPROBE_SECONDS", 0.0)
    state = {"down": True, "models": 0}

    def flaky(url, body, key):
        if url.endswith("/models"):
            state["models"] += 1
            if state["models"] == 1:
                return 503, {}  # the probe at the threshold fails: dropped
            state["down"] = False  # the re-probe finds it back
            return 200, {"data": [{"id": "m"}]}
        return (503, {}) if state["down"] else _ok("x")

    healthy_calls = []

    def slow_ok(url, body, key):
        import time
        healthy_calls.append(1)
        time.sleep(0.02)
        return _ok("y")

    eps = _eps(flaky, slow_ok)
    got = []
    llm.run_pool(eps, list(range(40)), 1, lambda c, it: c.complete([], max_tokens=1, seed=it)[0],
                 lambda it, r, ep: got.append(r), key=lambda x: x)
    assert len(got) == 40 and eps[0].reprobes >= 1 and "x" in got


def test_pool_ctrl_c_stops_and_joins_workers():
    import _thread
    import signal
    import threading
    import time
    # an earlier test may have replaced SIGINT's handler; interrupt_main needs Python's own
    old = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        _ctrl_c_case(_thread, threading, time)
    finally:
        signal.signal(signal.SIGINT, old)


def _ctrl_c_case(_thread, threading, time):
    started = threading.Event()
    calls, results = [], []

    def fn(c, it):
        calls.append(it)
        started.set()
        time.sleep(0.2)
        return it

    def interrupt():
        started.wait()
        _thread.interrupt_main()

    threading.Thread(target=interrupt, daemon=True).start()
    with pytest.raises(KeyboardInterrupt):
        llm.run_pool(_eps(Spy([_ok("x")])), list(range(50)), 2, fn, lambda it, r, ep: results.append(it))
    n0 = len(calls)
    time.sleep(0.5)
    assert len(calls) == n0 and n0 < 50  # no new item after the interrupt
    assert not any(t.name.startswith("llm-") and t.is_alive() for t in threading.enumerate())
    assert len(results) < n0 + 1  # a result that arrives after stop is dropped


# --- poisoned items vs. a dead endpoint (PKG-177 delta review) ------------------------------------

def _poison_transport(poison: set, calls: list | None = None):
    """A healthy endpoint that answers 503 to the poisoned items (by seed) and to nothing else."""
    def t(url, body, key):
        if calls is not None:
            calls.append(body)
        if body is None:
            return 200, {"data": [{"id": "m"}]}
        return (503, {"error": {"message": "overloaded"}}) if body["seed"] in poison else _ok("x")
    return t


def _fn(c, it):
    return c.complete([{"role": "system", "content": "s"}, {"role": "user", "content": "[b:1] x\n[b:2] y"}],
                      max_tokens=1, seed=it)[0]


@pytest.mark.parametrize("n_eps,threads", [(1, 1), (1, 4), (4, 4)])
def test_pool_poisoned_items_are_endpoint_errors_not_service_down(n_eps, threads):
    items = list(range(1, 201)) if n_eps > 1 else list(range(1, 41))
    poison = set(items[3::13]) if n_eps > 1 else {3, 17, 29, 33}
    eps = _eps(*[_poison_transport(poison) for _ in range(n_eps)])
    got, fails = [], []
    llm.run_pool(eps, items, threads, _fn, lambda it, r, ep: got.append(it),
                 on_fail=lambda it, code, msg: fails.append((it, code)), key=lambda x: x)
    assert sorted(got) == sorted(set(items) - poison)
    assert sorted(fails) == sorted((p, "endpoint_error") for p in poison)
    assert not any(ep.dropped for ep in eps) and sum(ep.probes_kept for ep in eps) >= 1


def test_pool_probe_is_models_and_a_one_token_chat_request():
    calls = []
    c = llm.ChatClient("http://127.0.0.1:9000/v1", model="m", transport=_poison_transport(set(), calls))
    assert c.probe() is True
    assert calls[0] is None and calls[1]["max_tokens"] == 1 and calls[1]["model"] == "m"
    assert calls[1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert llm.ChatClient("http://127.0.0.1:9000/v1", transport=FakeChat(status=503)).probe() is False
    assert llm.ChatClient("http://127.0.0.1:9000/v1", transport=Spy([(503, {})])).probe() is False
    assert llm.ChatClient("http://127.0.0.1:9000/v1", transport=FakeChat()).probe() is True


def test_pool_a_dead_endpoint_is_still_service_down():
    """/models answers but every chat request fails: the probe fails, the endpoint is dropped."""
    eps = _eps(FakeChat(status=503))
    fails = []
    with pytest.raises(llm.ServiceDown):
        llm.run_pool(eps, list(range(40)), 4, _fn, lambda *a: None,
                     on_fail=lambda it, code, msg: fails.append(it), key=lambda x: x)
    assert eps[0].dropped and fails == []


def test_pool_failures_while_probing_are_not_counted():
    """A dead endpoint's in-flight failures do not count against the items (they get their 3 attempts
    on a live endpoint)."""
    import threading
    import time
    gate = threading.Event()

    def dead(url, body, key):
        if body is None:
            gate.wait(1.0)  # a slow probe: the other workers' failures arrive meanwhile
            return 503, {}
        time.sleep(0.01)
        return 503, {}

    eps = _eps(dead)
    with pytest.raises(llm.ServiceDown):
        llm.run_pool(eps, list(range(12)), 6, _fn, lambda *a: None,
                     on_fail=lambda *a: pytest.fail("no item fails on a dead endpoint"), key=lambda x: x)
