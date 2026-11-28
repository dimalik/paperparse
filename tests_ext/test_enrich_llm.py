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


def test_pool_every_endpoint_down_is_service_down():
    eps = _eps(Spy([(503, {})]), Spy([(500, {})]))
    with pytest.raises(llm.ServiceDown):
        llm.run_pool(eps, [1, 2, 3], 2, lambda c, it: c.complete([], max_tokens=1, seed=it), lambda *a: None)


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
