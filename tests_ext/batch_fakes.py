"""Fake OpenAI and Gemini batch / embeddings HTTP servers for the PKG-191 tests (no network): a transport
``(method, url, headers, data) -> (status, headers, body bytes)`` with in-memory files and jobs.

Vectors are ``embed_helpers.vec(text, width)`` (deterministic per text), scaled by 3 so the client must re-normalise.
``outcomes``: one entry per created job, in order (the last repeats): ``completed`` (all lines), ``partial`` (lines
for which ``bad(text)`` holds go to the error file), ``failed`` (the job fails, no files), ``expired`` (OpenAI: the
first half of the lines in the output file; Gemini: no results), ``nan`` (one line's vector is non-finite),
``narrow`` (one line's vector is too narrow). ``polls`` polls answer "running" before the terminal state.
"""

from __future__ import annotations

import json
import urllib.parse

import numpy as np

from embed_helpers import vec


class Killed(BaseException):
    """A simulated kill of the process (not an Exception: nothing may catch it)."""


def _lines(data: bytes) -> list[dict]:
    return [json.loads(x) for x in data.decode().splitlines() if x.strip()]


def _multipart_file(headers: dict, data: bytes) -> bytes:
    ctype = next(v for k, v in headers.items() if k.lower() == "content-type")
    b = ctype.split("boundary=", 1)[1].encode()
    for part in data.split(b"--" + b):
        if b'name="file"' in part:
            body = part.split(b"\r\n\r\n", 1)[1]
            return body[:-2] if body.endswith(b"\r\n") else body
    raise AssertionError("no file part")


class _Base:
    key = "sk-test-SECRET-0123456789abcdef"

    def __init__(self, dim: int, *, outcomes=("completed",), polls: int = 1, bad=None, kill_on_poll: int | None = None,
                 shuffle: bool = True):
        self.dim = dim
        self.outcomes = list(outcomes)
        self.polls = polls
        self.bad = bad or (lambda t: False)
        self.kill_on_poll = kill_on_poll   # raise Killed on this (1-based) poll of the whole fake
        self.shuffle = shuffle
        self.files: dict[str, bytes] = {}
        self.jobs: dict[str, dict] = {}
        self.calls: list[tuple] = []
        self.creates = 0
        self.n_polls = 0
        self.deleted: list[str] = []
        self.uploads = 0
        self.direct_calls = 0
        self._n = 0

    def _id(self, p: str) -> str:
        self._n += 1
        return f"{p}{self._n}"

    def _vec(self, text: str, width: int | None = None) -> list[float]:
        return (3.0 * vec(text, width or self.dim)).tolist()

    def outcome(self, k: int) -> str:
        return self.outcomes[min(k, len(self.outcomes) - 1)]

    def _poll_hook(self):
        self.n_polls += 1
        if self.kill_on_poll is not None and self.n_polls == self.kill_on_poll:
            raise Killed("killed while polling")

    def files_left(self) -> list[str]:
        return [f for f in self.files if f not in self.deleted]


class FakeOpenAI(_Base):
    base = "https://api.openai.test/v1"

    def __call__(self, method, url, headers, data):
        self.calls.append((method, url, dict(headers)))
        if headers.get("Authorization") != f"Bearer {self.key}":
            return 401, {}, b'{"error": {"message": "bad key"}}'
        path = urllib.parse.urlsplit(url).path.removeprefix("/v1")
        if method == "POST" and path == "/files":
            fid = self._id("file-in")
            self.files[fid] = _multipart_file(headers, data)
            self.uploads += 1
            return 200, {}, json.dumps({"id": fid}).encode()
        if method == "POST" and path == "/batches":
            body = json.loads(data)
            assert body["endpoint"] == "/v1/embeddings" and body["completion_window"] == "24h"
            jid = self._id("batch_")
            self.jobs[jid] = {"id": jid, "input": body["input_file_id"], "polls": 0, "k": self.creates,
                              "metadata": body.get("metadata") or {}, "status": "validating"}
            self.creates += 1
            return 200, {}, json.dumps({"id": jid, "status": "validating"}).encode()
        if method == "GET" and path == "/batches":
            return 200, {}, json.dumps({"data": [{"id": j["id"], "metadata": j["metadata"]}
                                                 for j in self.jobs.values()]}).encode()
        if method == "GET" and path.startswith("/batches/"):
            self._poll_hook()
            j = self.jobs[path.rsplit("/", 1)[1]]
            j["polls"] += 1
            if j["polls"] <= self.polls:
                return 200, {}, json.dumps({"id": j["id"], "status": "in_progress"}).encode()
            if j["status"] in ("validating", "in_progress"):
                self._finish(j)
            out = {"id": j["id"], "status": j["status"], "output_file_id": j.get("out"), "error_file_id": j.get("err")}
            if j["status"] == "failed":
                out["errors"] = {"data": [{"message": "input file failed validation"}]}
            return 200, {}, json.dumps(out).encode()
        if method == "GET" and path.startswith("/files/") and path.endswith("/content"):
            fid = path.split("/")[2]
            return (200, {}, self.files[fid]) if fid in self.files and fid not in self.deleted else (404, {}, b"")
        if method == "DELETE" and path.startswith("/files/"):
            self.deleted.append(path.rsplit("/", 1)[1])
            return 200, {}, b'{"deleted": true}'
        if method == "POST" and path == "/embeddings":  # the direct interactive endpoint
            self.direct_calls += 1
            body = json.loads(data)
            assert body["model"].startswith("text-embedding-3-")
            ins = body["input"] if isinstance(body["input"], list) else [body["input"]]
            return 200, {}, json.dumps({"data": [{"index": i, "embedding": self._vec(t, body.get("dimensions"))}
                                                 for i, t in enumerate(ins)],
                                        "usage": {"prompt_tokens": 3 * len(ins)}}).encode()
        return 404, {}, b"{}"

    def _finish(self, j):
        lines = _lines(self.files[j["input"]])
        kind = self.outcome(j["k"])
        if kind == "failed":
            j["status"] = "failed"
            return
        ok, err = [], []
        for i, ln in enumerate(lines):
            b = ln["body"]
            assert ln["url"] == "/v1/embeddings" and b["model"].startswith("text-embedding-3-")
            if kind == "expired" and i >= len(lines) // 2:
                continue
            if kind == "partial" and self.bad(b["input"]):
                err.append({"id": f"r{i}", "custom_id": ln["custom_id"], "response": {
                    "status_code": 400, "body": {"error": {"message": "input rejected"}}}, "error": None})
                continue
            v = self._vec(b["input"], b.get("dimensions"))
            if kind == "nan" and i == 0:
                v[0] = float("nan")
            if kind == "narrow" and i == 0:
                v = v[:10]
            ok.append({"id": f"r{i}", "custom_id": ln["custom_id"], "response": {"status_code": 200, "body": {
                "data": [{"index": 0, "embedding": v}], "usage": {"prompt_tokens": 7, "total_tokens": 7}}},
                "error": None})
        if self.shuffle:
            ok.reverse()
        j["status"] = "expired" if kind == "expired" else "completed"
        if ok:
            j["out"] = self._id("file-out")
            self.files[j["out"]] = "".join(json.dumps(x) + "\n" for x in ok).encode()
        if err:
            j["err"] = self._id("file-err")
            self.files[j["err"]] = "".join(json.dumps(x) + "\n" for x in err).encode()


class FakeGemini(_Base):
    base = "https://gemini.test"

    def __init__(self, dim: int = 1536, *, keyless: bool = False, **kw):
        super().__init__(dim, **kw)
        self.keyless = keyless   # result lines without "key" (mapped by input order)
        self.seen_lines: list[dict] = []
        self.direct_bodies: list[dict] = []

    def __call__(self, method, url, headers, data):
        self.calls.append((method, url, dict(headers)))
        sp = urllib.parse.urlsplit(url)
        path, q = sp.path, urllib.parse.parse_qs(sp.query)
        if path == "/upload/v1beta/files" and "upload_id" in q:  # the upload URL itself: no key needed
            assert headers.get("X-Goog-Upload-Command") == "upload, finalize"
            fid = f"files/{q['upload_id'][0]}"
            self.files[fid] = data
            self.uploads += 1
            return 200, {}, json.dumps({"file": {"name": fid}}).encode()
        if headers.get("x-goog-api-key") != self.key:
            return 401, {}, b'{"error": {"message": "bad key"}}'
        if method == "POST" and path == "/upload/v1beta/files":
            assert headers.get("X-Goog-Upload-Command") == "start"
            return 200, {"X-Goog-Upload-URL": f"{self.base}/upload/v1beta/files?upload_id={self._id('in')}"}, b"{}"
        if method == "POST" and path.endswith(":asyncBatchEmbedContent"):
            assert path == "/v1beta/models/gemini-embedding-001:asyncBatchEmbedContent"
            body = json.loads(data)["batch"]
            jid = f"batches/{self._id('b')}"
            self.jobs[jid] = {"name": jid, "input": body["input_config"]["file_name"], "polls": 0, "k": self.creates,
                              "display_name": body.get("display_name"), "state": "BATCH_STATE_PENDING"}
            self.creates += 1
            return 200, {}, json.dumps({"name": jid, "metadata": {"state": "BATCH_STATE_PENDING"}}).encode()
        if method == "GET" and path == "/v1beta/batches":
            return 200, {}, json.dumps({"batches": [{"name": j["name"], "metadata": {"displayName": j["display_name"]}}
                                                    for j in self.jobs.values()]}).encode()
        if method == "GET" and path.startswith("/v1beta/batches/"):
            self._poll_hook()
            j = self.jobs[path.removeprefix("/v1beta/")]
            j["polls"] += 1
            if j["polls"] <= self.polls:
                return 200, {}, json.dumps({"name": j["name"], "metadata": {"state": "BATCH_STATE_RUNNING"}}).encode()
            if j["state"] in ("BATCH_STATE_PENDING",):
                self._finish(j)
            md = {"state": j["state"]}
            if j.get("out"):
                md["output"] = {"responsesFile": j["out"]}
            return 200, {}, json.dumps({"name": j["name"], "metadata": md, "done": True}).encode()
        if method == "GET" and path.startswith("/download/v1beta/") and path.endswith(":download"):
            fid = path.removeprefix("/download/v1beta/").removesuffix(":download")
            return (200, {}, self.files[fid]) if fid in self.files and fid not in self.deleted else (404, {}, b"")
        if method == "DELETE" and path.startswith("/v1beta/files/"):
            self.deleted.append(path.removeprefix("/v1beta/"))
            return 200, {}, b"{}"
        if method == "POST" and path.endswith(":batchEmbedContents"):  # direct interactive
            self.direct_calls += 1
            body = json.loads(data)
            self.direct_bodies.append(body)
            return 200, {}, json.dumps({"embeddings": [
                {"values": self._vec(r["content"]["parts"][0]["text"], r.get("outputDimensionality") or 3072)}
                for r in body["requests"]]}).encode()
        return 404, {}, b"{}"

    def _finish(self, j):
        lines = _lines(self.files[j["input"]])
        self.seen_lines += lines
        kind = self.outcome(j["k"])
        if kind in ("failed", "expired"):
            j["state"] = "BATCH_STATE_FAILED" if kind == "failed" else "BATCH_STATE_EXPIRED"
            return
        out = []
        for i, ln in enumerate(lines):
            r = ln["request"]
            text = r["content"]["parts"][0]["text"]
            rec = {} if self.keyless else {"key": ln["key"]}
            if kind == "partial" and self.bad(text):
                out.append({**rec, "error": {"code": 400, "message": "input rejected"}})
                continue
            v = self._vec(text, r.get("output_dimensionality") or 3072)
            if kind == "nan" and i == 0:
                v[0] = float("inf")
            out.append({**rec, "response": {"embedding": {"values": v}}})
        j["state"] = "BATCH_STATE_SUCCEEDED"
        j["out"] = f"files/{self._id('out')}"
        self.files[j["out"]] = "".join(json.dumps(x) + "\n" for x in out).encode()


def unit(text: str, dim: int) -> np.ndarray:
    v = vec(text, dim)
    return v / np.linalg.norm(v)
