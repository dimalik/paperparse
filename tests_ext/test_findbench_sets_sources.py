"""PKG-20261127-180: published-set loaders and the download command (verified locations) — QASPER's
parquet revision, QASA from GitHub, the mteb LitSearch corpus, CiteME TSV, ``dataset_infos.json`` never
read, retries with Retry-After, gated sources, the token never logged; parquet column selection."""

from __future__ import annotations

import json

import pytest
import sets_helpers as sh

from paperparse_ext.findbench import sets_sources as ss
from paperparse_ext.findbench.sets_common import SourceFormatError


class FakeHub:
    def __init__(self, listing=None, files=None, fail=None):
        self.listing, self.files, self.fail = listing or {}, files or {}, dict(fail or {})
        self.calls = []

    def __call__(self, url, headers):
        self.calls.append((url, dict(headers)))
        if url in self.fail and self.fail[url]:
            status, h = self.fail[url].pop(0)
            if status is None:
                raise OSError("connection reset")
            return status, h, b""
        for k, v in self.listing.items():
            if url.startswith(k):
                return 200, {}, json.dumps(v).encode()
        if url in self.files:
            return 200, {}, self.files[url]
        return 404, {}, b""


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    waits = []
    monkeypatch.setattr(ss, "_sleep", waits.append)
    return waits


def test_qasper_uses_the_parquet_revision_and_skips_metadata(tmp_path, _no_sleep, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    base = "https://huggingface.co/api/datasets/allenai/qasper/tree/refs%2Fconvert%2Fparquet"
    hub = FakeHub(listing={base: [{"type": "file", "path": "qasper/test/0000.parquet"},
                                  {"type": "file", "path": "dataset_infos.json"},
                                  {"type": "file", "path": "qasper/train/0000.parquet"}]},
                  files={"https://huggingface.co/datasets/allenai/qasper/resolve/refs%2Fconvert%2Fparquet/"
                         "qasper/test/0000.parquet": b"PAR1",
                         "https://huggingface.co/datasets/allenai/qasper/resolve/refs%2Fconvert%2Fparquet/"
                         "qasper/train/0000.parquet": b"PAR1"},
                  fail={base + "?recursive=1": [(503, {"Retry-After": "7"}), (None, {})]})
    got = ss.fetch("qasper", tmp_path, transport=hub, log=lambda m: None)
    assert sorted(got) == ["qasper/test/0000.parquet", "qasper/train/0000.parquet"]
    assert _no_sleep[0] == 7.0 and len(_no_sleep) == 2  # Retry-After honoured, then a broken exchange retried
    assert not (tmp_path / "qasper" / "dataset_infos.json").exists()
    meta = json.loads((tmp_path / "qasper" / "fetch.json").read_text())
    assert meta["revision"] == "refs/convert/parquet"


def test_qasa_from_github_and_its_release_format(tmp_path):
    files = {u: json.dumps({"0": {"paper_id": "p1", "question_id": 3, "question": "Why?", "arxiv_id": "2405.00003",
                                  "evidential_info": [{"context": "Because widgets.", "rationale": "r"}]}}).encode()
             for u in ss.SOURCES["qasa"]["urls"]}
    got = ss.fetch("qasa", tmp_path, transport=FakeHub(files=files), log=lambda m: None)
    assert sorted(got) == ["testset_answerable_1554_v1.1.json", "testset_unanswerable_244_v1.1.json"]
    rows = ss.qasa(tmp_path)
    assert rows[0] == {"arxiv_id": "2405.00003", "question_id": "p1#3", "question": "Why?",
                       "evidence": ["Because widgets."]}


def test_gated_source_sends_the_token_to_the_hub_only_and_never_logs_it(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret_value")
    base = "https://huggingface.co/api/datasets/bethgelab/CiteME/tree/main"
    hub = FakeHub(listing={base: [{"type": "file", "path": "CiteME.tsv"}]},
                  files={"https://huggingface.co/datasets/bethgelab/CiteME/resolve/main/CiteME.tsv": b"id\tx\n1\ty\n"})
    logs = []
    ss.fetch("citeme", tmp_path, transport=hub, log=logs.append)
    assert all(h.get("Authorization") == "Bearer hf_secret_value" for _, h in hub.calls)
    assert not any("hf_secret" in m for m in logs)
    monkeypatch.delenv("HF_TOKEN")
    denied = FakeHub(fail={base + "?recursive=1": [(401, {})]})
    with pytest.raises(OSError, match="gated"):
        ss.fetch("citeme", tmp_path, transport=denied, log=lambda m: None)
    qasa_hub = FakeHub(files={u: b"{}" for u in ss.SOURCES["qasa"]["urls"]})
    monkeypatch.setenv("HF_TOKEN", "hf_secret_value")
    ss.fetch("qasa", tmp_path, transport=qasa_hub, log=lambda m: None)
    assert all("Authorization" not in h for _, h in qasa_hub.calls)  # not sent to GitHub


def test_loaders_mteb_corpus_citeme_tsv_and_hf_rows(tmp_path):
    (tmp_path / "litsearch").mkdir()
    (tmp_path / "litsearch" / "query.jsonl").write_text(json.dumps({"query": "q", "corpusids": [7]}) + "\n")
    (tmp_path / "litsearch_mteb").mkdir()
    (tmp_path / "litsearch_mteb" / "corpus.jsonl").write_text(json.dumps({"_id": "d7", "title": "T", "text": "A"}) + "\n")
    d = ss.litsearch(tmp_path)
    assert d["corpus"] == {7: {"title": "T", "abstract": "A"}} and d["corpus_source"] == "mteb"
    rows = ss.probe_items(sh.FIXTURES, "citeme")
    assert "2405.00006" in rows["arxiv_ids"] and any("galaxy" in t for t in rows["titles"])
    (tmp_path / "qasper").mkdir()
    (tmp_path / "qasper" / "dataset_infos.json").write_text('{"x": {}}')
    (tmp_path / "qasper" / "qasper-hf.jsonl").write_text(json.dumps(
        {"id": "2405.00001", "qas": {"question": ["Q?"], "question_id": ["q1"],
                                     "answers": [{"answer": [{"evidence": ["E."]}]}]}}) + "\n")
    assert ss.qasper(tmp_path) == [{"arxiv_id": "2405.00001", "question_id": "q1", "question": "Q?", "evidence": ["E."]}]
    (tmp_path / "qasper" / "qasper-hf.jsonl").unlink()
    assert ss.qasper(tmp_path) is None  # dataset_infos.json alone is no data (and no misleading error)


def test_parquet_reads_only_the_needed_columns(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    (tmp_path / "m3sciqa" / "data").mkdir(parents=True)
    t = pa.table({"anchor_arxiv_id": ["2405.00003"], "reference_arxiv_id": ["2101.00001"], "image": [b"x" * 1000]})
    pq.write_table(t, tmp_path / "m3sciqa" / "data" / "test-00000-of-00001.parquet")
    rows = ss.rows(tmp_path / "m3sciqa" / "data" / "test-00000-of-00001.parquet", ["anchor_arxiv_id"])
    assert rows == [{"anchor_arxiv_id": "2405.00003"}]
    with pytest.raises(SourceFormatError, match="missing"):
        ss.rows(tmp_path / "m3sciqa" / "data" / "test-00000-of-00001.parquet", ["nope"])


def test_parquet_without_pyarrow_is_a_named_error(tmp_path, monkeypatch):
    import builtins
    real = builtins.__import__

    def no_pyarrow(name, *a, **k):
        if name.startswith("pyarrow"):
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_pyarrow)
    (tmp_path / "x.parquet").write_bytes(b"PAR1")
    with pytest.raises(SourceFormatError, match="pyarrow"):
        ss.rows(tmp_path / "x.parquet", ["a"])


def test_redirect_to_another_host_drops_the_token():
    import urllib.request
    h = ss.AuthDropRedirect()
    req = urllib.request.Request("https://huggingface.co/datasets/x/resolve/main/f",
                                 headers={"Authorization": "Bearer hf_secret", "User-Agent": "u"})
    other = h.redirect_request(req, None, 302, "Found", {}, "https://cdn-lfs.hf.co/x/f?sig=1")
    assert "Authorization" not in other.headers and other.get_header("User-agent") == "u"
    same = h.redirect_request(req, None, 302, "Found", {}, "https://huggingface.co/api/resolve-cache/x/f")
    assert same.get_header("Authorization") == "Bearer hf_secret"
