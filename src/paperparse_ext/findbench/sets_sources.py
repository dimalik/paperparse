"""Published query sets: loaders over ``bench/sets/cache/<source>/`` and an explicit download command.

Field names and locations follow ``SOURCES.md`` (checked against the public cards on 2026-11-28; the
remaining unknowns are marked there). A file that lacks a field raises ``SourceFormatError`` naming
the source, the file and the field; the stage then writes the set with ``n: 0, counts: false`` and the
error in the manifest. Parquet needs ``pyarrow`` (the optional extra ``bench``); only the needed
columns are read.

Files a loader reads (``SOURCES[name]["load"]``, paths relative to ``<cache>/<name>/``):

- ``litsearch``: ``query/*.parquet`` (``query, corpusids, query_set, specificity, quality``) and
  ``corpus_clean/*.parquet`` (``corpusid, title, abstract``; ≈ 1.26 GB) — or, instead of the latter,
  ``litsearch_mteb`` ``corpus*`` rows ``{_id: "d<corpusid>", title, text}`` (``mteb/LitSearchRetrieval``,
  34 MB). JSON / JSON lines with the same fields are accepted too.
- ``qasper``: ``qasper/<split>/*.parquet`` of the revision ``refs/convert/parquet`` (``id, qas{question,
  question_id, answers[{answer[{evidence}]}]}``), or the release JSON ``{arxiv_id: {qas: [...]}}``.
- ``qasa``: ``testset_*.json`` from GitHub ``lgresearch/QASA`` (``{"0": {paper_id, question_id,
  question, evidential_info: [{context, rationale}], arxiv_id, …}}``).
- ``spiqa``: ``test-A/SPIQA_testA.json`` ``{paper: {qa: [{question, reference}], all_figures: {file:
  {caption, content_type, figure_type}}}}``.
- ``m3sciqa`` (probe): ``data/*.parquet`` (``anchor_arxiv_id, reference_arxiv_id``; no titles).
- ``citeme`` (probe): ``CiteME.tsv`` (``target_paper_title, target_paper_url, source_paper_title, …``).

``fetch(source, cache)``: Hugging Face sources are listed through ``/api/datasets/<repo>/tree/<revision>
?recursive=1`` and downloaded from ``/datasets/<repo>/resolve/<revision>/<path>`` (files matching the
source's patterns; ``dataset_infos.json`` and the like never match); URL sources are downloaded as
given. ``HF_TOKEN`` (when set) is sent as a bearer token to huggingface.co only (a redirect to another
host drops it: ``AuthDropRedirect``) and never logged (CiteME is gated). Every request is retried on 429 / 5xx / a broken exchange (``Retry-After`` honoured, at
most ``RETRY_AFTER_MAX`` s); ``http.client.HTTPException`` becomes ``OSError``. ``<cache>/<source>/
fetch.json`` lists the files with their sha256. Only on request (``paperparse-findbench sets fetch``);
the stage never opens a socket.
"""

from __future__ import annotations

import csv
import fnmatch
import io
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from urllib.parse import quote, urlsplit

from .sets_common import SourceFormatError, file_sha256, guard_path, open_text, read_bytes, read_jsonl

__all__ = ["SOURCES", "files", "rows", "litsearch", "qasper", "qasa", "spiqa", "probe_items", "fetch", "present",
           "LOAD_EXT", "RETRY_AFTER_MAX", "AuthDropRedirect"]

HF = "https://huggingface.co"
QASA_RAW = "https://raw.githubusercontent.com/lgresearch/QASA/main/data"
SOURCES = {
    "litsearch": {"repo": "princeton-nlp/LitSearch", "revision": "main",
                  "patterns": ["query/*.parquet", "corpus_clean/*.parquet"],
                  "load": ["query/*", "corpus_clean/*", "query*.json*", "corpus_clean*.json*"],
                  "note": "corpus_clean is about 1.26 GB; `--only litsearch_mteb` fetches a 34 MB corpus instead"},
    "litsearch_mteb": {"repo": "mteb/LitSearchRetrieval", "revision": "main", "patterns": ["corpus*", "*/corpus*"],
                       "load": ["corpus*", "*/corpus*"]},
    "qasper": {"repo": "allenai/qasper", "revision": "refs/convert/parquet", "patterns": ["qasper/*/*.parquet"],
               "load": ["qasper/*/*.parquet", "qasper-*.json", "*.jsonl"]},
    "qasa": {"urls": [f"{QASA_RAW}/testset_answerable_1554_v1.1.json", f"{QASA_RAW}/testset_unanswerable_244_v1.1.json"],
             "load": ["testset_*.json", "*.jsonl"]},
    "spiqa": {"repo": "google/spiqa", "revision": "main", "patterns": ["test-A/SPIQA_testA.json"],
              "load": ["test-A/SPIQA_testA.json", "SPIQA_testA.json"]},
    "m3sciqa": {"repo": "yale-nlp/M3SciQA", "revision": "main", "patterns": ["data/*.parquet"],
                "load": ["data/*.parquet", "*.jsonl", "*.json"], "columns": ["anchor_arxiv_id", "reference_arxiv_id"]},
    "citeme": {"repo": "bethgelab/CiteME", "revision": "main", "patterns": ["CiteME.tsv"],
               "load": ["CiteME.tsv", "*.tsv", "*.csv", "*.json", "*.jsonl"], "gated": True},
}
LOAD_EXT = (".jsonl", ".json", ".parquet", ".tsv", ".csv")
_NEVER = {"dataset_infos.json", "dataset_dict.json", "fetch.json", "readme.md", ".gitattributes"}
_ARXIV = re.compile(r"(?<![\d.])(\d{4}\.\d{4,5})(?:v\d+)?(?![\d])")
RETRY_AFTER_MAX = 600.0
RETRIES = 4
_sleep = time.sleep


def present(cache: Path, source: str) -> bool:
    return bool(files(cache, source))


def files(cache: Path, source: str, stem: str | None = None) -> list[Path]:
    """Files of ``<cache>/<source>/`` matching the source's load patterns (``stem``: only those whose
    relative path starts with it)."""
    d = guard_path(Path(cache) / source)
    if not d.is_dir():
        return []
    pats = SOURCES.get(source, {}).get("load") or ["*"]
    out = []
    for p in sorted(d.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in LOAD_EXT or p.name.lower() in _NEVER or p.name.startswith("."):
            continue
        rel = str(p.relative_to(d))
        if not any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(p.name, pat) for pat in pats):
            continue
        if stem is None or rel.startswith(stem) or p.name.startswith(stem):
            out.append(p)
    return out


def rows(path: Path, columns: list[str] | None = None) -> list:
    """Rows of one file: JSON lines, a JSON list, a JSON object (one row), TSV / CSV (``csv.DictReader``)
    or parquet (only ``columns`` when given)."""
    path = guard_path(path)
    suf = path.suffix.lower()
    if suf == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError:
            raise SourceFormatError(f"{path}: reading parquet needs pyarrow (pip install 'paperparse[bench]')") from None
        try:
            if columns:
                have = set(pq.read_schema(path).names)
                missing = [c for c in columns if c not in have]
                if missing:
                    raise SourceFormatError(f"{path.name}: column(s) {missing} missing (have {sorted(have)[:12]})")
                return pq.read_table(path, columns=columns).to_pylist()
            return pq.read_table(path).to_pylist()
        except (OSError, ValueError) as e:
            if isinstance(e, SourceFormatError):
                raise
            raise SourceFormatError(f"{path.name}: unreadable parquet ({e})") from None
    if suf in (".tsv", ".csv"):
        text = read_bytes(path).decode("utf-8-sig")
        return list(csv.DictReader(io.StringIO(text, newline=""), delimiter="\t" if suf == ".tsv" else ","))
    if suf == ".jsonl":
        return read_jsonl(path, skip_torn=False)
    with open_text(path) as f:
        data = json.load(f)
    return data if isinstance(data, list) else [data]


def _need(row, keys, where) -> None:
    if not isinstance(row, dict):
        raise SourceFormatError(f"{where}: a row is a {type(row).__name__}, not an object")
    missing = [k for k in keys if k not in row]
    if missing:
        raise SourceFormatError(f"{where}: field(s) {missing} missing (have {sorted(row)[:12]})")


def litsearch(cache: Path) -> dict | None:
    """``{"queries": [{row, query, corpusids, query_set, specificity, quality}], "corpus": {corpusid:
    {title, abstract}}, "corpus_source": …}`` or None when absent."""
    qf = files(cache, "litsearch", "query")
    cf = files(cache, "litsearch", "corpus_clean")
    mf = files(cache, "litsearch_mteb")
    if not qf and not cf and not mf:
        return None
    if not qf or not (cf or mf):
        raise SourceFormatError(f"litsearch: need query/*.parquet and a corpus (corpus_clean/*.parquet or "
                                f"litsearch_mteb corpus) under {cache}")
    queries = []
    for p in qf:
        for r in rows(p, ["query", "corpusids", "query_set", "specificity", "quality"] if p.suffix == ".parquet" else None):
            _need(r, ("query", "corpusids"), f"litsearch {p.name}")
            queries.append({"row": len(queries), "query": " ".join(str(r["query"]).split()),
                            "corpusids": [int(x) for x in r["corpusids"]], "query_set": r.get("query_set"),
                            "specificity": r.get("specificity"), "quality": r.get("quality")})
    corpus = {}
    if cf:
        for p in cf:
            for r in rows(p, ["corpusid", "title", "abstract"] if p.suffix == ".parquet" else None):
                _need(r, ("corpusid", "title", "abstract"), f"litsearch {p.name}")
                corpus[int(r["corpusid"])] = {"title": r.get("title") or "", "abstract": r.get("abstract") or ""}
    else:
        for p in mf:
            for r in rows(p, ["_id", "title", "text"] if p.suffix == ".parquet" else None):
                _need(r, ("_id", "title", "text"), f"litsearch_mteb {p.name}")
                m = re.fullmatch(r"d?(\d+)", str(r["_id"]))
                if not m:
                    raise SourceFormatError(f"litsearch_mteb {p.name}: _id {r['_id']!r} is not d<corpusid>")
                corpus[int(m.group(1))] = {"title": r.get("title") or "", "abstract": r.get("text") or ""}
    return {"queries": queries, "corpus": corpus, "corpus_source": "corpus_clean" if cf else "mteb"}


def _qasper_paper(aid: str, paper: dict, where: str) -> list[dict]:
    out = []
    qas = paper.get("qas")
    if isinstance(qas, dict):  # Hugging Face columnar rows
        _need(qas, ("question", "question_id", "answers"), where)
        items = [{"question": q, "question_id": qi, "answers": a}
                 for q, qi, a in zip(qas["question"], qas["question_id"], qas["answers"])]
    elif isinstance(qas, list):
        items = qas
    else:
        raise SourceFormatError(f"{where}: paper {aid}: field 'qas' missing")
    for it in items:
        _need(it, ("question", "answers"), f"{where} paper {aid}")
        ev: list[str] = []
        ans = it["answers"]
        if isinstance(ans, dict) and "answer" in ans:  # HF: {answer: [...]}
            ans = [{"answer": a} for a in ans["answer"]]
        for a in ans or []:
            a = a.get("answer", a) if isinstance(a, dict) else {}
            for e in a.get("evidence") or []:
                if isinstance(e, str) and e.strip() and e not in ev:
                    ev.append(e)
        out.append({"arxiv_id": aid, "question_id": it.get("question_id") or f"{aid}#{len(out)}",
                    "question": " ".join(str(it["question"]).split()), "evidence": ev})
    return out


def qasper(cache: Path) -> list[dict] | None:
    fs = files(cache, "qasper")
    if not fs:
        return None
    out = []
    for p in fs:
        for r in rows(p, ["id", "qas"] if p.suffix == ".parquet" else None):
            if isinstance(r, dict) and "qas" not in r and r and all(isinstance(v, dict) for v in r.values()):
                for aid, paper in r.items():  # the release JSON: {arxiv_id: paper}
                    out += _qasper_paper(str(aid), paper, f"qasper {p.name}")
            else:
                _need(r, ("id", "qas"), f"qasper {p.name}")
                out += _qasper_paper(str(r["id"]), r, f"qasper {p.name}")
    return out


def qasa(cache: Path) -> list[dict] | None:
    """QASA test sets (GitHub release: one object keyed "0", "1", …) or normalised rows
    ``{arxiv_id, question, evidence: [str], question_id?}``. ``question_id`` = ``<paper_id>#<question_id>``."""
    fs = files(cache, "qasa")
    if not fs:
        return None
    out = []
    for p in fs:
        for r in rows(p):
            recs = list(r.values()) if isinstance(r, dict) and r and all(isinstance(v, dict) for v in r.values()) else [r]
            for x in recs:
                if "evidential_info" in x:
                    _need(x, ("arxiv_id", "question", "evidential_info"), f"qasa {p.name}")
                    ev = [e.get("context") for e in x["evidential_info"] or [] if isinstance(e, dict)]
                    qid = f"{x.get('paper_id') or x['arxiv_id']}#{x.get('question_id')}"
                else:
                    _need(x, ("arxiv_id", "question", "evidence"), f"qasa {p.name}")
                    ev = x["evidence"] if isinstance(x["evidence"], list) else [x["evidence"]]
                    qid = x.get("question_id") or f"qasa#{len(out)}"
                out.append({"arxiv_id": str(x["arxiv_id"]), "question_id": str(qid),
                            "question": " ".join(str(x["question"]).split()),
                            "evidence": [e for e in ev if isinstance(e, str) and e.strip()]})
    return out


def spiqa(cache: Path) -> list[dict] | None:
    """``[{arxiv_id, paper_key, question_id, question, reference, caption, content_type}]``."""
    fs = files(cache, "spiqa")
    if not fs:
        return None
    out = []
    for p in fs:
        for r in rows(p):
            if not isinstance(r, dict):
                raise SourceFormatError(f"spiqa {p.name}: not an object of papers")
            for key, paper in r.items():
                _need(paper, ("qa", "all_figures"), f"spiqa {p.name} paper {key}")
                m = _ARXIV.search(str(key))
                figs = paper["all_figures"] or {}
                for i, qa in enumerate(paper["qa"] or []):
                    _need(qa, ("question", "reference"), f"spiqa {p.name} paper {key}")
                    fig = figs.get(qa["reference"]) or {}
                    kind = str(fig.get("content_type") or fig.get("figure_type") or "")
                    out.append({"arxiv_id": m.group(1) if m else None, "paper_key": str(key),
                                "question_id": f"{key}#{i}", "question": " ".join(str(qa["question"]).split()),
                                "reference": qa["reference"], "caption": fig.get("caption") or "",
                                "content_type": "table" if "table" in kind.lower() else "figure"})
    return out


def probe_items(cache: Path, source: str) -> dict | None:
    """``{"arxiv_ids": set, "titles": set}`` found in a probe source's files (None when absent)."""
    fs = files(cache, source)
    if not fs:
        return None
    ids, titles = set(), set()
    cols = SOURCES.get(source, {}).get("columns")

    def walk(x, key=""):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, str(k).lower())
        elif isinstance(x, list):
            for v in x:
                walk(v, key)
        elif isinstance(x, str):
            ids.update(_ARXIV.findall(x))
            if "title" in key and len(x.split()) >= 3:
                titles.add(x)

    for p in fs:
        for r in rows(p, cols if p.suffix == ".parquet" else None):
            walk(r)
    return {"arxiv_ids": ids, "titles": titles}


# --- download (on request only) ------------------------------------------------------------------

class AuthDropRedirect(urllib.request.HTTPRedirectHandler):
    """Follows a redirect but drops ``Authorization`` when it leaves the host (the Hugging Face CDN
    gets no token)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urlsplit(newurl).hostname != urlsplit(req.full_url).hostname:
            for k in [k for k in new.headers if k.lower() == "authorization"]:
                del new.headers[k]
            new.unredirected_hdrs.pop("Authorization", None)
        return new


def _urllib_get(url: str, headers: dict) -> tuple[int, dict, bytes]:  # pragma: no cover - network
    import http.client
    import urllib.error
    req = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(AuthDropRedirect())
    try:
        try:
            with opener.open(req, timeout=300) as r:
                return r.status, dict(r.headers), r.read()
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers or {}), e.read() or b""
    except http.client.HTTPException as e:
        raise OSError(f"{type(e).__name__}: {e}") from e


def _get(url: str, transport, log, *, token: str | None = None) -> bytes:
    headers = {"User-Agent": "paperparse-findbench/1"}
    if token and url.startswith(HF + "/"):
        headers["Authorization"] = f"Bearer {token}"
    last = ""
    for attempt in range(RETRIES + 1):
        try:
            status, h, body = transport(url, headers)
        except OSError as e:
            status, h, body, last = None, {}, b"", f"{type(e).__name__}: {e}"
        if status == 200:
            return body
        if status is not None:
            last = f"HTTP {status}"
            if status in (401, 403):
                raise OSError(f"{url}: {last} (gated: set HF_TOKEN, or place the file by hand)")
            if status not in (408, 429) and status < 500:
                raise OSError(f"{url}: {last}")
        if attempt == RETRIES:
            break
        ra = (h or {}).get("Retry-After") or (h or {}).get("retry-after")
        try:
            wait = min(RETRY_AFTER_MAX, max(0.0, float(ra))) if ra is not None else min(60.0, 2.0 ** attempt)
        except ValueError:
            wait = min(60.0, 2.0 ** attempt)
        log(f"retry {url} in {wait:g} s ({last})")
        _sleep(wait)
    raise OSError(f"{url}: failed after {RETRIES + 1} attempts ({last})")


def fetch(source: str, cache: Path, transport=None, log=print) -> dict:
    """Download a source's files into ``<cache>/<source>/``; returns ``{file: sha256}``."""
    spec = SOURCES[source]
    get = transport or _urllib_get
    token = os.environ.get("HF_TOKEN", "").strip() or None
    d = guard_path(Path(cache) / source)
    if spec.get("urls"):
        targets = [(u.rsplit("/", 1)[1], u) for u in spec["urls"]]
    else:
        rev = quote(spec["revision"], safe="")
        listing = json.loads(_get(f"{HF}/api/datasets/{spec['repo']}/tree/{rev}?recursive=1", get, log, token=token))
        paths = sorted(e["path"] for e in listing if isinstance(e, dict) and e.get("type") == "file"
                       and Path(e["path"]).name.lower() not in _NEVER
                       and any(fnmatch.fnmatch(e["path"], pat) for pat in spec["patterns"]))
        if not paths:
            raise SourceFormatError(f"{source}: no file of {spec['repo']}@{spec['revision']} matches "
                                    f"{spec['patterns']}; check the card")
        targets = [(p, f"{HF}/datasets/{spec['repo']}/resolve/{rev}/{quote(p)}") for p in paths]
    if spec.get("note"):
        log(f"{source}: {spec['note']}")
    got = {}
    for rel, url in targets:
        out = guard_path(d / rel)
        out.parent.mkdir(parents=True, exist_ok=True)
        log(f"fetch {source}: {rel}")
        tmp = out.with_name(f".{out.name}.part")
        tmp.write_bytes(_get(url, get, log, token=token))
        tmp.replace(out)
        got[rel] = file_sha256(out)
    (d / "fetch.json").write_text(json.dumps({"source": source, "repo": spec.get("repo"),
                                              "revision": spec.get("revision"), "files": got},
                                             indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return got
