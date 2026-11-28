"""Published query sets: loaders over ``bench/sets/cache/<source>/`` and an explicit download command.

The field names below are those listed in ``SOURCES.md`` (beside this file). They were written from
the dataset cards **as remembered, not checked in this run** (no network was allowed while it was
built); a file that lacks a field raises ``SourceFormatError`` naming the source, the file and the
field, so a card that differs stops the loader loudly instead of yielding nothing. The stage then
writes the set with ``n: 0, counts: false`` and the error in the manifest.

Accepted files per source (any of ``.jsonl``, ``.json``; ``.parquet`` when ``pyarrow`` is importable):

- ``litsearch``: ``query*`` rows ``{query, corpusids: [int], query_set?, specificity?, quality?}``;
  ``corpus_clean*`` rows ``{corpusid, title, abstract}``.
- ``qasper``: the release JSON (``{arxiv_id: {title, abstract, full_text: [{section_name, paragraphs}],
  qas: [{question, question_id, answers: [{answer: {evidence: [str], unanswerable}}]}]}}``) or the
  Hugging Face rows (``{id, qas: {question: [], question_id: [], answers: [{answer: [{evidence}]}]}}``).
- ``qasa``: normalised rows ``{arxiv_id, question, evidence: [str], question_id?}``.
- ``spiqa``: test-A JSON ``{paper: {qa: [{question, reference, answer?}], all_figures: {file: {caption,
  content_type?, figure_type?}}}}``; the arXiv id is read from the paper key.
- ``m3sciqa``, ``citeme``: any JSON / JSON lines; probes read arXiv ids (pattern) and ``*title*`` fields.

``fetch(source, cache, transport)``: lists the Hugging Face dataset repository (``/api/datasets/<repo>
/tree/main?recursive=1``), downloads the files matching the source's patterns over HTTPS (no key) and
records ``{file: sha256}`` in ``<cache>/<source>/fetch.json``. Only on request (``paperparse-findbench
sets fetch``); the stage itself never opens a socket.
"""

from __future__ import annotations

import fnmatch
import json
import re
from pathlib import Path

from .sets_common import SourceFormatError, file_sha256, guard_path, open_text, read_jsonl

__all__ = ["SOURCES", "files", "rows", "litsearch", "qasper", "qasa", "spiqa", "probe_items", "fetch", "present"]

SOURCES = {
    "litsearch": {"repo": "princeton-nlp/LitSearch", "patterns": ["query/*", "corpus_clean/*", "*query*.json*",
                                                                   "*corpus_clean*.json*"]},
    "qasper": {"repo": "allenai/qasper", "patterns": ["*.json", "*.jsonl", "*.parquet"]},
    "qasa": {"repo": None, "patterns": []},
    "spiqa": {"repo": "google/spiqa", "patterns": ["test-A/*.json"]},
    "m3sciqa": {"repo": "yale-nlp/M3SciQA", "patterns": ["*.json", "*.jsonl"]},
    "citeme": {"repo": "bethgelab/CiteME", "patterns": ["*.json", "*.jsonl", "*.csv"]},
}
_EXT = (".jsonl", ".json", ".parquet")
_ARXIV = re.compile(r"(?<![\d.])(\d{4}\.\d{4,5})(?:v\d+)?(?![\d])")


def present(cache: Path, source: str) -> bool:
    d = Path(cache) / source
    return d.is_dir() and any(p.suffix in _EXT for p in d.rglob("*") if p.is_file() and p.name != "fetch.json")


def files(cache: Path, source: str, stem: str | None = None) -> list[Path]:
    d = guard_path(Path(cache) / source)
    if not d.is_dir():
        return []
    out = []
    for p in sorted(d.rglob("*")):
        if not p.is_file() or p.suffix not in _EXT or p.name == "fetch.json":
            continue
        rel = str(p.relative_to(d)).lower()
        if stem is None or rel.startswith(stem) or f"/{stem}" in rel or Path(rel).name.startswith(stem):
            out.append(p)
    return out


def rows(path: Path) -> list:
    """Rows of one file: JSON lines, a JSON list, a JSON object (returned as one row) or parquet."""
    path = guard_path(path)
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError:
            raise SourceFormatError(f"{path}: reading parquet needs pyarrow (pip install pyarrow)") from None
        return pq.read_table(path).to_pylist()
    if path.suffix == ".jsonl":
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
    {title, abstract}}}`` or None when absent."""
    qf, cf = files(cache, "litsearch", "query"), files(cache, "litsearch", "corpus_clean")
    if not qf and not cf:
        return None
    if not qf or not cf:
        raise SourceFormatError(f"litsearch: need both query* and corpus_clean* files under {cache}/litsearch")
    queries = []
    for p in qf:
        for r in rows(p):
            _need(r, ("query", "corpusids"), f"litsearch {p.name}")
            queries.append({"row": len(queries), "query": " ".join(str(r["query"]).split()),
                            "corpusids": [int(x) for x in r["corpusids"]], "query_set": r.get("query_set"),
                            "specificity": r.get("specificity"), "quality": r.get("quality")})
    corpus = {}
    for p in cf:
        for r in rows(p):
            _need(r, ("corpusid", "title", "abstract"), f"litsearch {p.name}")
            corpus[int(r["corpusid"])] = {"title": r.get("title") or "", "abstract": r.get("abstract") or ""}
    return {"queries": queries, "corpus": corpus}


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
        for r in rows(p):
            if isinstance(r, dict) and "qas" not in r and all(isinstance(v, dict) for v in r.values()):
                for aid, paper in r.items():  # the release JSON: {arxiv_id: paper}
                    out += _qasper_paper(str(aid), paper, f"qasper {p.name}")
            else:
                _need(r, ("id", "qas"), f"qasper {p.name}")
                out += _qasper_paper(str(r["id"]), r, f"qasper {p.name}")
    return out


def qasa(cache: Path) -> list[dict] | None:
    fs = files(cache, "qasa")
    if not fs:
        return None
    out = []
    for p in fs:
        for r in rows(p):
            _need(r, ("arxiv_id", "question", "evidence"), f"qasa {p.name}")
            ev = r["evidence"] if isinstance(r["evidence"], list) else [r["evidence"]]
            out.append({"arxiv_id": str(r["arxiv_id"]), "question_id": r.get("question_id") or f"qasa#{len(out)}",
                        "question": " ".join(str(r["question"]).split()),
                        "evidence": [e for e in ev if isinstance(e, str) and e.strip()]})
    return out


def spiqa(cache: Path) -> list[dict] | None:
    """``[{arxiv_id, paper_key, question_id, question, reference, caption, content_type}]``."""
    fs = [p for p in files(cache, "spiqa") if "testa" in p.name.lower().replace("-", "").replace("_", "")]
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
        for r in rows(p):
            walk(r)
    return {"arxiv_ids": ids, "titles": titles}


# --- download (on request only) ------------------------------------------------------------------

HF = "https://huggingface.co"


def _urllib_get(url: str) -> bytes:  # pragma: no cover - network
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "paperparse-findbench/1"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def fetch(source: str, cache: Path, transport=None, log=print) -> dict:
    """Download a source's files into ``<cache>/<source>/``; returns ``{file: sha256}``."""
    spec = SOURCES[source]
    if not spec["repo"]:
        raise SourceFormatError(f"{source}: no download location; place normalised rows under {cache}/{source}/")
    get = transport or _urllib_get
    listing = json.loads(get(f"{HF}/api/datasets/{spec['repo']}/tree/main?recursive=1"))
    paths = sorted(e["path"] for e in listing if isinstance(e, dict) and e.get("type") == "file"
                   and any(fnmatch.fnmatch(e["path"], pat) for pat in spec["patterns"]))
    if not paths:
        raise SourceFormatError(f"{source}: no file of {spec['repo']} matches {spec['patterns']}; check the card")
    d = guard_path(Path(cache) / source)
    got = {}
    for rel in paths:
        out = d / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        log(f"fetch {spec['repo']}/{rel}")
        tmp = out.with_name(f".{out.name}.part")
        tmp.write_bytes(get(f"{HF}/datasets/{spec['repo']}/resolve/main/{rel}"))
        tmp.replace(out)
        got[rel] = file_sha256(out)
    (d / "fetch.json").write_text(json.dumps({"repo": spec["repo"], "files": got}, indent=1, sort_keys=True) + "\n",
                                  encoding="utf-8")
    return got
