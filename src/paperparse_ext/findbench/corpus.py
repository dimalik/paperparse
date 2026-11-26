"""findbench v0 corpus (design §5.2): one version per open-fold work, parsed from recorded transcripts.

- ``select_pdfs``: from ``pairs.json``, the ``venue`` entry of each distinct ``paper`` if present,
  else ``arxiv``.
- ``guard_pdf``: the path must lie under ``folds/pdfs/`` and its sha256 must equal the listed one.
- ``build_corpus``: guard -> ``paperparse-chandra parse --from-raw`` (never the server) ->
  ``paperparse-corpus add --no-embed`` -> ``corpus.json`` (``findbench-corpus/1``).

Blind sets are never touched: only paths listed in the open fold file are accepted.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable

__all__ = ["CORPUS_SCHEMA", "FOLDS", "PAIRS", "RAW", "PARSES", "BENCH_CORPUS", "GuardError",
           "load_pairs", "select_pdfs", "guard_pdf", "sha256_file", "build_corpus", "corpus_manifest"]

CORPUS_SCHEMA = "findbench-corpus/1"
FOLDS = Path("/home/dimi/dev/paperparse-recovery/pkg114-work/folds")
PAIRS = FOLDS / "pairs.json"
RAW = Path("/home/dimi/dev/paperparse-recovery/pkg114-work/raw/chandra-2/folds")
PARSES = Path("/home/dimi/dev/paperparse-recovery/findbench/parses")
BENCH_CORPUS = Path("/home/dimi/dev/paperparse-recovery/findbench/corpus")
SRC = Path(__file__).resolve().parents[2]  # .../src

Runner = Callable[[list], "subprocess.CompletedProcess"]


class GuardError(Exception):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_pairs(path: Path = PAIRS) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["pairs"] if isinstance(data, dict) else data


def select_pdfs(pairs: list[dict]) -> list[dict]:
    """One entry per distinct ``paper``: venue if present, else arxiv; sorted by paper."""
    by: dict[str, dict] = {}
    for p in pairs:
        cur = by.get(p["paper"])
        if cur is None or (p["pdf"] == "venue" and cur["pdf"] != "venue"):
            by[p["paper"]] = p
    return [by[k] for k in sorted(by)]


def guard_pdf(entry: dict, folds: Path, allowed_sha: set[str]) -> Path:
    """The resolved PDF path of ``entry``; raises ``GuardError`` if it is outside ``folds/pdfs/``
    or its sha256 is not the listed one (or not listed at all)."""
    root = (Path(folds) / "pdfs").resolve()
    path = (Path(folds).parent / entry["path"]).resolve()  # paths in pairs.json start with folds/
    if root not in path.parents:
        raise GuardError(f"{entry.get('paper')}: {path} is not under {root}")
    if not path.is_file():
        raise GuardError(f"{entry.get('paper')}: {path} missing")
    sha = sha256_file(path)
    if sha != entry.get("sha256") or sha not in allowed_sha:
        raise GuardError(f"{entry.get('paper')}: sha256 {sha} does not match pairs.json")
    return path


def _py(module: str, args: list[str]) -> list[str]:
    return [sys.executable, "-m", module, *args]


def _run(cmd: list) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, env=env)


def corpus_manifest(corpus: Path, rows: list[dict]) -> dict:
    """``corpus.json`` content: per paper the parse facts joined with the indexed paper and counts."""
    from paperparse_ext.corpus.db import open_db
    Path(corpus).mkdir(parents=True, exist_ok=True)
    store = open_db(Path(corpus) / "corpus.sqlite")
    try:
        papers = []
        for r in rows:
            pid = r.get("paper_id")
            row = store.conn.execute("SELECT title, n_pages FROM paper WHERE paper_id = ?", (pid,)).fetchone() \
                if pid else None
            counts = {k: n for k, n in store.conn.execute(
                "SELECT kind, count(*) FROM chunk WHERE paper_id = ? GROUP BY kind ORDER BY kind", (pid,))} \
                if pid else {}
            papers.append({"work": r["work"], "version": r["version"], "pdf_sha256": r["pdf_sha256"],
                           "paper_id": pid, "title": row["title"] if row else None,
                           "n_pages": row["n_pages"] if row else None, "counts": counts,
                           "page_errors": r.get("page_errors") or [], "error": r.get("error")})
    finally:
        store.close()
    return {"schema": CORPUS_SCHEMA, "corpus": str(corpus), "n_papers": sum(1 for p in papers if p["paper_id"]),
            "papers": papers}


def _page_errors(doc: dict) -> list:
    out = []
    for i, p in enumerate(doc.get("pages") or []):
        if isinstance(p, dict) and (p.get("error") or p.get("errors")):
            out.append({"page": p.get("index", i), "error": p.get("error") or p.get("errors")})
    return out


def build_corpus(*, out: Path, pairs_path: Path = PAIRS, folds: Path = FOLDS, raw: Path = RAW,
                 parses: Path = PARSES, corpus: Path = BENCH_CORPUS, skip_parse: bool = False,
                 runner: Runner | None = None, entries: list[dict] | None = None, log=print) -> dict:
    """Build the bench corpus; writes ``<out>/corpus.json``. Per-paper failures are recorded in the
    manifest (``error``), never silently skipped."""
    run = runner or _run
    pairs = load_pairs(pairs_path)
    allowed = {p["sha256"] for p in pairs}
    chosen = entries if entries is not None else select_pdfs(pairs)
    rows: list[dict] = []
    dirs: list[Path] = []
    for e in chosen:
        row = {"work": e["paper"], "version": e["pdf"], "pdf_sha256": e.get("sha256"), "paper_id": None}
        rows.append(row)
        try:
            pdf = guard_pdf(e, folds, allowed)
            tdir = Path(raw) / e["paper"] / e["pdf"]
            if not tdir.is_dir():
                raise GuardError(f"{e['paper']}: transcript directory {tdir} missing")
            odir = Path(parses) / f"{e['paper']}-{e['pdf']}"
            js = odir / f"{e['pdf']}.json"
            if not skip_parse or not js.is_file():
                odir.parent.mkdir(parents=True, exist_ok=True)
                res = run(_py("paperparse_ext.chandra", ["parse", str(pdf), "-o", str(odir), "--from-raw", str(tdir)]))
                (odir.parent / f"{odir.name}.log").write_text((res.stdout or "") + (res.stderr or ""), encoding="utf-8")
                if not js.is_file():
                    raise GuardError(f"{e['paper']}: parse produced no JSON (exit {res.returncode})")
            doc = json.loads(js.read_text(encoding="utf-8"))
            row["paper_id"] = (doc.get("source") or {}).get("sha256", "")[:16] or None
            row["page_errors"] = _page_errors(doc)
            dirs.append(odir)
            log(f"parsed {e['paper']}/{e['pdf']}")
        except (GuardError, OSError, ValueError) as ex:
            row["error"] = str(ex)
            log(f"FAIL {ex}")
    if dirs:
        Path(corpus).mkdir(parents=True, exist_ok=True)
        res = run(_py("paperparse_ext.corpus", ["add", "--corpus", str(corpus), "--no-embed",
                                                *[str(d) for d in dirs]]))
        try:
            added = json.loads(res.stdout)
        except ValueError:
            added = {"added": [], "errors": [{"error": (res.stderr or "")[-2000:]}]}
        for err in added.get("errors") or []:
            log(f"add error: {err}")
            for r in rows:
                if r["paper_id"] and str(Path(parses) / f"{r['work']}-{r['version']}") == err.get("path"):
                    r["error"] = f"add: {err.get('error')}"
                    r["paper_id"] = None
    man = corpus_manifest(corpus, rows)
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "corpus.json").write_text(json.dumps(man, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return man
