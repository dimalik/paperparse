"""``find_results``: "results for task X on dataset or language Y" from the grounded result tuples
(PKG-20261127-182; design §6c), with table-row retrieval as the fallback.

Tuples path (``path: "tuples"``; only when a facts profile is current and is the one committed with the
tuple rows of ``enrich.sqlite`` — otherwise the rows path with ``tuples.unavailable``; only rows of
``source = 'facts'``, i.e. strictly grounded): the arguments are normalised with ``enrich.store.query_norm`` (aliases of
``enrich/aliases.json`` applied); every argument given is a condition and none is required (at least one of
task, metric, dataset, system must be given): ``n_task``, ``n_dataset``, ``n_metric`` (equal norms) and
``system`` (equal ``norm_term``). The task is optional because the model fills it only when the table, caption
or mention sentences state it (about 1 tuple in 5 on the fold smoke). ``language``: the tuple's ``n_language``
is the language, or the language's name (``LANGUAGES``, the ``language`` aliases) occurs as whole words in
the tuple's dataset, row header or column header — a bare code (``it``) counts there only as an upper-case
token (``IT``) or inside a pair (``en-it``, ``it→en``), since free text is full of short words.
Only grounded tuples are in the index (``enrich.prompt_facts.strict_ground``: the value is verbatim in its
cell, headers and names checked). Order: paper year descending (unknown last), then paper id, table,
row, column; ``k`` cuts the number of **tables**, and every matching tuple of a kept table is returned
(all systems — the caller ranks). Per tuple: value (verbatim), unit, metric, system, dataset, language,
split (model-written labels, checked against the table), ``label_source`` (``stated`` | ``inferred``:
task / language not found in the paper's text), paper id, title, arXiv id, year, page, table object id,
row, col, headers, quote (the cell as printed).

Rows path (``path: "rows"``): when no tuple matches (or there is no tuple table),
``corpus.search.search(target="table", lists=["row-bm25", "chunk-bm25"])`` with the arguments joined as
the query; each table hit carries its matching rows (its ``table_row`` support records). ``rows_too``
returns both. ``note`` is always present: the tuple table is incomplete, so no tuple is never evidence
that no result exists.
"""

from __future__ import annotations

import re
from pathlib import Path

__all__ = ["find_results", "LANGUAGES", "NOTE", "language_matches", "MAX_TUPLES"]

NOTE = "the tuple table is incomplete; absence is not evidence"
LABELS_NOTE = ("value, quote, row_labels and col_path are verbatim from the table; task, dataset, metric, system, "
               "language and split are model-written labels (local LLM, facts/v1) checked against the cell's own "
               "labels and the table's context; is_own is not verified; label_source 'inferred' = task or language "
               "not found in the paper's text")
MAX_TUPLES = 32_000
ROW_LISTS = ["row-bm25", "chunk-bm25"]
# ISO 639-1 code -> English name (languages common in NLP evaluation tables)
LANGUAGES = {
    "af": "afrikaans", "am": "amharic", "ar": "arabic", "az": "azerbaijani", "be": "belarusian", "bg": "bulgarian",
    "bn": "bengali", "bs": "bosnian", "ca": "catalan", "cs": "czech", "cy": "welsh", "da": "danish", "de": "german",
    "el": "greek", "en": "english", "es": "spanish", "et": "estonian", "eu": "basque", "fa": "persian",
    "fi": "finnish", "fr": "french", "ga": "irish", "gl": "galician", "gu": "gujarati", "ha": "hausa", "he": "hebrew",
    "hi": "hindi", "hr": "croatian", "hu": "hungarian", "hy": "armenian", "id": "indonesian", "ig": "igbo",
    "is": "icelandic", "it": "italian", "ja": "japanese", "jv": "javanese", "ka": "georgian", "kk": "kazakh",
    "km": "khmer", "kn": "kannada", "ko": "korean", "ky": "kyrgyz", "lt": "lithuanian", "lv": "latvian",
    "mk": "macedonian", "ml": "malayalam", "mn": "mongolian", "mr": "marathi", "ms": "malay", "mt": "maltese",
    "my": "burmese", "ne": "nepali", "nl": "dutch", "no": "norwegian", "pa": "punjabi", "pl": "polish",
    "ps": "pashto", "pt": "portuguese", "ro": "romanian", "ru": "russian", "si": "sinhala", "sk": "slovak",
    "sl": "slovenian", "so": "somali", "sq": "albanian", "sr": "serbian", "sv": "swedish", "sw": "swahili",
    "ta": "tamil", "te": "telugu", "th": "thai", "tl": "tagalog", "tr": "turkish", "uk": "ukrainian", "ur": "urdu",
    "uz": "uzbek", "vi": "vietnamese", "wo": "wolof", "xh": "xhosa", "yo": "yoruba", "zh": "chinese", "zu": "zulu"}
_NAME_TO_CODE = {v: k for k, v in LANGUAGES.items()}
_CODE_RE = re.compile(r"^[a-z]{2,3}$")


def _pad(s: str) -> str:
    return f" {s} "


def _lang_terms(value: str, aliases: dict) -> tuple[set, set]:
    """``(names, codes)`` the user's language stands for (normalised names, lower-case codes)."""
    from ..enrich.schema import norm_term
    v = (value or "").strip()
    la = aliases.get("language") or {}
    names, codes = set(), set()
    if _CODE_RE.match(v):
        codes.add(v)
    else:
        n = norm_term(v)
        if n:
            names.add(n)
            if _CODE_RE.match(n) and n in LANGUAGES:  # "IT", "De"
                codes.add(n)
    for _ in range(2):  # close over the map and the aliases (name <-> code)
        for c in list(codes):
            if c in LANGUAGES:
                names.add(LANGUAGES[c])
        for n in list(names):
            if n in _NAME_TO_CODE:
                codes.add(_NAME_TO_CODE[n])
        for a, b in la.items():
            if a in names or a in codes or b in names or b in codes:
                for x in (a, b):
                    (codes if _CODE_RE.match(x) else names).add(x)
    return names, codes


def _code_in(text: str, code: str) -> bool:
    if not text:
        return False
    if re.search(rf"(?<![A-Za-z]){re.escape(code.upper())}(?![A-Za-z])", text):
        return True
    return bool(re.search(rf"(?i)(?<![a-z])(?:[a-z]{{2,3}}\s*(?:-|→|->|>|/|2)\s*{code}|{code}\s*(?:-|→|->|>|/|2)\s*"
                          rf"[a-z]{{2,3}})(?![a-z])", text))


def language_matches(fact: dict, names: set, codes: set) -> bool:
    from ..enrich.schema import norm_term
    nl = fact.get("n_language") or ""
    if nl and (nl in names or nl in codes):
        return True
    for k in ("dataset", "row_header", "col_header"):
        t = fact.get(k) or ""
        hay = _pad(norm_term(t))
        if any(_pad(n) in hay for n in names if n):
            return True
        if any(_code_in(t, c) for c in codes):
            return True
    return False


def _store(corpus: Path, store):
    if store is not None:
        return store, False
    from .bundle import db_path
    from .db import open_db
    from .read import release_tiers
    rel, present = release_tiers(Path(corpus))
    p = db_path(Path(corpus))
    if not p.is_file() or (rel is not None and "T2" not in present):  # a release copy without a verified T2
        return None, False
    return open_db(p), True


def _paper_info(corpus: Path, store, pids: list[str]) -> dict:
    """``{paper_id: {title, arxiv_id, year}}`` from the index (else the bundle's title)."""
    out = {p: {"title": None, "arxiv_id": None, "year": None} for p in pids}
    if store is not None:
        try:
            for p, rec in store.paper_records(pids).items():
                out[p]["title"] = rec.get("title")
            for p, a in store.paper_attrs(pids).items():
                out[p].update(arxiv_id=a.get("arxiv_id"), year=a.get("year"))
        except Exception:  # noqa: BLE001 - an index without these tables: titles from the bundles
            pass
    from ..enrich.prompt_facts import title_of
    from ..enrich.store import load_doc
    for p, d in out.items():
        if d["title"] is None:
            try:
                d["title"] = title_of(load_doc(corpus, p)[0]) or None
            except Exception:  # noqa: BLE001
                pass
    return out


def _fact_out(f: dict, info: dict) -> dict:
    return {"value": f["value"], "unit": f.get("unit"), "metric": f.get("metric"), "system": f.get("system"),
            "dataset": f.get("dataset"), "language": f.get("language"), "split": f.get("split"),
            "task": f.get("task"), "label_source": f.get("label_source"), "is_own": f.get("is_own"),
            "is_own_status": "unverified",
            "paper_id": f["paper_id"], "title": info.get("title"), "arxiv_id": info.get("arxiv_id"),
            "year": info.get("year"), "page": f.get("page"), "table_id": f.get("object_id"), "row": f.get("row"),
            "col": f.get("col"), "row_header": f.get("row_header"), "col_header": f.get("col_header"),
            "row_labels": f.get("row_labels"), "col_path": f.get("col_path"),
            "quote": f.get("quote"), "fact_id": f["fact_id"]}


_LIGHT = "fact_id, paper_id, object_id, row, col, n_language, dataset, row_header, col_header"


def _tuples(corpus: Path, store, *, task, dataset, language, metric, system, k) -> tuple[list[dict], dict]:
    """Two steps: the matching tuples' light columns (SQL filters on task, dataset, metric, system; the
    language in Python) choose the tables (newest paper first); then every matching tuple of those tables."""
    from ..enrich.schema import norm_term
    from ..enrich.store import (FACT_SOURCE_FACTS, current_facts_profile, db_facts_profile, facts_matching,
                                load_aliases, query_norm)
    aliases = load_aliases(corpus)
    q = {"task": query_norm(aliases, "task", task) if task else None,
         "dataset": query_norm(aliases, "dataset", dataset) if dataset else None,
         "metric": query_norm(aliases, "metric", metric) if metric else None,
         "system": query_norm(aliases, "system", system) if system else None}
    curf, dbf = current_facts_profile(corpus), db_facts_profile(corpus)
    info = {"normalised": dict(q), "facts_profile": curf}
    if not curf or dbf != curf:  # B4: only the strict tuples of the committed facts profile
        info["unavailable"] = ("no result tuples (no facts profile is current)" if not curf else
                               f"the tuple table belongs to {dbf!r}, not the current facts profile {curf!r}")
        return [], info
    light = facts_matching(corpus, n_task=q["task"], n_dataset=q["dataset"], n_metric=q["metric"],
                           n_system=q["system"], source=FACT_SOURCE_FACTS, columns=_LIGHT, limit=MAX_TUPLES)
    if light is None:
        info["unavailable"] = "no enrich.sqlite (no result tuples)"
        return [], info
    info["capped"] = len(light) >= MAX_TUPLES
    if language:
        names, codes = _lang_terms(language, aliases)
        info["normalised"]["language"] = {"names": sorted(names), "codes": sorted(codes)}
        light = [f for f in light if language_matches(f, names, codes)]
    pids = sorted({f["paper_id"] for f in light})
    pinfo = _paper_info(corpus, store, pids)

    def tkey(t):
        y = pinfo[t[0]].get("year")
        return (-(y if isinstance(y, int) else -10 ** 6), t[0], t[1] or "")

    tables = sorted({(f["paper_id"], f.get("object_id")) for f in light}, key=tkey)
    keep = tables[:k]
    ids = {f["fact_id"] for f in light if (f["paper_id"], f.get("object_id")) in set(keep)}
    full = facts_matching(corpus, n_task=q["task"], n_dataset=q["dataset"], n_metric=q["metric"],
                          n_system=q["system"], source=FACT_SOURCE_FACTS, tables=keep) or []
    rows = [f for f in full if f["fact_id"] in ids]
    order = {t: i for i, t in enumerate(keep)}
    rows.sort(key=lambda f: (order[(f["paper_id"], f.get("object_id"))],
                             f.get("row") if f.get("row") is not None else -1,
                             f.get("col") if f.get("col") is not None else -1, f["fact_id"]))
    out = [_fact_out(f, pinfo[f["paper_id"]]) for f in rows]
    info["tables_matched"] = len(tables)
    return out, info


def _rows(corpus: Path, store, query: str, k: int) -> dict:
    """Table hits of the fallback with their matching rows."""
    if store is None:
        return {"query": query, "hits": [], "degraded": ["no corpus.sqlite: table rows unavailable"]}
    from .search import search
    try:
        res = search(store, query, target="table", lists=list(ROW_LISTS), mode="bm25", k=min(k, 25))
    except ValueError as e:  # e.g. no searchable words
        return {"query": query, "lists": list(ROW_LISTS), "hits": [], "degraded": [f"table rows: {e}"]}
    sup = sorted({c for h in res.get("hits") or [] for c in h.get("support") or []})
    recs = store.get_chunks(sup) if sup else {}
    hits = []
    for h in res.get("hits") or []:
        rows = []
        for c in h.get("support") or []:
            r = recs.get(c)
            if r and r.get("kind") == "table_row":
                meta = r.get("meta") or {}
                rows.append({"chunk_id": c, "row": meta.get("row"), "text": r.get("body")})
        hits.append({"paper_id": h["paper_id"], "title": h.get("title"), "table_id": h.get("table_id"),
                     "page": h.get("page"), "score": h.get("score"), "text": h.get("text"),
                     "truncated": h.get("truncated"), "rows": rows, "chunk_id": h.get("chunk_id")})
    out = {"query": query, "lists": list(ROW_LISTS), "mode": res.get("mode"), "hits": hits}
    if res.get("degraded"):
        out["degraded"] = res["degraded"]
    return out


def find_results(corpus, *, task: str | None = None, dataset: str | None = None, language: str | None = None,
                 metric: str | None = None, system: str | None = None, k: int = 20, rows_too: bool = False,
                 store=None, results: str = "tuples") -> dict:
    """See the module notes. ``k``: tables (1–100). ``store``: an open corpus store (default: the corpus's
    ``corpus.sqlite``, opened and closed here). ``ValueError`` without any of task, metric, dataset, system."""
    task, dataset, language, metric, system = (x.strip() if isinstance(x, str) and x.strip() else None
                                               for x in (task, dataset, language, metric, system))
    if not (task or metric or dataset or system):
        raise ValueError("give at least one of task, metric, dataset, system")
    k = max(1, min(100, int(k)))
    corpus = Path(corpus)
    st, opened = _store(corpus, store)
    try:
        if results not in ("tuples", "rows"):
            raise ValueError(f"results must be tuples or rows, not {results!r}")
        if results == "rows":
            facts, info = [], {"skipped": "results = rows (release default or --results rows)"}
        else:
            facts, info = _tuples(corpus, st, task=task, dataset=dataset, language=language, metric=metric,
                                  system=system, k=k)
        args = {"task": task, "dataset": dataset, "language": language, "metric": metric, "system": system, "k": k}
        note = NOTE + ("; the candidate tuples were capped at 32 000: narrow the query (more arguments)"
                       if info.get("capped") else "")
        out: dict = {"path": "tuples" if facts else "rows", "args": args, "note": note, "results": results}
        if facts:
            out.update(facts=facts, n=len(facts), n_tables=len({(f["paper_id"], f["table_id"]) for f in facts}),
                       labels_note=LABELS_NOTE)
        else:
            out.update(facts=[], n=0)
        out["tuples"] = info
        if not facts or rows_too:
            lang = language
            if language and _CODE_RE.match(language.strip()) and language.strip() in LANGUAGES:
                lang = f"{language} {LANGUAGES[language.strip()]}"
            q = " ".join(x for x in (task, dataset, lang, metric, system) if x)
            out["rows"] = _rows(corpus, st, q, k)
        return out
    finally:
        if opened:
            st.close()
