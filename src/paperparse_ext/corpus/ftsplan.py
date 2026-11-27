"""Lexical query planning and BM25 re-scoring (PKG-20261127-172). No SQL here (that is ``db.py``).

**Tokens.** ``query_tokens`` is today's ``fts_query`` rule: lower case, ``\\w+``, keep tokens longer
than one character or made of digits, de-duplicated in query order. A database built with the
tokenizer ``… tokenchars '-_'`` keeps ``-`` inside words, so its query rule is ``[\\w-]+``.

**Planner.** FTS5 evaluates ``a OR b OR c ORDER BY bm25(...) LIMIT n`` by scoring every row that
matches any term (no early termination). ``plan`` bounds that work: tokens unknown to the vocabulary
are dropped; the rest, sorted by document frequency (ascending, ties by token), are kept while the
summed frequencies stay within ``budget``; the first ``min_terms`` are always kept; a token in more
than ``max_df_share`` of the records is dropped unless fewer than ``min_terms`` would remain.
Deterministic. The kept tokens are written in query order, so a plan that drops nothing gives the
same FTS expression (and the same scores) as the unplanned query.

**Re-scoring.** FTS5's built-in ``bm25()`` takes one weight per declared column (UNINDEXED columns
included) but hard-codes ``k1 = 1.2`` and ``b = 0.75`` (``fts5_aux.c``; there is no SQL option to
change them). Other values are measured by ``rescore``: the BM25 of FTS5 recomputed in Python over
the top lexical candidates, with FTS5's document frequencies (``fts5vocab``), FTS5's IDF
(``log((N - n + 0.5) / (n + 0.5))``, at least 1e-6), per-column weighted term frequencies counted
with the token rule above, and row lengths from ``chunk_len`` (same rule, stored at load time).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

__all__ = ["DEFAULT_TOKENIZER", "TOKENIZERS", "BM25_K1", "BM25_B", "DEFAULT_WEIGHTS", "WEIGHT_COLUMNS",
           "DEFAULT_BUDGET", "DEFAULT_MAX_DF", "DEFAULT_MIN_TERMS", "PLANNER_MIN_RECORDS", "RESCORE_DEPTH",
           "token_re", "tokens", "query_tokens", "fts_string", "Plan", "plan", "idf", "bm25_score", "rescore"]

DEFAULT_TOKENIZER = "unicode61 remove_diacritics 2"
TOKENIZERS = (DEFAULT_TOKENIZER, "porter unicode61 remove_diacritics 2",
              "unicode61 remove_diacritics 2 tokenchars '-_'")
BM25_K1, BM25_B = 1.2, 0.75  # FTS5's built-in constants
WEIGHT_COLUMNS = ("title", "path", "body", "context")
DEFAULT_WEIGHTS = {"title": 2.0, "path": 2.0, "body": 1.0, "context": 1.0}  # = header 2x, body 1x
DEFAULT_BUDGET = 400_000
DEFAULT_MAX_DF = 0.20
DEFAULT_MIN_TERMS = 2
PLANNER_MIN_RECORDS = 200_000  # planner="auto" is on from this many records
RESCORE_DEPTH = 1000

_WORD = re.compile(r"\w+")
_WORD_DASH = re.compile(r"[\w-]+")


def token_re(tokenizer: str | None = None) -> re.Pattern:
    return _WORD_DASH if tokenizer and "tokenchars" in tokenizer and "-" in tokenizer.split("tokenchars", 1)[1] \
        else _WORD


def tokens(text: str, tokenizer: str | None = None) -> list[str]:
    """Every token of ``text`` under the query rule (no length filter): used for lengths and counts."""
    return token_re(tokenizer).findall((text or "").lower())


def query_tokens(query: str, tokenizer: str | None = None) -> list[str]:
    toks = [t for t in tokens(query, tokenizer) if len(t) > 1 or t.isdigit()]
    return list(dict.fromkeys(toks))


def fts_string(toks: list[str]) -> str:
    return " OR ".join(f'"{t}"' for t in toks)


@dataclass
class Plan:
    kept: list[str] = field(default_factory=list)
    dropped: list[dict] = field(default_factory=list)
    postings: int = 0
    fts: str = ""

    def as_dict(self) -> dict:
        return {"kept": list(self.kept), "dropped": [dict(d) for d in self.dropped], "postings": self.postings,
                "fts": self.fts}


def plan(query: str, term_stats: dict, n_docs: int, *, budget: int = DEFAULT_BUDGET,
         max_df_share: float = DEFAULT_MAX_DF, min_terms: int = DEFAULT_MIN_TERMS,
         tokenizer: str | None = None) -> Plan:
    """``term_stats``: ``{token: doc}`` (records containing the token); tokens absent are unknown."""
    toks = query_tokens(query, tokenizer)
    dropped: list[dict] = []
    known = []
    for t in toks:
        d = term_stats.get(t)
        if d is None or d <= 0:
            dropped.append({"term": t, "doc": 0, "why": "unknown"})
        else:
            known.append((int(d), t))
    known.sort()
    cap = max_df_share * n_docs
    keep: set[str] = set()
    running = 0
    for d, t in known:
        if len(keep) < min_terms:
            keep.add(t)
            running += d
        elif d > cap:
            dropped.append({"term": t, "doc": d, "why": "max_df"})
        elif running + d > budget:
            dropped.append({"term": t, "doc": d, "why": "budget"})
        else:
            keep.add(t)
            running += d
    kept = [t for t in toks if t in keep]
    return Plan(kept=kept, dropped=dropped, postings=running, fts=fts_string(kept) if kept else "")


def idf(n_docs: int, n_t: int) -> float:
    """FTS5's IDF: ``log((N - n + 0.5) / (n + 0.5))``, at least 1e-6."""
    v = math.log((n_docs - n_t + 0.5) / (n_t + 0.5))
    return v if v > 0 else 1e-6


def bm25_score(freqs: dict, length: float, idfs: dict, avgdl: float, k1: float, b: float) -> float:
    """``sum_t idf(t) * f(t) * (k1 + 1) / (f(t) + k1 * (1 - b + b * D / avgdl))`` (higher = better);
    ``freqs`` are weighted term frequencies of one row, ``length`` its token count ``D``."""
    norm = k1 * (1.0 - b + b * (length / avgdl if avgdl > 0 else 0.0))
    s = 0.0
    for t, w in idfs.items():
        f = freqs.get(t, 0.0)
        if f:
            s += w * (f * (k1 + 1.0)) / (f + norm)
    return s


def rescore(rows: list[dict], terms: list[str], term_stats: dict, n_docs: int, avgdl: float, *, k1: float,
            b: float, weights: dict, tokenizer: str | None = None) -> list[dict]:
    """Re-score candidate rows. Each row carries ``_fts`` = ``{column: indexed text}`` and ``_len`` =
    ``{column: token count}`` (from ``chunk_len``; counted here when missing). Returns new row dicts,
    best first (ties by ``chunk_id``), with ``bm25`` = minus the new score (lower = better, as FTS5)."""
    idfs = {t: idf(n_docs, int(term_stats[t])) for t in terms if term_stats.get(t)}
    out = []
    for r in rows:
        cols = r.get("_fts") or {}
        lens = r.get("_len") or {}
        freqs: dict[str, float] = {}
        length = 0
        for col, text in cols.items():
            toks = tokens(text, tokenizer)
            n = lens.get(col)
            length += n if n is not None else len(toks)
            w = float(weights.get(col, 1.0))
            if not w:
                continue
            for t in toks:
                if t in idfs:
                    freqs[t] = freqs.get(t, 0.0) + w
        s = bm25_score(freqs, length, idfs, avgdl, k1, b)
        out.append({**r, "bm25": -s})
    out.sort(key=lambda r: (r["bm25"], r["chunk_id"]))
    return out
