"""Document-level metrics against gold.json (+ alignment) (DESIGN §16.6).

``document_metrics(doc, gold, alignment=None, *, tests=None) -> dict``. A metric
whose inputs are missing (no gold tables, no numbered equations, ...) is None.

`alignment` is the JSON object of ``alignment.<pdf_id>.json`` (a dict, or any
object with ``model_dump()``); ``fragments`` (element id -> list of location-or-null
per fragment) and ``captions`` / ``caption_labels`` are read: when given,
``order_concordance`` uses only the gold fragments that were located in this PDF,
``figure_recall`` uses the gold figures whose caption was located in this PDF, and the
table metrics match gold tables by the label as printed in this PDF.

* ``order_concordance``: the share of concordant pairs among the gold fragments found
  in the predicted flow (1.0 = same order as the gold, 0.0 = fully reversed). A pair
  (i, j), i before j in the gold, is concordant when fragment i starts strictly before
  fragment j in the prediction; ties count as discordant. Fragments whose squash form
  occurs more than once among the gold fragments or more than once in the predicted
  flow are excluded. ``order_n`` is the number of fragments used.
* ``table_cell_f1`` / ``table_adj_f1``: gold tables are matched one-to-one, once, to
  predicted tables by label (the printed label from ``caption_labels``, else the gold
  label; normalized), in document order among tables with the same label; both metrics
  come from the same matched pairs; an unmatched gold table scores 0.
  ``table_extra_pred`` = predicted tables left unmatched. Adjacency relations use
  ``tablegrid.neighbour`` (right and down).
* ``cite_link_precision`` / ``cite_link_recall``: gold citations and predicted mentions
  are matched one-to-one (each gold citation takes the first unused predicted mention
  starting 0..60 squash chars after its ``context_before``). Precision = correct links of
  matched mentions / all links of predicted resolved mentions (``ref_ids`` non-empty) in
  flow blocks, so spurious mentions lower it; recall = correct links / gold links.

No metric depends on a figure or table box (addendum P11, §27.2): ``figure_recall``
matches label + page only. `tests` is accepted for API stability and not read.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any

from rapidfuzz.distance import Levenshtein

from paperparse.bench.predview import PredView, lenient, lenient_eq, norm_label
from paperparse.bench.schema import BenchTest, GoldDoc
from paperparse.bench.score import _title_eq, eq_number, latex_sim
from paperparse.bench.tablegrid import build_grid, neighbour
from paperparse.model import Document, Table
from paperparse.textnorm import squash

__all__ = ["document_metrics", "count_inversions", "concordance", "MAX_TOKENS", "METRIC_KEYS"]

MAX_TOKENS = 60_000
_MATH = "￼"
_CITE = "￻"

METRIC_KEYS = (
    "text_sim", "order_concordance", "heading_f1", "heading_level_acc", "table_cell_f1",
    "table_adj_f1", "table_extra_pred", "footnote_recall", "ref_count_err", "ref_field_acc",
    "cite_link_precision", "cite_link_recall", "figure_recall", "equation_latex_sim",
)


def _f1(p: float, r: float) -> float:
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def _multiset_f1(pred: Counter[Any], gold: Counter[Any]) -> float | None:
    if not pred and not gold:
        return None
    tp = sum((pred & gold).values())
    np_, ng = sum(pred.values()), sum(gold.values())
    p = tp / np_ if np_ else 0.0
    r = tp / ng if ng else 0.0
    return _f1(p, r)


# ---------------------------------------------------------------- text

def _words(s: str) -> list[str]:
    return lenient(s).split()


def _text_sim(doc: Document, gold: GoldDoc) -> tuple[float | None, bool]:
    gold_parts = []
    for e in gold.elements:
        if e.kind == "caption":
            continue
        text = e.text.replace(_MATH, " ").replace(_CITE, "")
        if e.kind == "heading" and e.number:  # the PDF renders "3.1 Title"
            text = f"{e.number} {text}"
        gold_parts.append(text)
    g = _words(" ".join(gold_parts))
    p = _words(" ".join(b.text for b in doc.flow_blocks() if b.role != "reference_entry"))
    if not g:
        return None, False
    truncated = len(g) > MAX_TOKENS or len(p) > MAX_TOKENS
    g, p = g[:MAX_TOKENS], p[:MAX_TOKENS]
    return float(Levenshtein.normalized_similarity(g, p)), truncated


def count_inversions(xs: list[int]) -> int:
    """Number of pairs i<j with xs[i] > xs[j] (merge sort, O(n log n)); ties are not
    inversions."""
    def rec(a: list[int]) -> tuple[list[int], int]:
        if len(a) <= 1:
            return a, 0
        mid = len(a) // 2
        left, il = rec(a[:mid])
        right, ir = rec(a[mid:])
        merged: list[int] = []
        inv = il + ir
        i = j = 0
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                merged.append(left[i])
                i += 1
            else:
                merged.append(right[j])
                inv += len(left) - i
                j += 1
        merged.extend(left[i:])
        merged.extend(right[j:])
        return merged, inv
    return rec(xs)[1]


def concordance(xs: list[int]) -> float | None:
    """Share of pairs i<j with xs[i] < xs[j] (ties and inversions are discordant);
    None for fewer than two values."""
    n = len(xs)
    if n < 2:
        return None
    total = n * (n - 1) // 2
    ties = sum(c * (c - 1) // 2 for c in Counter(xs).values())
    return (total - count_inversions(xs) - ties) / total


def _located(alignment: Any) -> dict[str, list[Any]] | None:
    if alignment is None:
        return None
    if hasattr(alignment, "model_dump"):
        alignment = alignment.model_dump(mode="json")
    frags = alignment.get("fragments") if isinstance(alignment, dict) else None
    return frags if isinstance(frags, dict) else None


def _count(text: str, q: str) -> int:
    n, i = 0, text.find(q)
    while i >= 0:
        n += 1
        i = text.find(q, i + 1)
    return n


def _order_concordance(view: PredView, gold: GoldDoc,
                       alignment: Any) -> tuple[float | None, int]:
    located = _located(alignment)
    qs: list[str] = []
    for e in gold.elements:
        locs = located.get(e.id) if located is not None else None
        for k, frag in enumerate(e.fragments):
            if located is not None and (locs is None or k >= len(locs) or locs[k] is None):
                continue
            q = squash(frag)
            if q:
                qs.append(q)
    in_gold = Counter(squash(f) for e in gold.elements for f in e.fragments)
    pos: list[int] = []
    for q in qs:
        if in_gold[q] > 1 or _count(view.flow_squash, q) != 1:
            continue  # repeated in the gold, repeated in the prediction, or not found
        pos.append(view.flow_squash.find(q))
    return concordance(pos), len(pos)


# ---------------------------------------------------------------- headings

def _headings(doc: Document, gold: GoldDoc) -> tuple[float | None, float | None]:
    gold_h = [e for e in gold.elements if e.kind == "heading"]
    if not gold_h:
        return None, None
    pred = list(doc.sections)
    used: set[int] = set()
    matched = 0
    level_ok = 0
    for g in gold_h:
        title = g.section_path[-1] if g.section_path else g.text
        for i, s in enumerate(pred):
            if i not in used and (_title_eq(s.title, title) or _title_eq(s.title, g.text)):
                used.add(i)
                matched += 1
                level_ok += int(g.level is not None and s.level == g.level)
                break
    p = matched / len(pred) if pred else 0.0
    r = matched / len(gold_h)
    return _f1(p, r), (level_ok / matched if matched else None)


# ---------------------------------------------------------------- tables

def _adjacency(cells: list[Any]) -> Counter[tuple[str, str, str]]:
    """ICDAR-2013 adjacency relations: each non-empty cell with its ``tablegrid``
    neighbour to the right and below. An oversize table has no relations."""
    cells = list(cells)
    n_rows = max((c.r + max(1, c.rs) for c in cells), default=0)
    n_cols = max((c.c + max(1, c.cs) for c in cells), default=0)
    try:
        grid = build_grid(cells, n_rows, n_cols)
    except ValueError:
        return Counter()
    out: Counter[tuple[str, str, str]] = Counter()
    for c in cells:
        t = lenient(c.text)
        if not t:
            continue
        for direction in ("right", "down"):
            o = neighbour(grid, c, direction)
            if o is not None and lenient(o.text):
                out[(t, lenient(o.text), direction)] += 1
    return out


def _cell_bag(cells: Iterable[Any]) -> Counter[str]:
    return Counter(t for t in (lenient(c.text) for c in cells) if t)


def _caption_labels(alignment: Any) -> dict[str, str]:
    if alignment is None:
        return {}
    if hasattr(alignment, "model_dump"):
        alignment = alignment.model_dump(mode="json")
    labels = alignment.get("caption_labels") if isinstance(alignment, dict) else None
    return labels if isinstance(labels, dict) else {}


def _tables(doc: Document, gold: GoldDoc,
            alignment: Any = None) -> tuple[float | None, float | None, int]:
    """(table_cell_f1, table_adj_f1, table_extra_pred); see the module docstring."""
    labels = _caption_labels(alignment)
    by_label: dict[str, list[Table]] = {}
    for t in doc.tables:
        if t.label:
            by_label.setdefault(norm_label(t.label), []).append(t)
    used: set[int] = set()
    cell_scores: list[float] = []
    adj_scores: list[float] = []
    for g in gold.tables:
        key = norm_label(labels.get(g.id) or g.label)
        pred = next((p for p in by_label.get(key, []) if id(p) not in used), None)
        if pred is not None:
            used.add(id(pred))
        gc, ga = _cell_bag(g.cells), _adjacency(g.cells)
        if gc:
            cell_scores.append((_multiset_f1(_cell_bag(pred.cells), gc) or 0.0)
                               if pred is not None else 0.0)
        if ga:
            adj_scores.append((_multiset_f1(_adjacency(pred.cells), ga) or 0.0)
                              if pred is not None else 0.0)
    extra = len(doc.tables) - len(used)
    if not gold.tables:
        return None, None, extra
    mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
    return mean(cell_scores), mean(adj_scores), extra


# ---------------------------------------------------------------- footnotes, refs, cites

def _footnote_recall(doc: Document, gold: GoldDoc) -> float | None:
    if not gold.footnotes:
        return None
    pred = [squash(f.text) for f in doc.footnotes]
    pred += [s[len(squash(f.marker)):] for f, s in zip(doc.footnotes, pred)
             if f.marker and s.startswith(squash(f.marker))]
    hit = 0
    for g in gold.footnotes:
        want = squash(g.text)[:40]
        if want and any(p.startswith(want) for p in pred):
            hit += 1
    return hit / len(gold.footnotes)


def _match_refs(doc: Document, gold: GoldDoc) -> dict[str, str]:
    """gold ref id -> predicted ref id (title containment in raw, else raw prefix)."""
    out: dict[str, str] = {}
    pred = [(r.id, squash(r.raw)) for r in doc.references]
    taken: set[str] = set()
    for g in gold.references:
        q = squash(g.title) if g.title else ""
        if len(q) < 8:
            q = squash(g.raw)[:60]
        if not q:
            continue
        for pid, raw in pred:
            if pid not in taken and q in raw:
                out[g.id] = pid
                taken.add(pid)
                break
    return out


def _ref_field_acc(doc: Document, gold: GoldDoc, match: dict[str, str]) -> float | None:
    by_id = {r.id: r for r in doc.references}
    checked = correct = 0
    for g in gold.references:
        if g.fields_source == "none":
            continue
        r = by_id.get(match.get(g.id, ""))
        if g.title is not None:
            checked += 1
            correct += int(r is not None and r.fields.title is not None
                           and lenient(r.fields.title).rstrip(" .,") ==
                           lenient(g.title).rstrip(" .,"))
        if g.year is not None:
            checked += 1
            correct += int(r is not None and lenient_eq(r.fields.year, g.year))
        if g.first_author_surname is not None:
            checked += 1
            correct += int(r is not None and bool(r.fields.authors)
                           and lenient(g.first_author_surname) in lenient(r.fields.authors[0]))
    return correct / checked if checked else None


def _cite_links(view: PredView, gold: GoldDoc,
                match: dict[str, str]) -> tuple[float | None, float | None]:
    """Links (citation, reference). Each gold citation is matched to the first predicted
    mention, not yet used by another gold citation, starting 0..60 chars after one of
    its context_before hits (same block). A matched mention's links are its ref_ids
    mapped back to gold refs (unmappable ones are wrong). Precision is over the links
    of every predicted resolved mention in a flow block (matched or not)."""
    if not gold.citations:
        return None, None
    back = {pid: gid for gid, pid in match.items()}
    used: set[str] = set()
    gold_links = 0
    correct = 0
    for gc in gold.citations:
        want = set(gc.ref_ids)
        gold_links += len(want)
        mention = None
        for h in view.find(gc.context_before) if gc.context_before.strip() else []:
            for m in view.citations.get(h.end_block_id, []):
                if m.id not in used and 0 <= m.start - h.end_offset <= 60:
                    mention = m
                    break
            if mention is not None:
                break
        if mention is None:
            continue
        used.add(mention.id)
        got = {back.get(r, f"?{r}") for r in mention.ref_ids}
        correct += len(got & want)
    pred_links = sum(len(set(m.ref_ids)) for m in view.doc.citations
                     if m.ref_ids and m.block_id in view.flow_index)
    precision = correct / pred_links if pred_links else None
    recall = correct / gold_links if gold_links else None
    return precision, recall


# ---------------------------------------------------------------- figures, equations

def _figure_recall(doc: Document, gold: GoldDoc, alignment: Any) -> float | None:
    """Share of gold figures with a located caption (and a label) for which a predicted
    Figure with the same label exists on the caption's page. None without alignment
    captions or without such gold figures."""
    if alignment is None:
        return None
    if hasattr(alignment, "model_dump"):
        alignment = alignment.model_dump(mode="json")
    caps = alignment.get("captions") if isinstance(alignment, dict) else None
    if not isinstance(caps, dict):
        return None
    labels = alignment.get("caption_labels") or {}
    want: list[tuple[str, int]] = []
    for f in gold.figures:
        loc = caps.get(f.id)
        label = labels.get(f.id, f.label)
        if loc is None or not label.strip():
            continue
        want.append((norm_label(label), int(loc["page"])))
    if not want:
        return None
    have = {(norm_label(f.label), f.page) for f in doc.figures if f.label}
    return sum(1 for w in want if w in have) / len(want)


def _equations(doc: Document, gold: GoldDoc) -> float | None:
    numbered = [g for g in gold.equations if g.number]
    if not numbered:
        return None
    by_num: dict[str, list[Any]] = {}
    for e in doc.equations:
        if e.number:
            by_num.setdefault(eq_number(e.number), []).append(e)
    sims = [max((latex_sim(e.latex, g.latex) for e in by_num.get(eq_number(g.number), [])),
                default=0.0) for g in numbered]
    return sum(sims) / len(sims)


# ---------------------------------------------------------------- integrity, cost

def _integrity(doc: Document) -> dict[str, Any]:
    errors = [d for d in doc.diagnostics if d.severity == "error"]
    n_blocks = len(doc.blocks)
    ev = []
    if doc.insights is not None:
        ins = doc.insights
        claims = [c for c in (ins.tldr, ins.problem) if c is not None]
        claims += [*ins.contributions, *ins.methods, *ins.results, *ins.limitations]
        ev = [e for c in claims for e in c.evidence]
    return {
        "diag_errors": len(errors),
        "verify_errors": sum(1 for d in errors if d.stage == "verify"),
        "diag_warnings": sum(1 for d in doc.diagnostics if d.severity == "warn"),
        "unverified_block_share": (sum(1 for b in doc.blocks if not b.provenance.verified)
                                   / n_blocks if n_blocks else None),
        "insight_grounding_rate": (sum(1 for e in ev if e.grounded) / len(ev) if ev else None),
        "table_cells_grounded_rate": _table_cells_grounded_rate(doc),
    }


def _table_cells_grounded_rate(doc: Document) -> float | None:
    """Grounded cells / non-empty cells over the document's tables (None without any)."""
    cells = [c for t in doc.tables for c in t.cells if c.text.strip()]
    return sum(1 for c in cells if c.grounded) / len(cells) if cells else None


def _cost(doc: Document) -> dict[str, Any]:
    stats = doc.pipeline.llm_stats
    tot: dict[str, float] = {"calls": 0, "cached": 0, "attempts": 0, "failed_attempts": 0,
                             "prompt_tokens": 0, "completion_tokens": 0, "secs": 0.0}
    for st in stats.values():
        for k in tot:
            v = st.get(k)
            if isinstance(v, (int, float)):
                tot[k] += v
    wall = None
    for key in ("wall_secs", "total"):
        v = stats.get(key)
        if isinstance(v, dict) and isinstance(v.get("secs"), (int, float)):
            wall = float(v["secs"])
            break
    return {
        "wall_secs": wall,
        "llm_calls": int(tot["calls"]),
        "llm_cached": int(tot["cached"]),
        "llm_attempts": int(tot["attempts"]),
        "llm_failed_attempts": int(tot["failed_attempts"]),
        "prompt_tokens": int(tot["prompt_tokens"]),
        "completion_tokens": int(tot["completion_tokens"]),
        "llm_secs": round(float(tot["secs"]), 3),
    }


# ---------------------------------------------------------------- entry point

def document_metrics(doc: Document, gold: GoldDoc | None, alignment: Any = None, *,
                     tests: list[BenchTest] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {k: None for k in METRIC_KEYS}
    out["text_sim_truncated"] = False
    out["order_n"] = 0
    if gold is not None:
        view = PredView(doc)
        out["text_sim"], out["text_sim_truncated"] = _text_sim(doc, gold)
        out["order_concordance"], out["order_n"] = _order_concordance(view, gold, alignment)
        out["heading_f1"], out["heading_level_acc"] = _headings(doc, gold)
        out["table_cell_f1"], out["table_adj_f1"], out["table_extra_pred"] = _tables(
            doc, gold, alignment)
        out["footnote_recall"] = _footnote_recall(doc, gold)
        out["ref_count_err"] = abs(len(doc.references) - len(gold.references))
        match = _match_refs(doc, gold)
        out["ref_field_acc"] = _ref_field_acc(doc, gold, match)
        out["cite_link_precision"], out["cite_link_recall"] = _cite_links(view, gold, match)
        out["equation_latex_sim"] = _equations(doc, gold)
        out["figure_recall"] = _figure_recall(doc, gold, alignment)
    out.update(_integrity(doc))
    out.update(_cost(doc))
    return out

