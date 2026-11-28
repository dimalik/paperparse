"""Fixtures for the results layer (PKG-182): a fake facts answer built from the request's own grid lines,
an Italian/English results table, a meta record, and a facts record maker."""

from __future__ import annotations

import copy
import json
import re

from corpus_helpers import write_parse_dir
from enrich_helpers import make_enrich_doc

from paperparse_ext.corpus.bundle import add_paper
from paperparse_ext.enrich import prompt_facts as pf
from paperparse_ext.enrich import store
from paperparse_ext.enrich.tables import grid

_ROW = re.compile(r"^r(\d+)((?: \| c\d+: .*)*)$")
_CELL = re.compile(r" \| c(\d+): ")
_NUM = re.compile(r"^\**-?\d+(?:[.,]\d+)*\**$")
LANG_TABLE = "p001-b020"
PID_LANG = ("b2" * 32)[:16]
LANG_HTML = ("<table><tr><th>System</th><th>English</th><th>Italian</th></tr>"
             "<tr><td>Baseline</td><td>40.1</td><td>35.2</td></tr>"
             "<tr><td>GECToR</td><td>52.3</td><td>47.9</td></tr></table>")


def grid_lines(user: str) -> dict:
    """``{row: {col: text}}`` of the ``rN | cM: text`` lines of a facts request."""
    out: dict = {}
    for ln in user.split("\n"):
        m = _ROW.match(ln)
        if not m:
            continue
        r = int(m.group(1))
        parts = _CELL.split(ln[len(f"r{r}"):])
        cells = {}
        for i in range(1, len(parts) - 1, 2):
            cells[int(parts[i])] = parts[i + 1]
        out[r] = cells
    return out


def facts_answer(user: str, *, wrong_value: bool = False, extra: dict | None = None) -> dict:
    """Every numeric cell of a data row (a non-numeric first cell) as a correct tuple: row header = the first
    cell, column header = the lowest header above it, metric = that header (or the caption's metric)."""
    g = grid_lines(user)
    head = [r for r in sorted(g) if not any(_NUM.match(v.strip()) for v in g[r].values())]
    facts = []
    for r in sorted(g):
        if r in head:
            continue
        row = g[r]
        label = row.get(0, "")
        if not label or _NUM.match(label.strip()):
            continue
        for c, v in sorted(row.items()):
            if c == 0 or not _NUM.match(v.strip()):
                continue
            col = next((g[h][c] for h in reversed(head) if g[h].get(c, "").strip()), "")
            val = v.strip().strip("*")
            if wrong_value:
                val = str(round(float(val.replace(",", "")) + 7.7, 1))
            in_head = any(v.strip() == "F0.5" for h in head for v in g[h].values())
            # a metric named by the caption or mentions, unless it is another column's header (conflict rule)
            metric = "F0.5" if ("F0.5" in user and not in_head) else (col or "value")
            facts.append({"row": r, "col": c, "value": val, "metric": metric, "task": "", "dataset": "",
                          "language": "", "split": "", "system": label, "is_own": None, "row_header": label,
                          "col_header": col})
    if extra:
        facts.append(extra)
    return {"facts": facts}


def lang_doc(sha: str) -> dict:
    """The enrich fixture plus a table with English / Italian columns (caption: GEC F0.5)."""
    d = make_enrich_doc(sha)
    blocks = d["blocks"]
    at = next(i for i, b in enumerate(blocks) if b["id"] == "p001-b016") + 1

    def blk(bid, role, md, **extra):
        b = {"id": bid, "page": 1, "bbox": [10.0, 400.0, 200.0, 420.0], "label": role, "role": role, "order": 0,
             "text": md, "md": md, "html": "", "flags": []}
        b.update(extra)
        return b

    new = [blk("p001-b019", "table_caption", "Table 3: F0.5 of grammatical error correction systems per language."),
           blk(LANG_TABLE, "table_body", "| System | English | Italian |\n|---|---|---|\n| GECToR | 52.3 | 47.9 |",
               html=LANG_HTML, caption_id="p001-b019")]
    blocks[at:at] = new
    n = 0
    for b in blocks:
        if b["order"] is not None:
            b["order"] = n
            n += 1
    d["tables"].append({"id": LANG_TABLE, "page": 1, "bbox": new[1]["bbox"], "caption_id": "p001-b019",
                        "md": new[1]["md"], "html": LANG_HTML})
    return d


def add_doc(corpus, tmp_path, doc: dict, name: str):
    add_paper(corpus, write_parse_dir(tmp_path / name, doc=copy.deepcopy(doc)))


def dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def put_lang(corpus, task="grammatical error correction"):
    doc, _ = store.load_doc(corpus, PID_LANG)
    t = next(x for x in doc["tables"] if x["id"] == LANG_TABLE)
    g = grid(t)
    items = []
    for r, sysname in ((1, "Baseline"), (2, "GECToR")):
        for c, lang in ((1, "English"), (2, "Italian")):
            items.append({"row": r, "col": c, "value": g[r][c], "metric": "F0.5", "task": task, "dataset": "",
                          "language": "", "split": "", "system": sysname, "is_own": None, "row_header": sysname,
                          "col_header": lang})
    rec = pf.make_record(PID_LANG, pf.to_facts({"object_id": LANG_TABLE, "grid": g}, {"facts": items}),
                         pf.profile("m"), None)
    out = store.put(corpus, rec)
    assert out["stats"]["facts_grounded"] == 4
    return out
