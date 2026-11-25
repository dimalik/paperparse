"""Pooled judging (design §5.5 step 3): pool the top hits of every variant, grade them with local Qwen.

- ``pool``: per query, the union of the top ``depth`` hits of all run files plus the gold chunks,
  minus pairs already judged.
- ``judge``: one Qwen call per pair (thinking off, JSON schema ``{"grade": 0|1|2}``), appended to
  the judgments file; resumable. Writes ``flags.tsv`` beside it: gold graded 0 (suspect gold) and
  non-gold graded 2 at rank 1 (probable second answer).
- ``sample_agreement``: a seeded sheet of judged pairs with an empty ``human_grade`` column.
"""

from __future__ import annotations

import hashlib
import json
import random
import urllib.request
from pathlib import Path
from typing import Callable, Sequence

__all__ = ["JUDGE_PROMPT", "JUDGE_SCHEMA", "QWEN_URL", "load_runs", "load_judgments", "judge_query",
           "build_pool", "judge_pool", "write_flags", "sample_agreement", "read_agreement", "http_transport"]

QWEN_URL = "http://localhost:9931/v1/chat/completions"
BODY_CHARS = 1500
SHEET_CHARS = 600
JUDGE_SCHEMA = {"type": "object", "properties": {"grade": {"type": "integer", "enum": [0, 1, 2]}},
                "required": ["grade"], "additionalProperties": False}
JUDGE_PROMPT = """You judge search results for a researcher who searches their own library of academic papers.

Request:
{query}

Record (from a paper; the first line names the paper and the section):
{header}
{body}

Grade the record against the request:
2 = the record answers the request (it is what the researcher is looking for);
1 = same topic, useful context, but it does not answer the request;
0 = not relevant.

Answer with JSON only: {{"grade": 0}}, {{"grade": 1}} or {{"grade": 2}}.
"""

Transport = Callable[[dict], dict]


def http_transport(body: dict, url: str = QWEN_URL, timeout: float = 120) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def load_runs(runs: Path) -> dict[str, dict[str, dict]]:
    """``{variant: {qid: run line}}`` from ``<runs>/*.jsonl`` (not judgments/pool files)."""
    out: dict[str, dict[str, dict]] = {}
    for p in sorted(Path(runs).glob("*.jsonl")):
        for line in _jsonl(p):
            if "variant" in line and "hits" in line:
                out.setdefault(line["variant"], {})[line["qid"]] = line
    return out


def load_judgments(path: Path | None) -> dict[str, dict[str, int]]:
    """``{qid: {chunk_id: grade}}``; the last line of a pair wins."""
    out: dict[str, dict[str, int]] = {}
    for j in _jsonl(path) if path else []:
        out.setdefault(j["qid"], {})[j["chunk_id"]] = int(j["grade"])
    return out


def judge_query(q: dict) -> str:
    """The text the judge sees: the query, for T8 the ``oracle`` variant."""
    if q.get("type") == "T8":
        return (q.get("variants") or {}).get("oracle") or q.get("query") or ""
    return q.get("query") or ""


def build_pool(runs: Path, queries: Sequence[dict], *, depth: int = 5, judgments: Path | None = None) -> list[dict]:
    judged = load_judgments(judgments)
    by_variant = load_runs(runs)
    rows: list[dict] = []
    for q in sorted((q for q in queries if q.get("status") != "dropped"), key=lambda q: q["qid"]):
        qid = q["qid"]
        cand: dict[str, dict] = {}
        for vname in sorted(by_variant):
            line = by_variant[vname].get(qid)
            if not line:
                continue
            for h in line["hits"][:depth]:
                c = cand.setdefault(h["chunk_id"], {"best_rank": h["rank"], "variants": []})
                c["best_rank"] = min(c["best_rank"], h["rank"])
                c["variants"].append(vname)
        gold = list((q.get("gold") or {}).get("chunk_ids") or [])
        for cid in gold:
            cand.setdefault(cid, {"best_rank": None, "variants": []})
        for cid, c in cand.items():
            if cid in judged.get(qid, {}):
                continue
            rows.append({"qid": qid, "type": q.get("type"), "query": judge_query(q), "chunk_id": cid,
                         "gold": cid in gold, "best_rank": c["best_rank"], "variants": c["variants"]})
    return rows


def _body(prompt: str) -> dict:
    return {"messages": [{"role": "user", "content": prompt}], "max_tokens": 32, "temperature": 0.0,
            "top_p": 0.95, "top_k": 20, "seed": 0, "cache_prompt": False, "reasoning_format": "deepseek",
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": JUDGE_SCHEMA}}}


def _grade(resp: dict) -> int:
    content = resp["choices"][0]["message"]["content"]
    g = json.loads(content)["grade"]
    if g not in (0, 1, 2):
        raise ValueError(f"grade out of range: {g!r}")
    return int(g)


def judge_pool(pool: Sequence[dict], store, out: Path, *, max_pairs: int = 2000,
               transport: Transport | None = None, prompt: str = JUDGE_PROMPT, judge: str = "qwen-local",
               log=None) -> dict:
    """Grade unjudged pool pairs; append to ``out``; write ``flags.tsv`` beside it."""
    send = transport or http_transport
    out = Path(out)
    done = {(j["qid"], j["chunk_id"]) for j in _jsonl(out)}
    n_new = n_err = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    for row in pool:
        key = (row["qid"], row["chunk_id"])
        if key in done:
            continue
        if n_new >= max_pairs:
            break
        c = store.get_chunk(row["chunk_id"])
        if c is None:
            n_err += 1
            continue
        text = prompt.format(query=row["query"], header=c.get("header") or "", body=(c.get("body") or "")[:BODY_CHARS])
        try:
            grade = _grade(send(_body(text)))
        except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
            n_err += 1
            if log:
                log(f"judge failed for {key}: {type(e).__name__}: {e}")
            continue
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"qid": row["qid"], "chunk_id": row["chunk_id"], "grade": grade, "judge": judge,
                                "prompt_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                                "gold": bool(row.get("gold")), "best_rank": row.get("best_rank"),
                                "query": row["query"]}, ensure_ascii=False) + "\n")
        done.add(key)
        n_new += 1
    flags = write_flags(out, out.parent / "flags.tsv")
    return {"judged": n_new, "errors": n_err, "flags": flags}


def _tsv(s) -> str:
    return " ".join(str("" if s is None else s).split())


def write_flags(judgments: Path, path: Path) -> int:
    """Gold graded 0 (suspect gold) and non-gold graded 2 at best rank 1 (probable second answer).
    Gold / rank come from the judgment lines (copied from the pool); the last line of a pair wins."""
    last: dict[tuple, dict] = {}
    for j in _jsonl(judgments):
        last[(j["qid"], j["chunk_id"])] = j
    rows = []
    for j in last.values():
        if j.get("gold") and int(j["grade"]) == 0:
            rows.append(("suspect_gold", j))
        elif not j.get("gold") and int(j["grade"]) == 2 and j.get("best_rank") == 1:
            rows.append(("second_answer", j))
    with Path(path).open("w", encoding="utf-8") as f:
        f.write("flag\tqid\tchunk_id\tgrade\tbest_rank\tquery\n")
        for flag, j in rows:
            f.write(f"{flag}\t{j['qid']}\t{j['chunk_id']}\t{j['grade']}\t{_tsv(j.get('best_rank'))}\t"
                    f"{_tsv(j.get('query'))}\n")
    return len(rows)


def sample_agreement(judgments: Path, queries: Sequence[dict], store, out: Path, *, n: int = 30,
                     seed: int = 20261125) -> int:
    """A seeded sheet of ``n`` judged pairs for the human; ``human_grade`` left empty."""
    qmap = {q["qid"]: q for q in queries}
    pairs = sorted({(j["qid"], j["chunk_id"]) for j in _jsonl(judgments) if j["qid"] in qmap})
    pick = random.Random(seed).sample(pairs, min(n, len(pairs)))
    with Path(out).open("w", encoding="utf-8") as f:
        f.write("qid\tchunk_id\tquery\ttext\thuman_grade\n")
        for qid, cid in pick:
            c = store.get_chunk(cid) or {}
            text = f"{c.get('header') or ''}\n{c.get('body') or ''}"[:SHEET_CHARS]
            f.write(f"{qid}\t{cid}\t{_tsv(judge_query(qmap[qid]))}\t{_tsv(text)}\t\n")
    return len(pick)


def read_agreement(path: Path, judgments: Path) -> dict:
    """Kappa of the filled ``human_grade`` column against the judge (>= 1 vs 0)."""
    from .metrics import cohen_kappa
    judged = load_judgments(judgments)
    human, model = [], []
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) < 5 or not parts[4].strip():
            continue
        g = judged.get(parts[0], {}).get(parts[1])
        if g is None:
            continue
        human.append(int(parts[4].strip()))
        model.append(g)
    return {"n": len(human), "kappa": cohen_kappa(human, model) if human else None}
