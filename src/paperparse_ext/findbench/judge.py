"""Pooled judging (design §5.5 step 3): pool the top hits of every variant, grade them with local Qwen.

- ``pool``: per query, the union of the top ``depth`` hits of all run files plus the gold chunks,
  minus pairs already judged.
- ``judge``: one Qwen call per pair (thinking off, JSON schema ``{"grade": 0|1|2}``), appended to
  the judgments file; resumable. Writes ``flags.tsv`` beside it: gold graded 0 (suspect gold) and
  non-gold graded 2 at rank 1 (probable second answer).
- ``sample_agreement``: a seeded sheet of judged pairs with an empty ``human_grade`` column.

PKG-20261127-181: ``build_pool(…, depths={qid: depth})`` (the ladder pools the top 5 of the wider sets and
the top 20 of G150); ``judge_pool(…, endpoints=[URL, …])`` judges with one worker per endpoint (default:
the laptop's Qwen, ``QWEN_URL``); each judged pair is appended and flushed under one lock; a worker that
fails records the error and stops the others, and the main thread re-raises it after joining them.
"""

from __future__ import annotations

import hashlib
import json
import random
import threading
import urllib.request
from pathlib import Path
from typing import Callable, Sequence

__all__ = ["JUDGE_PROMPT", "JUDGE_SCHEMA", "QWEN_URL", "load_runs", "load_judgments", "judge_query",
           "build_pool", "judge_pool", "write_flags", "sample_agreement", "read_agreement", "http_transport",
           "load_all_judgments", "HUMAN_FILE"]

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
    """POST to a local chat endpoint only: the enrich pass's allow-list (``enrich.llm.check_local``; a
    non-local URL raises ``NotLocal``, an ``OSError``) and its opener (no proxy, no redirect)."""
    from paperparse_ext.enrich.llm import NotLocal, check_local
    try:
        check_local(url)
    except NotLocal as e:
        raise OSError(f"judge endpoint refused: {e}") from None
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with _opener().open(req, timeout=timeout) as r:
        return json.loads(r.read())


_OPENER = None


def _opener():
    global _OPENER
    if _OPENER is None:
        from paperparse_ext.enrich.llm import local_opener
        _OPENER = local_opener()
    return _OPENER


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


HUMAN_FILE = "judgments.human.jsonl"


def load_all_judgments(bench_dir: Path) -> dict[str, dict[str, int]]:
    """``<bench>/judgments.jsonl`` with the human corrections of ``audit-apply`` (``judgments.human.jsonl``)
    laid over it: a human grade replaces the judge's for the same pair."""
    out = load_judgments(Path(bench_dir) / "judgments.jsonl")
    for qid, m in load_judgments(Path(bench_dir) / HUMAN_FILE).items():
        out.setdefault(qid, {}).update(m)
    return out


def judge_query(q: dict) -> str:
    """The text the judge sees: the query, for T8 the ``oracle`` variant."""
    if q.get("type") == "T8":
        return (q.get("variants") or {}).get("oracle") or q.get("query") or ""
    return q.get("query") or ""


def build_pool(runs: Path, queries: Sequence[dict], *, depth: int = 5, judgments: Path | None = None,
               depths: dict | None = None) -> list[dict]:
    judged = load_judgments(judgments)
    by_variant = load_runs(runs)
    depths = depths or {}
    rows: list[dict] = []
    for q in sorted((q for q in queries if q.get("status") != "dropped"), key=lambda q: q["qid"]):
        qid = q["qid"]
        cand: dict[str, dict] = {}
        for vname in sorted(by_variant):
            line = by_variant[vname].get(qid)
            if not line:
                continue
            for h in line["hits"][:depths.get(qid, depth)]:
                c = cand.setdefault(h["chunk_id"], {"best_rank": h["rank"], "variants": [],
                                                    "space": line.get("space") or "default"})
                c["best_rank"] = min(c["best_rank"], h["rank"])
                c["variants"].append(vname)
        gold = list((q.get("gold") or {}).get("chunk_ids") or [])
        for cid in gold:
            cand.setdefault(cid, {"best_rank": None, "variants": []})
        for cid, c in cand.items():
            if cid in judged.get(qid, {}):
                continue
            row = {"qid": qid, "type": q.get("type"), "query": judge_query(q), "chunk_id": cid,
                   "gold": cid in gold, "best_rank": c["best_rank"], "variants": c["variants"]}
            if c.get("space", "default") != "default":
                row["space"] = c["space"]  # a chunk / db variant's record: judged from that store
            rows.append(row)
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
               log=None, endpoints: Sequence[str] | None = None, stores: dict | None = None) -> dict:
    """Grade unjudged pool pairs; append to ``out``; write ``flags.tsv`` beside it. ``endpoints``: chat
    completion URLs, one worker each. ``stores``: ``{space: store}`` — a pool row of a chunk / db variant
    (``space``) is read from its own store."""
    if endpoints:
        return _judge_concurrent(pool, store, out, max_pairs=max_pairs, transport=transport, prompt=prompt,
                                 judge=judge, log=log, endpoints=list(endpoints), stores=stores)
    send = transport or http_transport
    out = Path(out)
    done = {(j["qid"], j["chunk_id"]): j.get("prompt_sha256") for j in _jsonl(out)}
    n_new = n_err = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    for row in pool:
        key = (row["qid"], row["chunk_id"])
        if n_new >= max_pairs:
            break
        c = store.get_chunk(row["chunk_id"])
        if c is None:
            n_err += 1
            continue
        text = prompt.format(query=row["query"], header=c.get("header") or "", body=(c.get("body") or "")[:BODY_CHARS])
        if done.get(key) == hashlib.sha256(text.encode("utf-8")).hexdigest():
            continue  # judged with this very prompt (another prompt or record text: asked again)
        try:
            resp = send(_body(text))
            grade = _grade(resp)
        except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
            n_err += 1
            if log:
                log(f"judge failed for {key}: {type(e).__name__}: {e}")
            continue
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"qid": row["qid"], "chunk_id": row["chunk_id"], "grade": grade,
                                "judge": _model_of(resp, judge),
                                "prompt_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                                "gold": bool(row.get("gold")), "best_rank": row.get("best_rank"),
                                "query": row["query"]}, ensure_ascii=False) + "\n")
        done[key] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        n_new += 1
    flags = write_flags(out, out.parent / "flags.tsv")
    return {"judged": n_new, "errors": n_err, "flags": flags}


def _model_of(resp: dict, default: str) -> str:
    """The model that answered (the server's ``model`` field), else ``default``."""
    m = resp.get("model") if isinstance(resp, dict) else None
    return m if isinstance(m, str) and m else default


RETIRE_AFTER = 5        # consecutive failures that retire an endpoint's worker
MAX_ATTEMPTS = 3        # attempts per pair before it is a per-item failure
SYSTEMATIC_FIRST = 5    # the first answers all failing with the same error: stop (a configuration problem)


class JudgeDown(OSError):
    """Every judge worker retired with pairs left (the servers stopped answering)."""


class JudgeSystematic(ValueError):
    """The first answers all failed the same way (e.g. HTTP 400 on every request)."""


def _judge_concurrent(pool, store, out: Path, *, max_pairs, transport, prompt, judge, log, endpoints,
                      stores=None) -> dict:
    """One worker per endpoint over a shared queue; a pair judged with the same prompt sha256 is reused;
    a worker retires after ``RETIRE_AFTER`` consecutive failures and its pair goes back to the queue (at most
    ``MAX_ATTEMPTS`` tries per pair); ``JudgeSystematic`` when the first ``SYSTEMATIC_FIRST`` answers all failed
    alike; ``JudgeDown`` when every worker retired with pairs left. Appends are flushed under one lock."""
    from collections import deque
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(j["qid"], j["chunk_id"]): j.get("prompt_sha256") for j in _jsonl(out)}
    stores = stores or {}

    def source(r):
        return stores.get(r["space"]) if r.get("space") else store
    chunks = {}
    for r in pool:  # the stores stay on this thread
        st = source(r)
        chunks[r["chunk_id"]] = st.get_chunk(r["chunk_id"]) if st is not None else None
    todo: deque = deque()
    seen: set = set()
    n_missing = 0
    for row in pool:
        key = (row["qid"], row["chunk_id"])
        c = chunks.get(row["chunk_id"])
        if c is None:
            n_missing += 1
            continue
        text = prompt.format(query=row["query"], header=c.get("header") or "", body=(c.get("body") or "")[:BODY_CHARS])
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if done.get(key) == sha or key in seen:
            continue
        seen.add(key)
        todo.append([row, text, sha, 0])
        if len(todo) >= max_pairs:
            break
    lock = threading.Lock()
    stop = threading.Event()
    counts = {"judged": 0, "errors": n_missing, "failed_items": 0, "retired": []}
    first: list = []
    failure: list = []
    active = [len(endpoints)]

    def worker(url: str) -> None:
        if transport is None:
            send = lambda body: http_transport(body, url)  # noqa: E731
        elif getattr(transport, "takes_url", False):  # a transport that serves several endpoints (tests)
            send = lambda body: transport(body, url)  # noqa: E731
        else:
            send = transport
        consecutive = 0
        try:
            while not stop.is_set():
                with lock:
                    if not todo:
                        return
                    item = todo.popleft()
                row, text, sha, attempts = item
                try:
                    resp = send(_body(text))
                    grade = _grade(resp)
                except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
                    msg = f"{type(e).__name__}: {e}"
                    with lock:
                        counts["errors"] += 1
                        if len(first) < SYSTEMATIC_FIRST:
                            first.append(msg)
                            if len(first) == SYSTEMATIC_FIRST and len(set(first)) == 1:
                                failure.append(JudgeSystematic(f"the first {SYSTEMATIC_FIRST} judge answers all "
                                                               f"failed with {msg}"))
                                stop.set()
                        item[3] = attempts + 1
                        if item[3] < MAX_ATTEMPTS:
                            todo.append(item)
                        else:
                            counts["failed_items"] += 1
                    if log:
                        log(f"judge failed for {(row['qid'], row['chunk_id'])} at {url}: {msg}")
                    consecutive += 1
                    if consecutive >= RETIRE_AFTER:
                        with lock:
                            counts["retired"].append(url)
                        if log:
                            log(f"judge worker for {url} retired after {consecutive} consecutive failures")
                        return
                    continue
                consecutive = 0
                line = json.dumps({"qid": row["qid"], "chunk_id": row["chunk_id"], "grade": grade,
                                   "judge": _model_of(resp, judge), "prompt_sha256": sha,
                                   "gold": bool(row.get("gold")), "best_rank": row.get("best_rank"),
                                   "query": row["query"], "endpoint": url}, ensure_ascii=False)
                with lock:
                    if len(first) < SYSTEMATIC_FIRST:
                        first.append(None)
                    with out.open("a", encoding="utf-8") as f:
                        f.write(line + "\n")
                        f.flush()
                    counts["judged"] += 1
        except BaseException as e:  # noqa: BLE001 - recorded, the others stop, the main thread re-raises
            failure.append(e)
            stop.set()
        finally:
            with lock:
                active[0] -= 1

    threads = [threading.Thread(target=worker, args=(u,), daemon=True) for u in endpoints]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failure:
        raise failure[0]
    if todo:
        raise JudgeDown(f"every judge worker retired ({counts['retired']}) with {len(todo)} pair(s) left")
    flags = write_flags(out, out.parent / "flags.tsv")
    return {**counts, "flags": flags, "endpoints": len(endpoints)}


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
