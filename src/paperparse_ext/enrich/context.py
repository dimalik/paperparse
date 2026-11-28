"""Prompt ``ctx/v1``: one model-written sentence per chunk record, for the header ablation (C31, PKG-177).

``run_context(index, endpoints=…, model_name=…)`` reads the chunk shards of an index
(``chunks/shard-NNNN.jsonl.gz``, the ones its ``chunk`` manifest lists) and, for every record of the
five base kinds (paper, passage, table, equation, figure), asks for one plain-text sentence of at
most 40 words situating the chunk within the paper, from the title, the abstract (≤ 1 200
characters), the section path and the chunk's body (≤ 4 000 characters), with the instruction to
add no new facts. Output per shard: ``chunks/ctx-shard-NNNN.jsonl.gz`` — one canonical JSON line
``{chunk_id, text_sha256, sentence}`` per record that got a valid sentence, in record order (gzip
``mtime=0``, no file name: equal sentences give equal bytes) — and
``chunks/ctx-shard-NNNN.failed.jsonl`` for records without one (after one retry). The sentences
are a labelled, separate layer: they are never written into a bundle or a chunk record, never
indexed as the paper's text, and only the embed stage's form ``hdr_llm`` reads them
(``header + "\n" + sentence + "\n" + body``; a record without a current sentence falls back to its
``hdr`` text).

Pilot only: refused (``ContextRefused``) unless ``index.json: sample`` is set or ``allow_full``.

Resume by key: a record whose ``(chunk_id, text_sha256)`` already has a sentence (in the shard file
or in the progress file ``chunks/.ctx-shard-NNNN.partial.jsonl``, appended as answers arrive) is not
asked again; a changed chunk text changes the key. ``chunks/ctx-meta.json`` holds the profile the
sentences were made under; under another profile every old sentence is deleted first. A sentence is
valid when, whitespace collapsed and surrounding quotes removed, it is non-empty and ≤ 40 words.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

from .llm import ChatClient, Endpoint, InputRejected, run_pool

__all__ = ["PROMPT_VERSION", "CTX_FORMAT", "SYSTEM", "USER_TEMPLATE", "PROMPT_SHA256", "MAX_WORDS", "BASE_KINDS",
           "ContextRefused", "profile", "messages", "clean_sentence", "shard_records", "ctx_name", "run_context",
           "read_ctx_shard", "META_FILE", "PROVENANCE_FILE", "read_provenance"]

PROMPT_VERSION = "ctx/v1"
CTX_FORMAT = 1  # bump by hand when the prompt input, the cleaning rule or the shard lines change
MAX_WORDS = 40
ABSTRACT_CHARS = 1_200
CHUNK_CHARS = 4_000
MAX_TOKENS = 120
SEED = 20261127
TEMPERATURE = 0.0
GZIP_LEVEL = 6
BASE_KINDS = ("paper", "passage", "table", "equation", "figure")
META_FILE = "ctx-meta.json"
PROVENANCE_FILE = "ctx-provenance.json"  # {ctx shard: {vllm_versions, backends, served_models}} of the asks
_SHARD = re.compile(r"^shard-\d+$")
_QUOTES = "\"'“”‘’«»"

SYSTEM = ("You write one sentence that situates a chunk of a research paper within the paper, for a search "
          "index. Plain text only.")
USER_TEMPLATE = (
    "Paper title: {title}\n"
    "Abstract: {abstract}\n"
    "Section: {section}\n\n"
    "Chunk:\n{chunk}\n\n"
    "Write one sentence of at most 40 words situating this chunk within the paper: which part of the paper "
    "it is and what it is about. Use only the information above; add no new facts, numbers or names. Answer "
    "with the sentence only: no quotes, no list, no preamble.")
RETRY_NOTE = "That answer was rejected ({why}). Answer again with one sentence of at most 40 words, plain text only."

PROMPT_SHA256 = hashlib.sha256(json.dumps(
    {"version": PROMPT_VERSION, "format": CTX_FORMAT, "system": SYSTEM, "user": USER_TEMPLATE, "retry": RETRY_NOTE,
     "max_words": MAX_WORDS, "abstract_chars": ABSTRACT_CHARS, "chunk_chars": CHUNK_CHARS,
     "kinds": list(BASE_KINDS)}, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class ContextRefused(ValueError):
    """The context pass is pilot-only."""


def profile(model: str, *, max_tokens: int = MAX_TOKENS, seed: int = SEED, temperature: float = TEMPERATURE) -> dict:
    return {"prompt": PROMPT_VERSION, "prompt_sha256": PROMPT_SHA256, "model": str(model),
            "params": {"temperature": temperature, "seed": int(seed), "max_tokens": int(max_tokens)}}


def _cap(text: str, n: int) -> str:
    t = " ".join((text or "").split())
    if len(t) <= n:
        return t
    sp = t.rfind(" ", 0, n + 1)
    return (t[:sp] if sp > 0 else t[:n]) + " …"


def messages(title: str, abstract: str, section_path, chunk: str) -> list[dict]:
    sec = " › ".join(section_path or []) or "(none)"
    user = USER_TEMPLATE.format(title=_cap(title, 500) or "(none)", abstract=_cap(abstract, ABSTRACT_CHARS) or "(none)",
                                section=sec, chunk=(chunk or "").strip()[:CHUNK_CHARS])
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def clean_sentence(text: str) -> tuple[str | None, str | None]:
    """``(sentence, None)`` or ``(None, why)``."""
    s = " ".join((text or "").split())
    while len(s) >= 2 and s[0] in _QUOTES and s[-1] in _QUOTES:
        s = s[1:-1].strip()
    if not s:
        return None, "empty answer"
    n = len(s.split())
    if n > MAX_WORDS:
        return None, f"{n} words, more than {MAX_WORDS}"
    return s, None


def ctx_name(shard: str) -> str:
    return f"ctx-{shard}"


def shard_records(path: Path) -> list[dict]:
    """The base-kind records of one chunk shard with what the prompt needs, in record order."""
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            paper = d.get("paper") or {}
            for c in d.get("chunks") or []:
                if c.get("kind") in BASE_KINDS:
                    out.append({"chunk_id": c["chunk_id"], "text_sha256": c.get("text_sha256"), "kind": c["kind"],
                                "title": paper.get("title") or "", "abstract": paper.get("abstract") or "",
                                "section_path": c.get("section_path") or [], "body": c.get("body") or ""})
    return out


def read_ctx_shard(path: Path) -> dict:
    """``{(chunk_id, text_sha256): sentence}`` of a ``ctx-shard`` file (empty when absent)."""
    if not Path(path).is_file():
        return {}
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[(r["chunk_id"], r["text_sha256"])] = r["sentence"]
    return out


def _dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _write_gz(path: Path, lines: list[str]) -> str:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with open(tmp, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=GZIP_LEVEL) as gz:
            for ln in lines:
                gz.write(ln.encode("utf-8") + b"\n")
        raw.flush()
        os.fsync(raw.fileno())
    os.replace(tmp, path)
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def chunk_shards(index: Path) -> list[str]:
    """The finished paper shards of the index's ``chunk`` manifest."""
    p = Path(index) / "state" / "chunk.json"
    try:
        man = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError(f"no chunk manifest in {index} (run chunk first)") from None
    return sorted(k for k, v in (man.get("shards") or {}).items() if _SHARD.match(k) and v.get("status") == "done")


def _reset_if_other_profile(cdir: Path, prof: dict, log) -> None:
    mp = cdir / META_FILE
    try:
        old = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old = None
    if old == {"profile": prof}:
        return
    stale = sorted(p for p in cdir.iterdir() if p.name.startswith(("ctx-shard-", ".ctx-shard-"))
                   or p.name == PROVENANCE_FILE)
    if stale:
        log(f"context sentences were made under another profile: {len(stale)} old file(s) deleted")
    for p in stale:
        p.unlink(missing_ok=True)
    _write_text(mp, json.dumps({"profile": prof}, ensure_ascii=False, indent=1, sort_keys=True) + "\n")


def read_provenance(index) -> dict:
    try:
        d = json.loads((Path(index) / "chunks" / PROVENANCE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def _merge_prov(old: dict | None, new: dict) -> dict:
    old = old or {}
    return {f"{k}s": sorted(set(old.get(f"{k}s") or []) | {str(new.get(k))})
            for k in ("vllm_version", "backend", "served_model")}


def run_context(index, *, endpoints: list[str], model_name: str, workers: int = 24, allow_full: bool = False,
                shards: list[str] | None = None, max_tokens: int = MAX_TOKENS, seed: int = SEED, transport=None,
                provenance: dict | None = None, log=None, on_shard=None) -> dict:
    """Write the ``ctx-shard`` files (see the module notes). ``on_shard(result)`` is called after
    each shard is written (the stage records it). Returns ``{profile, shards: [...], totals}``."""
    index = Path(index)
    log = log or (lambda m: None)
    try:
        cfg = json.loads((index / "index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError(f"no readable index.json in {index}") from None
    if not cfg.get("sample") and not allow_full:
        raise ContextRefused("the context-sentence pass is pilot-only: index.json has no sample (pass allow_full / "
                             "--allow-full to run it on a full index anyway)")
    if not endpoints:
        raise ValueError("no endpoint given")
    clients = [ChatClient(u, model=model_name, transport=transport) for u in endpoints]  # NotLocal first
    prof = profile(model_name, max_tokens=max_tokens, seed=seed)
    cdir = index / "chunks"
    names = shards if shards is not None else chunk_shards(index)
    _reset_if_other_profile(cdir, prof, log)
    eps = [Endpoint(c) for c in clients]
    t_start = time.monotonic()
    out_shards = []
    tot = {"records": 0, "sentences": 0, "failed": 0, "requested": 0, "words": 0, "tokens_in": 0, "tokens_out": 0,
           "input_rejected": 0}

    def one(client: ChatClient, rec: dict) -> dict:
        msgs = messages(rec["title"], rec["abstract"], rec["section_path"], rec["body"])
        usage = {"tokens_in": 0, "tokens_out": 0}
        why = None
        for attempt in (1, 2):
            try:
                text, u, finish = client.complete(msgs, max_tokens=max_tokens, seed=seed, temperature=TEMPERATURE)
            except InputRejected as e:
                return {"error": "input_rejected", "why": str(e)[:300], "usage": usage}
            for k in usage:
                usage[k] += u.get(k) or 0
            if finish == "length":
                s, why = None, f"cut at max_tokens={max_tokens}"
            else:
                s, why = clean_sentence(text)
            if s is not None:
                return {"sentence": s, "attempts": attempt, "usage": usage}
            msgs = msgs + [{"role": "assistant", "content": text}, {"role": "user", "content": RETRY_NOTE.format(why=why)}]
        return {"error": "invalid", "why": why, "usage": usage}

    for name in names:
        recs = shard_records(cdir / f"{name}.jsonl.gz")
        final = cdir / f"{ctx_name(name)}.jsonl.gz"
        partial = cdir / f".{ctx_name(name)}.partial.jsonl"
        failed_p = cdir / f"{ctx_name(name)}.failed.jsonl"
        have = read_ctx_shard(final)
        if partial.is_file():
            for x in partial.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(x)
                except ValueError:
                    continue  # a line cut by a stop
                if r.get("sentence"):
                    have[(r["chunk_id"], r["text_sha256"])] = r["sentence"]
        keys = [(r["chunk_id"], r["text_sha256"]) for r in recs]
        todo = [r for r, k in zip(recs, keys) if k not in have]
        fails: dict = {}
        lock = threading.Lock()
        if todo:
            log(f"{name}: {len(recs)} records, {len(todo)} to ask")
            pf = open(partial, "a", encoding="utf-8")
            try:
                def done(rec, res, ep):
                    k = (rec["chunk_id"], rec["text_sha256"])
                    with lock:
                        tot["requested"] += 1
                        tot["tokens_in"] += res["usage"]["tokens_in"]
                        tot["tokens_out"] += res["usage"]["tokens_out"]
                        if "sentence" in res:
                            have[k] = res["sentence"]
                            pf.write(_dumps({"chunk_id": k[0], "text_sha256": k[1], "sentence": res["sentence"]}) + "\n")
                            pf.flush()
                        else:
                            fails[k] = {"chunk_id": k[0], "text_sha256": k[1], "error": res["error"], "why": res["why"]}
                            tot["input_rejected"] += res["error"] == "input_rejected"
                run_pool(eps, todo, workers, one, done, log)
            finally:
                pf.close()
        keyset = set(keys)
        lines = [_dumps({"chunk_id": k[0], "text_sha256": k[1], "sentence": have[k]}) for k in keys if k in have]
        current = read_ctx_shard(final)
        if final.is_file() and set(current) == {k for k in keys if k in have} and not todo:
            sha = hashlib.sha256(final.read_bytes()).hexdigest()
        else:
            sha = _write_gz(final, lines)
        failed_rows = [fails.get(k) or {"chunk_id": k[0], "text_sha256": k[1], "error": "not_done", "why": None}
                       for k in keys if k not in have]
        _write_text(failed_p, "".join(_dumps(r) + "\n" for r in failed_rows))
        partial.unlink(missing_ok=True)
        if todo:  # the provenance of the asks that made this shard's sentences
            pv = read_provenance(index)
            pv[ctx_name(name)] = _merge_prov(pv.get(ctx_name(name)), dict(provenance or {}))
            _write_text(cdir / PROVENANCE_FILE, json.dumps(pv, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
        words = sum(len(have[k].split()) for k in keys if k in have)
        res = {"name": ctx_name(name), "chunk_shard": name, "sha256": sha, "n": len(lines), "records": len(recs),
               "failed": len(failed_rows), "words": words, "asked": len(todo), "stale_dropped": len(set(current) - keyset)}
        tot["records"] += len(recs)
        tot["sentences"] += len(lines)
        tot["failed"] += len(failed_rows)
        tot["words"] += words
        out_shards.append(res)
        log(f"{res['name']}: {res['n']} sentences, {res['failed']} failed")
        if on_shard is not None:
            on_shard(res)
    tot["mean_words"] = round(tot["words"] / tot["sentences"], 3) if tot["sentences"] else None
    secs = time.monotonic() - t_start
    tot["seconds"] = round(secs, 3)
    tot["endpoints"] = [ep.info(secs) for ep in eps]
    return {"profile": prof, "shards": out_shards, "totals": tot, "provenance": dict(provenance or {})}
