"""Prompt ``ctx/v1``: one model-written sentence per chunk record, for the header ablation (C31, PKG-177).

``run_context(index, endpoints=…, model_name=…)`` reads the chunk shards of an index
(``chunks/shard-NNNN.jsonl.gz``, the ones its ``chunk`` manifest lists) and, for every record of the
five base kinds (paper, passage, table, equation, figure), asks for one plain-text sentence of at
most 40 words situating the chunk within the paper, from the title, the abstract (≤ 1 200
characters), the section path and the chunk's body (≤ 4 000 characters), with the instruction to
add no new facts. Output per shard: ``chunks/ctx-shard-NNNN.jsonl.gz`` — one canonical JSON line
``{chunk_id, text_sha256, profile_sha256, sentence, run}`` per record that got a valid sentence, in
record order (gzip ``mtime=0``, no file name) — and ``chunks/ctx-shard-NNNN.failed.jsonl`` for the
others (codes: ``invalid``, ``input_rejected``, ``context_overflow``, ``endpoint_error`` after 3
attempts, ``internal``). ``run`` holds the run facts (backend, vLLM version, weights revision). The
sentences are a labelled, separate layer: never written into a bundle, a chunk record or the lexical
index; only the embed form ``hdr_llm`` reads them (``header + "\\n" + sentence + "\\n" + body``; a
record without a sentence keeps its ``hdr`` text).

Pilot only: refused (``ContextRefused``) unless ``index.json: sample`` is set or ``allow_full``.

Resume by key: a sentence is reused when its ``(chunk_id, text_sha256)`` matches the record, its
``profile_sha256`` is the current profile's digest (``profile_digest``: prompt hash, model,
parameters) and its run facts meet ``require`` (under a vLLM profile: the locked vLLM version);
anything else is asked again. The key leaves the abstract out: a changed abstract with an unchanged
chunk text reuses the sentence. Answers are appended and flushed to
``chunks/.ctx-shard-NNNN.partial.jsonl`` as they arrive, so a stopped run loses nothing.

A profile change does not delete anything at first: the old profile's files are moved to
``chunks/.ctx-profiles/<old digest>/`` (and the current profile's files are moved back from there when
they exist, so switching back costs nothing). The set-aside copies are deleted only when a run of the
new profile has finished every shard with a failed share within the gate (``MAX_FAILED_SHARE``, ≤ 1 %
of the base records); a run with more failures keeps them. A sentence is valid when, whitespace
collapsed and surrounding quotes removed, it is non-empty, ≤ 40 words, holds no think tag and is encodable text.
The first ``CONFIG_K`` (20) answers all the same HTTP 400 → ``ConfigError``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

from .llm import THINK_TAGS, ChatClient, ConfigError, Endpoint, InputRejected, run_pool

__all__ = ["PROMPT_VERSION", "CTX_FORMAT", "SYSTEM", "USER_TEMPLATE", "PROMPT_SHA256", "MAX_WORDS", "BASE_KINDS",
           "ContextRefused", "profile", "profile_digest", "messages", "clean_sentence", "shard_records", "ctx_name",
           "run_context", "read_ctx_shard", "read_ctx_lines", "META_FILE", "ASIDE_DIR", "chunk_shards", "pending",
           "MAX_FAILED_SHARE"]

PROMPT_VERSION = "ctx/v1"
CTX_FORMAT = 2  # 2: profile digest and run facts per line, set-aside on a profile change
MAX_WORDS = 40
ABSTRACT_CHARS = 1_200
CHUNK_CHARS = 4_000
MAX_TOKENS = 120
SEED = 20261127
TEMPERATURE = 0.0
GZIP_LEVEL = 6
CONFIG_K = 20
MAX_FAILED_SHARE = 0.01  # the ctx stage's gate; set-aside sentences are deleted only by a run within it
BASE_KINDS = ("paper", "passage", "table", "equation", "figure")
META_FILE = "ctx-meta.json"
ASIDE_DIR = ".ctx-profiles"
_SHARD = re.compile(r"^shard-\d+$")
_QUOTES = "\"'“”‘’«»"
_CONTEXT_MSG = re.compile(r"context length|context window|maximum context|too many tokens|exceed", re.I)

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
REQUEST_SHAPE = {"chat_template_kwargs": {"enable_thinking": False}, "response_format": None,
                 "retry": "first exchange + note, same sampling"}

PROMPT_SHA256 = hashlib.sha256(json.dumps(
    {"version": PROMPT_VERSION, "format": CTX_FORMAT, "system": SYSTEM, "user": USER_TEMPLATE, "retry": RETRY_NOTE,
     "request": REQUEST_SHAPE, "max_words": MAX_WORDS, "abstract_chars": ABSTRACT_CHARS, "chunk_chars": CHUNK_CHARS,
     "kinds": list(BASE_KINDS)}, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class ContextRefused(ValueError):
    """The context pass is pilot-only."""


def profile(model: str, *, max_tokens: int = MAX_TOKENS, seed: int = SEED, temperature: float = TEMPERATURE) -> dict:
    return {"prompt": PROMPT_VERSION, "prompt_sha256": PROMPT_SHA256, "model": str(model),
            "params": {"temperature": temperature, "seed": int(seed), "max_tokens": int(max_tokens)}}


def profile_digest(prof: dict) -> str:
    return hashlib.sha256(json.dumps(prof, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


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
    if any(t in (text or "") for t in THINK_TAGS):
        return None, "a think tag (thinking mode leaked)"
    s = " ".join((text or "").split())
    while len(s) >= 2 and s[0] in _QUOTES and s[-1] in _QUOTES:
        s = s[1:-1].strip()
    if not s:
        return None, "empty answer"
    try:
        s.encode("utf-8")
    except UnicodeEncodeError:
        return None, "not encodable text (lone surrogate)"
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


def _parse_lines(lines) -> list[dict]:
    out = []
    for x in lines:
        if not x.strip():
            continue
        try:
            r = json.loads(x)
        except ValueError:
            continue  # a torn line
        if isinstance(r, dict) and r.get("chunk_id") and r.get("sentence"):
            out.append(r)
    return out


def read_ctx_lines(path: Path) -> list[dict]:
    """The lines of a ``ctx-shard`` file (empty when absent or unreadable)."""
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return _parse_lines(f.read().splitlines())
    except (OSError, EOFError, ValueError):
        return []


def _usable(r: dict, digest: str | None, require: dict | None) -> bool:
    if digest is not None and r.get("profile_sha256") != digest:
        return False
    run = r.get("run") or {}
    return all(run.get(k) == v for k, v in (require or {}).items())


def read_ctx_shard(path: Path, digest: str | None = None, require: dict | None = None) -> dict:
    """``{(chunk_id, text_sha256): sentence}`` of the usable lines of a ``ctx-shard`` file."""
    return {(r["chunk_id"], r.get("text_sha256")): r["sentence"] for r in read_ctx_lines(path)
            if _usable(r, digest, require)}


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
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def _ctx_files(cdir: Path) -> list[Path]:
    return sorted(p for p in cdir.iterdir() if p.is_file() and (p.name.startswith(("ctx-shard-", ".ctx-shard-"))
                                                               or p.name == META_FILE))


def _switch_profile(cdir: Path, prof: dict, log) -> None:
    """Make ``chunks/`` hold the current profile's files: the others are set aside, never deleted here."""
    digest = profile_digest(prof)
    mp = cdir / META_FILE
    try:
        old = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old = None
    if old == {"profile": prof}:
        return
    files = _ctx_files(cdir)
    if files:
        od = profile_digest(old["profile"]) if isinstance(old, dict) and isinstance(old.get("profile"), dict) \
            else "unknown"
        dest = cdir / ASIDE_DIR / od
        dest.mkdir(parents=True, exist_ok=True)
        for p in files:
            os.replace(p, dest / p.name)
        log(f"context sentences of another profile set aside in chunks/{ASIDE_DIR}/{od}/ ({len(files)} files); they "
            f"are deleted only when this profile's run has finished every shard, and come back if that profile "
            f"is used again")
    back = cdir / ASIDE_DIR / digest
    if back.is_dir():
        for p in sorted(back.iterdir()):
            os.replace(p, cdir / p.name)
        shutil.rmtree(back, ignore_errors=True)
        log(f"context sentences of this profile taken back from chunks/{ASIDE_DIR}/{digest}/")
    _write_text(mp, json.dumps({"profile": prof}, ensure_ascii=False, indent=1, sort_keys=True) + "\n")


def pending(index, names, prof: dict, require: dict | None = None) -> int:
    """Base records of the shards without a usable sentence (read-only: looks at the set-aside copy
    of this profile too)."""
    cdir = Path(index) / "chunks"
    digest = profile_digest(prof)
    n = 0
    for name in names:
        recs = shard_records(cdir / f"{name}.jsonl.gz")
        have = {}
        for d in (cdir, cdir / ASIDE_DIR / digest):
            have.update(read_ctx_shard(d / f"{ctx_name(name)}.jsonl.gz", digest, require))
            pp = d / f".{ctx_name(name)}.partial.jsonl"
            if pp.is_file():
                have.update({(r["chunk_id"], r.get("text_sha256")): r["sentence"] for r in
                             _parse_lines(pp.read_text(encoding="utf-8", errors="replace").splitlines())
                             if _usable(r, digest, require)})
        n += sum(1 for r in recs if (r["chunk_id"], r["text_sha256"]) not in have)
    return n


def run_context(index, *, endpoints: list[str], model_name: str, workers: int = 24, allow_full: bool = False,
                shards: list[str] | None = None, max_tokens: int = MAX_TOKENS, seed: int = SEED, transport=None,
                provenance: dict | None = None, require: dict | None = None, log=None, on_shard=None,
                max_failed_share: float = MAX_FAILED_SHARE) -> dict:
    """Write the ``ctx-shard`` files (see the module notes). ``provenance``: the run facts written on each
    new line; ``require``: run facts a reused line must have. ``on_shard(result)`` is called after each
    shard is written. ``max_failed_share``: the set-aside sentences of other profiles are deleted only
    when every shard is done and the failed share is at most this. Returns ``{profile, shards: [...],
    totals}``."""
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
    digest = profile_digest(prof)
    run_facts = dict(provenance or {})
    cdir = index / "chunks"
    names = shards if shards is not None else chunk_shards(index)
    _switch_profile(cdir, prof, log)
    eps = [Endpoint(c) for c in clients]
    t_start = time.monotonic()
    out_shards = []
    tot = {"records": 0, "sentences": 0, "failed": 0, "requested": 0, "words": 0, "tokens_in": 0, "tokens_out": 0,
           "input_rejected": 0, "failed_by_code": {}}
    first: list = []

    def one(client: ChatClient, rec: dict) -> dict:
        usage = {"tokens_in": 0, "tokens_out": 0}
        try:
            msgs = messages(rec["title"], rec["abstract"], rec["section_path"], rec["body"])
        except Exception as e:  # noqa: BLE001
            return {"error": "internal", "why": f"{type(e).__name__}: {e}"[:300], "usage": usage}
        why = None
        for attempt in (1, 2):
            try:
                text, u, finish = client.complete(msgs, max_tokens=max_tokens, seed=seed, temperature=TEMPERATURE)
            except InputRejected as e:
                code = "context_overflow" if _CONTEXT_MSG.search(str(e)) else "input_rejected"
                return {"error": code, "why": str(e)[:300], "rejected": e.server_message, "usage": usage}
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
        have = {(r["chunk_id"], r.get("text_sha256")): r for r in read_ctx_lines(final) if _usable(r, digest, require)}
        if partial.is_file():
            for r in _parse_lines(partial.read_text(encoding="utf-8", errors="replace").splitlines()):
                if _usable(r, digest, require):
                    have[(r["chunk_id"], r.get("text_sha256"))] = r
        keys = [(r["chunk_id"], r["text_sha256"]) for r in recs]
        todo = [r for r, k in zip(recs, keys) if k not in have]
        fails: dict = {}
        if todo:
            log(f"{name}: {len(recs)} records, {len(todo)} to ask")
            pf = open(partial, "a", encoding="utf-8")
            try:
                def done(rec, res, ep):
                    k = (rec["chunk_id"], rec["text_sha256"])
                    tot["requested"] += 1
                    tot["tokens_in"] += res["usage"]["tokens_in"]
                    tot["tokens_out"] += res["usage"]["tokens_out"]
                    if "sentence" in res:
                        line = {"chunk_id": k[0], "text_sha256": k[1], "profile_sha256": digest,
                                "sentence": res["sentence"], "run": run_facts}
                        have[k] = line
                        pf.write(_dumps(line) + "\n")
                        pf.flush()
                    else:
                        fails[k] = {"chunk_id": k[0], "text_sha256": k[1], "error": res["error"], "why": res["why"]}
                        tot["input_rejected"] += res["error"] == "input_rejected"
                    if len(first) < CONFIG_K:
                        first.append(res)
                        if len(first) == CONFIG_K and all(r.get("error") in ("input_rejected", "context_overflow")
                                                          for r in first) \
                                and len({r.get("rejected") for r in first}) == 1:  # same server message, any endpoint
                            raise ConfigError(f"the first {CONFIG_K} chunks were all refused with the same HTTP 400 "
                                              f"({first[0].get('rejected')}): a configuration problem")

                def fail(rec, code, message):
                    k = (rec["chunk_id"], rec["text_sha256"])
                    fails[k] = {"chunk_id": k[0], "text_sha256": k[1], "error": code, "why": message[:300]}

                run_pool(eps, todo, workers, one, done, log, on_fail=fail, key=lambda r: r["chunk_id"])
            finally:
                pf.close()
        keyset = set(keys)
        lines = [_dumps(have[k]) for k in keys if k in have]
        current = {(r["chunk_id"], r.get("text_sha256")) for r in read_ctx_lines(final)}
        if final.is_file() and not todo and current == {k for k in keys if k in have} and \
                len(read_ctx_lines(final)) == len(lines):
            sha = hashlib.sha256(final.read_bytes()).hexdigest()
        else:
            sha = _write_gz(final, lines)
        failed_rows = [fails.get(k) or {"chunk_id": k[0], "text_sha256": k[1], "error": "not_done", "why": None}
                       for k in keys if k not in have]
        _write_text(failed_p, "".join(_dumps(r) + "\n" for r in failed_rows))
        partial.unlink(missing_ok=True)
        words = sum(len(have[k]["sentence"].split()) for k in keys if k in have)
        res = {"name": ctx_name(name), "chunk_shard": name, "sha256": sha, "n": len(lines), "records": len(recs),
               "failed": len(failed_rows), "words": words, "asked": len(todo), "stale_dropped": len(current - keyset)}
        tot["records"] += len(recs)
        tot["sentences"] += len(lines)
        tot["failed"] += len(failed_rows)
        tot["words"] += words
        for r in failed_rows:
            tot["failed_by_code"][r["error"]] = tot["failed_by_code"].get(r["error"], 0) + 1
        out_shards.append(res)
        log(f"{res['name']}: {res['n']} sentences, {res['failed']} failed")
        if on_shard is not None:
            on_shard(res)
    aside = cdir / ASIDE_DIR
    try:
        complete = set(names) >= set(chunk_shards(index))
    except ValueError:
        complete = False
    failed_share = tot["failed"] / tot["records"] if tot["records"] else 0.0
    if aside.is_dir() and complete and failed_share <= max_failed_share:
        shutil.rmtree(aside, ignore_errors=True)  # every shard of this profile is written, within the gate
        log(f"set-aside sentences of other profiles deleted (chunks/{ASIDE_DIR}/)")
    elif aside.is_dir() and complete:
        log(f"set-aside sentences of other profiles kept in chunks/{ASIDE_DIR}/: failed share "
            f"{failed_share:.4f} > {max_failed_share:g}")
    tot["mean_words"] = round(tot["words"] / tot["sentences"], 3) if tot["sentences"] else None
    secs = time.monotonic() - t_start
    tot["seconds"] = round(secs, 3)
    tot["endpoints"] = [ep.info(secs) for ep in eps]
    return {"profile": prof, "profile_sha256": digest, "shards": out_shards, "totals": tot,
            "provenance": run_facts}
