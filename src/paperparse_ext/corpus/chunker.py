"""Turn one parser output JSON (``paperparse-chandra/1``) into retrieval records.

Pure and deterministic; standard library only. The only parser-specific knowledge is the
accepted schema name and the role names below, so another recogniser that writes the same
JSON shape can be added to ``SCHEMAS``.
"""

from __future__ import annotations

import hashlib
import math
import re

__all__ = ["chunk_paper", "est_tokens", "split_sentences", "index_text", "SCHEMAS", "SEP", "KINDS"]

SCHEMAS = frozenset({"paperparse-chandra/1"})
SEP = " › "
KINDS = ("paper", "passage", "table", "equation", "figure")
RUN_ROLES = frozenset({"paragraph", "list_item", "code", "other"})
CONTEXT_ROLES = frozenset({"paragraph", "list_item"})
MAX_TOKENS = 400
SPLIT_TOKENS = 1200
TABLE_EMBED_ROWS = 30

_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_ABSTRACT_HEAD = re.compile(r"^\s*abstract\s*$", re.I)
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}")


_PROTECT = re.compile(r"\$\$.+?\$\$|\$[^$\n]+?\$|`[^`\n]+`", re.S)
_STRONG = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1", re.S)
_EM_STAR = re.compile(r"(?<![\w*\\])\*(?=[^\s*])([^*\n]+?)(?<=[^\s*])\*(?!\*)")
_EM_UND = re.compile(r"(?<![\w\\])_(?=[^\s_])([^_\n]+?)(?<=[^\s_])_(?!\w)")


def index_text(text: str) -> str:
    """The copy of ``text`` that is indexed (FTS) and embedded: Markdown emphasis markers removed
    (``**B**idirectional`` -> ``Bidirectional``), so words split by markup are whole again.
    Maths (``$…$``, ``$$…$$``) and inline code are left untouched. Stored and returned text never
    goes through this function."""
    if "*" not in text and "_" not in text:
        return text
    keep: list[str] = []

    def stash(m):
        keep.append(m.group(0))
        return f"\x00{len(keep) - 1}\x00"

    s = _PROTECT.sub(stash, text)
    for _ in range(3):  # nested emphasis (***x***, **_x_**)
        t = _EM_UND.sub(r"\1", _EM_STAR.sub(r"\1", _STRONG.sub(r"\2", s)))
        if t == s:
            break
        s = t
    return re.sub("\x00(\\d+)\x00", lambda m: keep[int(m.group(1))], s)


def est_tokens(s: str) -> int:
    return math.ceil(len(s) / 4)


def split_sentences(text: str) -> list[str]:
    return _SENT_RE.split(text.strip())


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _header(title: str, path: list[str], label: str | None = None) -> str:
    parts = [p for p in [title, *path] if p]
    if label:
        parts.append(label)
    return SEP.join(parts)


def _split_long(text: str, limit: int = MAX_TOKENS) -> list[str]:
    """Split at sentence ends into pieces of at most ``limit`` estimated tokens."""
    pieces: list[str] = []
    cur = ""
    for s in split_sentences(text):
        while est_tokens(s) > limit:  # one sentence longer than the limit: cut by characters
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(s[: limit * 4])
            s = s[limit * 4:].lstrip()
        if not s:
            continue
        cand = f"{cur} {s}" if cur else s
        if est_tokens(cand) <= limit:
            cur = cand
        else:
            pieces.append(cur)
            cur = s
    if cur:
        pieces.append(cur)
    return pieces


def _pack(units: list[tuple[str, dict]]) -> list[list[tuple[str, dict]]]:
    """Pack (text, block) units into groups whose joined text stays <= MAX_TOKENS.

    A unit over SPLIT_TOKENS is split at sentence ends first; a unit between the limits stands
    alone.
    """
    flat: list[tuple[str, dict]] = []
    for text, b in units:
        if est_tokens(text) > SPLIT_TOKENS:
            flat.extend((p, b) for p in _split_long(text))
        else:
            flat.append((text, b))
    groups: list[list[tuple[str, dict]]] = []
    cur: list[tuple[str, dict]] = []
    for u in flat:
        if cur and est_tokens("\n\n".join(t for t, _ in [*cur, u])) > MAX_TOKENS:
            groups.append(cur)
            cur = []
        cur.append(u)
    if cur:
        groups.append(cur)
    return groups


def _table_embed_part(md: str) -> tuple[str, int, bool]:
    lines = [ln for ln in md.strip().splitlines() if ln.strip()]
    sep = next((i for i, ln in enumerate(lines) if _TABLE_SEP.match(ln)), None)
    head, data = (lines[: sep + 1], lines[sep + 1:]) if sep is not None else ([], lines)
    keep = data[:TABLE_EMBED_ROWS]
    return "\n".join(head + keep), len(data), len(data) > TABLE_EMBED_ROWS


def chunk_paper(doc: dict) -> dict:
    schema = doc.get("schema")
    if schema not in SCHEMAS:
        raise ValueError(f"unsupported schema {schema!r}; expected one of {sorted(SCHEMAS)}")
    source = doc.get("source") or {}
    sha = source.get("sha256") or ""
    if len(sha) < 16:
        raise ValueError("source.sha256 missing")
    paper_id = sha[:16]
    pipeline = doc.get("pipeline") or {}
    blocks = doc.get("blocks") or []
    by_id = {b["id"]: b for b in blocks}
    flow = sorted((b for b in blocks if b.get("order") is not None and not b.get("merged_into")),
                  key=lambda b: b["order"])
    pos = {b["id"]: i for i, b in enumerate(flow)}

    title = next((b.get("text") or "" for b in flow if b.get("role") == "title"), "")
    sec_of_block = {s["block_id"]: s["id"] for s in doc.get("sections") or []}

    # Section path per flow block.
    stack: list[dict] = []
    sec_path: dict[str, list[str]] = {}
    sec_id: dict[str, str | None] = {}
    head_path: dict[str, list[str]] = {}
    for b in flow:
        if b.get("role") == "heading":
            lvl = b.get("level") or 2
            while stack and (stack[-1].get("level") or 2) >= lvl:
                stack.pop()
            stack.append(b)
            head_path[b["id"]] = [h.get("text") or "" for h in stack]
        sec_path[b["id"]] = [h.get("text") or "" for h in stack]
        sec_id[b["id"]] = sec_of_block.get(stack[-1]["id"]) if stack else None
    cur_head: dict[str, str | None] = {}
    last = None
    for b in flow:
        if b.get("role") == "heading":
            last = b["id"]
        cur_head[b["id"]] = last

    # Abstract.
    abs_blocks = [b for b in flow if b.get("role") == "abstract"]
    if not abs_blocks:
        abs_heads = {b["id"] for b in flow if b.get("role") == "heading" and _ABSTRACT_HEAD.match(b.get("text") or "")}
        abs_blocks = [b for b in flow if b.get("role") == "paragraph" and cur_head[b["id"]] in abs_heads]
    abstract = "\n\n".join((b.get("md") or "").strip() for b in abs_blocks if (b.get("md") or "").strip())
    abs_ids = {b["id"] for b in abs_blocks}

    chunks: list[dict] = []
    counters = {k: 0 for k in KINDS}

    def emit(kind, key, *, section_id, section_path, pages, bbox, object_id, block_ids, header, body,
             embed_part, meta=None):
        ordinal = counters[kind]
        counters[kind] += 1
        text_embed = index_text(header + "\n" + embed_part)
        chunks.append({
            "chunk_id": _sha(f"{paper_id}|{kind}|{key}|{ordinal}")[:24],
            "paper_id": paper_id, "kind": kind, "ordinal": ordinal,
            "section_id": section_id, "section_path": list(section_path),
            "page_start": min(pages) if pages else None, "page_end": max(pages) if pages else None,
            "bbox": list(bbox) if bbox is not None else None, "object_id": object_id,
            "block_ids": list(block_ids), "header": header, "body": body, "text_embed": text_embed,
            "text_sha256": _sha(text_embed), "n_tokens_est": est_tokens(text_embed), "meta": meta or {},
        })

    # paper record
    title_block = next((b for b in flow if b.get("role") == "title"), None)
    anchor = abs_blocks or ([title_block] if title_block else [])
    emit("paper", "paper", section_id=None, section_path=[],
         pages=[b["page"] for b in anchor], bbox=title_block.get("bbox") if title_block else None,
         object_id=None, block_ids=([title_block["id"]] if title_block else []) + [b["id"] for b in abs_blocks],
         header=title, body=abstract, embed_part=abstract)

    # passages: runs inside one section
    runs: list[list[tuple[str, dict]]] = []
    run: list[tuple[str, dict]] = []
    run_sec = object()
    for b in flow:
        role = b.get("role")
        if role in ("heading", "title"):
            if run:
                runs.append(run)
            run = []
            continue
        if b["id"] in abs_ids:
            continue
        if role in RUN_ROLES:
            text = (b.get("md") or "").strip()
        elif role == "equation" and (b.get("latex") or "").strip():
            text = f"$${b['latex'].strip()}$$"
        else:
            continue
        if not text:
            continue
        if run and sec_id[b["id"]] != run_sec:  # defensive: a run never spans sections
            runs.append(run)
            run = []
        run_sec = sec_id[b["id"]]
        run.append((text, b))
    if run:
        runs.append(run)
    for r in runs:
        for g in _pack(r):
            first = g[0][1]
            ids = list(dict.fromkeys(b["id"] for _, b in g))
            body = "\n\n".join(t for t, _ in g)
            path = sec_path[first["id"]]
            emit("passage", first["id"], section_id=sec_id[first["id"]], section_path=path,
                 pages=[b["page"] for _, b in g], bbox=first.get("bbox"), object_id=None, block_ids=ids,
                 header=_header(title, path), body=body, embed_part=body)
    footnotes = [(((f.get("text") or "").strip()), f) for f in doc.get("footnotes") or []]
    for g in _pack([u for u in footnotes if u[0]]):
        first = g[0][1]
        body = "\n\n".join(t for t, _ in g)
        emit("passage", first["id"], section_id=None, section_path=["Footnotes"],
             pages=[f["page"] for _, f in g], bbox=first.get("bbox"), object_id=None,
             block_ids=list(dict.fromkeys(f["id"] for _, f in g)),
             header=_header(title, ["Footnotes"]), body=body, embed_part=body)

    def caption_md(cid):
        b = by_id.get(cid) if cid else None
        return (b.get("md") or "").strip() if b else ""

    def where(oid):
        return sec_id.get(oid), sec_path.get(oid, [])

    # tables
    for t in doc.get("tables") or []:
        sid, path = where(t["id"])
        cap = caption_md(t.get("caption_id"))
        md = (t.get("md") or "").strip()
        part, n_rows, trunc = _table_embed_part(md)
        body = f"{cap}\n\n{md}" if cap else md
        embed = f"{cap}\n\n{part}" if cap else part
        emit("table", t["id"], section_id=sid, section_path=path, pages=[t["page"]], bbox=t.get("bbox"),
             object_id=t["id"], block_ids=[t["id"]] + ([t["caption_id"]] if cap else []),
             header=_header(title, path, "Table"), body=body, embed_part=embed,
             meta={"n_rows_total": n_rows, "rows_truncated": trunc})

    # equations
    for e in doc.get("equations") or []:
        latex = (e.get("latex") or "").strip()
        if not latex or e["id"] not in pos:
            continue
        sid, path = where(e["id"])
        i = pos[e["id"]]
        prev = next((b for b in reversed(flow[:i]) if b.get("role") in CONTEXT_ROLES
                     and sec_id[b["id"]] == sid and b["id"] not in abs_ids), None)
        nxt = next((b for b in flow[i + 1:] if b.get("role") in CONTEXT_ROLES
                    and sec_id[b["id"]] == sid and b["id"] not in abs_ids), None)
        before = split_sentences(prev.get("md") or "")[-1] if prev and (prev.get("md") or "").strip() else ""
        after = split_sentences(nxt.get("md") or "")[0] if nxt and (nxt.get("md") or "").strip() else ""
        body = (before + f"\n$${latex}$$\n" + after).strip()
        blk = by_id.get(e["id"], {})
        meta = {"number": blk["number"]} if blk.get("number") else {}
        emit("equation", e["id"], section_id=sid, section_path=path, pages=[e["page"]], bbox=e.get("bbox"),
             object_id=e["id"], block_ids=[e["id"]] + [b["id"] for b in (prev, nxt) if b],
             header=_header(title, path, "Equation"), body=body, embed_part=body, meta=meta)

    # figures
    for f in doc.get("figures") or []:
        cap = caption_md(f.get("caption_id"))
        lines = [cap] if cap else []
        lines += [s.strip() for s in f.get("subcaptions") or [] if s and s.strip()]
        alt = (f.get("alt") or "").strip()
        if alt and alt != cap:
            lines.append(alt)
        if not lines:
            continue
        sid, path = where(f["id"])
        body = "\n".join(lines)
        emit("figure", f["id"], section_id=sid, section_path=path, pages=[f["page"]], bbox=f.get("bbox"),
             object_id=f["id"], block_ids=[f["id"]] + ([f["caption_id"]] if cap else []),
             header=_header(title, path, "Figure"), body=body, embed_part=body, meta={"image": f.get("image")})

    sections = []
    for s in doc.get("sections") or []:
        sections.append({**s, "path": head_path.get(s["block_id"], [])})
    references = [{"ref_id": r.get("id"), "ordinal": i, "text": r.get("text") or "", "page": r.get("page"),
                   "block_id": r.get("block_id")} for i, r in enumerate(doc.get("references") or [])]
    stats = {k: v for k, v in counters.items()}
    stats["reference"] = len(references)
    pages = doc.get("pages")
    n_pages = source.get("page_count") or (len(pages) if isinstance(pages, list) else pages)
    paper = {"paper_id": paper_id, "source_sha256": sha, "title": title, "abstract": abstract,
             "n_pages": n_pages, "pipeline": pipeline, "schema": schema,
             "parser_name": pipeline.get("name"), "parser_version": pipeline.get("version"),
             "recogniser": (pipeline.get("recognition") or {}).get("model_id")}
    return {"paper": paper, "sections": sections, "chunks": chunks, "references": references, "stats": stats}
