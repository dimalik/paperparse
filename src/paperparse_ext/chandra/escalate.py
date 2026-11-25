"""Opt-in Opus re-reading of flagged blocks (``--escalate opus``).

A block is escalated when the text-layer check flagged it (``low_match`` or
``diacritics_mismatch``) and it is prose, a heading or the title (never tables, maths or code;
see ``assemble.ESCALATABLE``). The block's bbox is cropped at 200 dpi and Opus is asked for an
exact transcription, which replaces the block's Markdown; Chandra's version stays in the JSON.

Money rules, enforced here:
- per request: the worst case (input estimate x1.3 + max output and reasoning tokens) must be
  <= ``REQ_CAP`` ($0.50) or the block is skipped;
- per paper (pdf sha256): ledger spend for this paper + reservations + worst case <= ``PAPER_CAP``
  ($2.00) or escalation stops;
- responses are cached (key: model, prompt version, crop sha256); a cached answer costs nothing;
- every paid call is appended to the ledger (jsonl) with its usage cost;
- HTTP 402 (credit exhausted) stops escalation for the run.
The key is read from ~/.config/paperparse/openrouter.env into memory only and never printed.
``dry_run`` never reads the key and never calls the network.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf as fitz
from PIL import Image

from .assemble import Block, needs_escalation
from .ocr import DEFAULT_CACHE, _RENDER_LOCK

__all__ = ["Escalator", "MODEL", "REQ_CAP", "PAPER_CAP", "PROMPT", "CapExceeded", "read_key"]

MODEL = "anthropic/claude-opus-5.5"
PRICE_IN = 4e-6     # USD / token, OpenRouter models list 2026-11-23 (chandra-eval/meta)
PRICE_OUT = 2e-5
REASONING_TOKENS = 1024   # the endpoint makes reasoning mandatory; billed as output
REQ_CAP = 0.50
PAPER_CAP = 2.00
DPI = 200
PROMPT_VERSION = "block-v1"
KEY_FILE = Path.home() / ".config/paperparse/openrouter.env"
URL = "https://openrouter.ai/api/v1/chat/completions"

PROMPT = """This image is one block (a paragraph, list, caption, footnote or reference entries) cropped from a page of an academic document. Transcribe its text exactly as printed.

- Output only the transcription, nothing else.
- Keep the original language, spelling, punctuation, accents and diacritics exactly (e.g. ħ, ż, ġ, à, ñ, ő). Do not translate, correct or complete anything.
- Join the printed lines of a paragraph into one line; join words hyphenated across a line break, keep hyphens that belong to the word.
- Inline maths as $...$ LaTeX. List items one per line starting with "- " followed by the printed marker if any. A bold run-in label at the start stays inside the paragraph as **...**.
- Ignore text cut by the crop edge that belongs to neighbouring blocks. If something is illegible write [illegible]."""


def heading_md(content: str) -> str:
    """A heading / title answer as one line: leading ``#`` marks and outer whitespace dropped,
    lines joined with one space, and a ``**...**`` pair removed only when it wraps the whole
    text (partial emphasis such as ``**B**idirectional`` is kept)."""
    s = re.sub(r"(?m)^\s*#{1,6}\s*", "", content)
    s = re.sub(r"\s*\n\s*", " ", s.strip())
    if len(s) > 4 and s.startswith("**") and s.endswith("**") and "**" not in s[2:-2]:
        s = s[2:-2].strip()
    return s


class CapExceeded(RuntimeError):
    pass


def read_key() -> str:
    for line in KEY_FILE.read_text().splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:]
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise SystemExit(f"OPENROUTER_API_KEY not found in {KEY_FILE}")


def _http_transport(body: dict, key: str) -> tuple[int, dict]:
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {key}",
                                          "Content-Type": "application/json",
                                          "X-Title": "paperparse"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except ValueError:
            return e.code, {}


@dataclass
class Plan:
    block: Block
    png: bytes
    in_tokens: int
    out_tokens: int
    max_tokens: int
    est_usd: float
    worst_usd: float
    cache_key: str
    cached: bool


@dataclass
class Escalator:
    pdf: Path
    pdf_sha: str
    cache_root: Path | None = DEFAULT_CACHE
    model: str = MODEL
    req_cap: float = REQ_CAP
    paper_cap: float = PAPER_CAP
    transport: object = None          # callable(body, key) -> (status, json); default: OpenRouter
    key_reader: object = None         # callable() -> key; default: read_key
    log: list[str] = field(default_factory=list)

    def __post_init__(self):
        root = Path(self.cache_root) if self.cache_root else DEFAULT_CACHE
        self.cache_dir = root / "opus"
        self.ledger = root / "opus-ledger.jsonl"
        self._lock = threading.Lock()
        self._reserved = 0.0

    # ------------------------------------------------------------ planning
    def crop(self, b: Block) -> bytes:
        pad = 4.0
        with _RENDER_LOCK, fitz.open(self.pdf) as d:
            pg = d[b.page]
            r = fitz.Rect(b.bbox[0] - pad, b.bbox[1] - pad, b.bbox[2] + pad, b.bbox[3] + pad) & pg.rect
            pix = pg.get_pixmap(dpi=DPI, clip=r, alpha=False)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    @staticmethod
    def image_tokens(png: bytes) -> int:
        w, h = Image.open(io.BytesIO(png)).size
        s = min(1.0, 1568 / max(w, h))            # provider downscales the long side to 1568
        return int(w * s * h * s / 750) + 1

    def plan(self, blocks: list[Block]) -> list[Plan]:
        out = []
        for b in blocks:
            if not needs_escalation(b):
                continue
            png = self.crop(b)
            i_t = self.image_tokens(png) + len(PROMPT) // 3 + 30
            o_t = int(len(b.text) / 3.0 * 1.2) + 60
            mx = min(4096, 2 * o_t + 256)
            est = i_t * PRICE_IN + (o_t + REASONING_TOKENS // 4) * PRICE_OUT
            worst = i_t * 1.3 * PRICE_IN + (mx + REASONING_TOKENS) * PRICE_OUT
            key = hashlib.sha256(f"{self.model}|{PROMPT_VERSION}|".encode() + hashlib.sha256(png).digest()).hexdigest()
            out.append(Plan(b, png, i_t, o_t, mx, round(est, 5), round(worst, 5), key,
                            (self.cache_dir / f"{key}.json").exists()))
        return out

    def spent_on_paper(self) -> float:
        if not self.ledger.exists():
            return 0.0
        tot = 0.0
        for line in self.ledger.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("pdf_sha") == self.pdf_sha:
                    tot += float(r.get("cost") or 0.0)
        return tot

    def dry_run(self, blocks: list[Block]) -> dict:
        plans = self.plan(blocks)
        rows = [{"block_id": p.block.id, "page": p.block.page + 1, "role": p.block.role,
                 "flags": p.block.check.flags if p.block.check else [],
                 "score": p.block.check.score if p.block.check else None,
                 "est_usd": 0.0 if p.cached else p.est_usd, "worst_usd": p.worst_usd, "cached": p.cached,
                 "over_request_cap": p.worst_usd > self.req_cap,
                 "text": p.block.text[:100]} for p in plans]
        to_call = [r for r in rows if not r["cached"] and not r["over_request_cap"]]
        return {"model": self.model, "flagged_blocks": len(rows), "to_call": len(to_call),
                "est_usd": round(sum(r["est_usd"] for r in to_call), 4),
                "worst_usd": round(sum(r["worst_usd"] for r in to_call), 4),
                "already_spent_on_paper": round(self.spent_on_paper(), 4),
                "request_cap": self.req_cap, "paper_cap": self.paper_cap, "rows": rows}

    # ------------------------------------------------------------ live
    def run(self, blocks: list[Block]) -> list[dict]:
        plans = self.plan(blocks)
        records: list[dict] = []
        key = None
        stop = None
        for p in plans:
            rec = {"block_id": p.block.id, "page": p.block.page, "model": self.model,
                   "est_usd": p.est_usd, "worst_usd": p.worst_usd}
            if p.cached:
                res = json.loads((self.cache_dir / f"{p.cache_key}.json").read_text())
                self._apply(p.block, res["content"], {**rec, "cost": 0.0, "cached": True})
                records.append({**rec, "status": "cached", "cost": 0.0})
                continue
            if stop:
                records.append({**rec, "status": f"skipped: {stop}"})
                continue
            if p.worst_usd > self.req_cap:
                records.append({**rec, "status": f"skipped: worst ${p.worst_usd:.3f} > request cap ${self.req_cap:.2f}"})
                continue
            with self._lock:
                spent = self.spent_on_paper()
                if spent + self._reserved + p.worst_usd > self.paper_cap:
                    stop = f"paper cap ${self.paper_cap:.2f} (spent {spent:.3f})"
                    records.append({**rec, "status": f"skipped: {stop}"})
                    continue
                self._reserved += p.worst_usd
            try:
                if key is None:
                    key = (self.key_reader or read_key)()
                status, resp, secs = self._call(p, key)
            finally:
                with self._lock:
                    self._reserved -= p.worst_usd
            if status == 402:
                stop = "HTTP 402 (OpenRouter credit exhausted)"
                records.append({**rec, "status": stop})
                continue
            if status != 200:
                records.append({**rec, "status": f"HTTP {status}"})
                continue
            u = resp.get("usage") or {}
            cost = u.get("cost")
            if cost is None:
                cost = (u.get("prompt_tokens") or 0) * PRICE_IN + (u.get("completion_tokens") or 0) * PRICE_OUT
            cost = float(cost)
            ch = (resp.get("choices") or [{}])[0]
            content = ((ch.get("message") or {}).get("content") or "").strip()
            with self._lock:
                self.ledger.parent.mkdir(parents=True, exist_ok=True)
                with self.ledger.open("a") as f:
                    f.write(json.dumps({"pdf_sha": self.pdf_sha, "pdf": str(self.pdf), "block_id": p.block.id,
                                        "model": resp.get("model") or self.model, "gen_id": resp.get("id"),
                                        "prompt_tokens": u.get("prompt_tokens"),
                                        "completion_tokens": u.get("completion_tokens"), "cost": cost,
                                        "cost_from_usage": u.get("cost") is not None, "seconds": secs,
                                        "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
            if not content or ch.get("finish_reason") not in (None, "stop", "end_turn"):
                records.append({**rec, "status": f"unusable ({ch.get('finish_reason')})", "cost": cost})
                continue
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            (self.cache_dir / f"{p.cache_key}.json").write_text(json.dumps(
                {"model": resp.get("model") or self.model, "prompt_version": PROMPT_VERSION,
                 "content": content, "usage": u}))
            self._apply(p.block, content, {**rec, "cost": cost, "cached": False})
            records.append({**rec, "status": "ok", "cost": cost})
        return records

    def _call(self, p: Plan, key: str) -> tuple[int, dict, float]:
        body = {"model": self.model, "max_tokens": p.max_tokens + REASONING_TOKENS, "temperature": 0,
                "reasoning": {"max_tokens": REASONING_TOKENS}, "usage": {"include": True},
                "messages": [{"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": "data:image/png;base64," + base64.b64encode(p.png).decode()}},
                    {"type": "text", "text": PROMPT}]}]}
        t0 = time.time()
        status, resp = (self.transport or _http_transport)(body, key)
        return status, resp, round(time.time() - t0, 1)

    @staticmethod
    def _apply(b: Block, content: str, rec: dict) -> None:
        b.escalation = {**rec, "chandra_md": b.md}
        if b.role in ("heading", "title"):
            content = heading_md(content)
        b.md = content
        b.text = content.replace("**", "")
        b.flags = list(dict.fromkeys(b.flags + ["escalated"]))
