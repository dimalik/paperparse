"""Chandra 2 page recognition against a local vLLM server, with a per-page cache.

Reproduces the settings of the evaluated run (pkg114-work ChandraFE + chandra-ocr 0.3.0):
prompt ``ocr_layout``, render at 300 dpi (min side 1024 px), ``scale_to_fit`` (<= 3072x2048 px
area, 28 px grid), temperature 0 / top_p 0.1, max 12384 output tokens, up to 6 retries on
repeated-token output or request error (retry temperature min(0.2*(k+1), 0.8), top_p 0.95).
The prompt and ``scale_to_fit`` / ``detect_repeat_token`` are copied from chandra-ocr 0.3.0
(Apache-2.0, datalab-to/chandra @ 9c3a195) so this module runs in the paperparse venv without
the chandra package. Rendering uses PyMuPDF instead of pypdfium2 (same dpi rule).

Cache key = sha256(pdf sha256, page, model, every setting above, prompt sha, serving profile).
``serving`` names the server's weight / KV-cache precision (scripts/chandra-up.sh defaults:
fp8 weights + fp8 KV since 2026-11-24); bf16-served pages cached before that keep their old key
and are not mixed in. A cached page is never re-requested.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf as fitz
from bs4 import BeautifulSoup
from PIL import Image

__all__ = ["Settings", "PageResult", "Chunk", "parse_native", "pdf_sha256", "render_page",
           "scale_to_fit", "detect_repeat_token", "ChandraClient", "RawDirSource", "PageCache",
           "DEFAULT_CACHE", "OCR_LAYOUT_PROMPT"]

DEFAULT_CACHE = Path(os.environ.get("PAPERPARSE_CHANDRA_CACHE",
                                    Path.home() / ".cache/paperparse/chandra"))
CLIENT_VERSION = "chandra-client-1"

# ---------------------------------------------------------------- prompt (chandra-ocr 0.3.0)
_ALLOWED_TAGS = ["math", "br", "i", "b", "u", "del", "sup", "sub", "table", "tr", "td", "p", "th",
                 "div", "pre", "h1", "h2", "h3", "h4", "h5", "ul", "ol", "li", "input", "a", "span",
                 "img", "hr", "tbody", "small", "caption", "strong", "thead", "big", "code", "chem"]
_ALLOWED_ATTRIBUTES = ["class", "colspan", "rowspan", "display", "checked", "type", "border",
                       "value", "style", "href", "alt", "align", "data-bbox", "data-label"]
_PROMPT_ENDING = f"""
Only use these tags {_ALLOWED_TAGS}, and these attributes {_ALLOWED_ATTRIBUTES}.

Guidelines:
* Inline math: Surround math with <math>...</math> tags. Math expressions should be rendered in KaTeX-compatible LaTeX. Use display for block math.
* Tables: Use colspan and rowspan attributes to match table structure.
* Formatting: Maintain consistent formatting with the image, including spacing, indentation, subscripts/superscripts, and special characters.
* Images: Include a description of any images in the alt attribute of an <img> tag. Do not fill out the src property. Describe in detail inside the div tag. Also convert charts to high fidelity data, and convert diagrams to mermaid.
* Forms: Mark checkboxes and radio buttons properly.
* Text: join lines together properly into paragraphs using <p>...</p> tags.  Use <br> tags for line breaks within paragraphs, but only when absolutely necessary to maintain meaning.
* Chemistry: Use <chem>...</chem> tags for chemical formulas with reactive SMILES.
* Lists: Preserve indents and proper list markers.
* Use the simplest possible HTML structure that accurately represents the content of the block.
* Make sure the text is accurate and easy for a human to read and interpret.  Reading order should be correct and natural.
""".strip()

OCR_LAYOUT_PROMPT = f"""
OCR this image to HTML, arranged as layout blocks.  Each layout block should be a div with the data-bbox attribute representing the bounding box of the block in x0 y0 x1 y1 format.  Bboxes are normalized 0-1000. The data-label attribute is the label for the block.

Use the following labels:
- Caption
- Footnote
- Equation-Block
- List-Group
- Page-Header
- Page-Footer
- Image
- Section-Header
- Table
- Text
- Complex-Block
- Code-Block
- Form
- Table-Of-Contents
- Figure
- Chemical-Block
- Diagram
- Bibliography
- Blank-Page

{_PROMPT_ENDING}
""".strip()


@dataclass(frozen=True)
class Settings:
    base_url: str = "http://127.0.0.1:30114/v1"
    model: str = "chandra"                       # served model name
    model_id: str = "datalab-to/chandra-ocr-2@af93b47d"   # weights revision (cache key)
    dpi: int = 300
    min_pdf_image_dim: int = 1024
    max_size: tuple[int, int] = (3072, 2048)
    min_size: tuple[int, int] = (1792, 28)
    grid: int = 28
    max_tokens: int = 12384
    temperature: float = 0.0
    top_p: float = 0.1
    max_retries: int = 6
    timeout: float = 900.0
    serving: str = "w-fp8,kv-fp8"               # must match scripts/chandra-up.sh (cache key)

    def key_dict(self) -> dict:
        return {"client": CLIENT_VERSION, "model": self.model, "model_id": self.model_id,
                "dpi": self.dpi, "min_dim": self.min_pdf_image_dim, "max_size": list(self.max_size),
                "min_size": list(self.min_size), "grid": self.grid, "max_tokens": self.max_tokens,
                "temperature": self.temperature, "top_p": self.top_p, "max_retries": self.max_retries,
                "prompt_sha": hashlib.sha256(OCR_LAYOUT_PROMPT.encode()).hexdigest()[:16],
                "serving": self.serving}


@dataclass
class Chunk:
    label: str
    bbox: list[float]      # PDF points, top-left origin [x0, y0, x1, y1]
    html: str
    idx: int               # position on the page (Chandra reading order)


@dataclass
class PageResult:
    page: int
    width: float           # PDF points
    height: float
    native: str
    token_count: int = 0
    seconds: float = 0.0
    retries: int = 0
    error: str | None = None
    cached: bool = False
    finish: str = "stop"
    chunks: list[Chunk] = field(default_factory=list)


# ---------------------------------------------------------------- native HTML -> chunks
_SANITIZE = [
    (re.compile(r"<\s*(script|style|iframe|object|embed|applet)\b[^>]*>[\s\S]*?<\s*/\s*\1\s*>", re.I), ""),
    (re.compile(r"<\s*/?\s*(?:script|iframe|object|embed|applet|meta|link|base|form|style)\b[^>]*>", re.I), ""),
    (re.compile(r"""\s+on[a-z]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)""", re.I), ""),
]


def parse_native(native: str, width: float, height: float, scale: float = 1000.0) -> list[Chunk]:
    """Top-level ``<div data-label data-bbox>`` blocks -> Chunks with bboxes in PDF points."""
    s = native or ""
    for rx, rep in _SANITIZE:
        s = rx.sub(rep, s)
    soup = BeautifulSoup(s, "html.parser")
    out: list[Chunk] = []
    for div in soup.find_all("div", recursive=False):
        label = div.get("data-label") or "Text"
        if label == "Blank-Page":
            continue
        nums = re.findall(r"-?\d+(?:\.\d+)?", div.get("data-bbox") or "")
        c = [float(n) for n in nums] if len(nums) == 4 else [0.0, 0.0, scale, scale]
        x0 = max(0.0, min(width, c[0] * width / scale))
        y0 = max(0.0, min(height, c[1] * height / scale))
        x1 = max(x0, min(width, c[2] * width / scale))
        y1 = max(y0, min(height, c[3] * height / scale))
        inner = BeautifulSoup(div.decode_contents(), "html.parser")
        for t in inner.find_all(attrs={"data-bbox": True}):
            del t["data-bbox"]
        out.append(Chunk(label, [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                         str(inner).strip(), len(out)))
    return out


# ---------------------------------------------------------------- rendering
_RENDER_LOCK = threading.Lock()   # MuPDF documents are not thread-safe


def pdf_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def page_sizes(path: str | Path) -> list[tuple[float, float]]:
    with _RENDER_LOCK, fitz.open(path) as d:
        return [(p.rect.width, p.rect.height) for p in d]


def render_page(path: str | Path, page: int, dpi: int = 300, min_dim: int = 1024) -> Image.Image:
    with _RENDER_LOCK, fitz.open(path) as d:
        p = d[page]
        mn = max(1.0, min(p.rect.width, p.rect.height))
        sdpi = max((min_dim / mn) * 72, dpi)
        pix = p.get_pixmap(matrix=fitz.Matrix(sdpi / 72, sdpi / 72), alpha=False, annots=True)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def scale_to_fit(img: Image.Image, max_size=(3072, 2048), min_size=(1792, 28), grid_size=28):
    """chandra.model.util.scale_to_fit (chandra-ocr 0.3.0, Apache-2.0)."""
    width, height = img.size
    if width <= 0 or height <= 0:
        return img
    original_ar = width / height
    current = width * height
    max_pixels = max_size[0] * max_size[1]
    min_pixels = min_size[0] * min_size[1]
    scale = 1.0
    if current > max_pixels:
        scale = (max_pixels / current) ** 0.5
    elif current < min_pixels:
        scale = (min_pixels / current) ** 0.5
    w_blocks = max(1, round((width * scale) / grid_size))
    h_blocks = max(1, round(w_blocks * (height / width)))
    while w_blocks * h_blocks * grid_size * grid_size > max_pixels:
        if w_blocks == 1 and h_blocks == 1:
            break
        if w_blocks == 1:
            h_blocks -= 1
            continue
        if h_blocks == 1:
            w_blocks -= 1
            continue
        if abs(((w_blocks - 1) / h_blocks) - original_ar) < abs((w_blocks / (h_blocks - 1)) - original_ar):
            w_blocks -= 1
        else:
            h_blocks -= 1
    nw, nh = w_blocks * grid_size, h_blocks * grid_size
    if (nw, nh) == (width, height):
        return img
    return img.resize((nw, nh), resample=Image.Resampling.LANCZOS)


def detect_repeat_token(s: str, base_max_repeats: int = 4, window_size: int = 500,
                        cut_from_end: int = 0, scaling_factor: float = 3.0) -> bool:
    """chandra.model.util.detect_repeat_token (chandra-ocr 0.3.0, Apache-2.0)."""
    if not s:
        return False
    if cut_from_end > 0:
        s = s[:-cut_from_end]
    if not s:
        return False
    for seq_len in range(1, window_size // 2 + 1):
        cand = s[-seq_len:]
        max_repeats = int(base_max_repeats * (1 + scaling_factor / seq_len))
        count, pos = 0, len(s) - seq_len
        if pos < 0:
            continue
        while pos >= 0 and s[pos:pos + seq_len] == cand:
            count += 1
            pos -= seq_len
        if count > max_repeats:
            return True
    return False


# ---------------------------------------------------------------- cache
class PageCache:
    def __init__(self, root: Path | None = DEFAULT_CACHE):
        self.root = Path(root) if root else None

    def key(self, pdf_sha: str, page: int, settings: Settings) -> str:
        blob = json.dumps({"pdf": pdf_sha, "page": page, **settings.key_dict()}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def path(self, pdf_sha: str, page: int, settings: Settings) -> Path | None:
        if self.root is None:
            return None
        return self.root / "pages" / pdf_sha[:16] / f"p{page:04d}-{self.key(pdf_sha, page, settings)[:16]}.json"

    def get(self, pdf_sha: str, page: int, settings: Settings) -> dict | None:
        p = self.path(pdf_sha, page, settings)
        if p is None or not p.exists():
            return None
        try:
            return json.loads(p.read_text())
        except (OSError, ValueError):
            return None

    def put(self, pdf_sha: str, page: int, settings: Settings, rec: dict) -> None:
        p = self.path(pdf_sha, page, settings)
        if p is None:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".tmp{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(json.dumps(rec))
        os.replace(tmp, p)


# ---------------------------------------------------------------- sources
class ChandraClient:
    """Calls the vLLM OpenAI endpoint for one page; caches the native output."""

    def __init__(self, settings: Settings = Settings(), cache: PageCache | None = None,
                 post=None):
        self.s = settings
        self.cache = cache if cache is not None else PageCache()
        self._post = post or self._http_post

    def _http_post(self, body: dict) -> dict:
        req = urllib.request.Request(self.s.base_url.rstrip("/") + "/chat/completions",
                                     data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json",
                                              "Authorization": "Bearer EMPTY"})
        with urllib.request.urlopen(req, timeout=self.s.timeout) as r:
            return json.loads(r.read())

    def health(self) -> bool:
        try:
            with urllib.request.urlopen(self.s.base_url.rstrip("/") + "/models", timeout=5) as r:
                return r.status == 200
        except (OSError, urllib.error.URLError):
            return False

    def _generate(self, b64: str, temperature: float, top_p: float) -> tuple[str, int, str | None, str]:
        body = {"model": self.s.model, "max_tokens": self.s.max_tokens, "temperature": temperature,
                "top_p": top_p,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": OCR_LAYOUT_PROMPT}]}]}
        try:
            resp = self._post(body)
        except urllib.error.URLError as e:
            if isinstance(getattr(e, "reason", None), ConnectionRefusedError):
                return "", 0, "server_down: connection refused", "error"
            return "", 0, f"{type(e).__name__}: {str(e)[:200]}", "error"
        except Exception as e:   # noqa: BLE001 - network / server errors are retried
            return "", 0, f"{type(e).__name__}: {str(e)[:200]}", "error"
        ch = (resp.get("choices") or [{}])[0]
        raw = ((ch.get("message") or {}).get("content")) or ""
        toks = int((resp.get("usage") or {}).get("completion_tokens") or 0)
        return raw, toks, None, ch.get("finish_reason") or "stop"

    def page(self, pdf: str | Path, pdf_sha: str, page: int) -> PageResult:
        w, h = page_sizes(pdf)[page]
        hit = self.cache.get(pdf_sha, page, self.s)
        if hit is not None:
            r = PageResult(page, w, h, hit["native"], hit.get("token_count", 0), hit.get("seconds", 0.0),
                           hit.get("retries", 0), None, True, hit.get("finish", "stop"))
            r.chunks = parse_native(r.native, w, h)
            return r
        t0 = time.time()
        img = scale_to_fit(render_page(pdf, page, self.s.dpi, self.s.min_pdf_image_dim),
                           self.s.max_size, self.s.min_size, self.s.grid)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        raw, toks, err, fin = self._generate(b64, self.s.temperature, self.s.top_p)
        k = 0
        while k < self.s.max_retries and not (err or "").startswith("server_down") and (err or detect_repeat_token(raw) or
                                          (len(raw) > 50 and detect_repeat_token(raw, cut_from_end=50))):
            if err:
                time.sleep(2 * (k + 1))
            raw, toks, err, fin = self._generate(b64, min(self.s.temperature + 0.2 * (k + 1), 0.8), 0.95)
            k += 1
        r = PageResult(page, w, h, raw, toks, round(time.time() - t0, 2), k, err, False,
                       "length" if toks >= self.s.max_tokens else fin)
        if err is None and raw.strip():
            self.cache.put(pdf_sha, page, self.s, {"native": raw, "token_count": toks, "seconds": r.seconds,
                                                   "retries": k, "finish": r.finish,
                                                   "image_size": list(img.size), "settings": self.s.key_dict(),
                                                   "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
        r.chunks = parse_native(raw, w, h)
        return r


class RawDirSource:
    """Offline source: pkg114 transcripts ``<dir>/p{page:04d}.json`` (field ``native``)."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def page(self, pdf: str | Path, pdf_sha: str, page: int) -> PageResult:
        w, h = page_sizes(pdf)[page]
        f = self.root / f"p{page:04d}.json"
        if not f.exists():
            r = PageResult(page, w, h, "", error=f"no transcript {f.name}")
            return r
        d = json.loads(f.read_text())
        r = PageResult(page, w, h, d.get("native") or "", d.get("token_count") or 0,
                       d.get("seconds") or 0.0, 0, d.get("error"), True, d.get("finish") or "stop")
        r.chunks = parse_native(r.native, w, h)
        return r
