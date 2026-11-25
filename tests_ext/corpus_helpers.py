"""Build a small synthetic ``paperparse-chandra/1`` dict for the corpus tests."""

from __future__ import annotations

SHA = "abcdef0123456789" + "0" * 48
TITLE = "Synthetic Paper on Widgets"
TABLE_ROWS = 40


def _sentences(n: int, word: str) -> str:
    return " ".join(f"Sentence {i} talks about {word} in some detail here." for i in range(n))


def make_doc() -> dict:
    blocks: list[dict] = []
    sections: list[dict] = []

    def add(bid, role, md, *, page=0, flow=True, **extra):
        b = {"id": bid, "page": page, "bbox": [10.0, 10.0 + len(blocks), 200.0, 30.0 + len(blocks)],
             "label": role, "role": role, "order": None, "text": md, "md": md, "html": "", "flags": []}
        b.update(extra)
        if flow:
            b["order"] = sum(1 for x in blocks if x["order"] is not None)
        blocks.append(b)
        if role in ("title", "heading"):
            sections.append({"id": f"s{len(sections):03d}", "block_id": bid, "title": md,
                             "level": extra.get("level", 1), "number": None, "page": page})
        return b

    add("p000-b000", "page_header", "FURNITUREWORD header", flow=False)
    add("p000-b001", "title", TITLE)
    add("p000-b002", "author_info", "Ada AUTHORWORD, Widget University")
    add("p000-b003", "abstract", "We study ABSTRACTWORD widgets. They are small.")
    add("p000-b004", "heading", "1 Introduction", level=2)
    add("p000-b005", "paragraph", "Widgets are everywhere. INTROWORD widgets matter a lot.")
    add("p000-b006", "paragraph", "MERGEDWORD tail of a split paragraph.", merged_into="p000-b005")
    add("p000-b007", "paragraph", "Second intro paragraph about gadgets.")
    add("p001-b000", "heading", "3 Method", level=2, page=1)
    add("p001-b001", "paragraph", "The method has two parts.", page=1)
    add("p001-b002", "heading", "3.1 Details", level=3, page=1)
    add("p001-b003", "paragraph", "First we compute things. The energy is defined as follows.", page=1)
    add("p001-b004", "equation", "", page=1, latex="E = m c^2")
    add("p001-b005", "paragraph", "Here m is mass and c is LIGHTWORD speed. More text follows.", page=1)
    add("p001-b006", "equation", "", page=1)  # no LaTeX: no equation record
    add("p001-b007", "table_caption", "Table 1: CAPTIONWORD results.", page=1)
    rows = "\n".join(f"| row{i} | {i} |" for i in range(TABLE_ROWS))
    add("p001-b008", "table_body", f"| name | value |\n|---|---|\n{rows}", page=1, caption_id="p001-b007")
    add("p001-b009", "figure", "", page=1, caption_id="p001-b010", image="figures/p001-b009.png",
        alt="A diagram of FIGALTWORD widgets.", subcaptions=["(a) left"])
    add("p001-b010", "figure_caption", "Figure 1: Widget FIGCAPWORD overview.", page=1)
    add("p002-b000", "heading", "4 Long", level=2, page=2)
    add("p002-b001", "paragraph", _sentences(240, "LONGWORD"), page=2)  # ~3000 tokens
    add("p002-b002", "heading", "5 Short", level=2, page=2)
    for i in range(30):
        add(f"p002-b{10 + i:03d}", "paragraph", _sentences(2, f"short{i}"), page=2)
    add("p003-b000", "heading", "References", level=2, page=3)
    add("p003-b001", "reference_entry", "[1] A. Author. REFWORD paper. 2020.", page=3)
    add("p003-b002", "footnote", "FOOTWORD note text.", page=3, flow=False)

    by = {b["id"]: b for b in blocks}
    flow = [b for b in blocks if b["order"] is not None and not b.get("merged_into")]
    tables = [{"id": b["id"], "page": b["page"], "bbox": b["bbox"], "caption_id": b.get("caption_id"),
               "md": b["md"], "html": ""} for b in flow if b["role"] == "table_body"]
    figures = [{"id": b["id"], "page": b["page"], "bbox": b["bbox"], "caption_id": b.get("caption_id"),
                "image": b.get("image"), "alt": b.get("alt"), "subcaptions": b.get("subcaptions", [])}
               for b in flow if b["role"] == "figure"]
    equations = [{"id": b["id"], "page": b["page"], "bbox": b["bbox"], "latex": b.get("latex")}
                 for b in flow if b["role"] == "equation"]
    fn = by["p003-b002"]
    return {
        "schema": "paperparse-chandra/1",
        "source": {"path": "/x.pdf", "sha256": SHA, "page_count": 4, "pages_parsed": [0, 1, 2, 3]},
        "pipeline": {"name": "paperparse-chandra", "version": "1.0.0", "recognition": {"model_id": "chandra@test"}},
        "pages": [{}, {}, {}, {}],
        "blocks": blocks, "sections": sections, "tables": tables, "figures": figures, "equations": equations,
        "footnotes": [{"id": fn["id"], "page": fn["page"], "bbox": fn["bbox"], "text": fn["md"]}],
        "references": [{"id": "r001", "text": "[1] A. Author. REFWORD paper. 2020.", "block_id": "p003-b001",
                        "page": 3}],
        "furniture": [{"id": "p000-b000", "page": 0, "bbox": by["p000-b000"]["bbox"], "role": "page_header",
                       "text": "FURNITUREWORD header"}],
    }


PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


def write_parse_dir(root, *, stem: str = "paper", sha: str | None = None, pdf: bytes | None = None,
                    md: bool = True, figures: bool = True, doc: dict | None = None):
    """Write a fake ``paperparse-chandra parse`` output directory: ``<stem>.json``, ``<stem>.md``,
    ``figures/p001-b009.png``. ``pdf`` writes ``<root>/<stem>.pdf`` and points ``source`` at it
    (sha256 of the bytes unless ``sha`` is given). Returns the directory."""
    import hashlib
    import json
    from pathlib import Path

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    d = doc if doc is not None else make_doc()
    d["pipeline"]["base_url"] = "http://127.0.0.1:30114/v1"
    if pdf is not None:
        (root / f"{stem}.pdf").write_bytes(pdf)
        d["source"]["path"] = str(root / f"{stem}.pdf")
        d["source"]["sha256"] = hashlib.sha256(pdf).hexdigest()
    if sha is not None:
        d["source"]["sha256"] = sha
    (root / f"{stem}.json").write_text(json.dumps(d), encoding="utf-8")
    if md:
        (root / f"{stem}.md").write_text(f"# {TITLE}\n\nWidgets.\n", encoding="utf-8")
    if figures:
        (root / "figures").mkdir(exist_ok=True)
        (root / "figures" / "p001-b009.png").write_bytes(PNG)
    return root
