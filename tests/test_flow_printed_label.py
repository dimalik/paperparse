"""PKG-93: `sections.number_label` — the label printed in front of a heading's title
("A. Title", "Appendix A: Title") is stored as `Section.number` under "printed"; level,
kind, parent and block membership keep today's ("legacy") values. Headings invented."""

from __future__ import annotations

import pytest
from test_runin import BOLD, Doc, blk, para_head_body, plain

from paperparse.stages import flow

STRUCT = ("id", "level", "kind", "parent", "children", "heading_block_id",
          "heading_block_ids", "block_ids", "page_start", "toc_match", "title_span")


def build(label: str, items: list[tuple[str, str, int | None]]) -> Doc:
    """items: (text, kind, level) with kind "h" (own-line heading), "p" (paragraph) or
    "r" (run-in paragraph "<text>. Body text."); level = the VLM heading level."""
    rows, answer = [], []
    for k, (text, kind, level) in enumerate(items):
        y = 100 + 20 * k
        if kind == "h":
            rows.append((plain(f"l{k}", text, y, BOLD), "heading", 0.5))
            answer.append(blk(f"b{k:03d}", "heading", level=level))
        elif kind == "r":
            rows.append((para_head_body(f"l{k}", text + ".", " Body text follows here.", y),
                         "paragraph", 0.5))
            answer.append(blk(f"b{k:03d}", "paragraph", runin=True))
        else:
            rows.append((plain(f"l{k}", text, y), "paragraph", 0.5))
            answer.append(blk(f"b{k:03d}", "paragraph"))
    d = Doc(rows, cfg={"page_layout": {"runin": True}, "sections": {"number_label": label}})
    d.layout({"blocks": answer, "floats": []})
    d.flow()
    assert not d.verify_errors()
    return d


def both(items):
    leg, pri = build("legacy", items), build("printed", items)
    ls, ps = leg.doc.sections, pri.doc.sections
    assert len(ls) == len(ps)
    for a, b in zip(ls, ps):  # the structure keeps today's value
        assert {k: getattr(a, k) for k in STRUCT} == {k: getattr(b, k) for k in STRUCT}
    # every non-section part of the document is identical
    assert leg.doc.model_dump(exclude={"sections"}) == pri.doc.model_dump(exclude={"sections"})
    return ls, ps


def by_block(secs, i: int):
    return next(s for s in secs if s.heading_block_id == f"p000-b{i:03d}")


BODY = [("1 Introduction", "h", 1), ("Some introductory text here.", "p", None)]


def test_letter_label_in_body():
    items = [*BODY, ("A. Related Work", "h", 2), ("Text of the subsection.", "p", None),
             ("2 Method", "h", 1), ("Text of the method.", "p", None)]
    ls, ps = both(items)
    leg, pri = by_block(ls, 2), by_block(ps, 2)
    assert (leg.number, leg.title) == (None, "A. Related Work")  # pre-edit result
    assert (pri.number, pri.title) == ("A.", "Related Work")
    assert (pri.level, pri.kind) == (2, "body")
    assert pri.parent == by_block(ps, 0).id
    nxt = by_block(ps, 4)
    assert (nxt.kind, nxt.number, nxt.title) == ("body", "2", "Method")


def test_bare_letter_article_unchanged():
    ls, ps = both([*BODY, ("A Note on Convergence", "h", 2), ("Text.", "p", None)])
    for s in (by_block(ls, 2), by_block(ps, 2)):
        assert (s.number, s.title, s.kind) == (None, "A Note on Convergence", "body")


@pytest.mark.parametrize("text,label,title", [
    ("Appendix A: Proofs", "Appendix A:", "Proofs"),
    ("APPENDIX B. Details", "APPENDIX B.", "Details"),
    ("Appendix C Extra Results", "Appendix C", "Extra Results"),
])
def test_appendix_label(text, label, title):
    ls, ps = both([*BODY, (text, "h", 1), ("Appendix text.", "p", None)])
    leg, pri = by_block(ls, 2), by_block(ps, 2)
    assert (leg.number, leg.title, leg.kind) == (None, text, "appendix")
    assert (pri.number, pri.title, pri.kind) == (label, title, "appendix")


def test_appendix_label_alone_unchanged():
    ls, ps = both([*BODY, ("APPENDIX A", "h", 1), ("Appendix text.", "p", None)])
    for s in (by_block(ls, 2), by_block(ps, 2)):
        assert (s.number, s.title, s.kind) == (None, "APPENDIX A", "appendix")


@pytest.mark.parametrize("text,number,title", [
    ("2.1 Method", "2.1", "Method"),
    ("IV. Results", "IV.", "Results"),
    ("A.1 Lemma", "A.1", "Lemma"),
])
def test_numbered_headings_unchanged(text, number, title):
    ls, ps = both([*BODY, (text, "h", 2), ("Text.", "p", None)])
    a, b = by_block(ls, 2), by_block(ps, 2)
    assert (a.number, a.title) == (b.number, b.title) == (number, title)


def test_runin_letter_label():
    ls, ps = both([*BODY, ("B. Setup", "r", None)])
    leg, pri = by_block(ls, 2), by_block(ps, 2)
    assert leg.title_span == pri.title_span == (0, len("B. Setup"))
    assert (leg.number, leg.title) == (None, "B. Setup")
    assert (pri.number, pri.title) == ("B.", "Setup")


def test_split_printed_label():
    assert flow.split_printed_label("A.  Related   Work") == ("A.", "Related Work")
    assert flow.split_printed_label("appendix 2: Proofs") == ("appendix 2:", "Proofs")
    assert flow.split_printed_label("Appendix IV Tables") == ("Appendix IV", "Tables")
    for t in ("A Note", "A.", "APPENDIX A", "a. lower", "Appendix", "Appendices A Proofs",
              "Appendix Implementation"):
        assert flow.split_printed_label(t) is None, t
