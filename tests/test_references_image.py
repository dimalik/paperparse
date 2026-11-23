"""PKG-52: bibliography split from the page image (`references.split_view: image`).

FakeLLM / stub server only; invented two-column bibliographies (no benchmark content).
The fixture prints the list in two columns per page but puts every line of a page into one
block sorted by height, so the text-layer order alternates between the columns (the
column-collapse case). The fake model answers from the printed structure, by line text.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from paperparse import textnorm
from paperparse.config import Config
from paperparse.context import ParseContext, make_block
from paperparse.llm import FakeLLM, LLMBadOutput
from paperparse.llm.prompts import references as prompt
from paperparse.llm.schema_check import validate
from paperparse.model import Block
from paperparse.pdf.atoms import Char, DocAtoms, Line, PageAtoms, Span
from paperparse.pipeline import _new_document
from paperparse.stages import citations as cs
from paperparse.stages import references as rs

REPO = Path(__file__).resolve().parents[1]
ATTENTION = REPO / "papers" / "attention.pdf"
CHAR_W = 4.0
LEAD = 12.0
COL_X = (60.0, 320.0)

# printed structure: (page, column, entry lines); an entry may continue on the next page
NUMBERED = [
    (0, 0, ["[1] A. Able and B. Baker, Counting small things in", "practice, J. Ex. 3, 2001."]),
    (0, 0, ["[2] C. Cole, Notes on larger things, in Proc. of", "the Example Workshop, 2003."]),
    (0, 1, ["[3] D. Dale, A survey of middle things, Example", "Press, 2005."]),
    (0, 1, ["[4] E. Eve and F. Fox, Things that continue over"]),
    (1, 0, ["a page break, Rev. Ex. 9, 2007."]),          # continues [4]
    (1, 0, ["[5] G. Gray, Last things first, Ex. Letters 4,", "pp. 10-19, 2009."]),
    (1, 1, ["[6] H. Hale, The final word on things, Example", "Annals 12, 2011."]),
]

AUTHOR_YEAR = [
    (0, 0, ["Able, A. (2001). Counting small things in", "practice. J. Ex. 3."]),
    (0, 0, ["Cole, C. (2003). Notes on larger things.", "Example Workshop."]),
    (0, 1, ["Dale, D. (2005). A survey of middle", "things. Example Press."]),
    (0, 1, ["Eve, E. (2007). Things that continue.", "Rev. Ex. 9."]),
]


class TwoCol:
    """Pages of a two-column bibliography; one collapsed block per page."""

    def __init__(self, spec, extra: dict[int, list[tuple[int, str]]] | None = None) -> None:
        self.spec = spec
        self.extra = extra or {}  # page -> [(column, text)] printed first (heading, ...)

    def build(self, llm=None, **ref_cfg) -> ParseContext:
        n_pages = max(p for p, _, _ in self.spec) + 1
        pages = [PageAtoms(index=i, width=612.0, height=792.0, rotation=0,
                           text_layer="native") for i in range(n_pages)]
        y_next = {(p, c): 60.0 for p in range(n_pages) for c in (0, 1)}
        self.printed: list[list[Line]] = []  # entries in printed order (lines)
        self.other_lines: list[Line] = []
        k = {p: 0 for p in range(n_pages)}

        def mk(page: int, col: int, text: str) -> Line:
            y = y_next[(page, col)]
            y_next[(page, col)] = y + LEAD
            x0 = COL_X[col]
            chars = [Char(c=c, bbox=(x0 + i * CHAR_W, y, x0 + (i + 1) * CHAR_W, y + 10))
                     for i, c in enumerate(text)]
            bb = (x0, y, x0 + max(1, len(text)) * CHAR_W, y + 10.0)
            sp = Span(text=text, bbox=bb, font="Times-Roman", size=8.0, flags=0, color=0,
                      origin=(x0, y + 10), chars=chars)
            ln = Line(id=f"p{page:03d}-l{k[page]:04d}", page=page, bbox=bb, spans=[sp],
                      text=text, dir=(1.0, 0.0), baseline_y=y + 10, src_block=0)
            k[page] += 1
            pages[page].lines.append(ln)
            return ln

        for p, items in self.extra.items():
            for col, text in items:
                self.other_lines.append(mk(p, col, text))
        for i, (p, col, texts) in enumerate(self.spec):
            ent = [mk(p, col, t) for t in texts]
            numbered = self.spec[0][2][0].startswith("[")
            if numbered and not texts[0].startswith("["):  # continues the previous entry
                self.printed[-1].extend(ent)
            else:
                self.printed.append(ent)
        atoms = DocAtoms(path="bib.pdf", sha256="0" * 64, pages=pages)
        cfg = Config(use_llm=llm is not None, references=ref_cfg)
        ctx = ParseContext(pdf_path=Path("bib.pdf"), config=cfg, llm=llm, atoms=atoms)
        ctx.lexicon = textnorm.build_lexicon(ln.text for pa in pages for ln in pa.lines)
        ctx.doc = _new_document(ctx)
        blocks: list[Block] = []
        for pa in pages:
            lines = sorted(pa.lines, key=lambda ln: (ln.bbox[1], ln.bbox[0]))  # collapsed
            b = make_block(ctx, pa.index, 0, lines)
            b.role = "reference_entry"
            b.column = 0
            blocks.append(b)
            ctx.rule_order[pa.index] = [b.id]
            ctx.page_order[pa.index] = [b.id]
        ctx.doc.blocks = blocks
        return ctx


def rows_of(messages) -> tuple[int, dict[str, str], list[str]]:
    """(0-based page, text -> line id, raw row strings) of an image split request."""
    text = messages[1]["content"][1]["text"]
    page = int(re.match(r"Page (\d+) of", text).group(1)) - 1
    rows = [r for r in text.split("\n") if re.match(r"L\d{3}", r)]
    by_text = {}
    for r in rows:
        lid, _x, _y, t = (s.strip() for s in r.split(" | ", 3))
        by_text[t] = lid.rstrip("*")
    return page, by_text, rows


def truth(tc: TwoCol, page: int, by_text: dict[str, str]) -> dict:
    """The printed answer for `page`: entries in reading order, extras in `other`."""
    entries = []
    first_cont = False
    for ent in tc.printed:
        on = [ln for ln in ent if ln.page == page]
        if not on:
            continue
        if not entries and ent[0].page < page:
            first_cont = True
        entries.append([by_text[ln.text] for ln in on])
    other = [by_text[ln.text] for ln in tc.other_lines if ln.page == page]
    return {"entries": entries, "other": other, "first_continues": first_cont}


def null_fields(messages, **kw):
    ids = re.findall(r"^\[(r\d+)\]", messages[1]["content"], re.M)
    return json.dumps([{"id": i, "authors": [], "title": None, "venue": None, "year": None,
                        "volume": None, "pages": None} for i in ids])


def fake(tc: TwoCol, mutate=None) -> FakeLLM:
    """FakeLLM answering the image split from the printed truth; `mutate(page, attempt,
    answer)` may change or replace it (an exception instance is raised)."""
    def respond(messages, **kw):
        if kw["stage"] == "references":
            return null_fields(messages)
        assert kw["stage"] == "references_split"
        page, by_text, _ = rows_of(messages)
        ans = truth(tc, page, by_text)
        if mutate is not None:
            ans = mutate(page, kw["attempt"], ans)
        return ans
    return FakeLLM(respond)


@pytest.fixture(autouse=True)
def no_render(monkeypatch):
    """No PDF behind the fixtures: record the dpi of every page image instead."""
    seen: list[tuple[int, int]] = []

    def png(ctx, page, dpi):
        seen.append((page, dpi))
        return f"PNG{page}@{dpi}".encode()
    monkeypatch.setattr(rs, "_page_png", png)
    return seen


def run_image(tc: TwoCol, llm, **cfg) -> ParseContext:
    ctx = tc.build(llm, split_view="image", **cfg)
    rs.run(ctx)
    return ctx


def diag(ctx, code):
    return [d for d in ctx.doc.diagnostics if d.code == code]


def raw_of(ctx, lines: list[Line]) -> str:
    return textnorm.join_lines([ln.text for ln in lines], ctx.lexicon).text


def split_calls(llm):
    return [c for c in llm.calls if c["stage"] == "references_split"]


# ---------------------------------------------------------------- the main case

def test_fixture_is_collapsed():
    ctx = TwoCol(NUMBERED).build()
    lines = rs.reference_lines(ctx)
    # left and right column lines alternate in the text-layer order
    assert [ln.bbox[0] for ln in lines[:4]] == [COL_X[0], COL_X[1], COL_X[0], COL_X[1]]


def test_two_columns_alternating_give_printed_entries():
    tc = TwoCol(NUMBERED)
    llm = fake(tc)
    ctx = run_image(tc, llm)
    refs = ctx.doc.references
    assert [r.label for r in refs] == ["[1]", "[2]", "[3]", "[4]", "[5]", "[6]"]
    assert [r.raw for r in refs] == [raw_of(ctx, e) for e in tc.printed]
    assert "page break" in refs[3].raw  # [4] continues on the next page
    # the stored order is what reference_lines returns, and citations recover each run
    seq = rs.reference_lines(ctx)
    assert seq == [ln for e in tc.printed for ln in e]
    by_ref = cs.reference_lines_by_ref(ctx)
    assert [by_ref[r.id] for r in refs] == tc.printed
    assert ctx.prompt_versions["references_split"] == prompt.SPLIT_IMAGE_VERSION
    assert ctx.prompt_versions["references"] == prompt.VERSION
    assert ctx.stage_methods["references"] == "llm"
    assert "strategy image, 6 entries" in diag(ctx, "reference_split_strategy")[0].message
    assert not diag(ctx, "reference_split_retry") and not diag(ctx, "reference_split_invariant")
    assert len(split_calls(llm)) == 2  # one call per page, no retry


def test_first_continues_ignored_on_first_page():
    tc = TwoCol(NUMBERED)

    def mut(page, attempt, ans):
        if page == 0:
            ans["first_continues"] = True
        return ans
    ctx = run_image(tc, fake(tc, mut))
    assert [r.label for r in ctx.doc.references][:2] == ["[1]", "[2]"]
    assert len(ctx.doc.references) == 6


def test_first_continues_false_keeps_part_as_own_entry():
    tc = TwoCol(NUMBERED)

    def mut(page, attempt, ans):
        if page == 1:
            ans["first_continues"] = False
        return ans
    ctx = run_image(tc, fake(tc, mut))
    refs = ctx.doc.references
    assert len(refs) == 7 and refs[4].raw.startswith("a page break")
    # an unlabelled entry between labelled ones violates I-a on page 1 (re-asked; the
    # re-ask gives the same answer, so the warning stays)
    assert [d.message for d in diag(ctx, "reference_split_retry")] == ["page 1: re-asked (I-a)"]
    assert diag(ctx, "reference_split_invariant")[0].message.startswith("page 1:")


# ---------------------------------------------------------------- invariants and retry

@pytest.mark.parametrize("kind", ["missing", "twice"])
def test_id_missing_or_twice_is_reasked_and_repaired(kind):
    tc = TwoCol(NUMBERED)

    def mut(page, attempt, ans):
        if page == 0 and attempt == 0:
            if kind == "missing":
                ans["entries"][1] = ans["entries"][1][:1]
            else:
                ans["entries"][2] = ans["entries"][2] + ans["entries"][0][:1]
        return ans
    llm = fake(tc, mut)
    ctx = run_image(tc, llm)
    assert [r.raw for r in ctx.doc.references] == [raw_of(ctx, e) for e in tc.printed]
    assert [d.message for d in diag(ctx, "reference_split_retry")] == ["page 0: re-asked (I-p)"]
    assert not diag(ctx, "reference_split_invariant")
    assert not diag(ctx, "reference_split_page_fallback")
    retry = [c for c in split_calls(llm) if c["attempt"] == 1]
    assert len(retry) == 1
    assert prompt.RETRY_SENTENCES["I-p"] in retry[0]["messages"][1]["content"][1]["text"]


def test_label_gap_found_on_the_right_page_and_repaired():
    tc = TwoCol(NUMBERED)

    def mut(page, attempt, ans):
        if page == 1 and attempt == 0:  # [6] before [5]
            e = ans["entries"]
            ans["entries"] = [e[0], e[2], e[1]]
        return ans
    llm = fake(tc, mut)
    ctx = run_image(tc, llm)
    assert [r.label for r in ctx.doc.references] == ["[1]", "[2]", "[3]", "[4]", "[5]", "[6]"]
    assert [d.message for d in diag(ctx, "reference_split_retry")] == ["page 1: re-asked (I-a)"]
    retry = [c for c in split_calls(llm) if c["attempt"] == 1]
    assert len(retry) == 1 and "Page 2 of 2" in retry[0]["messages"][1]["content"][1]["text"]
    assert prompt.RETRY_SENTENCES["I-a"] in retry[0]["messages"][1]["content"][1]["text"]
    assert not diag(ctx, "reference_split_invariant")


def test_retry_still_violating_warns_and_keeps_the_better_answer():
    def mut(page, attempt, ans):
        if page == 1:
            e = ans["entries"]
            # both answers put [6] before [5]; the first also cuts a letterless line off
            ans["entries"] = [e[0], e[2], e[1]]
            if attempt == 0:
                ans["entries"] = [e[0], e[2], e[1][:1], e[1][1:]]
        return ans
    tc_spec = [*NUMBERED[:-2], (1, 0, ["[5] G. Gray, Last things first, Ex. Letters 4,",
                                       "10-19, 2009."]), NUMBERED[-1]]
    tc = TwoCol(tc_spec)
    ctx = run_image(tc, fake(tc, mut))
    labels = [r.label for r in ctx.doc.references]
    assert labels == ["[1]", "[2]", "[3]", "[4]", "[6]", "[5]"]  # second answer kept
    assert [d.message for d in diag(ctx, "reference_split_retry")] == \
        ["page 1: re-asked (I-b, I-a)"]
    (w,) = diag(ctx, "reference_split_invariant")
    assert w.severity == "warn" and w.message == "page 1: still violated after the re-ask: I-a"


def test_retry_with_as_many_violations_keeps_the_first_answer():
    tc = TwoCol(NUMBERED)

    def mut(page, attempt, ans):
        if page == 1:
            e = ans["entries"]
            ans["entries"] = [e[0], e[2], e[1]]  # [6] before [5]: I-a on both answers
            if attempt == 1:  # same order, a line of [6] sent to "other" (I-p still holds)
                ans["entries"] = [e[0], e[2][:1], e[1]]
                ans["other"] = ans["other"] + e[2][1:]
        return ans
    ctx = run_image(tc, fake(tc, mut))
    six = next(r for r in ctx.doc.references if r.label == "[6]")
    assert six.raw.endswith("Annals 12, 2011.")  # tie -> the first answer
    assert diag(ctx, "reference_split_invariant")


def test_no_answer_with_every_id_falls_back_to_rule_order():
    tc = TwoCol(NUMBERED)

    def mut(page, attempt, ans):
        if page == 0:
            return LLMBadOutput("bad") if attempt == 0 else {**ans, "entries": ans["entries"][1:]}
        return ans
    llm = fake(tc, mut)
    ctx = run_image(tc, llm)
    (w,) = diag(ctx, "reference_split_page_fallback")
    assert w.severity == "warn" and w.message.startswith("page 0:")
    assert [d.message for d in diag(ctx, "reference_split_retry")] == ["page 0: re-asked (I-p)"]
    refs = ctx.doc.references
    # page 0 in today's (alternating) order split at the label lines; page 1 from the model,
    # its first_continues ignored because the previous page fell back
    base = rs._flow_reference_lines(ctx)
    page0 = [ln for ln in base if ln.page == 0]
    assert rs.reference_lines(ctx)[:len(page0)] == page0
    assert refs[4].raw.startswith("a page break")
    assert ctx.stage_methods["references"] == "llm"


def test_all_pages_failing_is_the_rule_fallback():
    tc = TwoCol(NUMBERED)
    ctx = run_image(tc, fake(tc, lambda p, a, ans: LLMBadOutput("bad")))
    assert len(diag(ctx, "reference_split_page_fallback")) == 2
    assert "strategy rules" in diag(ctx, "reference_split_strategy")[0].message
    assert ctx.stage_methods["references"] == "fallback"


def test_unlabelled_bibliography_has_no_label_check():
    tc = TwoCol(AUTHOR_YEAR)

    def mut(page, attempt, ans):
        ans["entries"] = ans["entries"][::-1]  # any order: I-a does not apply
        return ans
    llm = fake(tc, mut)
    ctx = run_image(tc, llm)
    assert len(ctx.doc.references) == 4
    assert ctx.doc.references[0].raw.startswith("Eve, E.")
    assert not diag(ctx, "reference_split_retry")
    assert len(split_calls(llm)) == 1


def test_other_lines_are_left_out():
    tc = TwoCol(NUMBERED, extra={0: [(0, "References")], 1: [(1, "Running text of the paper.")]})
    ctx = run_image(tc, fake(tc))
    refs = ctx.doc.references
    assert [r.raw for r in refs] == [raw_of(ctx, e) for e in tc.printed]
    assert not any("References" == r.raw or "Running text" in r.raw for r in refs)
    (d,) = diag(ctx, "reference_lines_not_bibliography")
    assert d.severity == "info" and d.message.startswith("2 ")
    assert all(b.role == "reference_entry" for b in ctx.doc.blocks)  # not re-roled
    assert all(ln not in rs.reference_lines(ctx) for ln in tc.other_lines)


def test_unavailable_llm_is_the_rule_path():
    from paperparse.llm import LLMUnavailable
    tc = TwoCol(NUMBERED)
    llm = FakeLLM(lambda m, **kw: LLMUnavailable("down"))
    ctx = run_image(tc, llm)
    assert "strategy rules" in diag(ctx, "reference_split_strategy")[0].message
    assert all(c["stage"] != "references_split" or c["attempt"] == 0 for c in llm.calls)


def test_no_llm_is_the_rule_path():
    tc = TwoCol(NUMBERED)
    ctx = tc.build(None, split_view="image")
    rs.run(ctx)
    assert ctx.stage_methods["references"] == "rules"
    assert rs.LINES_KEY not in ctx.scratch
    assert "references_split" not in ctx.prompt_versions


# ---------------------------------------------------------------- request shape

def test_request_shape(no_render):
    tc = TwoCol(NUMBERED)

    def mut(page, attempt, ans):
        if page == 1 and attempt == 0:
            ans["entries"] = ans["entries"][:-1]
        return ans
    llm = fake(tc, mut)
    ctx = run_image(tc, llm, split_retry_dpi=220)
    calls = split_calls(llm)
    assert [c["attempt"] for c in calls] == [0, 0, 1]
    assert no_render == [(0, 144), (1, 144), (1, 220)]  # layout_dpi, then the retry dpi
    base = rs._flow_reference_lines(ctx)
    hints = rs.rule_starts(ctx, base) | {0}
    for c, page in zip(calls, (0, 1, 1)):
        assert c["prompt_version"] == "references_split_image/v1"
        assert c["think"] is False and c["temperature"] == 0.0
        sys_msg, user = c["messages"]
        assert sys_msg["content"] == prompt.SPLIT_IMAGE_SYSTEM
        img, txt = user["content"]
        assert img["type"] == "image_url" and img["image_url"]["url"].startswith(
            "data:image/png;base64,")
        idx = [i for i, ln in enumerate(base) if ln.page == page]
        _, _, rows = rows_of(c["messages"])
        assert len(rows) == len(idx)
        for row, i in zip(rows, idx):  # ids over the whole document, today's order
            lid, x, y, text = row.split(" | ", 3)
            assert lid == f"L{i:03d}" + ("*" if i in hints else "")
            assert int(x) == round(base[i].bbox[0] / 612.0 * 1000)
            assert int(y) == round(base[i].bbox[1] / 792.0 * 1000)
            assert text == base[i].text[:prompt.LINE_CHARS]
        assert c["max_tokens"] == 300 + 8 * len(idx)
        enum = c["json_schema"]["properties"]["entries"]["items"]["items"]["enum"]
        assert enum == [f"L{i:03d}" for i in idx]
        assert c["json_schema"]["properties"]["other"]["items"]["enum"] == enum
    assert prompt.RETRY_SENTENCES["I-p"] in calls[2]["messages"][1]["content"][1]["text"]
    assert prompt.RETRY_SENTENCES["I-p"] not in calls[1]["messages"][1]["content"][1]["text"]


def test_image_schema_and_budget():
    s = prompt.split_image_schema(["L000", "L001"])
    assert validate({"entries": [["L001", "L000"]], "other": [], "first_continues": False},
                    s) == []
    assert validate({"entries": [["L002"]], "other": [], "first_continues": False}, s) != []
    assert validate({"entries": [], "other": []}, s) != []
    assert prompt.split_image_max_tokens(10) == 380
    assert prompt.VERSION == "references/v2"  # the text view's version is unchanged
    assert "never text" in prompt.SPLIT_IMAGE_SYSTEM


# ---------------------------------------------------------------- text view unchanged

@pytest.mark.skipif(not ATTENTION.exists(), reason="papers/attention.pdf missing")
def test_image_view_is_the_default_and_text_view_unchanged_on_attention():
    from helpers_llm import schema_responder

    from paperparse.llm.cache import canonical_json, normalize_messages
    from paperparse.pipeline import parse

    def run(cfg):
        llm = FakeLLM(schema_responder(), max_concurrency=1)
        doc = parse(ATTENTION, cfg, llm=llm)
        d = json.loads(doc.model_dump_json())
        d["pipeline"]["config_hash"] = "X"
        bodies = [canonical_json({**{k: v for k, v in c.items() if k != "messages"},
                                  "messages": normalize_messages(c["messages"])})
                  for c in llm.calls]
        return d, bodies
    assert Config().references.split_view == "image"  # PKG-86
    # PKG-67 flip: runin_extent pinned at "style", the value of the code fingerprinted here
    # PKG-126 flip: column_check / cont_interposed pinned at their pre-PKG-126 values
    # PKG-139 phase V flip: caption_policy pinned at "protected", its value before the flip
    d0, b0 = run(Config(references={"split_view": "text"},
                        page_layout={"runin_extent": "style", "caption_policy": "protected"},
                        layout={"column_check": "off"}, cont_interposed="keep"))
    # the 81 request bodies of the text view, byte-identical to the default before PKG-86
    # (fingerprint taken on the pre-PKG-86 source with the default config)
    import hashlib
    digest = hashlib.sha256(("\n".join(b0) + "\n").encode()).hexdigest()[:16]
    assert (len(b0), digest) == (81, "344f428c079f5a19")
    split = [json.loads(b) for b in b0 if '"references_split"' in b]
    assert split and all(s["prompt_version"] == "references/v2" for s in split)
    assert all(isinstance(m["content"], str) for s in split for m in s["messages"])


# ---------------------------------------------------------------- ro replay

def test_ro_replay_of_an_image_run_issues_no_attempt(tmp_path):
    from helpers_llm import Stub, completion

    from paperparse.llm import LLMCache, LLMClient

    tc = TwoCol(NUMBERED)
    stub = Stub()

    def respond(body):
        msgs = body["messages"]
        if isinstance(msgs[1]["content"], str):  # fields
            return 200, completion(null_fields(msgs))
        page, by_text, _ = rows_of(msgs)
        ans = truth(tc, page, by_text)
        if page == 1 and prompt.RETRY_SENTENCES["I-a"] not in msgs[1]["content"][1]["text"]:
            e = ans["entries"]
            ans["entries"] = [e[0], e[2], e[1]]  # forces one re-ask
        return 200, completion(json.dumps(ans))
    stub.respond = respond
    out = []
    try:
        for mode in ("rw", "ro"):
            n0 = len(stub.requests)
            ctx = tc.build(None, split_view="image")
            ctx.config = Config(references={"split_view": "image"})
            ctx.llm = LLMClient(base_url=stub.url, model_tag="t",
                                cache=LLMCache(tmp_path / "c", mode), sleep=lambda s: None)
            rs.run(ctx)
            out.append((ctx, len(stub.requests) - n0))
    finally:
        stub.close()
    (rw, n_rw), (ro, n_ro) = out
    assert n_rw == 4 and n_ro == 0  # 2 pages + 1 re-ask + 1 fields batch
    assert [r.model_dump() for r in rw.doc.references] == \
        [r.model_dump() for r in ro.doc.references]
    assert [r.label for r in ro.doc.references] == ["[1]", "[2]", "[3]", "[4]", "[5]", "[6]"]
    assert ([(d.code, d.message) for d in rw.doc.diagnostics]
            == [(d.code, d.message) for d in ro.doc.diagnostics])
    assert ro.llm.stats["references_split"]["attempts"] == 0
    assert ro.llm.stats["references"]["attempts"] == 0


# ---------------------------------------------------------------- line provenance (PKG-86)

def test_line_ids_image_view_printed_order_and_verify_clean():
    from paperparse.verify import verify
    tc = TwoCol(NUMBERED)
    ctx = run_image(tc, fake(tc))
    refs = ctx.doc.references
    assert [r.line_ids for r in refs] == [[ln.id for ln in e] for e in tc.printed]
    for r in refs:
        assert r.raw == textnorm.join_lines([ctx.line(i).text for i in r.line_ids],
                                            ctx.lexicon).text
    # the collapsed block's joined text does not contain [1] (columns interleave) ...
    blk = ctx.doc.blocks[0]
    assert textnorm.squash(refs[0].raw) not in textnorm.squash(blk.text)
    # ... and the line-level clause accepts every entry
    for b in ctx.doc.blocks:
        b.order = b.page
    diags = verify(ctx.doc, ctx.atoms, ctx.lexicon)
    assert not [d for d in diags if d.code == "derived_text_mismatch"]
    assert not [d for d in diags if d.code == "reference_block_lines_unused"]


def test_line_ids_image_view_other_lines_counted_unused():
    from paperparse.verify import verify
    tc = TwoCol(NUMBERED, extra={1: [(1, "Running text of the paper.")]})
    ctx = run_image(tc, fake(tc))
    assert all(r.line_ids for r in ctx.doc.references)
    for b in ctx.doc.blocks:
        b.order = b.page
    diags = verify(ctx.doc, ctx.atoms, ctx.lexicon)
    assert not [d for d in diags if d.code == "derived_text_mismatch"]
    (d,) = [d for d in diags if d.code == "reference_block_lines_unused"]
    assert d.severity == "warn" and d.message.startswith("1 ")


def test_line_ids_image_view_rule_fallback():
    tc = TwoCol(NUMBERED)
    ctx = tc.build(None, split_view="image")
    rs.run(ctx)
    refs = ctx.doc.references
    assert ctx.stage_methods["references"] == "rules" and refs
    assert [i for r in refs for i in r.line_ids] == [ln.id for ln in rs.reference_lines(ctx)]


# ---------------------------------------------------------------- I-e (PKG-106)

I_E = ('Your answer listed no entry, although the lines of this page were read as part of the '
       'bibliography. Look at the page again: if it shows bibliography entries, list them; put '
       'a line in "other" only if it is not part of the bibliography.')


def _empty_page1(second=None):
    """Page 1's first answer lists no entry (every row in `other`, I-p holds); `second`
    (page, ans) -> answer of the re-ask, default the printed truth."""
    def mut(page, attempt, ans):
        if page == 1 and attempt == 0:
            ids = [i for e in ans["entries"] for i in e] + ans["other"]
            return {"entries": [], "other": ids, "first_continues": False}
        if page == 1 and attempt == 1 and second is not None:
            return second(ans)
        return ans
    return mut


def _refs(ctx):
    return [r.model_dump() for r in ctx.doc.references]


def _split_bodies(llm):
    return [(c["attempt"], c["messages"][1]["content"][1]["text"]) for c in split_calls(llm)]


def test_i_e_sentence_verbatim():
    assert prompt.RETRY_SENTENCES["I-e"] == I_E


def test_i_e_key_default_on():
    assert Config().references.split_empty_retry is True


def test_i_e_empty_first_answer_reasked_and_second_answer_used():
    tc = TwoCol(NUMBERED)
    llm = fake(tc, _empty_page1())
    ctx = run_image(tc, llm, split_empty_retry=True)
    assert [r.raw for r in ctx.doc.references] == [raw_of(ctx, e) for e in tc.printed]
    assert [d.message for d in diag(ctx, "reference_split_retry")] == ["page 1: re-asked (I-e)"]
    retry = [c for c in split_calls(llm) if c["attempt"] == 1]
    assert len(retry) == 1
    text = retry[0]["messages"][1]["content"][1]["text"]
    assert "Page 2 of 2" in text and text.endswith("\n" + I_E)
    (d,) = diag(ctx, "reference_split_empty")
    assert d.severity == "info" and d.message == "page 1: second answer: 3 entries"
    assert not diag(ctx, "reference_lines_not_bibliography")


def test_i_e_second_answer_again_empty_leaves_todays_result():
    tc = TwoCol(NUMBERED)
    again = _empty_page1()
    on = run_image(tc, fake(tc, _empty_page1(second=lambda ans: again(1, 0, ans))),
                   split_empty_retry=True)
    off = run_image(tc, fake(tc, _empty_page1()), split_empty_retry=False)
    assert _refs(on) == _refs(off)
    assert [r.label for r in on.doc.references] == ["[1]", "[2]", "[3]", "[4]"]
    assert [d.message for d in diag(on, "reference_split_empty")] == \
        ["page 1: second answer: no entry"]
    assert [d.message for d in diag(on, "reference_lines_not_bibliography")] == \
        [d.message for d in diag(off, "reference_lines_not_bibliography")]


@pytest.mark.parametrize("kind", ["missing_id", "bad_output"])
def test_i_e_unusable_second_answer_keeps_the_first(kind):
    tc = TwoCol(NUMBERED)

    def second(ans):
        if kind == "bad_output":
            return LLMBadOutput("not json")
        ans["entries"][1] = ans["entries"][1][:1]  # an id missing: I-p fails
        return ans
    on = run_image(tc, fake(tc, _empty_page1(second=second)), split_empty_retry=True)
    off = run_image(tc, fake(tc, _empty_page1()), split_empty_retry=False)
    assert _refs(on) == _refs(off)
    assert [d.message for d in diag(on, "reference_split_empty")] == \
        ["page 1: second answer not usable"]
    assert not diag(on, "reference_split_page_fallback")


def test_i_e_second_answer_stands_whatever_its_other_violations():
    # the second answer lists entries but puts [6] before [5] (I-a): it is taken anyway
    tc = TwoCol(NUMBERED)

    def second(ans):
        e = ans["entries"]
        ans["entries"] = [e[0], e[2], e[1]]
        return ans
    ctx = run_image(tc, fake(tc, _empty_page1(second=second)), split_empty_retry=True)
    assert [r.label for r in ctx.doc.references] == ["[1]", "[2]", "[3]", "[4]", "[6]", "[5]"]
    assert [d.message for d in diag(ctx, "reference_split_empty")] == \
        ["page 1: second answer: 3 entries"]


def test_i_e_first_answer_with_an_entry_is_not_reasked():
    tc = TwoCol(NUMBERED)

    def mut(page, attempt, ans):
        if page == 1:  # one entry (the continuation of [4]); the rest answered as other
            e = ans["entries"]
            ans["entries"] = e[:1]
            ans["other"] = ans["other"] + [i for x in e[1:] for i in x]
        return ans
    on_llm, off_llm = fake(tc, mut), fake(tc, mut)
    on = run_image(tc, on_llm, split_empty_retry=True)
    off = run_image(tc, off_llm, split_empty_retry=False)
    assert not diag(on, "reference_split_retry") and not diag(on, "reference_split_empty")
    assert _split_bodies(on_llm) == _split_bodies(off_llm)
    assert all(a == 0 for a, _ in _split_bodies(on_llm))
    assert _refs(on) == _refs(off)


def test_i_e_not_listed_when_the_first_answer_fails_i_p():
    tc = TwoCol(NUMBERED)

    def mut(page, attempt, ans):
        if page == 1 and attempt == 0:  # no entry and one id missing: I-p fails
            ids = [i for e in ans["entries"] for i in e] + ans["other"]
            return {"entries": [], "other": ids[1:], "first_continues": False}
        return ans
    on_llm, off_llm = fake(tc, mut), fake(tc, mut)
    on = run_image(tc, on_llm, split_empty_retry=True)
    off = run_image(tc, off_llm, split_empty_retry=False)
    assert [d.message for d in diag(on, "reference_split_retry")] == ["page 1: re-asked (I-p)"]
    assert not diag(on, "reference_split_empty")
    assert _split_bodies(on_llm) == _split_bodies(off_llm)
    assert _refs(on) == _refs(off)


def test_i_e_key_off_is_todays_request_sequence_and_document():
    tc = TwoCol(NUMBERED)
    off_llm = fake(tc, _empty_page1())
    off = run_image(tc, off_llm, split_empty_retry=False)
    # today: no re-ask, page 1's lines left out
    assert [a for a, _ in _split_bodies(off_llm)] == [0, 0]
    assert not diag(off, "reference_split_retry") and not diag(off, "reference_split_empty")
    assert [r.label for r in off.doc.references] == ["[1]", "[2]", "[3]", "[4]"]
    on_llm = fake(tc, _empty_page1())
    run_image(tc, on_llm, split_empty_retry=True)
    # the key adds one request and changes none of the first ones
    assert _split_bodies(on_llm)[:2] == _split_bodies(off_llm)
    assert [a for a, _ in _split_bodies(on_llm)] == [0, 0, 1]


def test_i_e_ro_replay_of_a_reask_issues_no_attempt(tmp_path):
    from helpers_llm import Stub, completion

    from paperparse.llm import LLMCache, LLMClient

    tc = TwoCol(NUMBERED)
    stub = Stub()

    def respond(body):
        msgs = body["messages"]
        if isinstance(msgs[1]["content"], str):  # fields
            return 200, completion(null_fields(msgs))
        page, by_text, _ = rows_of(msgs)
        ans = truth(tc, page, by_text)
        if page == 1 and I_E not in msgs[1]["content"][1]["text"]:
            ids = [i for e in ans["entries"] for i in e] + ans["other"]
            ans = {"entries": [], "other": ids, "first_continues": False}
        return 200, completion(json.dumps(ans))
    stub.respond = respond
    out = []
    try:
        for mode in ("rw", "ro"):
            n0 = len(stub.requests)
            ctx = tc.build(None, split_view="image")
            ctx.config = Config(references={"split_view": "image", "split_empty_retry": True})
            ctx.llm = LLMClient(base_url=stub.url, model_tag="t",
                                cache=LLMCache(tmp_path / "c", mode), sleep=lambda s: None)
            rs.run(ctx)
            out.append((ctx, len(stub.requests) - n0))
    finally:
        stub.close()
    (rw, n_rw), (ro, n_ro) = out
    assert n_rw == 4 and n_ro == 0  # 2 pages + 1 I-e re-ask + 1 fields batch
    assert _refs(rw) == _refs(ro)
    assert [r.label for r in ro.doc.references] == ["[1]", "[2]", "[3]", "[4]", "[5]", "[6]"]
    assert ([(d.code, d.message) for d in rw.doc.diagnostics]
            == [(d.code, d.message) for d in ro.doc.diagnostics])
    assert [d.message for d in diag(ro, "reference_split_empty")] == \
        ["page 1: second answer: 3 entries"]
    assert ro.llm.stats["references_split"]["attempts"] == 0
    assert ro.llm.stats["references"]["attempts"] == 0
