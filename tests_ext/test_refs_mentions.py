"""PKG-20261127-175: in-text citation markers → entries (numeric ranges / lists, author–year, style)."""

from __future__ import annotations

from paperparse_ext.refs import mentions


def _paper(paras: list[str], refs: list[str]) -> dict:
    blocks = [{"id": "b-h1", "role": "heading", "order": 0, "level": 2, "md": "1 Introduction", "text": "1 Introduction"}]
    for i, t in enumerate(paras):
        blocks.append({"id": f"b{i}", "role": "paragraph", "order": i + 1, "md": t, "text": t})
    blocks.append({"id": "b-math", "role": "paragraph", "order": 99, "md": "For $x \\in [0, 1]$ and $[2]$ we stop.",
                   "text": ""})
    blocks.append({"id": "b-ref", "role": "reference_entry", "order": 100, "md": "[1] see [2]", "text": ""})
    return {"blocks": blocks, "sections": [{"id": "s001", "block_id": "b-h1"}],
            "references": [{"id": f"r{i + 1:03d}", "text": t} for i, t in enumerate(refs)]}


NUM_REFS = [f"[{i}] A. Author{i}. Title number {i} of a paper. In *Proc*, 20{10 + i}." for i in range(1, 11)]


def test_numeric_ranges_lists_and_out_of_range():
    p = _paper(["We follow [1]. Lists [2, 4] and ranges [6–8] work; so does [3-4,10].", "Too far: [11] and [0]."],
               NUM_REFS)
    r = mentions.find(p)
    assert r["style"] == "numeric"
    got = [(m["block_id"], m["ref_id"], m["sentence_index"]) for m in r["mentions"]]
    assert got == [("b0", "r001", 0), ("b0", "r002", 1), ("b0", "r004", 1), ("b0", "r006", 1), ("b0", "r007", 1),
                   ("b0", "r008", 1), ("b0", "r003", 1), ("b0", "r004", 1), ("b0", "r010", 1)]
    m = r["mentions"][3]
    assert p["blocks"][1]["md"][m["char_start"]:m["char_end"]] == "[6–8]" and m["section_id"] == "s001"
    # [11] is beyond the 10 entries; [0] holds 0 (dropped, not counted); maths ([0, 1], [2] inside
    # $…$) and the reference list itself are not text
    assert r["counts"]["numeric"] == {"found": 10, "mapped": 9}


def test_numeric_labels_win_over_position():
    refs = ["[5] A. Five. Paper five title here. 2001.", "[7] B. Seven. Paper seven title here. 2002."]
    r = mentions.find(_paper(["See [7] and [5] and [2]."], refs))
    assert [m["ref_id"] for m in r["mentions"]] == ["r002", "r001"]  # [2]: labelled list, no position fallback
    unlabelled = ["A. One. First paper title. 2001.", "B. Two. Second paper title. 2002."]
    r = mentions.find(_paper(["See [2] and [1]. And [3]."], unlabelled))
    assert [m["ref_id"] for m in r["mentions"]] == ["r002", "r001"] and r["counts"]["numeric"]["found"] == 3


AY_REFS = [
    "Vaswani, A., Shazeer, N., and Parmar, N. (2017). Attention is all you need. In *NeurIPS*.",
    "Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. (2019). BERT: Pre-training of deep transformers. In *NAACL*.",
    "Smith, J. (2020a). One paper by Smith. *J. A*.",
    "Smith, J. (2020b). Another paper by Smith. *J. B*.",
    "Lee, K. (2018). A first paper by Lee. *J. C*.",
    "Lee, M. (2018). A second paper by another Lee. *J. D*.",
]


def test_author_year_mapping_and_ambiguity():
    text = ("Transformers (Vaswani et al., 2017; Devlin et al., 2019) changed NLP. Devlin et al. (2019) showed it. "
            "Smith (2020b) and (Smith, 2020a, 2020b) are clear, but Lee (2018) is ambiguous; Smith (2020) too. "
            "Nobody (2015) is unknown.")
    r = mentions.find(_paper([text], AY_REFS))
    assert r["style"] == "author_year"
    assert [m["ref_id"] for m in r["mentions"]] == ["r001", "r002", "r002", "r004", "r003", "r004"]
    assert r["counts"]["author_year"] == {"found": 9, "mapped": 6}
    assert r["counts"]["numeric"]["mapped"] == 0


def test_style_majority():
    assert mentions.detect_style(5, 2, False) == "numeric"
    assert mentions.detect_style(1, 4, True) == "author_year"
    assert mentions.detect_style(2, 2, True) == "numeric" and mentions.detect_style(2, 2, False) == "author_year"
    assert mentions.detect_style(0, 0, True) == "none"
    # an author-year paper with a stray bracket: only author-year markers are mapped
    r = mentions.find(_paper(["(Vaswani et al., 2017) and (Lee, M., 2018) and [1]. Devlin et al. (2019)."], AY_REFS))
    assert r["style"] == "author_year" and r["counts"]["numeric"] == {"found": 1, "mapped": 0}
    assert "r001" in [m["ref_id"] for m in r["mentions"]]


def test_numeric_review_rules():
    """PKG-175 review: intervals with 0, duplicate labels, positional fallback, glued markers."""
    r = mentions.find(_paper(["Values in [0, 1] and [0,1] again; we follow [2]."], NUM_REFS))
    assert r["counts"]["numeric"] == {"found": 1, "mapped": 1} and [m["ref_id"] for m in r["mentions"]] == ["r002"]
    dup = ["[1] A. Bee. First title of things here. 2020.", "[1] C. Dee. Second title of things here. 2021."]
    r = mentions.find(_paper(["See [1]."], dup))
    assert r["mentions"] == [] and r["counts"]["numeric"] == {"found": 1, "mapped": 0}
    # labels that are not their positions: no positional fallback for the unlabelled entry
    partial = ["[10] A. Bee. First title of things here. 2020.", "C. Dee. Second title of things here. 2021.",
               "[12] E. Eff. Third title of things here. 2019."]
    r = mentions.find(_paper(["See [2] and [12]."], partial))
    assert [m["ref_id"] for m in r["mentions"]] == ["r003"]
    # every label equals its position: the unlabelled entry maps by position
    aligned = ["[1] A. Bee. First title of things here. 2020.", "C. Dee. Second title of things here. 2021."]
    r = mentions.find(_paper(["See [2] and [1]."], aligned))
    assert [m["ref_id"] for m in r["mentions"]] == ["r002", "r001"]
    # a marker glued to a word or to another bracket is not a citation
    r = mentions.find(_paper(["We set x[1] = 5 and BERT[2] and a[1][3], following [3]."], NUM_REFS))
    assert [m["ref_id"] for m in r["mentions"]] == ["r003"] and r["counts"]["numeric"]["found"] == 1
