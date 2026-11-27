"""PKG-20261127-175: bibliography entry parsing on 60 hand-written entries (refs_fixtures/entries.jsonl)."""

from __future__ import annotations

import json
from pathlib import Path

from paperparse_ext.lit.ids import title_key
from paperparse_ext.refs import entry

FIX = Path(__file__).parent / "refs_fixtures" / "entries.jsonl"
ROWS = [json.loads(x) for x in FIX.read_text(encoding="utf-8").splitlines() if x.strip()]


def test_fixture_shape():
    assert len(ROWS) == 60
    styles = {r["style"] for r in ROWS}
    assert {"ieee", "numeric", "acl", "apa", "natbib", "arxiv", "lncs", "ams", "de", "fr", "es", "ru", "zh",
            "astro", "web"} <= styles
    assert sum(r["no_reliable_title"] for r in ROWS) == 5
    assert sum(bool(r["doi"]) for r in ROWS) >= 9 and sum(bool(r["arxiv"]) for r in ROWS) >= 10


def test_ids_exact_for_all():
    for r in ROWS:
        p = entry.parse(r["text"])
        assert (p["arxiv"], p["doi"]) == (r["arxiv"], r["doi"]), (r["id"], p)


def test_years():
    ok = sum(entry.parse(r["text"])["year"] == r["year"] for r in ROWS)
    assert ok >= 57, ok


def test_titles_and_no_wrong_title():
    good = 0
    for r in ROWS:
        p = entry.parse(r["text"])
        if r["no_reliable_title"]:
            assert p["title"] is None, (r["id"], p["title"])
            good += 1
        elif p["title"] is not None and title_key(p["title"]) == title_key(r["title"]):
            good += 1
        if p["title"] is not None:  # the span points at the title in the raw text
            s, e = p["title_span"]
            assert title_key(r["text"][s:e]) == title_key(p["title"])
    assert good >= 51, good


def test_labels_authors_and_rules():
    p = entry.parse("[12] Y. Bengio, P. Simard, and P. Frasconi. Learning long-term dependencies with gradient "
                    "descent is difficult. *IEEE Transactions on Neural Networks*, 5(2):157–166, 1994.")
    assert p["label"] == "12" and p["style"] == "numeric" and p["authors_head"] == "bengio"
    assert p["title"] == "Learning long-term dependencies with gradient descent is difficult"
    assert p["title_rule"] == "authors" and p["year"] == 1994
    p = entry.parse("Kingma, D. P. and Welling, M. Auto-encoding variational bayes. In *ICLR*, 2014.")
    assert p["style"] == "plain" and p["authors_head"] == "kingma" and p["title"] == "Auto-encoding variational bayes"
    p = entry.parse("[BCV13] Yoshua Bengio, Aaron Courville, and Pascal Vincent. Representation learning: A review "
                    "and new perspectives. 2013.")
    assert p["label"] == "BCV13" and p["style"] == "alpha" and p["authors_head"] == "bengio"
    p = entry.parse("Smith, J. and Lee, K. (2019b). A study of widgets and their gadgets. *Journal of Widgets*, 3.")
    assert (p["year"], p["year_suffix"], p["title_rule"]) == (2019, "b", "year")
    # a page range is not a year; an id is not a year
    p = entry.parse("[3] A. Author, “Some title of four words,” *J. X*, pp. 1998–2005, arXiv:2001.02020.")
    assert p["year"] is None and p["arxiv"] == "2001.02020"
    # Markdown link forms of DOIs and old-style arXiv ids
    p = entry.parse("[4] B. C. “A title with many words in it,” 2020. [doi:10.1000/ABC.1](https://doi.org/10.1000/ABC.1)")
    assert p["doi"] == "10.1000/abc.1"
    assert entry.parse("[5] E. W. A theory. arXiv:hep-th/9711200v3, 1997.")["arxiv"] == "hep-th/9711200"
    # two different arXiv ids: none (conservative)
    assert entry.parse("[6] X. Y. Two things. arXiv:2001.00001 and arXiv:2001.00002, 2020.")["arxiv"] is None
    assert entry.parse("")["title"] is None and entry.parse(None)["year"] is None
