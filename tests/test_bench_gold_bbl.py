"""Tests for paperparse.bench.gold_bbl (package 11)."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import pytest

from paperparse.bench.gold_bbl import (
    detex,
    enrich_one,
    enrich_references,
    first_author_surname,
    main,
    parse_bbl,
)
from paperparse.bench.schema import GoldDoc, GoldReference

FIX = Path(__file__).parent / "fixtures" / "bbl"
ROOT = Path(__file__).resolve().parents[1]


def _parse(name: str):
    return parse_bbl((FIX / name).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ detex

@pytest.mark.parametrize("src,want", [
    (r"{\L}ukasz Kaiser", "Łukasz Kaiser"),
    (r"Mart{\'\i}n Abadi", "Martín Abadi"),
    (r"Erd\H{o}s and R\'{e}nyi", "Erdős and Rényi"),
    (r"G\"{o}del \"Uber Mu\~noz Fran\c{c}ois \v{C}ech \^ile \`a", "Gödel Über Muñoz François Čech île à"),
    (r"Wa\l{}\k{e}sa \o{}stergaard Stra\ss e {\AA}ngstr{\"o}m", "Wałęsa østergaard Straße Ångström"),
    (r"{\em Hello} \emph{World} \textit{a} \textbf{b} \mbox{c}", "Hello World a b c"),
    (r"\href{http://x.org}{Link text} \url{http://y.org}", "Link text http://y.org"),
    (r"9\penalty0 (Nov):\penalty0 2579--2605, 2016{\natexlab{b}}", "9 (Nov): 2579–2605, 2016b"),
    ("first % a comment\n   second", "first second"),
    (r"100\% of A~and~B \& C", "100% of A and B & C"),
    ("{BERT}: {P}re-training   of\n  deep", "BERT: Pre-training of deep"),
])
def test_detex(src: str, want: str) -> None:
    assert detex(src) == want


def test_detex_collapses_whitespace_and_newlines() -> None:
    assert detex("a\n  b\t\tc  ") == "a b c"


# ------------------------------------------------------------------ surnames

@pytest.mark.parametrize("authors,want", [
    ("Diederik P. Kingma and Jimmy Ba.", "Kingma"),
    ("Kingma, D. P. and Ba, J.", "Kingma"),
    ("Abadi, Martín, Agarwal, Ashish, et al.", "Abadi"),
    ("Laurens van der Maaten and Geoffrey Hinton.", "van der Maaten"),
    ("van der Maaten, L. and Hinton, G.", "van der Maaten"),
    ("Woo Lee, S. and Berg, T.", "Woo Lee"),
    ("Łukasz Kaiser, Aidan N. Gomez, et al.", "Kaiser"),
    ("R. Bekkerman.", "Bekkerman"),
    ("K. He, X. Zhang, S. Ren, and J. Sun", "He"),
    ("Vinyals, Oriol, Blundell, Charles, et al.", "Vinyals"),
    ("", None),
])
def test_first_author_surname(authors: str, want: str | None) -> None:
    assert first_author_surname(authors) == want


# ------------------------------------------------------------------ fixture styles

def test_parse_natbib_fixture() -> None:
    es = _parse("natbib.bbl")
    assert [e.key for e in es] == ["devlin2019bert", "kingma2015adam", "maaten2008", "vaswani2017"]
    assert {e.style for e in es} == {"newblock"}
    assert [e.title for e in es] == [
        "BERT: Pre-training of deep bidirectional transformers for language understanding",
        "Adam: A method for stochastic optimization",
        "Visualizing data using t-SNE",
        "Attention is all you need",
    ]
    assert [e.year for e in es] == ["2019", "2015", "2008", "2017"]
    assert [e.first_author_surname for e in es] == ["Devlin", "Kingma", "van der Maaten", "Vaswani"]
    assert es[0].label.startswith("Devlin et al.(2019)")
    assert "Łukasz Kaiser" in es[3].authors_text
    assert "ICLR" in es[1].rest and "accepted version" not in es[1].rest


def test_parse_ieee_fixture() -> None:
    es = _parse("ieeetran.bbl")
    assert [e.key for e in es] == ["He2014", "Girshick2015a", "Uijlings2013", "Dollar2014"]
    assert {e.style for e in es} == {"ieee"}
    assert [e.title for e in es] == [
        "Spatial pyramid pooling in deep convolutional networks for visual recognition",
        "Fast R-CNN",
        "Selective search for object recognition",
        "Fast edge detection using structured forests",
    ]
    assert [e.year for e in es] == ["2014", "2015", "2013", "2015"]
    assert [e.first_author_surname for e in es] == ["He", "Girshick", "Uijlings", "Dollár"]
    assert es[2].authors_text.startswith("J. R. Uijlings, K. E. van de Sande")


def test_parse_biblatex_fixture() -> None:
    es = _parse("biblatex.bbl")
    assert [e.key for e in es] == ["goodfellow2014gan", "erdos1959", "maaten2008"]
    assert {e.style for e in es} == {"biblatex"}
    assert [e.title for e in es] == ["Generative Adversarial Nets", "On random graphs I",
                                     "Visualizing Data using t-SNE"]
    assert [e.year for e in es] == ["2014", "1959", "2008"]
    assert [e.first_author_surname for e in es] == ["Goodfellow", "Erdős", "van der Maaten"]
    assert es[0].label == "GB14"


def test_parse_unstructured_fixture() -> None:
    # PKG-15: the fixture is splncs ("Surname, I.: Title. In: ..."), now parsed with titles
    es = _parse("unstructured.bbl")
    assert [e.key for e in es] == ["ciresan", "hypercolumns", "szegedy"]
    assert {e.style for e in es} == {"splncs"}
    assert [e.title for e in es] == [
        "Deep neural networks segment neuronal membranes in electron microscopy images",
        "Hypercolumns for object segmentation and fine-grained localization",
        "Going deeper with convolutions"]
    assert [e.year for e in es] == ["2012", "2014", "2014"]  # arXiv ids are not years
    assert [e.first_author_surname for e in es] == ["Ciresan", "Hariharan", "Szegedy"]
    assert "Arbeláez" in es[1].authors_text
    assert es[0].rest.startswith("In: NIPS")


def test_parse_truly_unstructured_entry() -> None:
    es = parse_bbl("\\bibitem{c}\nISBI cell tracking challenge (2014), http://example.org\n")
    assert es[0].style == "unstructured" and es[0].title is None


def test_parse_misc_title_with_trailing_year() -> None:
    es = parse_bbl("\\bibitem[K(2017)]{k}\nDiederik~P. Kingma and Jimmy Ba.\n"
                   "\\newblock Adam: A method for stochastic optimization, 2017.\n")
    assert es[0].title == "Adam: A method for stochastic optimization"
    assert es[0].year == "2017"


def test_parse_empty_and_garbage() -> None:
    assert parse_bbl("") == []
    assert parse_bbl("\\begin{thebibliography}{1}\\end{thebibliography}") == []
    es = parse_bbl("\\bibitem[{unbalanced]{k} Foo, B.\n\\newblock Title {x\n")
    assert len(es) == 1  # no exception on unbalanced input


# ------------------------------------------------------------------ enrichment

_RAWS = [
    ("Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. 2019. BERT: "
     "Pre-training of deep bidirectional transformers for language understanding. "
     "In Proceedings of NAACL, pp. 4171–4186, 2019."),
    "Kingma, D. P. and Ba, J. Adam: A method for stochastic optimization. In ICLR, 2015.",
    ("van der Maaten, L. and Hinton, G. Visualizing data using t-SNE. Journal of Machine "
     "Learning Research, 9 (Nov): 2579–2605, 2008a."),
    ("Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. "
     "Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. In NIPS, 2017."),
]


def _gold(raws: list[str], paper_id: str = "fixture") -> GoldDoc:
    refs = [GoldReference(id=f"bib.bib{k + 1}", index=k, label="", raw=r, title=None,
                          year=None, first_author_surname=None, fields_source="none")
            for k, r in enumerate(raws)]
    return GoldDoc(paper_id=paper_id, arxiv_id="0000.00000", html_source_url="", title="T",
                   authors=[], elements=[], tables=[], figures=[], footnotes=[], equations=[],
                   references=refs, citations=[], urls=[], conversion_errors=0)


def _src(tmp_path: Path, *names: str) -> Path:
    d = tmp_path / "source"
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        shutil.copy(FIX / n, d / n)
    return d


def test_enrich_order_path(tmp_path: Path) -> None:
    gold = _gold(_RAWS)
    rep = enrich_references(gold, _src(tmp_path, "natbib.bbl"))
    assert rep.mode == "order"
    assert (rep.references, rep.matched, rep.with_title) == (4, 4, 4)
    assert rep.styles == {"newblock": 4}
    r = gold.references
    assert all(x.fields_source == "bbl" for x in r)
    assert [x.first_author_surname for x in r] == ["Devlin", "Kingma", "van der Maaten", "Vaswani"]
    assert r[1].title == "Adam: A method for stochastic optimization" and r[1].year == "2015"
    assert r[2].year == "2008"
    GoldDoc.model_validate(gold.model_dump())


def test_enrich_fuzzy_path_shuffled_bbl(tmp_path: Path) -> None:
    text = (FIX / "natbib.bbl").read_text(encoding="utf-8")
    head, _, items = text.partition("\\bibitem")
    parts = ["\\bibitem" + p for p in items.split("\\bibitem")]
    parts[-1] = parts[-1].replace("\\end{thebibliography}", "")
    random.Random(3).shuffle(parts)
    d = tmp_path / "source"
    d.mkdir()
    (d / "shuffled.bbl").write_text(head + "".join(parts) + "\\end{thebibliography}\n",
                                    encoding="utf-8")
    # one extra gold reference without a bbl entry -> counts differ -> fuzzy path
    raws = _RAWS + ["Somebody Else. An unrelated paper about graphs. In SODA, 2001."]
    gold = _gold(raws)
    rep = enrich_references(gold, d)
    assert rep.mode == "fuzzy"
    assert (rep.matched, rep.with_title) == (4, 4)
    titles = [x.title for x in gold.references]
    assert titles[1] == "Adam: A method for stochastic optimization"
    assert titles[3] == "Attention is all you need"
    extra = gold.references[4]  # unpaired reference is left exactly as it was
    assert (extra.title, extra.year, extra.fields_source) == (None, None, "none")


_EXTRA_ITEM = ("\\bibitem[Ho et~al.(2020)]{ho2020}\nJonathan Ho, Ajay Jain, and Pieter Abbeel.\n"
               "\\newblock Denoising diffusion probabilistic models.\n\\newblock In "
               "\\emph{NeurIPS}, 2020.\n\n")
_EXTRA_RAW = ("Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffusion probabilistic "
              "models. In NeurIPS, 2020.")


def test_enrich_validation_guard(tmp_path: Path) -> None:
    d = tmp_path / "source"
    d.mkdir()
    text = (FIX / "natbib.bbl").read_text(encoding="utf-8")
    (d / "five.bbl").write_text(text.replace("\\end{thebibliography}",
                                             _EXTRA_ITEM + "\\end{thebibliography}"),
                                encoding="utf-8")
    raws = list(_RAWS) + [_EXTRA_RAW]
    # same order and count (4/5 titles agree -> order path), but reference 2's raw
    # carries a different title: the paired bbl title must not be written
    raws[2] = ("van der Maaten, L. and Hinton, G. Stochastic neighbour graphs for "
               "manifold learning. JMLR, 2008.")
    gold = _gold(raws)
    rep = enrich_references(gold, d)
    assert rep.mode == "order"
    assert (rep.matched, rep.with_title, rep.rejected) == (5, 4, 1)
    bad = gold.references[2]
    assert bad.title is None and bad.first_author_surname is None
    assert bad.fields_source != "bbl"
    assert gold.references[4].title == "Denoising diffusion probabilistic models"


def test_enrich_fuzzy_unmatched_title_stays_none(tmp_path: Path) -> None:
    raws = list(_RAWS)
    raws[2] = ("van der Maaten, L. and Hinton, G. Stochastic neighbour graphs for "
               "manifold learning. JMLR, 2008.")
    gold = _gold(raws)
    rep = enrich_references(gold, _src(tmp_path, "natbib.bbl"))
    assert rep.mode == "fuzzy" and rep.with_title == 3  # 3/4 < 80% -> fuzzy path
    assert gold.references[2].title is None and gold.references[2].fields_source == "none"


def test_enrich_resets_stale_bbl_fields(tmp_path: Path) -> None:
    """A reference marked bbl by an earlier run that no longer validates is reset to
    its HTML baseline (keeps the CLI idempotent and never leaves unvalidated fields)."""
    gold = _gold(["Someone. A paper nobody cites. In X, 1999."])
    gold.references[0] = gold.references[0].model_copy(update={
        "title": "Stale", "year": "2000", "first_author_surname": "Stale",
        "fields_source": "bbl"})
    enrich_references(gold, _src(tmp_path, "natbib.bbl"))
    r = gold.references[0]
    assert (r.title, r.year, r.first_author_surname, r.fields_source) == (
        None, "1999", None, "html")


def test_enrich_field_validation(tmp_path: Path) -> None:
    raws = list(_RAWS)
    raws[1] = "D. Kingmaa et al. Adam: A method for stochastic optimization. ICLR 2014."
    gold = _gold(raws)
    enrich_references(gold, _src(tmp_path, "natbib.bbl"))
    r = gold.references[1]
    assert r.fields_source == "bbl" and r.title.startswith("Adam")
    assert r.year == "2014"  # bbl year 2015 is not in raw -> raw (HTML) year
    assert r.first_author_surname == "Kingma"  # "kingma" is contained in "kingmaa" (squash)
    raws[1] = "D. P. K. Adam: A method for stochastic optimization. ICLR."
    gold = _gold(raws)
    enrich_references(gold, _src(tmp_path, "natbib.bbl"))
    r = gold.references[1]
    assert r.fields_source == "bbl" and r.year is None and r.first_author_surname is None


def test_enrich_picks_closest_bbl(tmp_path: Path) -> None:
    d = _src(tmp_path, "natbib.bbl", "biblatex.bbl", "unstructured.bbl")
    gold = _gold(_RAWS)
    rep = enrich_references(gold, d)
    assert rep.bbl == "natbib.bbl" and rep.bbl_entries == 4


def test_enrich_no_bbl_is_noop(tmp_path: Path) -> None:
    gold = _gold(_RAWS)
    before = gold.model_dump()
    rep = enrich_references(gold, tmp_path / "missing")
    assert rep.note.startswith("skipped") and gold.model_dump() == before


def test_enrich_splncs_sets_fields(tmp_path: Path) -> None:
    gold = _gold(["Ciresan, D.C., Gambardella, L.M., Giusti, A., Schmidhuber, J.: Deep neural "
                  "networks segment neuronal membranes in electron microscopy images. 2012"])
    rep = enrich_references(gold, _src(tmp_path, "unstructured.bbl"))
    assert rep.with_title == 1 and gold.references[0].fields_source == "bbl"
    assert gold.references[0].first_author_surname == "Ciresan"


def test_enrich_unstructured_never_sets_fields(tmp_path: Path) -> None:
    d = tmp_path / "source"
    d.mkdir()
    (d / "x.bbl").write_text("\\begin{thebibliography}{1}\n\\bibitem{c}\n"
                             "ISBI cell tracking challenge (2014), http://example.org\n"
                             "\\end{thebibliography}\n", encoding="utf-8")
    gold = _gold(["ISBI cell tracking challenge (2014), http://example.org"])
    rep = enrich_references(gold, d)
    assert rep.with_title == 0 and gold.references[0].fields_source != "bbl"


@pytest.mark.parametrize("authors, surname", [
    ("J. Dai, K. He, and J. Sun", "Dai"),          # "K. He" is not an initials chunk
    ("Quoc Le and Tomas Mikolov", "Le"),            # last token is never a particle
    ("Yilun Du and Igor Mordatch", "Du"),
    ("Da Li, Xiang Wang, and Yongxin Yang", "Li"),  # capitalized "Da" is a given name
    ("van Dyk, D. and Meng, X.", "van Dyk"),
    ("Aaron van den Oord, Nal Kalchbrenner, and Koray Kavukcuoglu", "van den Oord"),
])
def test_first_author_surname_regressions(authors: str, surname: str) -> None:
    assert first_author_surname(authors) == surname


def test_baseline_year_ignores_arxiv_ids() -> None:
    from paperparse.bench.gold_bbl import _baseline
    ref = _gold(["S. Humeau. Poly-encoders. arXiv:1905.01969."]).references[0]
    assert _baseline(ref).year is None
    ref = _gold(["A. B. Title. arXiv:1905.01969, 2019."]).references[0]
    assert _baseline(ref).year == "2019"


def test_enrich_ignores_symlinked_bbl(tmp_path: Path) -> None:
    d = tmp_path / "source"
    d.mkdir()
    (d / "link.bbl").symlink_to(FIX / "natbib.bbl")
    rep = enrich_references(_gold(_RAWS), d)
    assert rep.note == "skipped (no .bbl)"


def test_cli_idempotent(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    papers, gold_root = tmp_path / "papers", tmp_path / "gold"
    _src(papers / "p1", "natbib.bbl")
    (gold_root / "p1").mkdir(parents=True)
    gp = gold_root / "p1" / "gold.json"
    gp.write_text(_gold(_RAWS, "p1").model_dump_json(indent=1, by_alias=True) + "\n",
                  encoding="utf-8")
    args = ["--paper", "p1", "nope", "--papers-root", str(papers), "--gold-root", str(gold_root)]
    assert main(args) == 0
    first = gp.read_text(encoding="utf-8")
    out = capsys.readouterr().out
    assert "p1: bbl=natbib.bbl" in out and "with_title=4" in out
    assert "nope: skipped (no gold.json)" in out
    assert main(args) == 0
    assert gp.read_text(encoding="utf-8") == first
    doc = GoldDoc.model_validate_json(first)
    assert sum(r.fields_source == "bbl" for r in doc.references) == 4


# ------------------------------------------------------------------ real data

def _real(paper_id: str) -> tuple[Path, Path]:
    return ROOT / "papers" / paper_id / "source", ROOT / "bench" / "gold" / paper_id / "gold.json"


def _check_adam(gold: GoldDoc) -> None:
    adam = [r for r in gold.references
            if "adam: a method for stochastic optimization" in r.raw.lower()]
    assert adam
    for r in adam:
        assert r.fields_source == "bbl"
        assert r.first_author_surname == "Kingma"
        assert r.year is not None and r.year in r.raw


def test_real_vaswani() -> None:
    src, gp = _real("vaswani2017-attention")
    if not gp.is_file() or not src.is_dir() or not list(src.rglob("*.bbl")):
        pytest.skip("vaswani2017-attention source .bbl or gold.json absent")
    gold = GoldDoc.model_validate_json(gp.read_text(encoding="utf-8"))
    enrich_references(gold, src)
    good = [r for r in gold.references if r.fields_source == "bbl" and r.title]
    assert len(good) >= 0.8 * len(gold.references)
    _check_adam(gold)


@pytest.mark.parametrize("paper_id", ["hu2022-lora", "dosovitskiy2021-vit", "finn2017-maml"])
def test_real_papers_citing_adam(paper_id: str) -> None:
    """Same checks as the vaswani criterion, on papers that ship a .bbl (in memory only)."""
    src, gp = _real(paper_id)
    if not gp.is_file() or not src.is_dir():
        pytest.skip(f"{paper_id} not acquired")
    gold = GoldDoc.model_validate_json(gp.read_text(encoding="utf-8"))
    rep = enrich_references(gold, src)
    assert rep.with_title >= 0.8 * len(gold.references)
    _check_adam(gold)
    GoldDoc.model_validate(json.loads(gold.model_dump_json()))


# ---------------------------------------------------------------- PKG-20261116-39

def test_title_must_be_covered_by_raw_in_the_right_direction() -> None:
    from paperparse.bench.gold_bbl import _validated

    raw = "Attention is all you need. NeurIPS 2017."
    assert _validated("Attention is all you need", raw)
    assert _validated("Attention is all you ned", raw)  # near match, shorter than raw
    # contains the whole raw reference plus invented words: partial_ratio is 100, rejected
    assert not _validated(raw + " A completely invented extension of the title", raw)



def test_bbl_title_replaces_html_title(tmp_path: Path) -> None:
    """PKG-85: gold_html may set a title from LaTeXML's ltx_bib_title; a validated .bbl
    title replaces it (the .bbl wins); without a usable .bbl entry it stays."""
    gold = _gold(_RAWS)
    gold.references = [r.model_copy(update={"title": f"HTML title {k}", "fields_source": "html"})
                       for k, r in enumerate(gold.references)]
    enrich_references(gold, _src(tmp_path, "natbib.bbl"))
    r = gold.references
    assert all(x.fields_source == "bbl" for x in r)
    assert r[1].title == "Adam: A method for stochastic optimization"
    d = tmp_path / "other"
    d.mkdir()
    (d / "x.bbl").write_text("\\begin{thebibliography}{1}\n\\bibitem{c}\n"
                             "ISBI cell tracking challenge (2014), http://example.org\n"
                             "\\end{thebibliography}\n", encoding="utf-8")
    g2 = _gold(["ISBI cell tracking challenge (2014), http://example.org"])
    g2.references = [g2.references[0].model_copy(update={"title": "ISBI cell tracking challenge",
                                                         "fields_source": "html"})]
    enrich_references(g2, d)
    assert (g2.references[0].title, g2.references[0].fields_source) == (
        "ISBI cell tracking challenge", "html")
