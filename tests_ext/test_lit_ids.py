"""PKG-20261126-155: identifier normalisation and WORK references (lit/ids.py)."""

from __future__ import annotations

import pytest

from paperparse_ext.lit import ids

S2 = "0123456789ABCDEF0123456789abcdef01234567"


@pytest.mark.parametrize("raw,want", [
    ("10.1000/ABC", "10.1000/abc"),
    ("https://doi.org/10.1000/ABC", "10.1000/abc"),
    ("http://dx.doi.org/10.1000/abc", "10.1000/abc"),
    ("doi:10.1000/abc", "10.1000/abc"),
    ("DOI: 10.1000/abc", "10.1000/abc"),
    ("  10.18653/v1/P19-1001 ", "10.18653/v1/p19-1001"),
    ("not a doi", None), ("", None), (None, None), ("11.1000/x", None),
])
def test_norm_doi(raw, want):
    assert ids.norm_doi(raw) == want


@pytest.mark.parametrize("raw,want", [
    ("2301.01234", ("2301.01234", None)),
    ("2301.01234v3", ("2301.01234", "v3")),
    ("arXiv:2301.01234v3", ("2301.01234", "v3")),
    ("https://arxiv.org/abs/2301.01234v2", ("2301.01234", "v2")),
    ("https://arxiv.org/pdf/2301.01234v2.pdf", ("2301.01234", "v2")),
    ("http://export.arxiv.org/abs/2301.01234", ("2301.01234", None)),
    ("0704.0001", ("0704.0001", None)),
    ("cs/0301001", ("cs/0301001", None)),
    ("arXiv:math.GT/0309136v1", ("math.gt/0309136", "v1")),
    ("10.48550/arXiv.2301.01234", ("2301.01234", None)),
    ("2301.012", (None, None)), ("garbage", (None, None)), (None, (None, None)),
])
def test_norm_arxiv(raw, want):
    assert ids.norm_arxiv(raw) == want


def test_other_normalisers():
    assert ids.norm_s2(S2) == S2.lower()
    assert ids.norm_s2(f"https://www.semanticscholar.org/paper/Some-Title/{S2}") == S2.lower()
    assert ids.norm_s2("abc") is None
    assert ids.norm_openalex("https://openalex.org/W2741809807") == "W2741809807"
    assert ids.norm_openalex("w123") == "W123" and ids.norm_openalex("A123") is None
    assert ids.norm_acl("https://aclanthology.org/2020.acl-main.1/") == "2020.acl-main.1"
    assert ids.norm_acl("P19-1001.pdf") == "p19-1001"
    assert ids.norm_pmid("PMID: 12345") == "12345" and ids.norm_pmid("12a") is None
    assert ids.norm_sha256("A" * 64) == "a" * 64 and ids.norm_sha256("a" * 63) is None


def test_derived_ids():
    assert ids.derived_ids({"doi": "10.48550/arxiv.2301.01234"}) == {
        "doi": "10.48550/arxiv.2301.01234", "arxiv": "2301.01234"}
    assert ids.derived_ids({"doi": "10.18653/v1/2020.acl-main.1"}) == {
        "doi": "10.18653/v1/2020.acl-main.1", "acl": "2020.acl-main.1"}
    assert ids.derived_ids({"doi": "10.1000/x"}) == {"doi": "10.1000/x"}
    assert ids.derived_ids({"doi": "10.48550/arxiv.2301.01234", "arxiv": "2301.09999"})["arxiv"] == "2301.09999"


def test_norm_ids_drops_bad_values_and_keeps_version():
    got, ver = ids.norm_ids({"doi": "https://doi.org/10.48550/ARXIV.2301.01234", "s2": "nope", "pmid": None,
                             "openalex": "https://openalex.org/W1", "arxiv": "2301.01234v5"})
    assert got == {"doi": "10.48550/arxiv.2301.01234", "arxiv": "2301.01234", "openalex": "W1"} and ver == "v5"
    assert ids.norm_ids(None) == ({}, None)


def test_title_key_and_surname():
    assert ids.title_key("  Attention Is ALL You Need!  (v2) ") == "attention is all you need v2"
    assert ids.title_key("Über-Zerlegung: Ä/Ö") == "uber zerlegung a o"
    assert ids.title_key(None) == ""
    assert ids.surname(["Jörg Müller", "B"]) == "muller"
    assert ids.surname(["A. Lovelace"]) == "lovelace"
    assert ids.surname([{"name": "Grace B. Hopper"}]) == "hopper"
    assert ids.surname([]) is None and ids.surname(None) is None


@pytest.mark.parametrize("raw,want", [
    ("w0123456789ab", ("work", "w0123456789ab")),
    ("W0123456789AB", ("work", "w0123456789ab")),
    ("w0123456789abcd", ("work", "w0123456789abcd")),  # extended after a collision
    ("doi:10.1000/ABC", ("doi", "10.1000/abc")),
    ("arxiv:2301.01234v2", ("arxiv", "2301.01234")),
    ("arXiv:cs/0301001", ("arxiv", "cs/0301001")),
    (f"s2:{S2}", ("s2", S2.lower())),
    ("openalex:W2741809807", ("openalex", "W2741809807")),
    ("acl:2020.acl-main.1", ("acl", "2020.acl-main.1")),
    ("https://arxiv.org/abs/2301.01234v2", ("arxiv", "2301.01234")),
    ("https://arxiv.org/pdf/2301.01234", ("arxiv", "2301.01234")),
    ("arxiv.org/abs/2301.01234", ("arxiv", "2301.01234")),
    ("https://doi.org/10.1145/3301.4402", ("doi", "10.1145/3301.4402")),
    ("https://aclanthology.org/2020.acl-main.1.pdf", ("acl", "2020.acl-main.1")),
    ("https://aclanthology.org/P19-1001/", ("acl", "p19-1001")),
    ("abcdef", ("paper", "abcdef")),
    ("ABCDEF0123456789", ("paper", "abcdef0123456789")),
])
def test_parse_work_ref(raw, want):
    assert ids.parse_work_ref(raw) == want


@pytest.mark.parametrize("raw", ["", "abcde", "abcdef0123456789a", "doi:nope", "arxiv:x", "hello world",
                                 "https://example.org/paper", "s2:123"])
def test_parse_work_ref_rejects(raw):
    with pytest.raises(ValueError):
        ids.parse_work_ref(raw)
