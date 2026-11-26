"""Anthology XML parser, tarball extraction and id lists (PKG-20261126-161)."""

import io
import json
import shutil
import tarfile
from pathlib import Path

import pytest

from paperparse_ext.bulk import acl, idlist
from paperparse_ext.bulk.cli import main

FIX = Path(__file__).parent / "bulk_fixtures" / "acl"


def _by_id():
    items, stats = acl.parse_dir(FIX)
    return {i["source_id"]: i for i in items}, stats


def test_fixture_counts():
    items, st = _by_id()
    assert {k: st[k] for k in ("files", "papers", "loaded", "no_pdf", "no_id", "removed", "id_mismatch",
                               "parse_errors")} == {
        "files": 5, "papers": 12, "loaded": 10, "no_pdf": 1, "no_id": 0, "removed": 1, "id_mismatch": 1,
        "parse_errors": 0}
    assert sorted(items) == ["2020.bea-1.1", "2020.bea-1.2", "2020.bea-1.3", "2023.acl-long.1", "2023.acl-long.2",
                             "P15-2001", "P16-1001", "P16-1099", "W13-3601", "W13-5002"]
    assert st["mismatches"][0]["computed"] == "P16-1004" and st["mismatches"][0]["comment"] == "P16-1099"


@pytest.mark.parametrize("sid,venue,volume,year,lic", [
    ("2020.bea-1.2", "bea", "2020.bea-1", 2020, "cc-by-4.0"),
    ("2023.acl-long.1", "acl", "2023.acl-long", 2023, "cc-by-4.0"),     # venue and year from the id
    ("P16-1001", "acl", "P16-1", 2016, "cc-by-4.0"),
    ("P15-2001", "P", "P15-2", 2015, "cc-by-nc-sa-3.0"),                  # no <venue>: collection letters
    ("W13-3601", "W", "W13-36", 2013, "cc-by-nc-sa-3.0"),                 # only "ws": fallback
    ("W13-5002", "bea", "W13-50", 2013, "cc-by-nc-sa-3.0"),               # first venue that is not "ws"
])
def test_fields(sid, venue, volume, year, lic):
    it = _by_id()[0][sid]
    assert (it["venue"], it["volume"], it["year"], it["license"]) == (venue, volume, year, lic)
    assert it["item_id"] == f"acl:{sid}" and it["pdf_url"] == f"https://aclanthology.org/{sid}.pdf"


def test_text_and_markup():
    items = _by_id()[0]
    p = items["P16-1001"]
    assert p["title"] == "Neural Grammatical Error Correction with Character Models"
    assert p["abstract"] == "We correct learner errors. Code is at https://example.org/gec."
    assert p["authors"] == ["Chongyang Tao", "Wei Wu"]
    assert p["doi"] == "10.18653/v1/p16-1001" and p["pdf_hash"] == "a1b2c3d4"
    assert items["P15-2001"]["doi"] == "10.3115/v1/p15-2001"
    assert items["2020.bea-1.2"]["title"].startswith("Using PRMSE to evaluate")
    assert items["W13-5002"]["venues"] == ["ws", "bea"]


def test_anthology_id_rule():
    assert acl.anthology_id("2020.bea", "1", "1") == "2020.bea-1.1"
    assert acl.anthology_id("P19", "1", "1") == "P19-1001"
    assert acl.anthology_id("P19", "4", "12") == "P19-4012"
    assert acl.anthology_id("W19", "50", "1") == "W19-5001"
    assert acl.anthology_id("W19", "44", "10") == "W19-4410"
    assert acl.anthology_id("P19", "x", "1") is None


def test_live_sample_loads():
    stats = acl._new_stats()
    items = acl.parse_file(FIX / "live-sample.xml", stats)
    assert [i["source_id"] for i in items] == ["2020.bea-1.1", "2020.bea-1.2", "2020.bea-1.3"]
    assert stats["papers"] == 3 and stats["id_mismatch"] == 0
    assert all(i["title"] for i in items) and items[0]["venues"] == ["bea", "ws"]


def test_parse_error_counted(tmp_path):
    shutil.copy(FIX / "P15.xml", tmp_path / "P15.xml")
    (tmp_path / "bad.xml").write_text("<collection id='X'><volume", encoding="utf-8")
    st = acl.load(tmp_path)
    assert st["files"] == 2 and st["parse_errors"] == 1 and st["loaded"] == 1


def _tar(path: Path, members: dict[str, bytes], extra=None):
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        for ti in extra or []:
            tf.addfile(ti)


def test_extract_xml_refuses_traversal(tmp_path):
    good = (FIX / "P15.xml").read_bytes()
    link = tarfile.TarInfo("root-abc/data/xml/link.xml")
    link.type = tarfile.SYMTYPE
    link.linkname = "/etc/passwd"
    _tar(tmp_path / "t.tar.gz", {
        "root-abc/data/xml/P15.xml": good,
        "../x.xml": b"<evil/>",
        "/abs/data/xml/y.xml": b"<evil/>",
        "root-abc/data/xml/../../z.xml": b"<evil/>",
        "root-abc/data/yaml/venues.yaml": b"x",
        "root-abc/README.md": b"x",
        "root-abc/data/xml/sub/deeper.xml": b"<x/>",
    }, extra=[link])
    out = tmp_path / "meta" / "acl-xml"
    res = acl.extract_xml(tmp_path / "t.tar.gz", out)
    assert res["extracted"] == 1 and res["refused"] == 3
    assert sorted(p.name for p in out.iterdir()) == ["P15.xml"]
    assert not (tmp_path / "x.xml").exists() and not (tmp_path / "meta" / "x.xml").exists()


def test_cli_meta_download(tmp_path, monkeypatch, capsys):
    """``meta acl --download`` through a fake transport: one tarball request, redirect followed."""
    from paperparse_ext.bulk import cli, net
    buf = tmp_path / "src.tar.gz"
    _tar(buf, {f"acl-org-acl-anthology-1/data/xml/{p.name}": p.read_bytes() for p in FIX.glob("*.xml")})
    body = buf.read_bytes()
    seen = []

    def transport(url, headers):
        seen.append((url, headers["User-Agent"]))
        if url == acl.TARBALL_URL:
            return 302, {"Location": "https://codeload.github.com/acl-org/acl-anthology/legacy.tar.gz/main"}, []
        return 200, {"content-length": str(len(body))}, [body]

    monkeypatch.setattr(cli, "Client", lambda: net.Client(transport, sleep=lambda s: None,
                                                          stamp_dir=tmp_path / "pace"))
    assert main(["--corpus", str(tmp_path / "c"), "meta", "acl", "--download"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["extract"]["extracted"] == 5 and out["loaded"] == 10 and out["inserted"] == 10
    assert [u for u, _ in seen] == [acl.TARBALL_URL,
                                    "https://codeload.github.com/acl-org/acl-anthology/legacy.tar.gz/main"]
    assert all(ua == "paperparse-bulk/0.1" for _, ua in seen)
    assert not list((tmp_path / "c" / "bulk" / "meta").glob("*.part"))


def test_cli_meta_from_missing_dir(tmp_path, capsys):
    assert main(["meta", "acl", "--from", str(tmp_path / "nope"), "--corpus", str(tmp_path)]) == 3
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "not_found"
    assert main(["meta", "acl", "--corpus", str(tmp_path)]) == 2  # neither --from nor --download


# ---- id lists -------------------------------------------------------------------------------------
@pytest.mark.parametrize("ref,expect", [
    ("arxiv:1706.03762", ("arxiv", "1706.03762")),
    ("arxiv:1706.03762v5", ("arxiv", "1706.03762")),
    ("https://arxiv.org/abs/2301.01234v2", ("arxiv", "2301.01234")),
    ("https://arxiv.org/pdf/2301.01234", ("arxiv", "2301.01234")),
    ("https://arxiv.org/pdf/2301.01234v3.pdf", ("arxiv", "2301.01234")),
    ("http://arxiv.org/abs/cs/0112017v1", ("arxiv", "cs/0112017")),
    ("acl:2023.acl-long.1", ("acl", "2023.acl-long.1")),
    ("acl:W19-4406", ("acl", "W19-4406")),
    ("https://aclanthology.org/2020.bea-1.1/", ("acl", "2020.bea-1.1")),
    ("https://aclanthology.org/P19-1001.pdf", ("acl", "P19-1001")),
    ("https://aclanthology.org/2023.findings-acl.12", ("acl", "2023.findings-acl.12")),
    ("doi:10.1/xyz", None),
    ("arxiv:notanid", None),
    ("https://example.org/paper.pdf", None),
    ("acl:", None),
])
def test_parse_ref(ref, expect):
    assert idlist.parse_ref(ref) == expect


def test_add_ids_cli(tmp_path, capsys):
    f = tmp_path / "ids.txt"
    f.write_text("# seeds\n\narxiv:1706.03762v5\nhttps://arxiv.org/pdf/1706.03762.pdf  # dup\n"
                 "https://aclanthology.org/W19-4406/\nacl:2020.bea-1.1\nnot a reference\nfoo:bar\n",
                 encoding="utf-8")
    assert main(["--corpus", str(tmp_path / "c"), "add-ids", str(f)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ids"] == ["arxiv:1706.03762", "acl:W19-4406", "acl:2020.bea-1.1"]
    assert out["rejected"] == [{"line": 7, "text": "not a reference"}, {"line": 8, "text": "foo:bar"}]
    assert out["set"] == "seeds" and out["inserted"] == 3
    from paperparse_ext.bulk.state import State, state_path
    st = State(state_path(tmp_path / "c"))
    a = st.get("arxiv:1706.03762")
    assert (a["pdf_url"], a["license"], a["arxiv_id"], a["set_name"]) == \
        ("https://arxiv.org/pdf/1706.03762", None, "1706.03762", "seeds")
    assert st.get("acl:W19-4406")["pdf_url"] == "https://aclanthology.org/W19-4406.pdf"
    st.close()
    assert main(["--corpus", str(tmp_path / "c"), "add-ids", str(tmp_path / "missing.txt")]) == 3
