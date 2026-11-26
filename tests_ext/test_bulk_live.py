"""Live smoke for ``paperparse-bulk`` (PKG-20261126-161). Network; skipped unless ``BULK_LIVE=1``.

1. one Anthology XML file from the GitHub contents API (raw) parses: >= 95 % of its papers load
   with a title and an id;
2. three seeds (two Anthology, one arXiv) go through add-ids, plan --apply, fetch into a temporary
   corpus: three PDFs accepted. About 4 requests to aclanthology.org / arxiv.org at their pace.
"""

import json
import os

import pytest

from paperparse_ext.bulk import acl
from paperparse_ext.bulk.cli import main
from paperparse_ext.bulk.net import Client

pytestmark = pytest.mark.skipif(os.environ.get("BULK_LIVE") != "1", reason="live network smoke: BULK_LIVE=1")

XML_URL = "https://api.github.com/repos/acl-org/acl-anthology/contents/data/xml/2020.bea.xml"


def test_live_anthology_xml(tmp_path):
    status, _, body = Client().get(XML_URL, headers={"Accept": "application/vnd.github.raw"})
    assert status == 200
    d = tmp_path / "xml"
    d.mkdir()
    (d / "2020.bea.xml").write_bytes(body)
    items, stats = acl.parse_dir(d)
    good = [i for i in items if i["title"] and i["source_id"]]
    assert stats["papers"] > 0 and len(good) >= 0.95 * stats["papers"], stats
    assert stats["id_mismatch"] == 0, stats["mismatches"]


def test_live_three_pdfs(tmp_path, capsys):
    c = tmp_path / "corpus"
    ids = tmp_path / "ids.txt"
    ids.write_text("acl:2020.bea-1.1\nacl:W19-4406\narxiv:1706.03762\n", encoding="utf-8")
    assert main(["--corpus", str(c), "add-ids", str(ids)]) == 0
    assert main(["--corpus", str(c), "plan", "--apply"]) == 0
    capsys.readouterr()
    assert main(["--corpus", str(c), "fetch", "--min-free-gb", "1"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["counts"].get("fetched", 0) == 3, out
    assert len(list((c / "pdfs").glob("*.pdf"))) == 3
