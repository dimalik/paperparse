"""PKG-20261127-180: QS-U — the template (format examples only) and the validator."""

from __future__ import annotations

from paperparse_ext.findbench import set_user as su


def test_template_has_five_example_rows_and_no_query(tmp_path):
    p = tmp_path / su.TEMPLATE_NAME
    su.write_template(p)
    lines = p.read_text().splitlines()
    assert lines[0] == "query\ttarget\tnote" and len(lines) == 6 and all(x.startswith("#") for x in lines[1:])
    rows, probs = su.validate(p)
    assert rows == [] and probs == ["0 query rows; 30 to 50 are needed"]


def _file(tmp_path, n, target="passage"):
    p = tmp_path / su.USER_NAME
    p.write_text("query\ttarget\tnote\n" + "".join(f"my query {i}\t{target}\t\n" for i in range(n)))
    return p


def test_validator_counts_targets_and_builds(tmp_path):
    rows, probs = su.validate(_file(tmp_path, 30))
    assert probs == [] and len(rows) == 30
    recs = su.build(rows)
    assert recs[0]["qid"].startswith("qsu-") and recs[0]["origin"] == "human" and recs[0]["gold"]["paper_ids"] == []
    assert recs[0]["qid"] == su.build(list(reversed(rows)))[-1]["qid"]  # a hash of the query, not a position
    assert su.validate(_file(tmp_path, 51))[1] == ["51 query rows; 30 to 50 are needed"]
    _, probs = su.validate(_file(tmp_path, 30, target="tweet"))
    assert probs[0].startswith("line 2: target 'tweet'")


def test_validator_reads_bom_quotes_and_refuses_ragged_rows(tmp_path):
    p = tmp_path / su.USER_NAME
    body = "".join(f'"my query {i}, with ""quotes""\tand a tab"\tpassage\t\r\n' for i in range(30))
    p.write_bytes(("\ufeffquery\ttarget\tnote\r\n" + body).encode("utf-8"))
    rows, probs = su.validate(p)
    assert probs == [] and rows[0]["query"] == 'my query 0, with "quotes" and a tab'
    p.write_text("query\ttarget\tnote\nq1\tpassage\tnote\textra\n")
    rows, probs = su.validate(p)
    assert rows == [] and "line 2: 4 cells, the header has 3" in probs[0]
