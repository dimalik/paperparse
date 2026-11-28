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
    assert recs[0]["qid"] == "qsu-0001" and recs[0]["origin"] == "human" and recs[0]["gold"]["paper_ids"] == []
    assert su.validate(_file(tmp_path, 51))[1] == ["51 query rows; 30 to 50 are needed"]
    _, probs = su.validate(_file(tmp_path, 30, target="tweet"))
    assert probs[0].startswith("line 2: target 'tweet'")
