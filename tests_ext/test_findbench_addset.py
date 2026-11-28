"""PKG-20261127-181: ``add-set`` — a 10-query file is validated, frozen with its sha256, run, judged, and the
gates are recomputed side by side; no default changes and the benchsets stage stays current."""

from __future__ import annotations

import hashlib
import json

from bench_helpers import bench_index, copy
from index_helpers import run
from paperparse_ext.corpus.db import open_db
from paperparse_ext.findbench import set_user
from paperparse_ext.findbench.ladder import add_set, added_gates


def test_constructed_flip_is_reported():
    before = [{"gate": "G-CC", "verdict": "fail"}, {"gate": "aggregation", "verdict": "fail", "choice": "max"},
              {"gate": "G2", "verdict": "pass"}]
    after = [{"gate": "G-CC", "verdict": "pass"}, {"gate": "aggregation", "verdict": "fail", "choice": "max"},
             {"gate": "G2", "verdict": "pass"}]
    rows = added_gates(before, after)
    assert rows[0] == {"gate": "G-CC", "before": "fail", "with": "pass", "flipped": True}
    assert rows[1] == {"gate": "aggregation", "before": "fail / max", "with": "fail / max", "flipped": False}
    assert not rows[2]["flipped"]


def test_add_set_end_to_end(tmp_path_factory, tmp_path, monkeypatch):
    idx = copy(bench_index(tmp_path_factory), tmp_path / "idx")
    assert run("run", "bench", "--index", idx)[0] == 0
    monkeypatch.setattr(set_user, "MIN_ROWS", 10)  # the validator wants 30 to 50 rows; this fixture has 10
    rows = ["query\ttarget\tnote"] + [f"widget study {i} for efficient systems\tpaper\t" for i in range(1, 6)] + \
        [f"where do they describe the procedure of widget runs {i}\tpassage\t" for i in range(5)]
    f = tmp_path / "user.tsv"
    f.write_text("\n".join(rows) + "\n")
    ladder_before = json.loads((idx / "bench" / "ladder.json").read_text())["chosen"]
    sets_man = (idx / "bench" / "sets" / "manifest.json").read_bytes()
    seen = []

    def judge(body):
        seen.append(body)
        return {"choices": [{"message": {"content": json.dumps({"grade": 2 if "Widget study" in
                                                                 body["messages"][0]["content"] else 0})}}]}

    runs_before = {p.name: p.read_text().splitlines() for p in (idx / "bench" / "runs").glob("*.jsonl")}
    store = open_db(idx / "corpus.sqlite")
    try:
        code, rep = add_set(idx, store, f, "QS-U", judge_transport=judge)
    finally:
        store.close()
    assert code == 0, rep
    assert rep["n"] == 10 and seen
    man = json.loads((idx / "bench" / "sets" / "added" / "manifest.json").read_text())
    e = man["sets"]["qs-u"]
    assert e["file_sha256"] == hashlib.sha256(f.read_bytes()).hexdigest() and e["n"] == 10 and e["counts"] is False
    recs = [json.loads(x) for x in (idx / "bench" / "sets" / "added" / "qs-u.jsonl").read_text().splitlines()]
    assert {r["origin"] for r in recs} == {"human"} and {r["set"] for r in recs} == {"qs-u"}
    lines = [json.loads(x) for x in (idx / "bench" / "runs" / "bm25.jsonl").read_text().splitlines()]
    assert {r["qid"] for r in recs} <= {x["qid"] for x in lines}
    new_qids = {r["qid"] for r in recs}
    for name, before in runs_before.items():  # every other query's line is kept as it was
        after = (idx / "bench" / "runs" / name).read_text().splitlines()
        assert [x for x in after if json.loads(x)["qid"] not in new_qids] == before, name
    judged = {json.loads(x)["qid"] for x in (idx / "bench" / "judgments.jsonl").read_text().splitlines()}
    assert {r["qid"] for r in recs} & judged
    md = (idx / "reports" / "bench.md").read_text()
    assert "## Added sets" in md and "### QS-U" in md and "| gate | before | with QS-U | flipped |" in md
    gates = {g["gate"] for g in rep["gates"]}
    assert {"G-CC", "G-KW2 +card1", "aggregation", "keep-card0"} <= gates
    # nothing default changed: no release.json, the ladder's choices and the benchsets files are as they were
    assert not (idx / "release.json").exists()
    assert json.loads((idx / "bench" / "ladder.json").read_text())["chosen"] == ladder_before
    assert (idx / "bench" / "sets" / "manifest.json").read_bytes() == sets_man
    rc, v, _ = run("verify", "--index", idx, "--stage", "bench")  # add-set recorded the hashes it changed
    assert rc == 0 and not v["shards_bad"]
    rc, out, _ = run("gate", "pilot", "--index", idx)
    assert not [x for x in out["failing"] if x["stage"] in ("benchsets", "bench")]
    # the added set is part of the next report (QS-U row) and re-adding the same name is refused only when
    # the benchsets stage owns it
    assert run("run", "bench", "--index", idx, "--steps", "report")[0] == 0
    md = (idx / "reports" / "bench.md").read_text()
    assert "| qs-u | 10 | no (shown, not in gates) | add-set |" in md and "### QS-U" in md
