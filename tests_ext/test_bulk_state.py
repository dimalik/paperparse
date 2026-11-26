"""Bulk state database (PKG-20261126-161): schema, idempotent loads, transitions, hosts, invariants."""

import ast
import json
import sqlite3
from pathlib import Path

import pytest

from paperparse_ext.bulk import acl
from paperparse_ext.bulk.net import USER_AGENT
from paperparse_ext.bulk.state import SCHEMA, State, StateError, state_path

FIX = Path(__file__).parent / "bulk_fixtures" / "acl"
BULK_SRC = Path(__file__).resolve().parents[1] / "src" / "paperparse_ext" / "bulk"


def _dump(path: Path) -> list:
    con = sqlite3.connect(path)
    try:
        return con.execute("SELECT * FROM item ORDER BY item_id").fetchall()
    finally:
        con.close()


def test_schema_and_path(tmp_path):
    st = State(state_path(tmp_path))
    assert st.get_meta("schema") == SCHEMA
    st.close()
    assert (tmp_path / "bulk" / "bulk.sqlite").is_file()
    with pytest.raises(StateError):
        State(state_path(tmp_path / "nothing"), readonly=True)


def test_load_twice_changes_nothing(tmp_path):
    p = state_path(tmp_path)
    st = State(p)
    first = acl.load(FIX, st)
    assert first["inserted"] == first["loaded"] == 10
    before = _dump(p)
    second = acl.load(FIX, st)
    assert second["inserted"] == 0 and second["updated"] == 0 and second["unchanged"] == 10
    assert _dump(p) == before
    st.close()


def test_reload_after_fetch_keeps_state_and_set(tmp_path):
    st = State(state_path(tmp_path))
    st.upsert_ids([{"item_id": "acl:P16-1001", "source": "acl", "source_id": "P16-1001",
                    "pdf_url": "https://aclanthology.org/P16-1001.pdf", "license": None}], "seeds", 95)
    acl.load(FIX, st)
    it = st.get("acl:P16-1001")
    assert it["set_name"] == "seeds" and it["priority_override"] == 95  # metadata never overwrites set_name
    assert it["title"].startswith("Neural Grammatical Error Correction") and it["license"] == "cc-by-4.0"
    st.apply_plan([("acl:P16-1001", "planned", "seeds", 95, None)])
    st.set_fetched("acl:P16-1001", state="fetched", sha256="ab" * 32, n_bytes=10, n_pages=3, paper_id="ab" * 8)
    st.upsert_metadata([{**{k: it[k] for k in ("item_id", "source", "source_id", "year", "venue", "venues",
                                                "volume", "authors", "abstract", "doi", "arxiv_id", "pdf_url",
                                                "pdf_hash", "license")}, "title": "Changed title"}], "acl")
    it2 = st.get("acl:P16-1001")
    assert it2["title"] == "Changed title"
    assert (it2["state"], it2["pdf_sha256"], it2["n_pages"], it2["set_name"], it2["rule"]) == \
        ("fetched", "ab" * 32, 3, "seeds", "seeds")
    acl.load(FIX, st)
    assert st.get("acl:P16-1001")["state"] == "fetched"
    st.close()


def test_failure_attempts_and_host_rules(tmp_path):
    t = [1000.0]
    st = State(state_path(tmp_path), now=lambda: t[0])
    st.upsert_ids([{"item_id": "arxiv:1706.03762", "source": "arxiv", "source_id": "1706.03762",
                    "arxiv_id": "1706.03762", "pdf_url": "https://arxiv.org/pdf/1706.03762"}], "seeds", None)
    st.apply_plan([("arxiv:1706.03762", "planned", "seeds", 100, None)])
    assert st.record_failure("arxiv:1706.03762", "x") == "planned"
    assert st.record_failure("arxiv:1706.03762", "x") == "planned"
    assert st.record_failure("arxiv:1706.03762", "x") == "failed"
    for _ in range(4):
        h = st.host_failure("arxiv.org", threshold=5, pause_s=900, max_pauses=3)
    assert h["pauses"] == 0 and h["consecutive_failures"] == 4
    st.host_success("arxiv.org")
    assert st.host("arxiv.org")["consecutive_failures"] == 0
    for n in range(1, 4):
        for _ in range(5):
            h = st.host_failure("arxiv.org", threshold=5, pause_s=900, max_pauses=3)
        assert h["pauses"] == n and h["paused_until"] == 1900.0
        assert bool(h["halted"]) == (n == 3)
    st.resume_host("arxiv.org")
    h = st.host("arxiv.org")
    assert (h["halted"], h["pauses"], h["paused_until"]) == (0, 0, None)
    st.close()


def test_no_sql_outside_state_no_lit_import_user_agent():
    assert USER_AGENT == "paperparse-bulk/0.1"
    for f in sorted(BULK_SRC.glob("*.py")):
        src = f.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = ("." * node.level) + (node.module or "")
                assert "lit" not in mod.split("."), f"{f.name} imports {mod}"
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert not a.name.startswith("paperparse_ext.lit"), f.name
                    if f.name != "state.py":
                        assert a.name != "sqlite3", f"{f.name} imports sqlite3"
        if f.name != "state.py":
            for kw in ("SELECT ", "INSERT ", "UPDATE ", "CREATE TABLE", "DELETE FROM"):
                assert kw not in src, f"SQL ({kw.strip()}) in {f.name}"


def test_default_scope_is_valid_json():
    d = json.loads((BULK_SRC / "scopes" / "default.json").read_text(encoding="utf-8"))
    assert [r["name"] for r in d["rules"]] == ["seeds", "t0-gec-keywords", "t0-bea", "t0-shared-tasks",
                                               "t1-main", "t2-rest"]
