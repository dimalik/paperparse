from enrich_helpers import HELPER_TABLE, PARA_T1, PARA_T10, RESULTS, make_enrich_doc

from paperparse_ext.enrich.render import flow_text, table_text


def test_flow_text_ids_once_no_refs_no_merged():
    d = make_enrich_doc()
    text = flow_text(d)
    for b in d["blocks"]:
        if b["role"] == "paragraph" and b["order"] is not None and not b.get("merged_into"):
            assert text.count(f"[b:{b['id']}] {b['md']}") == 1
    assert f"[t:{HELPER_TABLE}]\n| name | value |" in text
    assert f"[t:{RESULTS}]" in text
    assert "REFWORD" not in text and "MERGEDWORD" not in text and "FURNITUREWORD" not in text
    assert "FIGALTWORD" not in text and "FOOTWORD" not in text
    assert text.startswith("# Synthetic Paper on Widgets\n\n[b:p000-b002]")
    assert "## 1 Introduction" in text
    assert "[b:p001-b004]" not in text  # empty-md equation


def test_flow_text_max_chars_drops_whole_blocks():
    d = make_enrich_doc()
    full = flow_text(d)
    cut = flow_text(d, max_chars=600)
    assert len(cut) <= 600 and cut.endswith("\n\n[truncated]")
    body = cut[: -len("\n\n[truncated]")]
    assert full.startswith(body + "\n\n")
    assert flow_text(d, max_chars=len(full)) == full


def test_table_text_helper_table_and_mentions():
    d = make_enrich_doc()
    t = table_text(d, HELPER_TABLE)
    lines = t.splitlines()
    assert lines[0] == "[b:p001-b007] Table 1: CAPTIONWORD results."
    assert lines[1] == "r0 | c0: name | c1: value"
    assert "r40 | c0: row39 | c1: 39" in lines
    assert f"[b:p001-b015] {PARA_T1}" in lines
    assert all("Table 10" not in x for x in lines)
    assert PARA_T10 not in t


def test_table_text_results_table():
    t = table_text(make_enrich_doc(), RESULTS)
    assert "r3 | c0: Ours | c1: **61.2** | c2: 60.4 | c3: 62.0 | c4: 1,234.5" in t
    assert "[b:p001-b013] As Table 2 shows" in t
