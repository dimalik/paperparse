"""PKG-20261127-185: ``init --config FILE`` (both committed configs, the template filled by ``sweep emit-config`` and
the review, unknown keys and placeholders refused) and ``plan`` (the design's order, disabled stages omitted)."""

from __future__ import annotations

import io
import json
import re
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest
from index_helpers import clean_tree

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "configs" / "index-85k-pilot.json"
TEMPLATE = ROOT / "configs" / "index-85k-full.template.json"
REHEARSAL = ROOT / "configs" / "index-rehearsal.json"
SWEEPS = ROOT / "configs" / "sweeps-85k.json"
REVIEW = {"rich": True, "dense_kinds": ["paper", "passage", "table", "equation", "figure", "section"],
          "results": "rows"}


def main(*args) -> tuple[int, dict, str]:
    from paperparse_ext.index import config
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = config.main([str(a) for a in args])
    return rc, json.loads(out.getvalue()), err.getvalue()


@pytest.fixture()
def parsed(tmp_path):
    return clean_tree(tmp_path, 3)


def filled_template(tmp_path: Path) -> Path:
    """The template through ``emit_config`` (every sweep final, defaults kept) and the review's three choices."""
    from paperparse_ext.findbench import sweep as S
    from paperparse_ext.findbench import sweep_report as R
    cfg = S.load(SWEEPS)
    state = {"sweeps": {s["id"]: {"status": "default kept"} for s in cfg["sweeps"]}, "adopted": {}}
    base = {"lists": ["chunk-bm25", "chunk-dense", "card-bm25"], "params": {}, "card_profile": "card1"}
    out = R.emit_config(cfg, state, json.loads(TEMPLATE.read_text()), base=base)
    assert re.findall(r"\{\{review:[^}]+\}\}", json.dumps(out))  # emit-config leaves the review's choices
    text = json.dumps(out)
    for k, v in REVIEW.items():
        text = text.replace(json.dumps(f"{{{{review:{k}}}}}"), json.dumps(v))
    p = tmp_path / "index-85k-full.json"
    p.write_text(text)
    return p


def test_pilot_config_is_accepted_and_written_into_index_json(tmp_path, parsed):
    rc, out, err = main("init", "--index", tmp_path / "idx", "--config", PILOT, "--parsed", parsed, "--workers", "2")
    assert rc == 0, (out, err)
    cfg = json.loads((tmp_path / "idx" / "index.json").read_text())
    assert cfg["sample"] == 5000 and cfg["build_id"] == "pilot-5000" and cfg["rich"] is True
    assert cfg["embedders"] == ["qwen3-embedding-0.6b", "qwen3-embedding-4b", "qwen3-embedding-8b"]
    assert "table_row" in cfg["dense_kinds"] and "hdr_llm" in cfg["text_forms"]
    assert cfg["config_source"]["name"] == "index-85k-pilot.json" and "_comment" not in cfg
    # the same again: a no-op; another value: refused naming it
    rc, out, _ = main("init", "--index", tmp_path / "idx", "--config", PILOT, "--parsed", parsed)
    assert rc == 0 and out["created"] is False
    rc, out, _ = main("init", "--index", tmp_path / "idx", "--config", PILOT, "--parsed", parsed, "--sample", "10")
    assert rc == 2 and "sample" in out["error"]["message"]


def test_template_filled_by_emit_config_and_review_is_accepted(tmp_path, parsed):
    full = filled_template(tmp_path)
    rc, out, err = main("init", "--index", tmp_path / "full", "--config", full, "--parsed", parsed,
                        "--expected", "85000")
    assert rc == 0, (out, err)
    cfg = json.loads((tmp_path / "full" / "index.json").read_text())
    assert cfg["build_id"] == "full" and cfg["sample"] is None
    assert cfg["embedders"] == ["qwen3-embedding-0.6b"] and cfg["text_forms"] == ["hdr"]
    assert cfg["reranker"] is None  # S-R default "none"
    assert cfg["ann"] == {"types": ["hnsw"]} and cfg["results"] == {"mode": "rows"}
    assert set(cfg["resweep"]) == {"S-N", "S-B4", "S-P"} and cfg["sweeps_sha256"]
    assert cfg["card_profile"] == "card1"  # @base resolved
    # the sample S2 under the same config
    rc, out, err = main("init", "--index", tmp_path / "s2", "--config", full, "--parsed", parsed, "--sample", "2",
                        "--sample-of", tmp_path / "full")
    assert rc == 0, (out, err)
    s2 = json.loads((tmp_path / "s2" / "index.json").read_text())
    assert s2["sample_of"]["build_id"] == "full" and s2["resweep"] == cfg["resweep"]


def test_rehearsal_config_is_accepted(tmp_path, parsed):
    rc, out, err = main("init", "--index", tmp_path / "r", "--config", REHEARSAL, "--parsed", parsed)
    assert rc == 0, (out, err)
    cfg = json.loads((tmp_path / "r" / "index.json").read_text())
    assert cfg["embedders"] == ["qwen3-embedding-0.6b", "qwen3-embedding-0.6b@512"]


@pytest.mark.parametrize("bad,needle", [
    ({"embedderz": ["qwen3-embedding-0.6b"]}, "'embedderz'"),
    ({"parsed_roots": ["/x"]}, "parsed_roots"),
    ({"embedders": ["{{sweep:embedder}}"]}, "{{sweep:embedder}}"),
    ({"rich": "{{review:rich}}"}, "{{review:rich}}"),
    ({"text_forms": ["hdr", "nope"]}, "nope"),
    ({"enrich": {"model": "x/y"}}, "enrich"),
    ({"results": {"mode": "maybe"}}, "results"),
    ({"reranker": "cohere/rerank-v3.5"}, "reranker"),
    ({"ann": {"types": ["kd-tree"]}}, "ann"),
    ({"dense_kinds": []}, "dense_kinds"),
])
def test_unknown_keys_placeholders_and_bad_values_are_refused_naming_them(tmp_path, parsed, bad, needle):
    f = tmp_path / "bad.json"
    f.write_text(json.dumps(bad))
    rc, out, err = main("init", "--index", tmp_path / "idx", "--config", f, "--parsed", parsed)
    assert rc == 2 and needle in out["error"]["message"], out
    assert not (tmp_path / "idx" / "index.json").exists()


def test_command_line_and_file_disagreeing_is_refused(tmp_path, parsed):
    rc, out, _ = main("init", "--index", tmp_path / "idx", "--config", PILOT, "--parsed", parsed, "--seed", "7")
    assert rc == 2 and "seed" in out["error"]["message"]


def test_init_without_config_still_goes_to_the_stage_cli(tmp_path, parsed):
    rc, out, err = main("init", "--index", tmp_path / "idx", "--parsed", parsed, "--no-rich")
    assert rc == 0 and out["created"] is True and "config_source" not in out["config"]


def _stages(plan: dict) -> list[str]:
    return [r["stage"] for r in plan["stages"] if r["run"]]


def test_plan_lists_the_pilot_stages_in_the_design_order(tmp_path, parsed, monkeypatch):
    monkeypatch.setenv("PP_GPUS", "0,1,2,3,4,5,6,7")
    main("init", "--index", tmp_path / "idx", "--config", PILOT, "--parsed", parsed)
    rc, plan, err = main("plan", "--index", tmp_path / "idx")
    assert rc == 0, (plan, err)
    st = _stages(plan)
    order = ["inventory", "bundle", "meta", "identity", "refs", "chunk", "lex", "ctx",
             "embed qwen3-embedding-0.6b", "embed qwen3-embedding-8b", "ann qwen3-embedding-4b", "enrich",
             "benchsets", "cards qwen3-embedding-0.6b", "results", "bench qvecs qwen3-embedding-8b", "bench 1-9",
             "bench judge,report", "bench 10 rerank-qwen3-4b", "bench 10 rerank-qwen3-8b",
             "bench judge,report (rerank pools)", "bench 11", "sweeps", "release"]
    assert [s for s in st if s in order] == order
    assert plan["gpus"] == 8 and plan["basis"].startswith("design") and plan["total"]["est_gpu_hours"] > 0
    emb = next(r for r in plan["stages"] if r["stage"] == "embed qwen3-embedding-4b")
    assert emb["server"] == "embed-qwen3-4b" and emb["commands"][2] == \
        "scripts/paperparse-index run embed --index $PP_INDEX --model qwen3-embedding-4b"
    ann = next(r for r in plan["stages"] if r["stage"] == "ann qwen3-embedding-0.6b")
    assert ann["commands"] == ["scripts/paperparse-index run ann --index $PP_INDEX --model qwen3-embedding-0.6b "
                               "--types hnsw,binary,ivfpq"]
    assert "--where S" in next(r for r in plan["stages"] if r["stage"] == "sweeps")["commands"][-1]


def test_plan_of_the_full_build_omits_disabled_stages(tmp_path, parsed):
    full = filled_template(tmp_path)
    main("init", "--index", tmp_path / "full", "--config", full, "--parsed", parsed, "--expected", "85000")
    rc, plan, _ = main("plan", "--index", tmp_path / "full", "--gpus", "32")
    assert rc == 0
    st = _stages(plan)
    skipped = {r["stage"]: r["why"] for r in plan["stages"] if not r["run"]}
    assert "ctx" in skipped and "results" in skipped and "bench 11" not in st
    assert not any(s.startswith("bench 10") for s in st)  # no reranker adopted
    assert st[:7] == ["inventory", "bundle", "meta", "identity", "refs", "chunk", "lex"] and st[-1] == "release"
    sw = next(r for r in plan["stages"] if r["stage"] == "sweeps")
    assert sw["commands"] == ["scripts/paperparse-index run sweeps --index $PP_INDEX --where S --only S-B4 "
                              "--only S-N --only S-P"]
    rel = next(r for r in plan["stages"] if r["stage"] == "release")
    assert rel["commands"][0] == "PP_GPUS=0 scripts/serve-model.sh query start"


def test_plan_on_a_missing_index_exits_3(tmp_path):
    rc, out, _ = main("plan", "--index", tmp_path / "none")
    assert rc == 3 and out["error"]["code"] == "not_found"


def test_plan_vars_name_the_committed_models_for_the_shell(tmp_path, parsed, capsys):
    full = filled_template(tmp_path)
    main("init", "--index", tmp_path / "full", "--config", full, "--parsed", parsed)
    from paperparse_ext.index import config
    assert config.main(["plan", "--index", str(tmp_path / "full"), "--vars"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == ["export PP_EMBEDDER=qwen3-embedding-0.6b", "export PP_EMBED_PROFILE=embed-qwen3-0.6b",
                     "export PP_TEXT_FORM=hdr", "export PP_LLM_PROFILE=llm-qwen3.8-27b",
                     "export PP_RERANK_PROFILE=none"]
