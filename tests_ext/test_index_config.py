"""PKG-20261127-185: ``init --config FILE`` (both committed configs, the template filled by ``sweep emit-config`` and
the review; unknown keys, braces, wrong types and shapes refused; one local embedder on a full build; adopted settings
accepted since PKG-188, values the resolver refuses refused) and ``plan`` (the runbook's order, disabled stages omitted, base form first, GPU
prefixes and per-role GPU counts from ``gpu_layout``, exit 2 on warnings, ``--vars``)."""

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
REHEARSAL_FAST = ROOT / "configs" / "index-rehearsal-fast.json"
SWEEPS = ROOT / "configs" / "sweeps-85k.json"
REVIEW = {"rich": True, "dense_kinds": ["paper", "passage", "table", "equation", "figure", "section"],
          "results": "rows"}


def main(*args) -> tuple[int, dict, str]:
    from paperparse_ext.index import config
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = config.main([str(a) for a in args])
    text = out.getvalue()
    return rc, (json.loads(text) if text.lstrip().startswith("{") else text), err.getvalue()


@pytest.fixture()
def parsed(tmp_path):
    return clean_tree(tmp_path, 3)


def filled_template(tmp_path: Path, adopted: dict | None = None, name: str = "index-85k-full.json") -> Path:
    """The template through ``emit_config`` (every sweep final; ``adopted`` values, else defaults kept) and the
    review's three choices."""
    from paperparse_ext.findbench import sweep as S
    from paperparse_ext.findbench import sweep_report as R
    cfg = S.load(SWEEPS)
    state = {"sweeps": {s["id"]: {"status": "adopted" if adopted else "default kept"} for s in cfg["sweeps"]},
             "adopted": {"values": dict(adopted or {}), "params": {}}}
    base = {"lists": ["chunk-bm25", "chunk-dense", "card-bm25"], "params": {}, "card_profile": "card1"}
    out = R.emit_config(cfg, state, json.loads(TEMPLATE.read_text()), base=base)
    assert re.findall(r"\{\{review:[^}]+\}\}", json.dumps(out))  # emit-config leaves the review's choices
    text = json.dumps(out)
    for k, v in REVIEW.items():
        text = text.replace(json.dumps(f"{{{{review:{k}}}}}"), json.dumps(v))
    p = tmp_path / name
    p.write_text(text)
    return p


def write_cfg(tmp_path: Path, d: dict, name: str = "c.json") -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(d))
    return p


# --- init --config --------------------------------------------------------------------------------------------

def test_pilot_config_is_accepted_and_written_into_index_json(tmp_path, parsed):
    rc, out, err = main("init", "--index", tmp_path / "idx", "--config", PILOT, "--parsed", parsed, "--workers", "2")
    assert rc == 0, (out, err)
    cfg = json.loads((tmp_path / "idx" / "index.json").read_text())
    assert cfg["sample"] == 5000 and cfg["build_id"] == "pilot-5000" and cfg["rich"] is True
    assert cfg["embedders"] == ["qwen3-embedding-0.6b", "qwen3-embedding-4b", "qwen3-embedding-8b"]
    assert "table_row" in cfg["dense_kinds"] and "hdr_llm" in cfg["text_forms"]
    assert cfg["config_source"]["name"] == "index-85k-pilot.json" and "_comment" not in cfg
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
    rc, out, err = main("init", "--index", tmp_path / "s2", "--config", full, "--parsed", parsed, "--sample", "2",
                        "--sample-of", tmp_path / "full")
    assert rc == 0, (out, err)
    s2 = json.loads((tmp_path / "s2" / "index.json").read_text())
    assert s2["sample_of"]["build_id"] == "full" and s2["resweep"] == cfg["resweep"]
    assert s2["build_id"] == "sample-2-of-full"  # its own build id, not the pilot's
    rc, plan, _ = main("plan", "--index", tmp_path / "s2")
    assert rc == 0 and not _row(plan, "sweeps")["run"]  # S2 takes the full build's sweep values; no re-sweep
    # the same S2 init again is a no-op (the build id is stable)
    rc, out, _ = main("init", "--index", tmp_path / "s2", "--config", full, "--parsed", parsed, "--sample", "2",
                      "--sample-of", tmp_path / "full")
    assert rc == 0 and out["created"] is False


def test_rehearsal_config_is_accepted(tmp_path, parsed):
    rc, out, err = main("init", "--index", tmp_path / "r", "--config", REHEARSAL, "--parsed", parsed)
    assert rc == 0, (out, err)
    cfg = json.loads((tmp_path / "r" / "index.json").read_text())
    assert cfg["embedders"] == ["qwen3-embedding-0.6b"] and "hdr_llm" in cfg["text_forms"]


def test_fast_rehearsal_config_runs_the_llm_on_llm_small(tmp_path, parsed):
    """The fast rehearsal's LLM is the filled llm-small profile (a vLLM profile the script starts), and its
    LLM settings pass the stages' own check (served model = the profile's)."""
    from paperparse_ext.index.stage_enrich import llm_settings
    from paperparse_ext.index.stage_results import results_params
    rc, out, err = main("init", "--index", tmp_path / "r", "--config", REHEARSAL_FAST, "--parsed", parsed)
    assert rc == 0, (out, err)
    cfg = json.loads((tmp_path / "r" / "index.json").read_text())
    s = llm_settings(cfg)
    assert s["serve_profile"] == "llm-small" and s["backend"] == "vllm" and s["weights_revision"]
    assert results_params(cfg)["mode"] == "tuples"
    prof = json.loads((ROOT / "serve" / "profiles.json").read_text())["profiles"]["llm-small"]
    assert not prof.get("placeholder") and prof["hf_id"].startswith("Qwen/") and len(prof["revision"]) == 40
    lock = json.loads((ROOT / "serve" / "vllm.lock").read_text())
    assert lock["verified"]["llm-small"]["args"] == prof["args"]
    full = json.loads(REHEARSAL.read_text())
    for k in ("embedders", "text_forms", "dense_kinds", "ann", "reranker", "rerank_profiles", "rich", "seed"):
        assert cfg[k] == full[k], k  # the same build as the full rehearsal; only size, LLM and parallelism differ


@pytest.mark.parametrize("bad,needle", [
    ({"embedderz": ["qwen3-embedding-0.6b"]}, "'embedderz'"),
    ({"parsed_roots": ["/x"]}, "parsed_roots"),
    ({"embedders": ["{{sweep:embedder}}"]}, "{{sweep:embedder}}"),
    ({"rich": "{{review:rich}}"}, "{{review:rich}}"),
    ({"enrich": {"model": "a {{ b"}}, "{{"),
    ({"text_form": "hdr}}"}, "}}"),
    ({"text_forms": ["hdr", "nope"]}, "nope"),
    ({"enrich": {"model": "x/y"}}, "enrich"),
    ({"results": {"mode": "maybe"}}, "results"),
    ({"reranker": "cohere/rerank-v3.5"}, "reranker"),
    ({"reranker": 7}, "reranker"),
    ({"ann": {"types": ["kd-tree"]}}, "ann"),
    ({"dense_kinds": []}, "dense_kinds"),
    ({"embedders": ["nope-embedding"]}, "embedders"),
    ({"embedders": ["openai/text-embedding-3-small@1024"]}, "hosted"),
    ({"embedders": "qwen3-embedding-0.6b"}, "embedders"),
    ({"vector_form": {"dims": "wide"}}, "vector_form.dims"),
    ({"vector_form": {"precision": "fp4"}}, "vector_form.precision"),
    ({"vector_form": [1024]}, "vector_form"),
    ({"rerank": {"model": 4}}, "rerank.model"),
    ({"rerank": {"pool": -1}}, "rerank.pool"),
    ({"sweeps_adopted": {"values": [1]}}, "sweeps_adopted.values"),
    ({"sweeps_adopted": {"other": {}}}, "sweeps_adopted keys"),
    ({"resweep": {"N": {}}}, "resweep"),
    ({"resweep": {"S-N": [1, 2]}}, "resweep.S-N"),
    ({"lex_variants": {"p": {"tokenizer": "whitespace"}}}, "lex_variants.p"),
    ({"lex_variants": {"p": "porter"}}, "lex_variants.p"),
    ({"chunk_variants": {"c": {"max_tokens": "big"}}}, "chunk_variants.c.max_tokens"),
    ({"gpu_layout": {"embed": "0-7"}}, "gpu_layout.embed"),
    ({"gpu_layout": {"gpu-farm": "0"}}, "gpu-farm"),
    ({"first_stage": "kd-tree"}, "first_stage"),
    ({"card_profile": "card9"}, "card_profile"),
    ({"seed": "7"}, "seed"),
    ({"sample": True}, "sample"),
])
def test_unknown_keys_braces_wrong_types_and_shapes_are_refused_naming_them(tmp_path, parsed, bad, needle):
    f = write_cfg(tmp_path, {"sample": 3, **bad} if "sample" not in bad else bad)
    rc, out, err = main("init", "--index", tmp_path / "idx", "--config", f, "--parsed", parsed)
    assert rc == 2 and needle in out["error"]["message"], out
    assert not (tmp_path / "idx" / "index.json").exists()


def test_a_full_build_has_exactly_one_local_embedder(tmp_path, parsed):
    two = write_cfg(tmp_path, {"embedders": ["qwen3-embedding-0.6b", "qwen3-embedding-4b"]})
    rc, out, _ = main("init", "--index", tmp_path / "f", "--config", two, "--parsed", parsed)
    assert rc == 2 and "exactly one embedder" in out["error"]["message"]
    none = write_cfg(tmp_path, {"rich": True}, "n.json")
    rc, out, _ = main("init", "--index", tmp_path / "f", "--config", none, "--parsed", parsed)
    assert rc == 2 and "exactly one embedder" in out["error"]["message"]
    rc, out, _ = main("init", "--index", tmp_path / "s", "--config", two, "--parsed", parsed, "--sample", "2")
    assert rc == 0  # a sample (the pilot) may carry several arms


@pytest.mark.parametrize("adopted,needle", [
    ({"tokenizer": "porter unicode61 remove_diacritics 2"}, "tokenizer"),
    ({"chunk.max_tokens": 800}, "chunk.max_tokens"),
    ({"chunk.overlap": 0.15}, "chunk.overlap"),
    ({"embedder": "qwen3-embedding-4b", "dims": 1024}, "1024 dimensions"),
    ({"precision": "int8"}, "precision"),
])
def test_a_full_build_accepts_the_adopted_settings_it_now_applies(tmp_path, parsed, adopted, needle):
    """PKG-188 relaxed the PKG-185 guard: the build applies tokenizer, chunking, width and precision."""
    full = filled_template(tmp_path, adopted)
    rc, out, err = main("init", "--index", tmp_path / "full", "--config", full, "--parsed", parsed)
    assert rc == 0, (out, err)
    cfg = json.loads((tmp_path / "full" / "index.json").read_text())
    assert cfg["sweeps_adopted"]["values"] == adopted
    rc, plan, err = main("plan", "--index", tmp_path / "full")
    assert rc == 0 and plan["warnings"] == [] and "WARN" not in err, (plan["warnings"], err)


@pytest.mark.parametrize("adopted,needle", [
    ({"tokenizer": "porter"}, "tokenizer"),
    ({"chunk.max_tokens": 10}, "chunk.max_tokens"),
    ({"embedder": "qwen3-embedding-4b", "dims": 4096}, "dims"),
    ({"precision": "float32"}, "precision"),
])
def test_a_full_build_refuses_adopted_values_the_resolver_refuses(tmp_path, parsed, adopted, needle):
    full = filled_template(tmp_path, adopted)
    rc, out, _ = main("init", "--index", tmp_path / "full", "--config", full, "--parsed", parsed)
    assert rc == 2 and needle in out["error"]["message"]
    assert not (tmp_path / "full" / "index.json").exists()


def test_native_dims_and_float16_are_applicable(tmp_path, parsed):
    full = filled_template(tmp_path, {"embedder": "qwen3-embedding-4b", "dims": 2560, "precision": "float16"})
    rc, out, err = main("init", "--index", tmp_path / "full", "--config", full, "--parsed", parsed)
    assert rc == 0, (out, err)


def test_command_line_and_file_disagreeing_is_refused(tmp_path, parsed):
    rc, out, _ = main("init", "--index", tmp_path / "idx", "--config", PILOT, "--parsed", parsed, "--seed", "7")
    assert rc == 2 and "seed" in out["error"]["message"]


def test_init_without_config_still_goes_to_the_stage_cli(tmp_path, parsed):
    rc, out, err = main("init", "--index", tmp_path / "idx", "--parsed", parsed, "--no-rich")
    assert rc == 0 and out["created"] is True and "config_source" not in out["config"]


# --- plan -----------------------------------------------------------------------------------------------------

def _stages(plan: dict) -> list[str]:
    return [r["stage"] for r in plan["stages"] if r["run"]]


def _row(plan: dict, stage: str) -> dict:
    return next(r for r in plan["stages"] if r["stage"] == stage)


def test_plan_lists_the_pilot_stages_in_the_runbook_order_with_gpu_prefixes(tmp_path, parsed, monkeypatch):
    monkeypatch.setenv("PP_GPUS", ",".join(map(str, range(32))))
    main("init", "--index", tmp_path / "idx", "--config", PILOT, "--parsed", parsed)
    rc, plan, err = main("plan", "--index", tmp_path / "idx")
    assert rc == 0, (plan, err)
    st = _stages(plan)
    order = ["inventory", "bundle", "meta", "identity", "refs", "chunk", "lex", "ctx",
             "embed qwen3-embedding-0.6b", "embed qwen3-embedding-8b", "ann qwen3-embedding-4b", "enrich",
             "results", "benchsets", "cards qwen3-embedding-0.6b", "bench qvecs qwen3-embedding-8b", "bench 1-9",
             "bench judge,report", "bench 10 rerank-qwen3-4b", "bench 10 rerank-qwen3-8b",
             "bench judge,report (rerank pools)", "bench 11", "sweeps", "release"]
    assert [s for s in st if s in order] == order
    assert plan["gpus"] == 32 and plan["basis"].startswith("design") and plan["total"]["est_gpu_hours"] > 0
    emb = _row(plan, "embed qwen3-embedding-4b")
    assert emb["server"] == "embed-qwen3-4b" and emb["gpus"] == 4
    assert emb["commands"][0] == "PP_GPUS=4,5,6,7 scripts/serve-model.sh embed-qwen3-4b start"
    assert emb["commands"][2] == ("scripts/paperparse-index run embed --index $PP_INDEX --model qwen3-embedding-4b "
                                  "--text-form hdr")
    # per-role GPU counts: the LLM pass's hours are its GPU-hours over the 8 LLM GPUs, not over all 32
    enr = _row(plan, "enrich")
    assert enr["gpus"] == 8 and enr["est_hours"] == pytest.approx(enr["est_gpu_hours"] / 8, rel=0.02)
    ann = _row(plan, "ann qwen3-embedding-0.6b")
    assert ann["commands"] == ["scripts/paperparse-index run ann --index $PP_INDEX --model qwen3-embedding-0.6b "
                               "--types hnsw,binary,ivfpq"]
    assert _row(plan, "sweeps")["commands"][-1].endswith("--where S --judge require")
    assert _row(plan, "sweeps")["est_disk_gb"] > 0 and plan["release_estimate_gb"] > 0
    assert "step 3a" not in json.dumps(plan)


def test_plan_of_the_full_build_omits_disabled_stages(tmp_path, parsed):
    full = filled_template(tmp_path)
    main("init", "--index", tmp_path / "full", "--config", full, "--parsed", parsed, "--expected", "85000")
    rc, plan, _ = main("plan", "--index", tmp_path / "full", "--gpus", "32")
    assert rc == 0
    st = _stages(plan)
    skipped = {r["stage"]: r["why"] for r in plan["stages"] if not r["run"]}
    assert "ctx" in skipped and "results" in skipped and "bench 11" not in st
    assert skipped["derive"] == "the adopted vector form is the native float16 set"  # PKG-188
    assert not any(s.startswith("bench 10") for s in st)  # no reranker adopted
    assert st[:7] == ["inventory", "bundle", "meta", "identity", "refs", "chunk", "lex"] and st[-1] == "release"
    assert _row(plan, "sweeps")["commands"] == ["scripts/paperparse-index run sweeps --index $PP_INDEX --where S "
                                                "--judge require --only S-B4 --only S-N --only S-P"]
    assert _row(plan, "release")["commands"][0] == "PP_GPUS=0 scripts/serve-model.sh query start"
    assert _row(plan, "enrich")["gpus"] == 20 and _row(plan, "embed qwen3-embedding-0.6b")["gpus"] == 8


def test_a_non_hdr_adoption_embeds_the_base_form_first_and_indexes_the_adopted_one(tmp_path, parsed):
    full = filled_template(tmp_path, {"text_form": "hdr_ctx"})
    rc, out, err = main("init", "--index", tmp_path / "full", "--config", full, "--parsed", parsed)
    assert rc == 0, (out, err)
    rc, plan, _ = main("plan", "--index", tmp_path / "full")
    assert rc == 0
    st = _stages(plan)
    assert st.index("embed qwen3-embedding-0.6b") < st.index("embed qwen3-embedding-0.6b ~hdr_ctx")
    assert _row(plan, "embed qwen3-embedding-0.6b ~hdr_ctx")["commands"][2].endswith("--text-form hdr_ctx")
    assert _row(plan, "ann qwen3-embedding-0.6b ~hdr_ctx")["commands"] == [
        "scripts/paperparse-index run ann --index $PP_INDEX --adopted --types hnsw"]  # PKG-188: the adopted set
    assert plan["vars"]["PP_TEXT_FORM"] == "hdr_ctx"
    # the runbook's commands with these values parse with the real parser
    from paperparse_ext.index import runbook_check as RC
    for c in (_row(plan, "embed qwen3-embedding-0.6b ~hdr_ctx")["commands"][2],
              _row(plan, "ann qwen3-embedding-0.6b ~hdr_ctx")["commands"][0]):
        assert RC.check_command(RC.split_commands(c)[0], "3") == ("paperparse-index", None)


def test_plan_exits_2_on_warnings(tmp_path, parsed, capsys):
    main("init", "--index", tmp_path / "s", "--config", PILOT, "--parsed", parsed)
    p = tmp_path / "s" / "index.json"
    cfg = json.loads(p.read_text())
    # PKG-188: an adopted tokenizer is applied now (no warning); the adopted embedder's profile marked unsupported is
    cfg["sweeps_adopted"] = {"values": {"tokenizer": "porter unicode61 remove_diacritics 2",
                                        "embedder": "qwen3-embedding-4b"}, "params": {}}
    cfg["unsupported_profiles"] = {"embed-qwen3-4b": {"reason": "does not come up"}}
    p.write_text(json.dumps(cfg))
    rc, plan, err = main("plan", "--index", tmp_path / "s")
    assert rc == 2 and plan["warnings"] and "WARN" in err and "embed-qwen3-4b" in plan["warnings"][0]
    from paperparse_ext.index import config
    capsys.readouterr()
    assert config.main(["plan", "--index", str(tmp_path / "s"), "--vars"]) == 2
    assert "export PP_EMBEDDER=" in capsys.readouterr().out


def test_plan_on_a_missing_index_exits_3(tmp_path):
    rc, out, _ = main("plan", "--index", tmp_path / "none")
    assert rc == 3 and out["error"]["code"] == "not_found"


def test_plan_vars_name_the_committed_models_for_the_shell(tmp_path, parsed, capsys):
    full = filled_template(tmp_path)
    main("init", "--index", tmp_path / "full", "--config", full, "--parsed", parsed)
    from paperparse_ext.index import config
    capsys.readouterr()
    assert config.main(["plan", "--index", str(tmp_path / "full"), "--vars"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == ["export PP_EMBEDDER=qwen3-embedding-0.6b", "export PP_EMBED_PROFILE=embed-qwen3-0.6b",
                     "export PP_TEXT_FORM=hdr", "export PP_LLM_PROFILE=llm-qwen3.8-27b",
                     "export PP_RERANK_PROFILE=none"]


def test_sweeps_next_line_carries_the_layout_prefix(tmp_path, parsed):
    from paperparse_ext.findbench.sweep_run import _gpu_next
    from paperparse_ext.index.config import with_gpu_prefix
    main("init", "--index", tmp_path / "idx", "--config", PILOT, "--parsed", parsed)
    cfg = json.loads((tmp_path / "idx" / "index.json").read_text())
    assert with_gpu_prefix("S-R: scripts/serve-model.sh rerank-qwen3-8b start", cfg) == \
        "S-R: PP_GPUS=28,29,30,31 scripts/serve-model.sh rerank-qwen3-8b start"
    assert _gpu_next(tmp_path / "idx", "S-H: scripts/serve-model.sh llm-qwen3.8-27b start") == \
        "S-H: PP_GPUS=12,13,14,15,16,17,18,19 scripts/serve-model.sh llm-qwen3.8-27b start"
    assert _gpu_next(tmp_path / "idx", "S-B2: scripts/paperparse-index run lex --index X") == \
        "S-B2: scripts/paperparse-index run lex --index X"
    assert _gpu_next(tmp_path / "nowhere", "x: scripts/serve-model.sh a start") == "x: scripts/serve-model.sh a start"


def test_a_full_build_refuses_an_adopted_embedder_outside_embedders(tmp_path, parsed):
    """Review item 6: without a sample the build embeds only its embedders."""
    bad = write_cfg(tmp_path, {"rich": True, "embedders": ["qwen3-embedding-0.6b"],
                               "sweeps_adopted": {"values": {"embedder": "qwen3-embedding-4b"}, "params": {}}})
    rc, out, _ = main("init", "--index", tmp_path / "full", "--config", bad, "--parsed", parsed)
    assert rc == 2 and "not in embedders" in out["error"]["message"]
    rc, out, _ = main("init", "--index", tmp_path / "s", "--config", bad, "--parsed", parsed, "--sample", "2")
    assert rc == 0, out  # a sample (the pilot) may carry several arms
