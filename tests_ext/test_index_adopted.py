"""PKG-20261128-188: the adopted build settings (``index.adopted``): defaults, bad values, the native-width rule, the
three set-name rules agreeing, and the stage input hashes unchanged without (or with default) adopted values (A1)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from paperparse_ext.index import adopted as A

M = "qwen3-embedding-0.6b"
PORTER = "porter unicode61 remove_diacritics 2"


def cfg(values=None, **extra):
    c = {"embedders": [M], **extra}
    if values is not None:
        c["sweeps_adopted"] = {"values": values, "params": {}}
    return c


def test_defaults_without_sweeps_adopted():
    s = A.build_settings(cfg())
    assert s == {"tokenizer": "unicode61 remove_diacritics 2", "chunking": {"max_tokens": 400, "overlap": 0.0},
                 "embedder": M, "text_form": "hdr", "dims": None, "int8": False, "precision": "float16",
                 "source": {"tokenizer": "default", "chunking": "default", "embedder": "default", "text_form": "default",
                            "dims": "default", "precision": "default"}}
    assert A.vector_set(cfg()) == M and A.source_set(cfg()) == M and not A.derived(cfg())
    assert A.build_settings({})["embedder"] is None and A.vector_set({}) is None


def test_adopted_values_and_the_native_width_rule():
    s = A.build_settings(cfg({"tokenizer": PORTER, "chunk.max_tokens": 200, "chunk.overlap": 0.15, "text_form": "nohdr",
                              "dims": 256, "precision": "int8"}))
    assert s["tokenizer"] == PORTER and s["chunking"] == {"max_tokens": 200, "overlap": 0.15}
    assert (s["dims"], s["int8"], s["text_form"]) == (256, True, "nohdr")
    assert s["source"]["tokenizer"] == "sweeps_adopted" and s["source"]["embedder"] == "default"
    assert A.vector_set(cfg({"text_form": "nohdr", "dims": 256, "precision": "int8"})) == f"{M}~nohdr@256.i8"
    assert A.source_set(cfg({"text_form": "nohdr", "dims": 256, "precision": "int8"})) == f"{M}~nohdr"
    for native in (1024, "native", None):  # S-E's default on a 1 024-wide model: no cut
        assert A.build_settings(cfg({"dims": native}))["dims"] is None
        assert not A.derived(cfg({"dims": native}))
    b = A.build_settings(cfg({"precision": "binary", "embedder": "qwen3-embedding-4b", "dims": 2560}))
    assert b["int8"] is False and b["dims"] is None and b["embedder"] == "qwen3-embedding-4b"  # R4: nothing derived
    assert A.vector_set(cfg({"embedder": "qwen3-embedding-4b", "dims": 1024})) == "qwen3-embedding-4b@1024"


@pytest.mark.parametrize("values,key", [
    ({"tokenizer": "porter"}, "tokenizer"),
    ({"chunk.max_tokens": 10}, "chunk.max_tokens"),
    ({"chunk.max_tokens": "400"}, "chunk.max_tokens"),
    ({"chunk.overlap": 0.9}, "chunk.overlap"),
    ({"text_form": "fancy"}, "text_form"),
    ({"dims": 0}, "dims"),
    ({"dims": "256"}, "dims"),
    ({"dims": True}, "dims"),
    ({"dims": 4096}, "dims"),
    ({"precision": "float32"}, "precision"),
    ({"embedder": "no-such-model"}, "embedder"),
])
def test_each_bad_value_names_its_key(values, key):
    with pytest.raises(ValueError, match=key.replace(".", r"\.")):
        A.build_settings(cfg(values))


def test_the_three_set_name_rules_agree():
    from paperparse_ext.corpus import cli as C
    from paperparse_ext.findbench.run import vector_set_of
    cases = [("hdr", None, "float16"), ("nohdr", 256, "int8"), ("hdr_ctx", 512, "float16"), ("hdr", None, "int8")]
    for form, dims, prec in cases:
        c = cfg({"text_form": form, "dims": dims, "precision": prec})
        mine = A.vector_set(c)
        vf = None if dims is None and prec == "float16" else {"dims": dims, "dtype": prec}
        theirs = vector_set_of({"embedder": M, "text_form": form, "vector_form": vf})
        assert mine == theirs, (form, dims, prec)
        if form == "hdr" and vf is None:
            continue  # the release path sets no vector_set for the plain set
        rel = {"defaults": {"embedder": M, "text_form": form, "vector_form": vf}}
        a = SimpleNamespace(lists=None, card_profile=None, rerank=None, rerank_pool=None, model=None, dimensions=None,
                            mode="hybrid", group=None, target=None, no_rerank=False)
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "vectors" / mine).mkdir(parents=True)
            (Path(d) / "vectors" / mine / "meta.json").write_text("{}")
            out = C._release_defaults(a, Path(d), rel, None)
        assert out[1]["vector_set"] == mine and out[6]["vector_set"] == mine


# --- A1: stage hashes unchanged in the default case -------------------------------------------------------------

def _inputs(idx, cfgd, name):
    from paperparse_ext.index.layout import Layout
    from paperparse_ext.index.stages import Context, get_stage
    st = get_stage(name)
    if name in ("embed", "ann"):
        st = st.instance({"model": M}, cfgd)
    return st.inputs(Context(Layout(idx), cfgd, st, {}))


def test_default_inputs_have_no_new_key_and_hash_equal_with_default_adoption(tmp_path_factory):
    import sets_helpers as sh

    from paperparse_ext.index.layout import Layout, read_config
    from paperparse_ext.index.stages import get_stage, stage_hashes
    idx = sh.shared_index(tmp_path_factory)
    base = read_config(idx)
    default_vals = {"tokenizer": "unicode61 remove_diacritics 2", "chunk.max_tokens": 400, "chunk.overlap": 0.0,
                    "embedder": M, "text_form": "hdr", "dims": 1024, "precision": "float16"}
    keys = {"chunk": {"config", "needs", "rich", "cited_titles_sha256"}, "lex": {"config", "needs", "meta_sha256"},
            "embed": {"config", "needs", "instance"}, "ann": {"config", "needs", "instance"}}
    for name in ("chunk", "lex", "embed", "ann"):
        a = _inputs(idx, {**base, "embedders": [M]}, name)
        b = _inputs(idx, {**base, "embedders": [M], "sweeps_adopted": {"values": default_vals, "params": {}}}, name)
        assert a == b, name
        assert set(a) <= keys[name], (name, sorted(a))
        if name in ("embed", "ann"):
            assert set(a["instance"]) == ({"model", "text_form", "variant"} | ({"types"} if name == "ann" else set()))
    for name in ("chunk", "lex"):
        st = get_stage(name)
        h0 = stage_hashes(Layout(idx), base, st)
        h1 = stage_hashes(Layout(idx), {**base, "sweeps_adopted": {"values": default_vals, "params": {}}}, st)
        assert h0 == h1
    # a non-default value enters under a new key
    lx = _inputs(idx, {**base, "sweeps_adopted": {"values": {"tokenizer": PORTER}}}, "lex")
    assert lx["tokenizer"] == PORTER
    ck = _inputs(idx, {**base, "sweeps_adopted": {"values": {"chunk.max_tokens": 200}}}, "chunk")
    assert ck["chunking"]["max_tokens"] == 200


def test_required_instances_unchanged_by_default_and_follow_the_adoption():
    from paperparse_ext.index.stages import get_stage
    emb, ann, der = get_stage("embed"), get_stage("ann"), get_stage("derive")
    two = {"embedders": [M, "qwen3-embedding-4b"]}
    assert emb.required_instances(two) == [f"embed.{M}", "embed.qwen3-embedding-4b"]
    assert ann.required_instances(two) == [f"ann.{M}", "ann.qwen3-embedding-4b"]
    assert der.required_instances(two) == [] and der.gate_role(two) == "optional"
    ad = {**two, "sweeps_adopted": {"values": {"text_form": "nohdr", "dims": 256, "precision": "int8"}}}
    assert emb.required_instances(ad) == [f"embed.{M}~nohdr", "embed.qwen3-embedding-4b"]
    assert ann.required_instances(ad) == [f"ann.{M}~nohdr@256.i8", "ann.qwen3-embedding-4b"]
    assert der.required_instances(ad) == [f"derive.{M}~nohdr@256.i8"] and der.gate_role(ad) == "required"


def test_derive_sample_and_seed_equal_the_ladder():
    from paperparse_ext.findbench import ladder
    from paperparse_ext.index import stage_derive
    assert (stage_derive.INT8_SAMPLE, stage_derive.INT8_SEED) == (ladder.INT8_SAMPLE, ladder.INT8_SEED)


def test_resolver_is_pure_and_light():
    """No file is read and no heavy module is needed (status / gate / plan use it)."""
    import subprocess
    import sys
    code = ("import sys; sys.modules['numpy'] = None; sys.modules['faiss'] = None\n"
            "from paperparse_ext.index import adopted as A\n"
            "print(A.vector_set({'embedders': ['qwen3-embedding-0.6b'], 'sweeps_adopted': {'values': {'dims': 256}}}))")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == f"{M}@256", r.stderr
    assert json.dumps(A.DEFAULT_CHUNKING) == '{"max_tokens": 400, "overlap": 0.0}'


# the input digests of chunk / lex / embed.<M> / ann.<M> on a fixed synthetic layout, computed with the code before
# PKG-188 (main 7f98e6d): the default case (and an adoption of today's defaults) must reproduce them exactly (A1)
PINNED_DEFAULT_INPUTS = {"ann": "add289c2daf70161d261fd2af699d2f4283d08c47f13806c32eaf32adb746565",
                         "chunk": "e2752465b870057e87e022b2c6c480a2f73020a7515c073cf244daa83749732d",
                         "embed": "0fd3eee14ed5638e58ada2d909444ab669c45c53e692154ad8ac14a15840aca2",
                         "lex": "343159674b1513c8241f5c76de0b9998cddecd6fa223d3dbc96592bdd0a86568"}


@pytest.mark.parametrize("adopt_defaults", [False, True])
def test_a1_pinned_input_digests_of_the_default_case(tmp_path, adopt_defaults):
    from paperparse_ext.index.layout import Layout, write_json_atomic
    from paperparse_ext.index.stages import Context, _hash, get_stage

    def man(stage, n):
        return {"stage": stage, "status": "done", "gate": "pass",
                "shards": {f"shard-{i:04d}": {"status": "done", "sha256": f"{i:x}" * 64, "n": 10 + i}
                           for i in range(n)}}
    c = {"schema": "paperparse-index/1", "build_id": "pin", "seed": 20261127, "shard_papers": 1000, "embedders": [M],
         "rich": False}
    if adopt_defaults:
        c["sweeps_adopted"] = {"values": {"tokenizer": "unicode61 remove_diacritics 2", "chunk.max_tokens": 400,
                                          "chunk.overlap": 0.0, "embedder": M, "text_form": "hdr", "dims": 1024,
                                          "precision": "float16"}, "params": {}}
    write_json_atomic(tmp_path / "index.json", c)
    for st, n in (("bundle", 2), ("chunk", 2), (f"embed.{M}", 2)):
        write_json_atomic(tmp_path / "state" / f"{st}.json", man(st, n))
    got = {}
    for name in ("chunk", "lex", "embed", "ann"):
        s = get_stage(name)
        if name in ("embed", "ann"):
            s = s.instance({"model": M}, c)
        got[name] = _hash(s.inputs(Context(Layout(tmp_path), c, s, {})))
    assert got == PINNED_DEFAULT_INPUTS
