"""``init --config FILE`` and ``plan --index DIR`` of ``paperparse-index`` (PKG-20261127-185).

Both are dispatched by ``python -m paperparse_ext.index`` (``__main__``) before the stage CLI (``index.cli``,
unchanged) sees the arguments: ``init`` with ``--config``, and ``plan``.

**init --config FILE** (``configs/index-85k-pilot.json``, ``configs/index-85k-full.json`` from
``sweep emit-config``, ``configs/index-rehearsal.json``): the same options as ``init`` plus the file. The file is
one JSON object whose keys must be ``index.json`` keys (``KNOWN_KEYS``); an unknown key is an error naming it
(exit 2), keys starting with ``_`` are comments and are dropped. Keys ``init`` itself writes (``schema``,
``build_id``, ``parsed_roots``, …) are refused in a file. Any ``{{`` or ``}}`` left in a value (an unfilled
``"{{sweep:…}}"`` / ``"{{sweeps:…}}"`` / ``"{{review:…}}"`` placeholder) is refused naming it: the full template is
filled by ``sweep emit-config`` (sweep knobs) and the review (``review:`` choices) before it can be used. Every key is
type- and shape-checked; every stage's own validator checks its key (``enrich``, ``results``, ``benchsets``,
``ann``, ``ann_grid``, ``rich``, ``hosted``: ``{subset_min: 2000, mode: "batch" | "interactive"}`` — PKG-191). Embedders must be local registry models; a non-sample build has exactly one.
``sample``, ``seed``, ``shard_papers``, ``workers`` and ``expected_papers`` may come from the file or the command line;
given in both with different values is an error. ``reranker: "none"`` (the S-R default) is stored as ``null``.
Every adopted value of ``sweeps_adopted`` is applied by the build (PKG-20261128-188: ``lex`` and ``chunk`` build the
adopted tokenizer and chunking as their default output, ``embed`` the adopted text form, ``derive`` the adopted width /
int8, ``ann --adopted`` the first stage on that set; ``index.adopted`` is the one reader); a value the resolver refuses
is an error naming the key (exit 2). ``unsupported_profiles`` (``{profile: {"reason": TEXT}}``, embed and rerank
profiles only; written by ``mark-profile`` or ``sweep emit-config``) is checked too. With
``--sample-of DIR`` the full build's settings are taken over afterwards (``release.link_sample``) and the build id is
``sample-<N>-of-<full build id>``. ``index.json`` records ``config_source = {name, sha256}``. A second ``init`` with
the same file and options is a no-op; with other values it is refused (``config_differs``), as for ``init``.

``gpu_layout`` (``plan`` only): ``{profile or role: "0,1,2"}`` — the GPUs each model server is started on. ``plan``
prints every ``serve-model.sh … start`` with its ``PP_GPUS=…`` prefix and divides a stage's GPU-hours by its
server's GPU count; ``run sweeps``' ``next:`` line carries the same prefix.

**plan --index DIR [--gpus N] [--vars]**: the stages this build runs, in the runbook's order, each with the exact
commands, the model server it needs, why a stage is left out, its status, and time and disk estimates (before
``chunk``: the design's planning numbers scaled to the paper count, ``[est.]``; afterwards from the census in
``reports/chunk.json``). The ``lex`` / ``chunk`` rows note an adopted tokenizer / chunking; the ``derive`` row runs
``run derive --adopted`` (or is ``skip derive``: "the adopted vector form is the native float16 set"); the adopted
embedder's ``embed`` / ``ann`` rows name the adopted text form and ``--adopted``. A row whose serve profile is marked
unsupported (``index.unsupported``) is not run, with the reason. Warnings (an adopted value the resolver refuses, an
adopted embedder outside ``embedders`` on a build without a sample, the adopted embedder's or reranker's profile marked
unsupported, ``card-dense`` adopted with a cut vector form) make it exit 2. ``--vars`` prints ``export`` lines for
the shell (the runbook's visit 2). Exit 0; 2 with warnings; 3 when the directory has no ``index.json``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

__all__ = ["KNOWN_KEYS", "INIT_FILE_KEYS", "REFUSED_KEYS", "PLACEHOLDER", "ConfigError", "load_config_file",
           "validate_config", "init_with_config", "plan", "main", "maybe_dispatch", "build_init_parser",
           "build_plan_parser", "unappliable", "gpu_prefix", "gpus_for", "PLAN_ORDER"]

PLACEHOLDER = re.compile(r"\{\{(sweeps?|review):([^{}]+)\}\}")

# key -> what it is (``init``: may also be given on the command line; ``stage``: read by a stage; ``sweeps``: written
# by ``sweep emit-config``; ``plan``: read by ``plan`` only; ``info``: the review's choices, recorded for the reader
# (the release's defaults come from ``sweeps_adopted`` and the bench, never from these))
KNOWN_KEYS: dict[str, str] = {
    "sample": "init", "seed": "init", "shard_papers": "init", "workers": "init", "expected_papers": "init",
    "equation_dense": "stage", "rich": "stage", "models": "stage", "gates": "stage", "arxiv_api": "stage",
    "embedders": "stage", "text_forms": "stage", "dense_kinds": "stage", "ann": "stage", "ann_grid": "stage",
    "lex_variants": "stage", "chunk_variants": "stage", "enrich": "stage", "benchsets": "stage",
    "results": "stage", "reranker": "stage", "hosted": "stage",
    "sweeps_sha256": "sweeps", "sweeps_adopted": "sweeps", "resweep": "sweeps", "unsupported_profiles": "sweeps",
    "rerank_profiles": "plan", "gpu_layout": "plan",
    "vector_form": "info", "text_form": "info", "first_stage": "info", "card_profile": "info", "rerank": "info",
}
INIT_FILE_KEYS = tuple(k for k, v in KNOWN_KEYS.items() if v == "init")
REFUSED_KEYS = ("schema", "build_id", "created", "git_commit", "parsed_roots", "sample_of", "vllm_version",
                "config_source")
TEXT_FORMS = ("hdr", "nohdr", "hdr_ctx", "hdr_llm")
EQUATION_DENSE = ("all", "numbered", "none")
PRECISIONS = ("float16", "int8", "binary")
FIRST_STAGES = ("exact", "hnsw", "binary", "ivfpq")
CARD_PROFILES = ("card0", "card1")
ROLES = ("embed", "llm", "rerank", "query")
DEFAULT_TOKENIZER = "unicode61 remove_diacritics 2"
DEFAULT_CHUNK = {"chunk.max_tokens": 400, "chunk.overlap": 0.0}
DEFAULT_GPUS = 8

EXIT_OK, EXIT_USAGE, EXIT_NOT_FOUND = 0, 2, 3


class ConfigError(ValueError):
    """A config file that cannot be used; the message names the key or the placeholder."""


# --- the config file --------------------------------------------------------------------------------------

def _braces(x, path: str = "") -> list[str]:
    """``path = value`` of every string (key or value) holding ``{{`` or ``}}``."""
    out = []
    if isinstance(x, dict):
        for k, v in x.items():
            p = f"{path}.{k}" if path else str(k)
            if "{{" in str(k) or "}}" in str(k):
                out.append(f"{p} (key)")
            out += _braces(v, p)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            out += _braces(v, f"{path}[{i}]")
    elif isinstance(x, str) and ("{{" in x or "}}" in x):
        out.append(f"{path} = {x}")
    return out


def load_config_file(path: str | Path) -> dict:
    """The file's keys (comments dropped), validated (``validate_config``); ConfigError otherwise."""
    p = Path(path)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except OSError as e:
        raise ConfigError(f"cannot read {p}: {e.strerror or e}")
    except ValueError as e:
        raise ConfigError(f"{p} is not JSON: {e}")
    if not isinstance(raw, dict):
        raise ConfigError(f"{p} must hold one JSON object")
    return validate_config({k: v for k, v in raw.items() if not str(k).startswith("_")}, name=p.name)


def _int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _positive_or_none(v, key: str):
    if v is None:
        return None
    if not _int(v) or v <= 0:
        raise ConfigError(f"{key} must be a positive integer (or null)")
    return v


def _str_list(v, key: str, *, allowed=None, nonempty: bool = True) -> list[str]:
    if not isinstance(v, list) or not all(isinstance(x, str) and x for x in v) or (nonempty and not v):
        raise ConfigError(f"{key} must be a {'non-empty ' if nonempty else ''}list of names")
    if allowed is not None:
        bad = [x for x in v if x not in allowed]
        if bad:
            raise ConfigError(f"{key}: unknown {bad}; known: {list(allowed)}")
    out = []
    for x in v:
        if x not in out:
            out.append(x)
    return out


def _obj(v, key: str) -> dict:
    if not isinstance(v, dict):
        raise ConfigError(f"{key} must be a JSON object")
    return v


def _stage_check(fn, cfg: dict, key: str):
    from .stages import StageError
    try:
        return fn(cfg)
    except StageError as e:
        raise ConfigError(f"{key}: {e}")


def _gpu_list(v, key: str) -> str:
    if not isinstance(v, str) or not re.fullmatch(r"\d+(,\d+)*", v):
        raise ConfigError(f"{key} must be a GPU list like \"0,1,2\"")
    return v


def _check_embedders(v) -> list[str]:
    from ..corpus import models
    out = _str_list(v, "embedders")
    for m in out:
        try:
            base, _ = models.split_id(m)
            sp = models.spec(m)
        except ValueError as e:
            raise ConfigError(f"embedders: {e}")
        if base not in models.MODELS:
            raise ConfigError(f"embedders: {m!r} is not a registry model")
        if not sp.local:
            raise ConfigError(f"embedders: {m!r} is a hosted model; embedders are local models only")
    return out


def _check_vector_form(v) -> dict:
    v = _obj(v, "vector_form")
    if set(v) - {"dims", "precision"}:
        raise ConfigError("vector_form keys: dims, precision")
    d = v.get("dims")
    if not (d is None or d == "native" or (_int(d) and d > 0)):
        raise ConfigError("vector_form.dims must be a positive integer, \"native\" or null")
    if v.get("precision") not in (None, *PRECISIONS):
        raise ConfigError(f"vector_form.precision must be one of {list(PRECISIONS)}")
    return v


def _check_rerank(v) -> dict:
    v = _obj(v, "rerank")
    if set(v) - {"model", "pool"}:
        raise ConfigError("rerank keys: model, pool")
    if not (v.get("model") is None or isinstance(v.get("model"), str)):
        raise ConfigError("rerank.model must be a model id, \"none\" or null")
    if not (v.get("pool") is None or (_int(v.get("pool")) and v["pool"] > 0)):
        raise ConfigError("rerank.pool must be a positive integer or null")
    return v


def _check_sweeps_adopted(v) -> dict:
    v = _obj(v, "sweeps_adopted")
    if set(v) - {"values", "params", "dropped_arms"}:
        raise ConfigError("sweeps_adopted keys: values, params, dropped_arms")
    _obj(v.get("values") or {}, "sweeps_adopted.values")
    _obj(v.get("params") or {}, "sweeps_adopted.params")
    for sid, arms in _obj(v.get("dropped_arms") or {}, "sweeps_adopted.dropped_arms").items():
        for arm, d in _obj(arms, f"sweeps_adopted.dropped_arms.{sid}").items():
            if not isinstance(d, dict) or set(d) != {"profile", "reason"}:
                raise ConfigError(f"sweeps_adopted.dropped_arms.{sid}.{arm} must be {{\"profile\", \"reason\"}}")
    from .adopted import build_settings
    try:
        build_settings({"sweeps_adopted": v})
    except ValueError as e:
        raise ConfigError(str(e))
    return v


def _check_unsupported_profiles(v) -> dict:
    from .unsupported import check_config_entry
    try:
        return check_config_entry(v)
    except ValueError as e:
        raise ConfigError(str(e))


def _check_resweep(v) -> dict:
    v = _obj(v, "resweep")
    for k, g in v.items():
        if not re.fullmatch(r"S-[A-Z0-9]+", str(k)):
            raise ConfigError(f"resweep: {k!r} is not a sweep id")
        _obj(g, f"resweep.{k}")
    return v


def _check_lex_variants(v) -> dict:
    from ..corpus.ftsplan import TOKENIZERS
    v = _obj(v, "lex_variants")
    for k, x in v.items():
        x = _obj(x, f"lex_variants.{k}")
        if set(x) != {"tokenizer"} or x["tokenizer"] not in TOKENIZERS:
            raise ConfigError(f"lex_variants.{k} must be {{\"tokenizer\": one of {list(TOKENIZERS)}}}")
    return v


def _check_chunk_variants(v) -> dict:
    from .stage_chunk import RESERVED_VARIANTS
    v = _obj(v, "chunk_variants")
    for k, x in v.items():
        if k in RESERVED_VARIANTS:
            raise ConfigError(f"chunk_variants: the name {k!r} is reserved (ann.<set>+sn is the S-N sweep instance)")
        x = _obj(x, f"chunk_variants.{k}")
        if set(x) - {"max_tokens", "split_tokens", "overlap"}:
            raise ConfigError(f"chunk_variants.{k} keys: max_tokens, split_tokens, overlap")
        for f in ("max_tokens", "split_tokens"):
            if f in x and not (_int(x[f]) and x[f] > 0):
                raise ConfigError(f"chunk_variants.{k}.{f} must be a positive integer")
        if "overlap" in x and not (isinstance(x["overlap"], (int, float)) and not isinstance(x["overlap"], bool)
                                   and 0 <= x["overlap"] < 1):
            raise ConfigError(f"chunk_variants.{k}.overlap must be a number in [0, 1)")
    return v


def _check_gpu_layout(v) -> dict:
    v = _obj(v, "gpu_layout")
    profs = _profiles()
    for k, g in v.items():
        if k not in ROLES and k not in profs:
            raise ConfigError(f"gpu_layout: {k!r} is neither a role {list(ROLES)} nor a serve profile")
        _gpu_list(g, f"gpu_layout.{k}")
    return v


def _check_hosted(v) -> None:
    """``hosted: {subset_min, mode}`` (PKG-191): the hosted subset's minimum size and the hosted arms' default mode."""
    from ..findbench.hosted_subset import hosted_config
    try:
        hosted_config({"hosted": v})
    except ValueError as e:
        raise ConfigError(str(e))


def validate_config(cfg: dict, *, name: str = "config") -> dict:
    """``cfg`` checked key by key against ``KNOWN_KEYS``, the shapes below and the stages' own validators; returns the
    normalised copy (``reranker: "none"`` → null, duplicate list entries dropped). ConfigError names the problem."""
    cfg = copy.deepcopy(cfg)
    refused = sorted(k for k in cfg if k in REFUSED_KEYS)
    if refused:
        raise ConfigError(f"{name}: {refused} are written by init itself and cannot come from a config file")
    unknown = sorted(k for k in cfg if k not in KNOWN_KEYS)
    if unknown:
        raise ConfigError(f"{name}: unknown key {unknown[0]!r}" + (f" (and {unknown[1:]})" if unknown[1:] else "")
                          + f"; index.json keys: {sorted(KNOWN_KEYS)}")
    left = _braces(cfg)
    if left:
        raise ConfigError(f"{name}: unfilled placeholder {left[0]}" + (f" (and {len(left) - 1} more)" if left[1:] else "")
                          + ": sweep knobs are filled by `paperparse-findbench sweep emit-config`, review choices by "
                            "the review, before the file is used")
    for k in ("sample", "shard_papers", "workers", "expected_papers"):
        if k in cfg:
            cfg[k] = _positive_or_none(cfg[k], k)
    if "seed" in cfg and not _int(cfg["seed"]):
        raise ConfigError("seed must be an integer")
    if "equation_dense" in cfg and cfg["equation_dense"] not in EQUATION_DENSE:
        raise ConfigError(f"equation_dense must be one of {list(EQUATION_DENSE)}")
    if "rich" in cfg:
        from .stage_chunk import rich_config
        try:
            rich_config(cfg)
        except (ValueError, TypeError) as e:
            raise ConfigError(f"rich: {e}")
    if "embedders" in cfg:
        cfg["embedders"] = _check_embedders(cfg["embedders"])
    if "text_forms" in cfg:
        cfg["text_forms"] = _str_list(cfg["text_forms"], "text_forms", allowed=TEXT_FORMS)
    if "dense_kinds" in cfg:
        from ..corpus import chunker
        cfg["dense_kinds"] = _str_list(cfg["dense_kinds"], "dense_kinds", allowed=chunker.KINDS)
    if "reranker" in cfg:
        rr = cfg["reranker"]
        if rr is not None and not isinstance(rr, str):
            raise ConfigError("reranker must be a rerank model id, \"none\" or null")
        if rr in (None, "none"):
            cfg["reranker"] = None
        else:
            from ..corpus.rerank import RERANK_MODELS
            if rr not in RERANK_MODELS:
                raise ConfigError(f"reranker {rr!r} is not a local rerank model; known: {sorted(RERANK_MODELS)}")
    if "rerank_profiles" in cfg:
        profs = _profiles()
        cfg["rerank_profiles"] = _str_list(cfg["rerank_profiles"], "rerank_profiles", nonempty=False)
        bad = [p for p in cfg["rerank_profiles"] if (profs.get(p) or {}).get("role") != "rerank"]
        if bad:
            raise ConfigError(f"rerank_profiles: {bad} are not rerank profiles of serve/profiles.json")
    for k in ("gates", "arxiv_api", "models"):
        if k in cfg:
            _obj(cfg[k], k)
    checks = {"vector_form": _check_vector_form, "rerank": _check_rerank, "sweeps_adopted": _check_sweeps_adopted,
              "resweep": _check_resweep, "lex_variants": _check_lex_variants, "chunk_variants": _check_chunk_variants,
              "gpu_layout": _check_gpu_layout, "unsupported_profiles": _check_unsupported_profiles,
              "hosted": _check_hosted}
    for k, fn in checks.items():
        if k in cfg:
            fn(cfg[k])
    if "text_form" in cfg and cfg["text_form"] not in TEXT_FORMS:
        raise ConfigError(f"text_form must be one of {list(TEXT_FORMS)}")
    if "first_stage" in cfg and cfg["first_stage"] not in FIRST_STAGES:
        raise ConfigError(f"first_stage must be one of {list(FIRST_STAGES)}")
    if "card_profile" in cfg and cfg["card_profile"] not in CARD_PROFILES:
        raise ConfigError(f"card_profile must be one of {list(CARD_PROFILES)}")
    if "enrich" in cfg:
        from .stage_enrich import llm_settings
        _stage_check(llm_settings, cfg, "enrich")
    if "results" in cfg:
        from .stage_results import results_params
        _stage_check(results_params, cfg, "results")
    if "benchsets" in cfg:
        from .stage_benchsets import settings
        _stage_check(settings, cfg, "benchsets")
    if "ann" in cfg:
        from .stage_ann import _ann_cfg
        _stage_check(_ann_cfg, cfg, "ann")
    if "ann_grid" in cfg:
        from .stage_ann import resolve_grid
        _stage_check(resolve_grid, cfg, "ann_grid")
    if "sweeps_sha256" in cfg and not (isinstance(cfg["sweeps_sha256"], str) or cfg["sweeps_sha256"] is None):
        raise ConfigError("sweeps_sha256 must be a string")
    if "sweeps_adopted" in cfg:  # the adopted values against the file's own embedders (native width)
        from .adopted import build_settings
        try:
            build_settings(cfg)
        except ValueError as e:
            raise ConfigError(str(e))
    return cfg


def unappliable(cfg: dict, *, full: bool | None = None) -> list[str]:
    """What ``sweeps_adopted`` asks for that this build cannot produce. Since PKG-20261128-188 the build applies the
    tokenizer, the chunking, the text form and the vector form (``index.adopted``); what remains is a value the
    resolver refuses and, on a build without a sample (``full``; default: ``cfg`` has no ``sample``), an adopted
    embedder that ``embedders`` does not list (the build would embed another model)."""
    from ..corpus import models
    from .adopted import build_settings
    try:
        build_settings(cfg)
    except ValueError as e:
        return [str(e)]
    full = (not cfg.get("sample")) if full is None else full
    vals = ((cfg.get("sweeps_adopted") or {}).get("values") or {}) if isinstance(cfg.get("sweeps_adopted"), dict) else {}
    emb = vals.get("embedder")
    if full and emb:
        listed = set()
        for m in cfg.get("embedders") or []:
            try:
                listed.add(models.spec(m).model_id)
            except ValueError:
                listed.add(m)
        if models.spec(emb).model_id not in listed:
            return [f"the adopted embedder {emb} (sweeps_adopted.values.embedder) is not in embedders "
                    f"{list(cfg.get('embedders') or [])}: a build without a sample embeds only its embedders"]
    return []


# --- init --config ----------------------------------------------------------------------------------------

def build_init_parser() -> argparse.ArgumentParser:
    from .cli import _Parser, _positive
    p = _Parser(prog="paperparse-index init", description="init with a config file (PKG-185)")
    p.add_argument("--index", required=True, help="the index (build) directory")
    p.add_argument("--config", required=True, metavar="FILE", help="a JSON object of index.json keys")
    p.add_argument("--parsed", action="append", required=True, metavar="ROOT")
    p.add_argument("--expected", type=_positive)
    p.add_argument("--sample", type=_positive)
    p.add_argument("--seed", type=int)
    p.add_argument("--workers", type=_positive)
    p.add_argument("--shard-papers", type=_positive)
    p.add_argument("--sample-of", metavar="DIR")
    p.add_argument("--no-rich", action="store_true")
    return p


def _merged_init_value(key: str, cli_value, file_cfg: dict):
    if key in file_cfg and cli_value is not None and file_cfg[key] != cli_value:
        raise ConfigError(f"{key}: the config file says {file_cfg[key]!r}, the command line {cli_value!r}")
    return cli_value if cli_value is not None else file_cfg.get(key)


def init_with_config(a) -> tuple[int, dict]:
    """``(exit code, JSON object)`` of ``init --config``."""
    from .layout import (DEFAULT_SEED, DEFAULT_SHARD_PAPERS, UPDATABLE_KEYS, Layout, config_diff, new_config,
                         write_json_atomic)
    from .stages import load_config
    cfile = Path(a.config)
    try:
        fc = load_config_file(cfile)
        if a.no_rich and fc.get("rich") not in (None, False):
            raise ConfigError("--no-rich contradicts the config file's rich")
        sample = _merged_init_value("sample", a.sample, fc)
        seed = _merged_init_value("seed", a.seed, fc)
        shard = _merged_init_value("shard_papers", a.shard_papers, fc)
        workers = _merged_init_value("workers", a.workers, fc)
        expected = _merged_init_value("expected_papers", a.expected, fc)
        if not sample:
            if len(fc.get("embedders") or []) != 1:
                raise ConfigError(f"a build without a sample has exactly one embedder (the committed one); "
                                  f"{cfile.name} lists {len(fc.get('embedders') or [])}")
            bad = unappliable(fc, full=True)
            if bad:
                raise ConfigError("; ".join(bad) + " — the full build cannot apply it; send the configuration back")
        if a.sample_of and not sample:
            raise ConfigError("--sample-of needs --sample N")
    except ConfigError as e:
        return EXIT_USAGE, {"error": {"code": "config", "message": str(e)}}
    cfg = new_config(parsed_roots=a.parsed, expected_papers=expected, sample=sample,
                     seed=DEFAULT_SEED if seed is None else seed, shard_papers=shard or DEFAULT_SHARD_PAPERS,
                     workers=workers, rich=not a.no_rich)
    for k, v in fc.items():
        if KNOWN_KEYS[k] != "init":
            cfg[k] = copy.deepcopy(v)
    cfg["config_source"] = {"name": cfile.name, "sha256": hashlib.sha256(cfile.read_bytes()).hexdigest()}
    if a.sample_of:
        from .release import link_sample
        try:
            cfg = link_sample(cfg, Path(a.sample_of))
        except (OSError, ValueError) as e:
            return EXIT_USAGE, {"error": {"code": "usage", "message": f"--sample-of {a.sample_of}: {e}"}}
        cfg["build_id"] = f"sample-{sample}-of-{(cfg.get('sample_of') or {}).get('build_id') or 'full'}"
    L = Layout(a.index)
    if L.config.exists():
        old = load_config(L)
        keys = sorted(set(cfg) - {"created", "git_commit", "workers", "expected_papers"})
        diff = config_diff(old, cfg, keys=keys)
        if diff:
            for k, v in diff.items():
                _say(f"differs: {k}: existing {json.dumps(v['existing'])}, given {json.dumps(v['given'])}")
            return EXIT_USAGE, {"error": {"code": "config_differs", "message": f"{L.config} exists with other values; "
                                          f"use a new --index directory", "diff": diff}}
        updated = {k: {"from": old.get(k), "to": cfg.get(k)} for k in UPDATABLE_KEYS
                   if cfg.get(k) is not None and old.get(k) != cfg.get(k)}
        if updated:
            old = {**old, **{k: v["to"] for k, v in updated.items()}}
            write_json_atomic(L.config, old)
        _say(f"ok: {L.config} exists with the same values" + (" (updated workers / expected)" if updated else ""))
        return EXIT_OK, {"index": str(L.root), "created": False, "updated": updated, "config": old}
    L.ensure()
    write_json_atomic(L.config, cfg)
    _say(f"ok: wrote {L.config} (build {cfg['build_id']}) from {cfile.name}")
    return EXIT_OK, {"index": str(L.root), "created": True, "updated": {}, "config": cfg}


# --- GPU layout ---------------------------------------------------------------------------------------------

def _profiles() -> dict:
    from .layout import repo_root
    try:
        return json.loads((repo_root() / "serve" / "profiles.json").read_text(encoding="utf-8"))["profiles"]
    except (OSError, ValueError, KeyError):
        return {}


def gpus_for(cfg: dict, profile: str | None) -> list[int]:
    """The GPUs ``gpu_layout`` gives ``profile`` (its own entry, else its role's); [] when the layout names none."""
    lay = cfg.get("gpu_layout") if isinstance(cfg.get("gpu_layout"), dict) else {}
    if not profile:
        return []
    g = lay.get(profile)
    if g is None:
        role = (_profiles().get(profile) or {}).get("role")
        g = lay.get("query" if role == "composite" else role) if role else None
    return [int(x) for x in g.split(",")] if isinstance(g, str) and g else []


def gpu_prefix(cfg: dict, profile: str | None) -> str:
    g = gpus_for(cfg, profile)
    return f"PP_GPUS={','.join(map(str, g))} " if g else ""


def with_gpu_prefix(cmd: str | None, cfg: dict) -> str | None:
    """``…scripts/serve-model.sh P start`` with the layout's ``PP_GPUS=`` prefix (``run sweeps``' ``next:``)."""
    if not cmd or "PP_GPUS=" in cmd:
        return cmd

    def rep(m):
        return f"{gpu_prefix(cfg, m.group(1))}scripts/serve-model.sh {m.group(1)} start"
    return re.sub(r"scripts/serve-model\.sh (\S+) start", rep, cmd)


# --- plan -------------------------------------------------------------------------------------------------

# design §1 planning numbers for 85 000 papers (hours; GPU-hours for model stages) [est.]
PLAN_PAPERS = 85_000
PLAN_TOKENS = 1.5e9          # embedded tokens, base records
PLAN_RECORDS = 8e6           # base records
PLAN_TABLES = 6e5            # tables with numeric cells
CPU_HOURS = {"inventory": 0.17, "bundle": 0.05, "identity": 0.15, "refs": 0.33, "chunk": 0.33, "lex": 1.0,
             "cards": 0.1}
EMBED_GPU_HOURS = {"qwen3-embedding-0.6b": 2.0, "qwen3-embedding-4b": 9.0, "qwen3-embedding-8b": 17.0}
ENRICH_GPU_HOURS = 50.0
RESULTS_GPU_HOURS = 60.0
CTX_GPU_HOURS_PER_PAPER = 14.0 / 5000  # pilot: ≈ 14 GPU-h on 5 000 papers
SWEEPS_PILOT_GPU_HOURS = 40.0
ANN_HOURS = 1.0
SQLITE_GB = 45.0
CHUNKS_GB = 12.0             # chunks/ (gzip JSON lines) of the full corpus
TEXT_GB_PER_PAPER = 0.0004   # text tars of a release (≈ 0.4 MB per paper)
META_SECONDS_PER_REQUEST = 3.5  # 1 request / 3 s, 100 ids each, + retries
# the runbook's order (visit 1 section 3, visit 2 section 5); any other registered stage follows
PLAN_ORDER = ("inventory", "bundle", "meta", "identity", "refs", "chunk", "lex", "ctx", "embed", "derive", "ann",
              "enrich", "results", "benchsets", "cards", "bench", "sweeps", "release")
DERIVE_HOURS = 0.25          # the derived vector set: one CPU pass over the stored vectors (85 000 papers) [est.]


def _embed_profile(model_id: str) -> str | None:
    from ..corpus import models
    try:
        base = models.split_id(model_id)[0]
    except ValueError:
        return None
    for name, p in _profiles().items():
        if p.get("role") == "embed" and p.get("model_id") == base:
            return name
    return None


def _rerank_profile(model_id: str | None) -> str | None:
    if not model_id:
        return None
    for name, p in _profiles().items():
        if p.get("role") == "rerank" and p.get("model_id") == model_id:
            return name
    return None


def _json(p: Path):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _gpus() -> int:
    g = [x for x in os.environ.get("PP_GPUS", "").split(",") if x.strip()]
    return len(g) or DEFAULT_GPUS


def _census(root: Path) -> dict | None:
    rep = _json(root / "reports" / "chunk.json")
    nums = (rep or {}).get("numbers") if isinstance(rep, dict) else None
    return nums if isinstance(nums, dict) and nums.get("records_total") is not None else None


def _status(root: Path, name: str) -> str:
    from .layout import Layout
    from .stages import load_manifest
    m = load_manifest(Layout(root), name)
    if not m:
        return "not run"
    return f"{m.get('status')}" + (f" (gate {m.get('gate')})" if m.get("gate") else "")


def _r(x: float, nd: int = 2) -> float:
    return round(float(x), nd) if x >= 0.01 else round(float(x), 4)


def plan(root: str | Path, *, gpus: int | None = None) -> dict:
    """The plan object of ``plan --index`` (see the module docstring)."""
    from ..corpus import models
    from .layout import Layout
    from .stages import load_config, registry
    root = Path(root)
    cfg = load_config(Layout(root))
    G = gpus or _gpus()
    n = cfg.get("sample") or cfg.get("expected_papers") or PLAN_PAPERS
    is_sample = bool(cfg.get("sample"))
    pilot = is_sample and not cfg.get("sample_of")  # a sample under the full config (S2) follows the full build
    census = _census(root)
    scale_p = n / PLAN_PAPERS
    if census:
        basis = "census (reports/chunk.json)"
        scale_tok = (census.get("tokens_total") or 0) / PLAN_TOKENS
        scale_rec = (census.get("records_total") or 0) / PLAN_RECORDS
        scale_tab = ((census.get("records_by_kind") or {}).get("table") or 0) / PLAN_TABLES
        sqlite_gb = ((census.get("projected") or {}).get("sqlite_bytes") or 0) / 1e9
        dense_rows = ((census.get("projected") or {}).get("vectors_bytes") or 0) / 2048
        chunks_gb = (census.get("body_bytes") or 0) * 0.5 / 1e9
    else:
        basis = "design planning numbers scaled to the paper count [est.]"
        scale_tok = scale_rec = scale_tab = scale_p
        sqlite_gb = SQLITE_GB * scale_p
        dense_rows = PLAN_RECORDS * scale_p
        chunks_gb = CHUNKS_GB * scale_p
    I = "$PP_INDEX"
    idx = f"--index {I}"
    pi = "scripts/paperparse-index"
    from . import adopted as A
    from .unsupported import unsupported_profiles
    try:
        ad = A.build_settings(cfg)
        aset = A.vector_set(cfg)
    except ValueError:
        ad, aset = A.build_settings({"embedders": cfg.get("embedders") or []}), None
    marked = unsupported_profiles(cfg=cfg)
    embedders = [m for m in (cfg.get("embedders") or []) if isinstance(m, str)]
    local = [m for m in embedders if _embed_profile(m)]
    forms = list(cfg.get("text_forms") or ["hdr"])
    # the base form first, then the adopted form when it differs (a full build; the pilot's forms are swept)
    adopted_form = ad["text_form"] if ad["source"]["text_form"] == "sweeps_adopted" else None
    embed_forms = ["hdr"] if pilot else ["hdr"] + ([adopted_form] if adopted_form and adopted_form != "hdr" else
                                                   [f for f in forms if f != "hdr"])
    text_form = embed_forms[-1]
    ann_types = (cfg.get("ann") or {}).get("types")
    types_opt = f" --types {','.join(ann_types) if isinstance(ann_types, list) else ann_types}" if ann_types else ""
    llm = ((cfg.get("enrich") or {}).get("serve_profile")) or "llm-qwen3.8-27b"
    results_mode = (cfg.get("results") or {}).get("mode", "rows")
    rerank_profiles = list(cfg.get("rerank_profiles") or [])
    if not rerank_profiles and not pilot:
        p = _rerank_profile(cfg.get("reranker"))
        rerank_profiles = [p] if p else []
    rows: list[dict] = []

    def start(prof):
        return f"{gpu_prefix(cfg, prof)}scripts/serve-model.sh {prof} start"

    def gpu_count(server):
        return len(gpus_for(cfg, server)) or G

    llm_started = []

    def add(stage, commands, *, run=True, why=None, server=None, cpu_h=0.0, gpu_h=0.0, disk_gb=0.0, note=None,
            key=None):
        if run and server in marked:  # R9: a marked profile is never started
            run, why = False, f"profile {server} is marked unsupported: {marked[server]['reason']}"
        if run and server == llm and not llm_started:  # the first stage on the LLM starts its servers
            commands = [start(llm), *commands]
            llm_started.append(stage)
        hours = cpu_h + (gpu_h / gpu_count(server) if gpu_h else 0.0)
        head, _, arg = stage.partition(" ")
        key = key or head
        if head in ("embed", "ann") and arg and key == head:  # one manifest per instance (state/<stage>.<dir>.json)
            from .stage_embed import vector_dir_name
            m, _, form = arg.partition(" ~")
            key = f"{head}.{vector_dir_name(m, form or 'hdr')}"
        rows.append({"stage": stage, "run": run, "why": why, "commands": commands if run else [],
                     "server": server, "gpus": len(gpus_for(cfg, server)) or None if server else None,
                     "status": _status(root, key),
                     "est_hours": _r(hours) if run else 0.0, "est_gpu_hours": _r(gpu_h) if run else 0.0,
                     "est_disk_gb": _r(disk_gb) if run else 0.0, **({"note": note} if note else {})})

    reg = {s.name: s for s in registry()}
    names = [x for x in PLAN_ORDER if x in reg] + [x for x in reg if x not in PLAN_ORDER]
    for name in names:
        if name in ("inventory", "bundle", "identity", "refs", "chunk", "lex"):
            disk = {"lex": sqlite_gb, "chunk": chunks_gb}.get(name, 0.002 * n / 1000 if name in ("inventory", "bundle")
                                                              else 0.0)
            note = None
            if name == "lex" and ad["source"]["tokenizer"] == "sweeps_adopted":
                note = f"adopted tokenizer {ad['tokenizer']!r} (index.json sweeps_adopted)"
            if name == "chunk" and ad["source"]["chunking"] == "sweeps_adopted":
                note = (f"adopted chunking max_tokens {ad['chunking']['max_tokens']}, overlap "
                        f"{ad['chunking']['overlap']:g} (index.json sweeps_adopted)")
            add(name, [f"{pi} run {name} {idx}"],
                cpu_h=max(CPU_HOURS[name] * (scale_rec if name == "lex" else scale_p), 1 / 60), disk_gb=disk,
                note=note)
            if name == "chunk":
                for v in sorted(cfg.get("chunk_variants") or {}):
                    add(f"chunk --variant {v}", [f"{pi} run chunk {idx} --variant {v}"],
                        cpu_h=CPU_HOURS["chunk"] * scale_p, disk_gb=chunks_gb)
            if name == "lex":
                for v in sorted(cfg.get("lex_variants") or {}):
                    add(f"lex --variant {v}", [f"{pi} run lex {idx} --variant {v}"], cpu_h=CPU_HOURS["lex"] * scale_rec,
                        disk_gb=sqlite_gb)
        elif name == "meta":
            add(name, [f"{pi} run meta {idx}"], cpu_h=max(math.ceil(n / 100) * META_SECONDS_PER_REQUEST / 3600, 1 / 60),
                note="needs export.arxiv.org (one request per 100 ids, 3 s apart)")
        elif name == "ctx":
            if "hdr_llm" not in forms:
                add(name, [], run=False, why="index.json text_forms does not list hdr_llm")
            else:
                add(name, [f"{pi} run ctx {idx}" + ("" if is_sample else " --allow-full")], server=llm,
                    gpu_h=CTX_GPU_HOURS_PER_PAPER * n, disk_gb=0.0002 * n)
        elif name == "embed":
            if not embedders:
                add(name, [], run=False, why="index.json embedders is empty")
            for m in embedders:
                prof = _embed_profile(m)
                if not prof:
                    add(f"embed {m}", [], run=False, why="a hosted comparison arm: embedded on the laptop (Appendix L)")
                    continue
                sp = models.spec(m)
                base = models.split_id(m)[0]
                gpu_h = EMBED_GPU_HOURS.get(base, 9.0) * scale_tok
                for f in embed_forms:
                    cmd = f"{pi} run embed {idx} --model {m} --text-form {f}"
                    add(f"embed {m}" + ("" if f == "hdr" else f" ~{f}"),
                        [start(prof), f"scripts/serve-model.sh {prof} status", cmd,
                         f"scripts/serve-model.sh {prof} stop"],
                        server=prof, gpu_h=gpu_h, disk_gb=dense_rows * sp.out_dim * 2 / 1e9)
        elif name == "derive":
            if pilot or not aset or not (ad["dims"] or ad["int8"]):
                add(name, [], run=False, why="the adopted vector form is the native float16 set")
            else:
                dim = ad["dims"] or models.spec(ad["embedder"]).out_dim
                add(f"derive {aset}", [f"{pi} run derive {idx} --adopted"], cpu_h=max(DERIVE_HOURS * scale_rec, 0.02),
                    disk_gb=dense_rows * dim * 2 / 1e9, key=f"derive.{aset}",
                    note=f"vectors/{aset} from vectors/{A.source_set(cfg)} (CPU)")
        elif name == "ann":
            for m in local:
                dim = models.spec(m).out_dim
                mine = not pilot and aset and models.spec(m).model_id == ad["embedder"]
                if mine:
                    add(f"ann {m}" + ("" if aset == A.set_name(ad["embedder"]) else f" {aset[len(A.set_name(m)):]}"),
                        [f"{pi} run ann {idx} --adopted{types_opt}"], cpu_h=max(ANN_HOURS * scale_rec, 0.05),
                        disk_gb=0.6 * dense_rows * (ad["dims"] or dim) * 2 / 1e9, key=f"ann.{aset}")
                    continue
                form = "" if pilot else f" --text-form {text_form}"
                add(f"ann {m}" + ("" if pilot or text_form == "hdr" else f" ~{text_form}"),
                    [f"{pi} run ann {idx} --model {m}{form}{types_opt}"], cpu_h=max(ANN_HOURS * scale_rec, 0.05),
                    disk_gb=0.6 * dense_rows * dim * 2 / 1e9)
        elif name == "enrich":
            add(name, [f"{pi} run enrich {idx} --smoke", f"{pi} run enrich {idx}"], server=llm,
                gpu_h=ENRICH_GPU_HOURS * scale_p, disk_gb=0.03 * n / 1000)
        elif name == "results":
            if pilot or results_mode == "tuples":
                add(name, [f"{pi} run results {idx} --smoke", f"{pi} run results {idx}"], server=llm,
                    gpu_h=RESULTS_GPU_HOURS * scale_tab)
            else:
                add(name, [], run=False, why="index.json results.mode is rows (the tuple pass runs on a full build "
                                             "only when the committed config says tuples)")
        elif name == "benchsets":
            add(name, ["scripts/paperparse-findbench sets fetch " + idx, f"{pi} run benchsets {idx}"], server=llm,
                cpu_h=0.75, disk_gb=2.0)
        elif name == "cards":
            for m in local:
                prof = _embed_profile(m)
                add(f"cards {m}", [start(prof), f"{pi} run cards {idx} --model {m}",
                                   f"scripts/serve-model.sh {prof} stop"], server=prof, cpu_h=CPU_HOURS["cards"])
        elif name == "bench":
            for m in local:
                prof = _embed_profile(m)
                add(f"bench qvecs {m}", [start(prof), f"{pi} run bench {idx} --steps qvecs --model {m}",
                                         f"scripts/serve-model.sh {prof} stop"], server=prof, cpu_h=0.05)
            add("bench 1-9", [f"{pi} run bench {idx} --steps 1-9"], cpu_h=0.67 if pilot else 2.0, disk_gb=0.3)
            add("bench judge,report", [f"{pi} run bench {idx} --steps judge,report $(llm_eps)"], server=llm, cpu_h=0.67)
            for p in rerank_profiles:
                add(f"bench 10 {p}", [start(p), f"{pi} rerank-smoke {idx} --profile {p}",
                                      f"{pi} run bench {idx} --steps 10 --rerank-profile {p}",
                                      f"scripts/serve-model.sh {p} stop"], server=p, gpu_h=0.75)
            if rerank_profiles:
                add("bench judge,report (rerank pools)", [f"{pi} run bench {idx} --steps judge,report $(llm_eps)"],
                    server=llm, cpu_h=0.5)
            if pilot or results_mode == "tuples":
                add("bench 11", [f"{pi} run bench {idx} --steps 11"], cpu_h=0.1)
        elif name == "sweeps":
            rs = cfg.get("resweep") or {}
            if pilot:
                add(name, ["scripts/paperparse-findbench sweep plan " + idx + " --where S",
                           f"{pi} run sweeps {idx} --where S --judge require"], cpu_h=1.0, gpu_h=SWEEPS_PILOT_GPU_HOURS,
                    disk_gb=2 * sqlite_gb + 2 * chunks_gb + 3 * dense_rows * 1024 * 2 / 1e9,
                    note="lexical and chunk variants, their vectors and the derived vector sets; repeat `run sweeps` "
                         "after starting the server its `next:` names, until no sweep is pending")
            elif rs and not is_sample:
                only = "".join(f" --only {k}" for k in sorted(rs))
                add(name, [f"{pi} run sweeps {idx} --where S --judge require{only}"], cpu_h=4.5,
                    disk_gb=0.6 * dense_rows * 1024 * 2 / 1e9, note="the reduced grids of index.json resweep (visit 2)")
            else:
                add(name, [], run=False, why="a sample built under the full config (--sample-of) or no resweep grids:"
                                             " the adopted values come from index.json sweeps_adopted")
        elif name == "release":
            cmds = [f"{pi} run release {idx}", f"{pi} verify-release {idx}"]
            if not is_sample:
                cmds = [f"{gpu_prefix(cfg, 'query') or 'PP_GPUS=0 '}scripts/serve-model.sh query start", *cmds]
            add(name, cmds, cpu_h=0.1 if is_sample else 0.5, disk_gb=TEXT_GB_PER_PAPER * n,
                note=None if is_sample else "G-PAR and G-REL need the query profile up")
        else:
            add(name, [f"{pi} run {name} {idx}"], note="a stage this plan has no estimate for")
    warnings = unappliable(cfg)
    emb_prof = _embed_profile(ad["embedder"]) if ad["embedder"] else None
    if emb_prof in marked:
        warnings.append(f"the adopted embedder {ad['embedder']} is served by profile {emb_prof}, which is marked "
                        f"unsupported ({marked[emb_prof]['source']}): {marked[emb_prof]['reason']}")
    vals = ((cfg.get("sweeps_adopted") or {}).get("values") or {}) if isinstance(cfg.get("sweeps_adopted"), dict) else {}
    rr_model = vals.get("rerank_model") if vals.get("rerank_model") not in (None, "none") else cfg.get("reranker")
    rr_prof = _rerank_profile(rr_model)
    if rr_prof in marked:
        warnings.append(f"the adopted reranker {rr_model} is served by profile {rr_prof}, which is marked unsupported "
                        f"({marked[rr_prof]['source']}): {marked[rr_prof]['reason']}")
    if vals.get("lists.card-dense") is True and ad["dims"]:  # review ruling: never ship a silently degraded default
        warnings.append(f"the sweeps adopted card-dense with a {ad['dims']}-dimension vector form: card vectors stay "
                        f"at the native width, so the release's card-dense list would be degraded (not applied; a "
                        f"follow-up package derives card vectors)")
    run_rows = [r for r in rows if r["run"]]
    vec_gb = sum(dense_rows * models.spec(m).out_dim * 2 / 1e9 for m in local)
    shell_vars = {"PP_EMBEDDER": local[0] if local else "none",
                  "PP_EMBED_PROFILE": (_embed_profile(local[0]) if local else None) or "none",
                  "PP_TEXT_FORM": text_form,
                  "PP_LLM_PROFILE": llm,
                  "PP_RERANK_PROFILE": (rerank_profiles[0] if rerank_profiles else "none")}
    return {"index": str(root), "build_id": cfg.get("build_id"), "papers": n, "sample": cfg.get("sample"),
            "gpus": G, "basis": basis, "vars": shell_vars, "stages": rows, "warnings": warnings,
            "adopted": {k: ad[k] for k in ("tokenizer", "chunking", "embedder", "text_form", "dims", "int8")}
            | {"vector_set": aset, "source": ad["source"]},
            "unsupported_profiles": marked,
            # the sample release a laptop pulls (T1–T4): the SQLite store, every arm's vectors, the text tars
            "release_estimate_gb": _r(sqlite_gb + vec_gb + TEXT_GB_PER_PAPER * n) if is_sample else None,
            "total": {"est_hours": _r(sum(r["est_hours"] for r in run_rows)),
                      "est_gpu_hours": _r(sum(r["est_gpu_hours"] for r in run_rows)),
                      "est_disk_gb": _r(sum(r["est_disk_gb"] for r in run_rows))}}


def build_plan_parser() -> argparse.ArgumentParser:
    from .cli import _Parser, _positive
    p = _Parser(prog="paperparse-index plan", description="the stages this build runs, in order, with estimates")
    p.add_argument("--index", required=True)
    p.add_argument("--gpus", type=_positive,
                   help="GPUs for a server gpu_layout does not name (default: the count in $PP_GPUS, else 8)")
    p.add_argument("--vars", action="store_true",
                   help="print only `export NAME=value` lines (PP_EMBEDDER, PP_EMBED_PROFILE, PP_TEXT_FORM, "
                        "PP_LLM_PROFILE, PP_RERANK_PROFILE) for `eval`")
    return p


# --- dispatch -----------------------------------------------------------------------------------------------

def _say(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=1))


def _plan_cmd(argv) -> int:
    from .cli import _UsageError
    try:
        a = build_plan_parser().parse_args(argv)
    except _UsageError as e:
        _print({"error": {"code": "usage", "message": str(e)}})
        return EXIT_USAGE
    if not (Path(a.index) / "index.json").is_file():
        _say(f"error: no index.json in {a.index}")
        _print({"error": {"code": "not_found", "message": f"no index.json in {a.index}"}})
        return EXIT_NOT_FOUND
    out = plan(a.index, gpus=a.gpus)
    if a.vars:
        import shlex
        for k, v in out["vars"].items():
            print(f"export {k}={shlex.quote(str(v))}")
        for w in out["warnings"]:
            _say(f"WARN {w}")
        return EXIT_USAGE if out["warnings"] else EXIT_OK
    for w in out["warnings"]:
        _say(f"WARN {w}")
    _say(f"plan for {out['build_id']} ({out['papers']} papers, {out['gpus']} GPUs; {out['basis']})")
    for r in out["stages"]:
        if not r["run"]:
            _say(f"  skip {r['stage']:34} {r['why']}")
            continue
        _say(f"  {r['stage']:39} {r['status']:16} ~{r['est_hours']:>6} h  {r['est_gpu_hours']:>6} GPU-h  "
             f"{r['est_disk_gb']:>7} GB" + (f"  server {r['server']}" if r["server"] else ""))
        for c in r["commands"]:
            _say(f"      {c}")
    t = out["total"]
    _say(f"total [est.]: {t['est_hours']} h, {t['est_gpu_hours']} GPU-h, {t['est_disk_gb']} GB"
         + (f"; sample release ≈ {out['release_estimate_gb']} GB" if out.get("release_estimate_gb") else ""))
    if out["warnings"]:
        _say("plan: the configuration asks for something this build cannot apply (WARN lines above): exit 2")
    _print(out)
    return EXIT_USAGE if out["warnings"] else EXIT_OK


def _init_cmd(argv) -> int:
    from .cli import _UsageError
    try:
        a = build_init_parser().parse_args(argv)
    except _UsageError as e:
        _print({"error": {"code": "usage", "message": str(e)}})
        return EXIT_USAGE
    code, out = init_with_config(a)
    if "error" in out:
        _say(f"error: {out['error']['message']}")
    _print(out)
    return code


def maybe_dispatch(argv: list[str]) -> int | None:
    """The exit code when ``argv`` is ``plan …`` or ``init … --config …``; None: the stage CLI handles it."""
    if not argv:
        return None
    if argv[0] == "plan":
        return _plan_cmd(argv[1:])
    if argv[0] == "init" and any(x == "--config" or x.startswith("--config=") for x in argv[1:]):
        return _init_cmd(argv[1:])
    return None


def main(argv: list[str] | None = None) -> int:
    """``plan`` / ``init --config`` here, everything else in ``index.cli``."""
    argv = list(sys.argv[1:] if argv is None else argv)
    code = maybe_dispatch(argv)
    if code is not None:
        return code
    from .cli import main as cli_main
    return cli_main(argv)
