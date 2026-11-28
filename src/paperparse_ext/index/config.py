"""``init --config FILE`` and ``plan --index DIR`` of ``paperparse-index`` (PKG-20261127-185).

Both are dispatched by ``python -m paperparse_ext.index`` (``__main__``) before the stage CLI (``index.cli``,
unchanged) sees the arguments: ``init`` with ``--config``, and ``plan``.

**init --config FILE** (``configs/index-85k-pilot.json``, ``configs/index-85k-full.json`` from
``sweep emit-config``, ``configs/index-rehearsal.json``): the same options as ``init`` plus the file. The file is
one JSON object whose keys must be ``index.json`` keys (``KNOWN_KEYS``); an unknown key is an error naming it
(exit 2), keys starting with ``_`` are comments and are dropped. Keys ``init`` itself writes (``schema``,
``build_id``, ``parsed_roots``, …) are refused in a file. A value still holding a placeholder (``"{{sweep:…}}"``,
``"{{sweeps:…}}"``, ``"{{review:…}}"``) is refused naming it: the full template is filled by ``sweep emit-config``
(sweep knobs) and the review (``review:`` choices) before it can be used. ``sample``, ``seed``, ``shard_papers``,
``workers`` and ``expected_papers`` may come from the file or the command line; given in both with different values
is an error. Every stage's own validator checks its key (``enrich``, ``results``, ``benchsets``, ``ann``,
``ann_grid``, ``rich``), so a bad value fails here, not hours later. ``reranker: "none"`` (the S-R default) is stored
as ``null``. With ``--sample-of DIR`` the full build's settings are taken over afterwards (``release.link_sample``).
``index.json`` records ``config_source = {name, sha256}``. A second ``init`` with the same file and options is a
no-op; with other values it is refused (``config_differs``), as for ``init``.

**plan --index DIR**: the stages this build runs, in the design's order (the stage registry's ``ORDER``), each with
the exact commands, the model server it needs, why a stage is left out (``index.json`` turns it off), its status,
and time and disk estimates. Before ``chunk`` has run the estimates are the design's planning numbers scaled to the
paper count (``[est.]``); afterwards they are computed from the census in ``reports/chunk.json`` (records, tokens,
tables, projected bytes). GPU-hours become hours with the number of GPUs in ``$PP_GPUS`` (default 8). Exit 0;
3 when the directory has no ``index.json``.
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
           "build_plan_parser"]

PLACEHOLDER = re.compile(r"\{\{(sweeps?|review):([^{}]+)\}\}")

# key -> what it is (``init``: may also be given on the command line; ``stage``: read by a stage; ``sweeps``: written
# by ``sweep emit-config``; ``plan``: read by ``plan`` only; ``info``: the review's choices, recorded for the reader
# (the release's defaults come from ``sweeps_adopted`` and the bench, never from these))
KNOWN_KEYS: dict[str, str] = {
    "sample": "init", "seed": "init", "shard_papers": "init", "workers": "init", "expected_papers": "init",
    "equation_dense": "stage", "rich": "stage", "models": "stage", "gates": "stage", "arxiv_api": "stage",
    "embedders": "stage", "text_forms": "stage", "dense_kinds": "stage", "ann": "stage", "ann_grid": "stage",
    "lex_variants": "stage", "chunk_variants": "stage", "enrich": "stage", "benchsets": "stage",
    "results": "stage", "reranker": "stage",
    "sweeps_sha256": "sweeps", "sweeps_adopted": "sweeps", "resweep": "sweeps",
    "rerank_profiles": "plan",
    "vector_form": "info", "text_form": "info", "first_stage": "info", "card_profile": "info", "rerank": "info",
}
INIT_FILE_KEYS = tuple(k for k, v in KNOWN_KEYS.items() if v == "init")
REFUSED_KEYS = ("schema", "build_id", "created", "git_commit", "parsed_roots", "sample_of", "vllm_version",
                "config_source")
TEXT_FORMS = ("hdr", "nohdr", "hdr_ctx", "hdr_llm")
EQUATION_DENSE = ("all", "numbered", "none")
DEFAULT_GPUS = 8

EXIT_OK, EXIT_USAGE, EXIT_NOT_FOUND = 0, 2, 3


class ConfigError(ValueError):
    """A config file that cannot be used; the message names the key or the placeholder."""


# --- the config file --------------------------------------------------------------------------------------

def _placeholders(x, path: str = "") -> list[str]:
    out = []
    if isinstance(x, dict):
        for k, v in x.items():
            out += _placeholders(v, f"{path}.{k}" if path else str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            out += _placeholders(v, f"{path}[{i}]")
    elif isinstance(x, str):
        out += [f"{path} = {m.group(0)}" for m in PLACEHOLDER.finditer(x)]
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


def _positive_or_none(v, key: str):
    if v is None:
        return None
    if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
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


def _stage_check(fn, cfg: dict, key: str):
    from .stages import StageError
    try:
        return fn(cfg)
    except StageError as e:
        raise ConfigError(f"{key}: {e}")


def validate_config(cfg: dict, *, name: str = "config") -> dict:
    """``cfg`` checked key by key against ``KNOWN_KEYS`` and the stages' own validators; returns the normalised
    copy (``reranker: "none"`` → null, duplicate list entries dropped). ConfigError names the first problem."""
    cfg = copy.deepcopy(cfg)
    refused = sorted(k for k in cfg if k in REFUSED_KEYS)
    if refused:
        raise ConfigError(f"{name}: {refused} are written by init itself and cannot come from a config file")
    unknown = sorted(k for k in cfg if k not in KNOWN_KEYS)
    if unknown:
        raise ConfigError(f"{name}: unknown key {unknown[0]!r}" + (f" (and {unknown[1:]})" if unknown[1:] else "")
                          + f"; index.json keys: {sorted(KNOWN_KEYS)}")
    left = _placeholders(cfg)
    if left:
        raise ConfigError(f"{name}: unfilled placeholder {left[0]}" + (f" (and {len(left) - 1} more)" if left[1:] else "")
                          + ": sweep knobs are filled by `paperparse-findbench sweep emit-config`, review choices by "
                            "the review, before the file is used")
    for k in ("sample", "shard_papers", "workers", "expected_papers"):
        if k in cfg:
            cfg[k] = _positive_or_none(cfg[k], k)
    if "seed" in cfg and (not isinstance(cfg["seed"], int) or isinstance(cfg["seed"], bool)):
        raise ConfigError("seed must be an integer")
    if "equation_dense" in cfg and cfg["equation_dense"] not in EQUATION_DENSE:
        raise ConfigError(f"equation_dense must be one of {list(EQUATION_DENSE)}")
    if "rich" in cfg:
        from .stage_chunk import rich_config
        try:
            rich_config(cfg)
        except ValueError as e:
            raise ConfigError(f"rich: {e}")
    if "embedders" in cfg:
        from ..corpus import models
        cfg["embedders"] = _str_list(cfg["embedders"], "embedders")
        for m in cfg["embedders"]:
            try:
                models.spec(m)
            except ValueError as e:
                raise ConfigError(f"embedders: {e}")
    if "text_forms" in cfg:
        cfg["text_forms"] = _str_list(cfg["text_forms"], "text_forms", allowed=TEXT_FORMS)
    if "dense_kinds" in cfg:
        from ..corpus import chunker
        cfg["dense_kinds"] = _str_list(cfg["dense_kinds"], "dense_kinds", allowed=chunker.KINDS)
    if "reranker" in cfg:
        rr = cfg["reranker"]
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
    for k in ("gates", "arxiv_api", "models", "lex_variants", "chunk_variants", "sweeps_adopted", "resweep"):
        if k in cfg and not isinstance(cfg[k], dict):
            raise ConfigError(f"{k} must be a JSON object")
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
    return cfg


# --- init --config ----------------------------------------------------------------------------------------

def build_init_parser() -> argparse.ArgumentParser:
    from .layout import DEFAULT_SHARD_PAPERS  # noqa: F401 - the defaults live in index.json, not here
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
        if not sample:
            return EXIT_USAGE, {"error": {"code": "usage", "message": "--sample-of needs --sample N"}}
        try:
            cfg = link_sample(cfg, Path(a.sample_of))
        except (OSError, ValueError) as e:
            return EXIT_USAGE, {"error": {"code": "usage", "message": f"--sample-of {a.sample_of}: {e}"}}
    L = Layout(a.index)
    if L.config.exists():
        old = load_config(L)
        keys = sorted(set(cfg) - {"created", "git_commit", "workers", "expected_papers", "build_id"})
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
ANN_HOURS = 1.0
SQLITE_GB = 45.0
VECTOR_GB_PER_1024 = 16.4
META_SECONDS_PER_REQUEST = 3.5  # 1 request / 3 s, 100 ids each, + retries


def _profiles() -> dict:
    from .layout import repo_root
    try:
        return json.loads((repo_root() / "serve" / "profiles.json").read_text(encoding="utf-8"))["profiles"]
    except (OSError, ValueError, KeyError):
        return {}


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
    from .stages import load_config, registry
    from .layout import Layout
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
        tables = (census.get("records_by_kind") or {}).get("table") or 0
        scale_tab = tables / PLAN_TABLES
        sqlite_gb = ((census.get("projected") or {}).get("sqlite_bytes") or 0) / 1e9
        dense_rows = ((census.get("projected") or {}).get("vectors_bytes") or 0) / 2048
    else:
        basis = "design planning numbers scaled to the paper count [est.]"
        scale_tok = scale_rec = scale_tab = scale_p
        sqlite_gb = SQLITE_GB * scale_p
        dense_rows = PLAN_RECORDS * scale_p
    I = "$PP_INDEX"
    idx = f"--index {I}"
    pi = "scripts/paperparse-index"
    embedders = [m for m in (cfg.get("embedders") or []) if isinstance(m, str)]
    local = [m for m in embedders if _embed_profile(m)]
    forms = list(cfg.get("text_forms") or ["hdr"])
    ann_types = (cfg.get("ann") or {}).get("types")
    types_opt = f" --types {','.join(ann_types) if isinstance(ann_types, list) else ann_types}" if ann_types else ""
    llm = ((cfg.get("enrich") or {}).get("serve_profile")) or "llm-qwen3.8-27b"
    results_mode = (cfg.get("results") or {}).get("mode", "rows")
    rerank_profiles = list(cfg.get("rerank_profiles") or [])
    if not rerank_profiles and not pilot:
        p = _rerank_profile(cfg.get("reranker"))
        rerank_profiles = [p] if p else []
    rows: list[dict] = []
    warnings: list[str] = []

    def add(stage, commands, *, run=True, why=None, server=None, cpu_h=0.0, gpu_h=0.0, disk_gb=0.0, note=None):
        hours = cpu_h + (gpu_h / G if gpu_h else 0.0)
        head, _, arg = stage.partition(" ")
        key = head
        if head in ("embed", "ann") and arg:  # one manifest per instance (state/<stage>.<vector dir>.json)
            from .stage_embed import vector_dir_name
            m, _, form = arg.partition(" ~")
            key = f"{head}.{vector_dir_name(m, form or 'hdr')}"
        rows.append({"stage": stage, "run": run, "why": why, "commands": commands if run else [],
                     "server": server, "status": _status(root, key),
                     "est_hours": _r(hours) if run else 0.0, "est_gpu_hours": _r(gpu_h) if run else 0.0,
                     "est_disk_gb": _r(disk_gb) if run else 0.0, **({"note": note} if note else {})})

    for s in registry():
        name = s.name
        if name in ("inventory", "bundle", "identity", "refs", "chunk", "lex"):
            disk = sqlite_gb if name == "lex" else (0.002 * n / 1000 if name in ("inventory", "bundle") else 0.0)
            add(name, [f"{pi} run {name} {idx}"], cpu_h=max(CPU_HOURS[name] * (scale_rec if name in ("lex",) else scale_p),
                                                            1 / 60), disk_gb=disk)
            if name == "chunk":
                for v in sorted(cfg.get("chunk_variants") or {}):
                    add(f"chunk --variant {v}", [f"{pi} run chunk {idx} --variant {v}"],
                        cpu_h=CPU_HOURS["chunk"] * scale_p)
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
            elif is_sample:
                add(name, [f"{pi} run ctx {idx}"], server=llm, gpu_h=CTX_GPU_HOURS_PER_PAPER * n)
            else:
                add(name, [f"{pi} run ctx {idx} --allow-full"], server=llm, gpu_h=CTX_GPU_HOURS_PER_PAPER * n,
                    note="the context-sentence pass on a full build (text_forms lists hdr_llm)")
        elif name == "embed":
            if not embedders:
                add(name, [], run=False, why="index.json embedders is empty")
            for m in embedders:
                prof = _embed_profile(m)
                if not prof:
                    add(f"embed {m}", [], run=False, why="hosted comparison arm: optional step 3a only")
                    continue
                sp = models.spec(m)
                dim = sp.out_dim
                base = models.split_id(m)[0]
                gpu_h = EMBED_GPU_HOURS.get(base, 9.0) * scale_tok
                for f in (["hdr"] if pilot else forms):
                    cmd = f"{pi} run embed {idx} --model {m}" + ("" if f == "hdr" else f" --text-form {f}")
                    add(f"embed {m}" + ("" if f == "hdr" else f" ~{f}"),
                        [f"scripts/serve-model.sh {prof} start", f"scripts/serve-model.sh {prof} status", cmd,
                         f"scripts/serve-model.sh {prof} stop"],
                        server=prof, gpu_h=gpu_h, disk_gb=dense_rows * dim * 2 / 1e9)
        elif name == "ann":
            for m in local:
                dim = models.spec(m).out_dim
                add(f"ann {m}", [f"{pi} run ann {idx} --model {m}{types_opt}"], cpu_h=max(ANN_HOURS * scale_rec, 0.05),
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
            add(name, [f"{pi} run benchsets {idx}"], server=llm, cpu_h=0.75)
        elif name == "cards":
            for m in local:
                prof = _embed_profile(m)
                add(f"cards {m}", [f"scripts/serve-model.sh {prof} start", f"{pi} run cards {idx} --model {m}",
                                   f"scripts/serve-model.sh {prof} stop"], server=prof, cpu_h=CPU_HOURS["cards"])
        elif name == "bench":
            for m in local:
                prof = _embed_profile(m)
                add(f"bench qvecs {m}", [f"scripts/serve-model.sh {prof} start",
                                         f"{pi} run bench {idx} --steps qvecs --model {m}",
                                         f"scripts/serve-model.sh {prof} stop"], server=prof, cpu_h=0.05)
            add("bench 1-9", [f"{pi} run bench {idx} --steps 1-9"], cpu_h=0.67 if is_sample else 2.0)
            add("bench judge,report", [f"{pi} run bench {idx} --steps judge,report"], server=llm, cpu_h=0.67)
            for p in rerank_profiles:
                add(f"bench 10 {p}", [f"scripts/serve-model.sh {p} start",
                                      f"{pi} rerank-smoke {idx} --profile {p}",
                                      f"{pi} run bench {idx} --steps 10 --rerank-profile {p}",
                                      f"scripts/serve-model.sh {p} stop"], server=p, gpu_h=0.75)
            if rerank_profiles:
                add("bench judge,report (rerank pools)", [f"{pi} run bench {idx} --steps judge,report"], server=llm,
                    cpu_h=0.5)
            if pilot or results_mode == "tuples":
                add("bench 11", [f"{pi} run bench {idx} --steps 11"], cpu_h=0.1)
        elif name == "sweeps":
            rs = cfg.get("resweep") or {}
            if pilot:
                add(name, ["scripts/paperparse-findbench sweep plan " + idx + " --where S",
                           f"{pi} run sweeps {idx} --where S"], cpu_h=1.0, gpu_h=40.0,
                    note="repeat `run sweeps` after starting the server its `next` names, until no sweep is pending")
            elif rs:
                only = "".join(f" --only {k}" for k in sorted(rs))
                add(name, [f"{pi} run sweeps {idx} --where S{only}"], cpu_h=4.5,
                    note="the reduced grids of index.json resweep (visit 2)")
            else:
                add(name, [], run=False, why="a sample built under the full config (--sample-of) or no resweep grids:"
                                             " the adopted values come from index.json sweeps_adopted")
        elif name == "release":
            cmds = [f"{pi} run release {idx}", f"{pi} verify-release {idx}"]
            if not is_sample:
                cmds = ["PP_GPUS=0 scripts/serve-model.sh query start", *cmds]
            add(name, cmds, cpu_h=0.1 if is_sample else 0.5, disk_gb=0.15 * sqlite_gb,
                note=None if is_sample else "G-PAR and G-REL need the query profile up")
        else:
            add(name, [f"{pi} run {name} {idx}"], note="a stage this plan has no estimate for")
    adopted = ((cfg.get("sweeps_adopted") or {}).get("values") or {})
    for k, default in (("tokenizer", "unicode61 remove_diacritics 2"), ("chunk.max_tokens", 400), ("chunk.overlap", 0.0)):
        if k in adopted and adopted[k] != default:
            warnings.append(f"the sweeps adopted {k} = {adopted[k]!r}; this build's default output does not apply it "
                            f"(send the plan back before running)")
    if adopted.get("dims") not in (None, "native") or adopted.get("precision") not in (None, "float16"):
        warnings.append(f"the sweeps adopted dims {adopted.get('dims')!r} / precision {adopted.get('precision')!r}: no "
                        f"stage of this build writes that derived vector set (vectors/<set>@<dims>[.i8]); send the plan "
                        f"back before running")
    run_rows = [r for r in rows if r["run"]]
    # the shell variables the runbook's visit-2 commands use, so the operator types no model name (``--vars``)
    shell_vars = {"PP_EMBEDDER": local[0] if local else "none",
                  "PP_EMBED_PROFILE": (_embed_profile(local[0]) if local else None) or "none",
                  "PP_TEXT_FORM": ([f for f in forms if f != "hdr"] or ["hdr"])[0] if not pilot else "hdr",
                  "PP_LLM_PROFILE": llm,
                  "PP_RERANK_PROFILE": (rerank_profiles[0] if rerank_profiles else "none")}
    out = {"index": str(root), "build_id": cfg.get("build_id"), "papers": n, "sample": cfg.get("sample"),
           "gpus": G, "basis": basis, "vars": shell_vars, "stages": rows, "warnings": warnings,
           "total": {"est_hours": _r(sum(r["est_hours"] for r in run_rows)),
                     "est_gpu_hours": _r(sum(r["est_gpu_hours"] for r in run_rows)),
                     "est_disk_gb": _r(sum(r["est_disk_gb"] for r in run_rows))}}
    return out


def build_plan_parser() -> argparse.ArgumentParser:
    from .cli import _Parser, _positive
    p = _Parser(prog="paperparse-index plan", description="the stages this build runs, in order, with estimates")
    p.add_argument("--index", required=True)
    p.add_argument("--gpus", type=_positive, help="GPUs to divide GPU-hours by (default: the count in $PP_GPUS, else 8)")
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
        return EXIT_OK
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
    _say(f"total [est.]: {t['est_hours']} h, {t['est_gpu_hours']} GPU-h, {t['est_disk_gb']} GB")
    _print(out)
    return EXIT_OK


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
