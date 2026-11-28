"""``paperparse-index`` / ``python -m paperparse_ext.index`` — staged build of a large corpus index.

Commands: ``init``, ``preflight``, ``run <stage>``, ``status``, ``gate pilot``, ``report [--tar]``,
``verify --stage NAME``, ``verify-release``, ``pull``, ``defaults set``, ``parity``, ``latency``, ``skill-text``
(PKG-184, ``index.release_cli``), ``export`` / ``pull --from-dir`` (PKG-189: the offline transfer bundle,
``index.transfer``), ``compact --model ID`` (fold a vector set's delta into it and its first stages), ``refvec make --model ID --endpoint URL`` (laptop: reference vectors for
the embed smoke, written to ``serve/refvec/<slug>.json``), ``rerank-smoke --profile P`` (the fixed-pair smoke of a
running rerank server, exit 5 when it fails; ``--make-reference --weights DIR``: the model card's scores),
``embed-batch prepare|ingest --model ID`` (PKG-191: a hosted arm through the provider's batch API,
the calls made by the server's harness skill; ``index.embed_batch``), ``mark-profile --profile P (--unsupported --reason TEXT | --supported)`` (PKG-188: ``index.json:
unsupported_profiles``; the sweeps drop the arms that wait for a marked profile; ``index.unsupported``). Each prints one JSON object on stdout; human-readable lines go to stderr
(and, for stages, to ``logs/<stage>.log``). An unexpected error prints one JSON error object; its
traceback goes to ``logs/cli.log`` only.

Exit codes: 0 pass, 1 a check failed (or a stage crashed), 2 usage / preflight / changed inputs /
missing or out-of-date prerequisite stage / corrupt ``index.json``, 3 not found, 4 locked (another
run is active), 5 a service is not answering (``meta``: the arXiv API; later stages: model servers).

Stages are discovered from the ``paperparse_ext.index.stage_*`` sources (see ``stages``).
"""

from __future__ import annotations

import argparse
import importlib
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

from .layout import (DEFAULT_SEED, DEFAULT_SHARD_PAPERS, UPDATABLE_KEYS, Layout, config_diff, new_config,
                     write_bytes_atomic, write_json_atomic)
from .stages import (EXIT_GATE, EXIT_OK, EXIT_USAGE, Check, StageError, instance_names, instance_warnings,
                     load_config, load_manifest,
                     lock_holder, manifest_passes, now, registry, registry_errors, run_stage, stage_current,
                     stage_passes, variant_names, verify_stage)

__all__ = ["main", "preflight"]

MIN_PYTHON = (3, 12)
MIN_SQLITE = (3, 38, 0)
MIN_FREE_GB_FULL = 300.0
MIN_FREE_GB_SAMPLE = 30.0
LOG_TAIL_LINES = 200
# Inodes one bundle uses: its directory, figures/ and manifest.json; with symbolic links also one
# per linked file (paper.json, paper.md and the figures: an estimate of 15 per paper).
INODES_PER_PAPER = {"hard": 3, "symlink": 3 + 2 + 15}
INODES_SLACK = 10_000  # chunks, state, reports, temporary files


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=1))


def _say(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


class _UsageError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # JSON on stdout instead of argparse's usage text
        raise _UsageError(f"{self.prog}: {message}")


def _fail(code: str, message: str, exit_code: int, **extra) -> int:
    print(f"error: {message}", file=sys.stderr)
    _print({"error": {"code": code, "message": message, **extra}})
    return exit_code


def _positive(v: str) -> int:
    try:
        n = int(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {v!r}")
    if n <= 0:
        raise argparse.ArgumentTypeError(f"must be positive: {v}")
    return n


def _build() -> argparse.ArgumentParser:
    ap = _Parser(prog="paperparse-index", description="Staged build of a large corpus index.")
    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=_Parser)

    def cmd(name, help_):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--index", required=True, help="the index (build) directory")
        return p

    p = cmd("init", "create the index directory and index.json (again: --workers / --expected update it)")
    p.add_argument("--parsed", action="append", required=True, metavar="ROOT",
                   help="a root containing <stem>.chandra directories at depth ≤ 3 (repeatable)")
    p.add_argument("--expected", type=_positive, help="number of papers believed parsed (count check)")
    p.add_argument("--sample", type=_positive, help="keep only this many papers (seeded): a pilot build")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--workers", type=_positive, help="worker processes (default: CPU count)")
    p.add_argument("--shard-papers", type=_positive, default=DEFAULT_SHARD_PAPERS, help="papers per shard")
    p.add_argument("--sample-of", metavar="DIR",
                   help="a sample of the full build in DIR: take every setting of its index.json (models, variants, "
                        "gates, emitted sweep values) and record sample_of (PKG-184)")
    p.add_argument("--no-rich", action="store_true",
                   help="index.json rich = false: no section / table-row / citation-context records (chunk then "
                        "does not need refs)")
    p = cmd("preflight", "check tools, versions, disk, inodes, links; exit 2 when a required check fails")
    p.add_argument("--min-free-gb", type=float, help=f"default {MIN_FREE_GB_FULL:g} (full) or "
                                                     f"{MIN_FREE_GB_SAMPLE:g} (sample)")
    p = cmd("run", "run one stage (resumable; --redo starts it over)")
    p.add_argument("stage")
    p.add_argument("--redo", action="store_true", help="delete this stage's outputs and manifest first")
    p.add_argument("--force", action="store_true", help="run although a needed stage has not passed or is stale")
    p.add_argument("--workers", type=_positive, help="worker processes for this run (no effect on the output)")
    p.add_argument("--snapshot", metavar="FILE", help="meta: read the arXiv metadata snapshot (JSON lines), no network")
    p.add_argument("--adopt", action="store_true", help="meta: validate an existing meta/arxiv-meta.jsonl, no network")
    p.add_argument("--refetch-missing", action="store_true",
                   help="meta: ask again for ids whose cached single-id answer did not contain them")
    p.add_argument("--model", metavar="ID", help="embed: the model id (corpus/models.py), e.g. qwen3-embedding-0.6b; "
                                                 "cards: embed the cards with this model (default index.json embedders)")
    p.add_argument("--text-form", metavar="FORM", help="embed: the text form (default hdr = text_embed)")
    p.add_argument("--endpoint", action="append", metavar="URL",
                   help="embed / cards: an OpenAI-compatible base URL (repeatable; default: serve-model.sh <profile> "
                        "status)")
    p.add_argument("--max-usd", type=float, metavar="X", help="embed: the cap for a hosted comparison arm (required)")
    p.add_argument("--papers", metavar="FILE", help="embed, hosted arms: only the papers of this hosted subset "
                                                    "(paperparse-findbench hosted-subset)")
    p.add_argument("--variant", metavar="NAME", help="build a variant named in index.json (lex_variants, chunk_variants); embed: the chunk set chunks.<NAME>/")
    p.add_argument("--types", metavar="T,T", help="ann: first stages to build and measure (hnsw,binary,ivfpq)")
    p.add_argument("--adopted", action="store_true",
                   help="derive / ann: the adopted model, text form, width and int8 of index.json sweeps_adopted")
    p.add_argument("--dims", type=_positive, metavar="N", help="derive / ann: the Matryoshka width of a derived set")
    p.add_argument("--int8", action="store_true", help="derive / ann: the int8 form of a derived set")
    p.add_argument("--sweep-grid", metavar="JSON", help="ann: a first-stage sweep's grid (S-N), run as the instance "
                                                        "ann.<set>+sn; index.json ann_grid is not touched")
    p.add_argument("--smoke", action="store_true",
                   help="enrich: the first 5 papers only, no manifest (exit 0 when all give valid records)")
    p.add_argument("--allow-full", action="store_true", help="ctx: run the pilot-only context pass on a full index")
    p.add_argument("--steps", metavar="S", help="bench: comma list of qvecs, 1-10 (ranges like 1-9), judge, report "
                                               "(default 1-9,report)")
    p.add_argument("--rerank-profile", metavar="P", help="bench step 10: the rerank serve profile, e.g. rerank-qwen3-4b")
    p.add_argument("--only", action="append", metavar="ID", help="sweeps: run only this sweep (repeatable)")
    p.add_argument("--where", choices=["L", "Lg", "S"], default=None,
                   help="sweeps: L = no model (laptop), Lg = small local model, S = every server that is up (default)")
    p.add_argument("--judge", choices=["auto", "require", "off"], default=None,
                   help="sweeps: judge added arms' pools (require: wait for the llm server; default auto)")
    p.add_argument("--allow-hosted", action="store_true",
                   help="sweeps: embed the hosted comparison arms (paid; needs --max-usd ≤ the $56 ceiling)")
    p.add_argument("--sweeps-file", metavar="FILE", help="sweeps: the sweep file (default configs/sweeps-85k.json)")
    p.add_argument("--allow-incomplete-sweeps", action="store_true",
                   help="release: make the release although a sweep is not final (or none ran)")
    cmd("status", "every stage: status, gate, shard progress, seconds")
    p = cmd("compact", "fold the delta of a vector set into it and into its first-stage indexes (ann)")
    p.add_argument("--model", required=True, metavar="ID")
    p.add_argument("--text-form", metavar="FORM", default="hdr")
    p.add_argument("--variant", metavar="NAME")
    p = cmd("gate", "GO when every registered stage passed and is current, else NO-GO (exit 1)")
    p.add_argument("which", choices=["pilot"])
    p = cmd("report", "all stage reports as one JSON object; --tar writes reports-<build_id>.tar.gz")
    p.add_argument("--tar", action="store_true")
    p = cmd("verify", "re-hash a stage's shards against its manifest")
    p.add_argument("--stage", required=True)
    p = sub.add_parser("refvec", help="reference vectors for the embed smoke (laptop)")
    p.add_argument("action", choices=["make"])
    p.add_argument("--model", required=True, metavar="ID")
    p.add_argument("--backend", default="transformers", choices=["transformers", "vllm", "llama.cpp"],
                   help="transformers (default): the model card's code on --weights, independent of any server; "
                        "vllm / llama.cpp: a running --endpoint (diagnosis)")
    p.add_argument("--weights", metavar="DIR", help="transformers: the weights at the profile's revision")
    p.add_argument("--device", default="cpu", help="transformers: cpu (default) or cuda")
    p.add_argument("--endpoint", metavar="URL", help="vllm / llama.cpp: a local OpenAI-compatible base URL")
    p.add_argument("--out", metavar="FILE", help="default serve/refvec/<slug>.json in this checkout")
    p = sub.add_parser("rerank-smoke", help="6 fixed query / relevant / irrelevant triples through a running rerank "
                                            "server (exit 5 unless 6/6 and within the reference)")
    p.add_argument("--profile", required=True, metavar="P", help="a rerank serve profile, e.g. rerank-qwen3-4b")
    p.add_argument("--index", help="the index (PP_INDEX for serve-model.sh status; default $PP_INDEX)")
    p.add_argument("--endpoint", action="append", metavar="URL",
                   help="a local base URL (repeatable; default: serve-model.sh <profile> status)")
    p.add_argument("--make-reference", action="store_true",
                   help="write the model card's transformers scores for the profile's model into serve/rerank-smoke.json "
                        "(needs --weights; no server)")
    p.add_argument("--weights", metavar="DIR", help="--make-reference: the weights at the profile's revision")
    p.add_argument("--device", default="cpu", help="--make-reference: cpu (default) or cuda")
    p = cmd("mark-profile", "mark a serve profile unsupported (or supported again) in index.json: the sweeps "
                            "drop the arms that wait for it (exit 2: refused, see error.code)")
    p.add_argument("--profile", required=True, metavar="P", help="an embed or rerank serve profile")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--unsupported", action="store_true", help="mark it unsupported (needs --reason)")
    g.add_argument("--supported", action="store_true", help="remove the mark of index.json")
    p.add_argument("--reason", metavar="TEXT", help="one line, 1-500 characters: why it cannot be served")
    p.add_argument("--sweeps", metavar="FILE", help="the sweep file whose default arms are checked (default "
                                                   "configs/sweeps-85k.json)")
    p = cmd("verify-release", "re-hash every file release.json lists (a pulled copy: its present tiers); exit 1 "
                              "naming the files that differ")
    p.add_argument("--quick", action="store_true", help="sizes only (no hashing)")
    p = cmd("export", "write a transfer bundle of the release (server side; no SSH): release.json, the tiers as "
                      "a deterministic tar in parts of at most 4 GB, MANIFEST.sha256, README.txt; resumable")
    p.add_argument("--out", required=True, metavar="BUNDLE_DIR", help="a new directory (or this release's bundle, to "
                                                                      "resume) outside the index")
    p.add_argument("--tier", action="append", metavar="T", help="T1..T5, R0, B (repeatable; required for a full "
                                                               "release; default: the sample's T1-T4)")
    p.add_argument("--model", action="append", metavar="SET", help="only this vector set of T3 (repeatable)")
    p.add_argument("--add", action="append", metavar="FILE", help="a file carried along under extra/ (the report "
                                                                  "archive, the sweeps bundle, reference files; "
                                                                  "repeatable)")
    p.add_argument("--part-bytes", type=_positive, metavar="N", help="largest part in bytes (default and maximum "
                                                                     "4000000000: FAT32 / exFAT media)")
    p = sub.add_parser("pull", help="import a transfer bundle (--from-dir, no network) or copy over rsync/SSH "
                                    "(--from); verify, unpack the text")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--from-dir", dest="from_dir", metavar="BUNDLE_DIR",
                   help="a bundle written by `export` and carried here (any medium)")
    g.add_argument("--from", dest="src", metavar="USER@HOST:DIR", help="rsync over SSH (needs SSH to the server)")
    p.add_argument("--to", required=True, metavar="DIR")
    p.add_argument("--tier", action="append", metavar="T", help="T1..T5, R0, B (repeatable; required for a full "
                                                               "release; default: the sample's T1-T4)")
    p.add_argument("--model", action="append", metavar="SET", help="only this vector set of T3 (repeatable)")
    p.add_argument("--bwlimit", type=_positive, metavar="KB", help="rsync bandwidth limit (KB/s; --from only)")
    p = sub.add_parser("defaults", help="edit release.json defaults of this copy (release_sha256 kept)")
    p.add_argument("action", choices=["set"])
    p.add_argument("key")
    p.add_argument("value", help="JSON (null, numbers, objects) or a plain string")
    p.add_argument("--index", required=True)
    p = cmd("parity", "G-PAR: stored vectors against the local query embedder (--serving) or the hosted fallback "
                      "(--hosted-fallback, < $0.01)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--serving", action="store_true")
    g.add_argument("--hosted-fallback", action="store_true")
    g.add_argument("--rerank-fallback", action="store_true",
                   help="the default reranker's hosted fallback against the bench's local rerank scores "
                        "(paperparse-corpus rerank-parity on bench/runs; at most --queries hosted calls)")
    p.add_argument("--n", type=_positive, default=200, help="records (default 200)")
    p.add_argument("--queries", type=_positive, default=50, help="regression queries for the overlap (default 50)")
    p = cmd("embed-batch", "a hosted arm through the provider's batch API via the server's harness skill: prepare "
                           "request files, then ingest the result files")
    p.add_argument("action", choices=["prepare", "ingest"])
    p.add_argument("--model", required=True, metavar="ID", help="a hosted comparison arm (corpus/models.py)")
    p.add_argument("--papers", metavar="FILE", help="prepare: the hosted subset (paperparse-findbench hosted-subset)")
    p.add_argument("--out", metavar="DIR", help="prepare: the batch directory (default <index>/batch/<arm>)")
    p.add_argument("--results", metavar="DIR", help="ingest: the batch directory (its results/ holds the provider's "
                                                    "result files; default <index>/batch/<arm>)")
    p.add_argument("--parity", action="store_true", help="ingest: also compare 100 texts through OpenRouter "
                                                         "(advisory, <= $0.03; laptop only, needs the OpenRouter key)")
    p.add_argument("--wave-tokens", type=_positive, metavar="N", help="prepare: estimated tokens per request file")
    p.add_argument("--limit", type=_positive, metavar="N", help="prepare: a test batch of the first N record texts "
                                                                "(its own --out; ingest runs no embed stage)")
    p.add_argument("--max-usd", type=float, metavar="X", help="prepare: the cap the worst-case reservation is booked "
                                                              "under (at most the arm's approved cap)")
    p = cmd("latency", "G-REL: the regression queries through the CLI as subprocesses with the release defaults")
    p.add_argument("--n", type=_positive, default=100)
    p = sub.add_parser("skill-text", help="the papers-corpus skill text from its template; every named command is "
                                          "checked with --help")
    p.add_argument("--out", metavar="FILE", help="write the text here (e.g. skills/papers-corpus/SKILL.md)")
    p.add_argument("--repo", metavar="DIR", help="the checkout the skill's commands live in (default: this one)")
    return ap


# --- init ---------------------------------------------------------------------------------------

def _init(a) -> int:
    L = Layout(a.index)
    cfg = new_config(parsed_roots=a.parsed, expected_papers=a.expected, sample=a.sample, seed=a.seed,
                     shard_papers=a.shard_papers, workers=a.workers, rich=not a.no_rich)
    if a.sample_of:
        from .release import link_sample
        if not a.sample:
            return _fail("usage", "--sample-of needs --sample N", EXIT_USAGE)
        try:
            cfg = link_sample(cfg, Path(a.sample_of))
        except (OSError, ValueError) as e:
            return _fail("usage", f"--sample-of {a.sample_of}: {e}", EXIT_USAGE)
    if L.config.exists():
        old = load_config(L)
        diff = config_diff(old, cfg)
        if diff:
            for k, v in diff.items():
                _say(f"differs: {k}: existing {json.dumps(v['existing'])}, given {json.dumps(v['given'])}")
            return _fail("config_differs", f"{L.config} exists with other values; use a new --index directory",
                         EXIT_USAGE, diff=diff)
        given = {"workers": a.workers, "expected_papers": a.expected}
        updated = {k: {"from": old.get(k), "to": v} for k, v in given.items()
                   if k in UPDATABLE_KEYS and v is not None and old.get(k) != v}
        if updated:
            new = {**old, **{k: v["to"] for k, v in updated.items()}}
            write_json_atomic(L.config, new)
            for k, v in updated.items():
                _say(f"updated: {k}: {json.dumps(v['from'])} -> {json.dumps(v['to'])} (no output changes)")
            _print({"index": str(L.root), "created": False, "updated": updated, "config": new})
            return EXIT_OK
        _say(f"ok: {L.config} exists with the same values (nothing changed)")
        _print({"index": str(L.root), "created": False, "updated": {}, "config": old})
        return EXIT_OK
    L.ensure()
    write_json_atomic(L.config, cfg)
    _say(f"ok: wrote {L.config} (build {cfg['build_id']})")
    _print({"index": str(L.root), "created": True, "updated": {}, "config": cfg})
    return EXIT_OK


# --- preflight ----------------------------------------------------------------------------------

def _ram_bytes() -> int | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def _gpu_count() -> int | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        r = subprocess.run([exe, "-L"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return sum(1 for x in r.stdout.splitlines() if x.startswith("GPU ")) if r.returncode == 0 else None


def _first_parse_file(root: Path) -> Path | None:
    from .stage_inventory import iter_chandra_dirs  # light: standard library and the corpus/lit helpers

    for d in iter_chandra_dirs(root):
        try:
            files = sorted(p for p in d.iterdir() if p.is_file() and not p.is_symlink())
        except OSError:
            continue
        if files:
            return files[0]
    return None


def link_probe(root: Path, parsed: Path) -> tuple[str, str]:
    """``(mode, detail)``: try a hard link from a file of the parse tree into the index directory."""
    src = _first_parse_file(parsed)
    if src is None:
        return "unknown", "no *.chandra directory with a file found to probe"
    dst = root / f".link-probe.tmp-{os.getpid()}"
    try:
        os.link(src, dst)
    except OSError as e:
        return "symlink", f"hard link refused ({e.strerror or e}): bundles will use symbolic links"
    dst.unlink(missing_ok=True)
    return "hard", "hard link works: bundles will use hard links"


def preflight(root: Path, cfg: dict, min_free_gb: float | None = None) -> list[dict]:
    """``[{name, ok, required, detail}]``; informational checks have ``required: False``."""
    out: list[dict] = []

    def add(name, ok, detail, required=True, **extra):
        out.append({"name": name, "ok": bool(ok), "required": required, "detail": detail, **extra})

    add("python", sys.version_info[:2] >= MIN_PYTHON,
        f"{sys.version.split()[0]} (need ≥ {'.'.join(map(str, MIN_PYTHON))})")
    add("sqlite", sqlite3.sqlite_version_info >= MIN_SQLITE,
        f"{sqlite3.sqlite_version} (need ≥ {'.'.join(map(str, MIN_SQLITE))})")
    try:
        con = sqlite3.connect(":memory:")
        con.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        con.close()
        add("fts5", True, "available")
    except sqlite3.Error as e:
        add("fts5", False, f"not available: {e}")
    try:
        np = importlib.import_module("numpy")
        add("numpy", True, np.__version__)
    except ImportError as e:
        add("numpy", False, f"not importable: {e}")
    try:
        probe = root / f".preflight.tmp-{os.getpid()}"
        probe.write_bytes(b"x")
        probe.unlink()
        add("index_writable", True, str(root))
        writable = True
    except OSError as e:
        add("index_writable", False, f"{root}: {e}")
        writable = False
    modes = []
    for r in cfg.get("parsed_roots") or []:
        p = Path(r)
        ok = p.is_dir() and os.access(p, os.R_OK | os.X_OK)
        add(f"parsed_root {r}", ok, "exists, readable" if ok else "missing or not readable")
        if ok and writable:
            mode, detail = link_probe(root, p)
            modes.append(mode)
            add(f"link_mode {r}", True, detail, required=False, mode=mode)
    mode = "symlink" if "symlink" in modes else "hard"
    need = min_free_gb if min_free_gb is not None else (MIN_FREE_GB_SAMPLE if cfg.get("sample") else MIN_FREE_GB_FULL)
    try:
        free = shutil.disk_usage(root).free / 1e9
        add("free_space", free >= need, f"{free:.1f} GB free under the index (need ≥ {need:g} GB)")
    except OSError as e:
        add("free_space", False, f"cannot read: {e}")
    papers = cfg.get("sample") or cfg.get("expected_papers")
    try:
        st = os.statvfs(root)
        if st.f_files == 0:
            add("free_inodes", True, "the filesystem does not limit inodes", required=False)
        elif papers:
            est = papers * INODES_PER_PAPER[mode] + INODES_SLACK
            add("free_inodes", st.f_favail >= est,
                f"{st.f_favail} free (need ≈ {est} for {papers} papers with {mode} links)")
        else:
            add("free_inodes", True, f"{st.f_favail} free (no --expected or --sample: no estimate)", required=False)
    except (OSError, AttributeError) as e:
        add("free_inodes", True, f"cannot read: {e}", required=False)
    add("cpu_count", True, str(os.cpu_count()), required=False)
    ram = _ram_bytes()
    add("ram", True, f"{ram / 2**30:.1f} GiB" if ram else "unknown", required=False)
    g = _gpu_count()
    add("gpus", True, "nvidia-smi not found" if g is None else f"{g} (nvidia-smi -L)", required=False)
    add(*_vllm_check())
    return out


def _vllm_check() -> tuple:
    """``$PP_VLLM/bin/vllm --version`` against ``serve/vllm.lock`` (required when PP_VLLM is set)."""
    from .stage_embed import lock_version

    want = lock_version()
    venv = os.environ.get("PP_VLLM")
    if not venv:
        return ("vllm", True, f"PP_VLLM not set (model servers need vLLM {want} there)", False)
    exe = Path(venv) / "bin" / "vllm"
    try:
        r = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=300)
        have = (r.stdout.strip().splitlines() or [""])[-1].strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        have = ""
    return ("vllm", bool(want) and have == want,
            f"$PP_VLLM has vLLM {have or 'none'}; serve/vllm.lock pins {want}", True)


def _preflight(a) -> int:
    L = Layout(a.index)
    cfg = load_config(L)
    res = preflight(L.root, cfg, a.min_free_gb)
    for c in res:
        _say(f"{'ok' if c['ok'] else 'FAIL':4} {c['name']}: {c['detail']}")
    failed = [c["name"] for c in res if c["required"] and not c["ok"]]
    out = {"index": str(L.root), "build_id": cfg.get("build_id"), "ok": not failed, "failed": failed, "checks": res}
    L.ensure()
    write_json_atomic(L.reports / "preflight.json", out)
    _print(out)
    if failed:
        _say(f"preflight failed: {', '.join(failed)}")
        return EXIT_USAGE
    return EXIT_OK


# --- run / status / gate / report / verify --------------------------------------------------------

def _smoke(a) -> int:
    """``run <stage> --smoke``: the stage's ``smoke`` under the lock, after the currency checks of its
    upstream stages; no manifest is written."""
    from .stages import Lock, _check_upstream, get_stage
    L = Layout(a.index)
    stage = get_stage(a.stage)
    if not hasattr(stage, "smoke"):
        raise StageError("usage", f"stage {a.stage} has no --smoke", EXIT_USAGE)
    cfg = load_config(L)
    opts = {"endpoint": a.endpoint} if a.endpoint else {}
    stage.validate_options(opts, cfg)
    with Lock(L, f"{stage.name}-smoke"):
        if not a.force:
            _check_upstream(L, cfg, stage)
        code, out = stage.smoke(L, cfg, opts, _say)
    _print(out)
    _say(f"smoke {stage.name}: {'ok' if code == EXIT_OK else 'FAIL'}")
    return code


def _run(a) -> int:
    if a.smoke:
        return _smoke(a)
    if a.stage == "sweeps":  # PKG-186: the driver (evaluation rounds of the stage + the builds between them)
        return _run_sweeps(a)
    code, report = run_stage(Layout(a.index), a.stage, redo=a.redo, force=a.force, workers=a.workers,
                             options={"snapshot": a.snapshot, "adopt": a.adopt,
                                      "refetch_missing": a.refetch_missing,
                                      "model": a.model, "text_form": a.text_form, "endpoint": a.endpoint,
                                      "max_usd": a.max_usd, "types": a.types, "allow_full": a.allow_full,
                                      "papers": _index_relative(a.index, a.papers),
                                      "steps": a.steps, "rerank_profile": a.rerank_profile,
                                      "allow_incomplete_sweeps": a.allow_incomplete_sweeps,
                                      "adopted": a.adopted, "dims": a.dims, "int8": a.int8,
                                      "sweep_grid": a.sweep_grid},
                             variant=a.variant)
    _print(report)
    for w in report.get("warnings") or []:
        _say(f"WARN {w}")
    _say(f"gate: {report['gate']}")
    for c in report["checks"]:
        _say(f"  {Check(c['name'], c['value'], c['threshold'], c['op'], advisory=c.get('advisory', False)).line()}")
    _say(f"next: {report['next']}")
    return code


def _index_relative(index, path) -> str | None:
    """A path inside the index directory as a path relative to it (portable to the sample copy); else as given."""
    if not path:
        return None
    p = Path(path)
    try:
        return p.resolve().relative_to(Path(index).resolve()).as_posix()
    except ValueError:
        return str(p if p.is_absolute() else p.resolve())


def _embed_batch(a) -> int:
    from . import embed_batch as EB
    if a.action == "prepare":
        if a.max_usd is None:
            return _fail("usage", "embed-batch prepare needs --max-usd (the reservation is booked under it)", EXIT_USAGE)
        code, out = EB.prepare(Path(a.index), a.model, papers=_index_relative(a.index, a.papers),
                               out=Path(a.out) if a.out else None, wave_tokens=a.wave_tokens, max_usd=a.max_usd,
                               limit=a.limit, log=_say)
    else:
        code, out = EB.ingest(Path(a.index), a.model, results=Path(a.results) if a.results else None, log=_say,
                              parity=a.parity)
    _print(out)
    return code


def _run_sweeps(a) -> int:
    from ..findbench.sweep_run import drive
    if a.redo or a.force or a.variant:
        return _fail("usage", "run sweeps takes no --redo / --force / --variant (it resumes by itself)", EXIT_USAGE)
    code, out = drive(Path(a.index), sweeps_file=a.sweeps_file, only=a.only, where=a.where or "S",
                      judge=a.judge, judge_endpoints=a.endpoint, allow_hosted=a.allow_hosted,
                      max_usd=a.max_usd or 0.0, log=_say)
    _print(out)
    if out.get("next"):
        _say(f"next: {out['next']}")
    return code


def provenance_changed(man: dict | None) -> list[str]:
    """Files recorded under ``provenance`` in a manifest whose sha256 differs now."""
    import hashlib

    from .layout import repo_root
    out = []
    for f, sha in sorted(((man or {}).get("provenance") or {}).items()):
        p = Path(f) if Path(f).is_absolute() else repo_root() / f
        try:
            now_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError:
            now_sha = None
        if now_sha != sha:
            out.append(f)
    return out


def _status(a) -> int:
    L = Layout(a.index)
    cfg = load_config(L)
    holder = lock_holder(L)
    rows = []

    def row_for(name: str, s) -> dict:
        man = load_manifest(L, name)
        shards = (man or {}).get("shards") or {}
        done = sum(1 for v in shards.values() if v.get("status") == "done")
        status = (man or {}).get("status", "not run")
        if status == "running" and not (holder and holder.get("stage") == name):
            status = "interrupted"
        row = {"stage": name, "order": s.order, "needs": list(s.needs), "status": status,
               "gate": (man or {}).get("gate"), "shards_done": done, "shards_total": (man or {}).get("shards_total"),
               "seconds": (man or {}).get("seconds"), "ended": (man or {}).get("ended"),
               "warnings": list((man or {}).get("warnings") or [])}
        if name != s.name:
            row["instance_of"] = s.name
            changed = provenance_changed(man)
            if changed:
                row["warnings"].append(f"provenance changed since the vectors were made ({', '.join(changed)}); "
                                       f"rerun the same run command to re-smoke (no re-embed)")
        _say(f"{name:12} {row['status']:11} gate {row['gate'] or '-':5} shards {done}/{row['shards_total'] or '?'} "
             f"seconds {row['seconds'] if row['seconds'] is not None else '-'}"
             + (f" warnings {len(row['warnings'])}" if row["warnings"] else ""))
        for w in row["warnings"]:
            _say(f"  WARN {w}")
        return row

    for s in registry():  # metadata only: no stage module is imported
        if s.instances:  # one row per instance; the stage's own row summarises them
            names = instance_names(L, s.name)
            ok = stage_passes(L, s.name, cfg)
            row = {"stage": s.name, "order": s.order, "needs": list(s.needs),
                   "status": "done" if ok else ("not run" if not names else "incomplete"),
                   "gate": "pass" if ok else None, "instances": names, "shards_done": None, "shards_total": None,
                   "seconds": None, "ended": None, "warnings": []}
            _say(f"{s.name:12} {row['status']:11} {len(names)} instance(s)")
            rows.append(row)
            rows += [row_for(n, s) for n in names]
            continue
        rows.append(row_for(s.name, s))
        for v in variant_names(L, s.name):  # variants (run <stage> --variant NAME): own manifest, own currency
            vman = load_manifest(L, v) or {}
            ok, why = _variant_current(L, cfg, v)
            rows.append({"stage": v, "variant_of": s.name, "order": s.order, "status": vman.get("status", "not run"),
                         "gate": vman.get("gate"), "current": ok, "why": why or None,
                         "seconds": vman.get("seconds"), "ended": vman.get("ended"),
                         "warnings": list(vman.get("warnings") or [])})
            _say(f"  variant {v}: {vman.get('status', 'not run')}, gate {vman.get('gate') or '-'}, "
                 + ("current" if ok else f"NOT current: {why}"))
    if any(r["status"] == "interrupted" for r in rows):
        _say("interrupted: a run stopped without finishing; run the same command again to resume")
    _print({"index": str(L.root), "build_id": cfg.get("build_id"), "lock": holder, "stages": rows,
            "unreadable_stages": registry_errors()})
    return EXIT_OK


def _variant_current(L: Layout, cfg: dict, name: str) -> tuple[bool, str]:
    try:
        return stage_current(L, cfg, name)
    except Exception as e:  # noqa: BLE001 - a variant that cannot even be built from index.json
        return False, f"{name} cannot be loaded: {type(e).__name__}: {e}"


def _gate_role(name: str, cfg: dict) -> str:
    try:
        from .stages import get_stage
        role = get_stage(name).gate_role(cfg)
    except Exception:  # noqa: BLE001 - a stage that cannot be loaded is treated as required (NO-GO path)
        return "required"
    return role if role in ("required", "ran", "optional") else "required"


def _current_or_why(L: Layout, cfg: dict, name: str, man: dict | None) -> tuple[bool, str]:
    """For ``ran`` / ``optional`` stages: finished (any gate) and current?"""
    if not man or man.get("status") != "done":
        return False, f"{name} has not run to the end (status {(man or {}).get('status', 'not run')})"
    try:
        from .stages import load_stage, stage_hashes
        ins, code = stage_hashes(L, cfg, load_stage(L, cfg, name))
    except Exception as e:  # noqa: BLE001
        return False, f"{name} cannot be loaded: {type(e).__name__}: {e}"
    if man.get("code_sha256") != code or man.get("inputs_sha256") != ins:
        return False, f"{name} is out of date; run {name} again (or --redo)"
    return True, ""


def _gate(a) -> int:
    L = Layout(a.index)
    cfg = load_config(L)
    failing = [{"stage": e["module"], "status": "unreadable", "gate": None, "failed_checks": [],
                "reason": f"cannot read {e['module']}.py: {e['error']}"} for e in registry_errors()]
    warnings = []
    for s in registry():
        if s.instances:
            names = instance_names(L, s.name)
            for n in names:
                m = load_manifest(L, n)
                if manifest_passes(m) and m.get("warnings"):
                    warnings.append({"stage": n, "warnings": list(m["warnings"])})
            role = _gate_role(s.name, cfg)
            if role == "optional" and not names:  # e.g. derive when the adopted vector form is the stored one
                continue
            try:
                ok, why = stage_current(L, cfg, s.name)
                extra = instance_warnings(L, cfg, s.name)
            except Exception as e:  # noqa: BLE001 - a stage that cannot even be imported is NO-GO
                ok, why, extra = False, f"{s.name} cannot be loaded: {type(e).__name__}: {e}", []
            if extra:
                warnings.append({"stage": s.name, "warnings": extra})
            if not ok and role == "optional":
                warnings.append({"stage": s.name, "warnings": [f"optional stage not current: {why}"]})
                continue
            if not ok:
                failing.append({"stage": s.name, "status": "done" if stage_passes(L, s.name, cfg) else "incomplete",
                                "gate": None, "reason": why, "failed_checks": [], "instances": names})
            continue
        man = load_manifest(L, s.name)
        role = _gate_role(s.name, cfg)  # required | ran | optional (Stage.gate_role)
        if role == "optional" and man is None:
            continue
        if role != "required" and not manifest_passes(man):
            ok, why = _current_or_why(L, cfg, s.name, man)
            if ok:  # ran to the end and is current: a failed gate warns, never blocks (design §2.4)
                warnings.append({"stage": s.name, "warnings": [f"gate {man.get('gate')} (ran to the end; does not "
                                                               f"block the pilot gate)"]})
                continue
            if role == "optional":
                warnings.append({"stage": s.name, "warnings": [f"optional stage not done: {why}"]})
                continue
        if manifest_passes(man) and man.get("warnings"):
            warnings.append({"stage": s.name, "warnings": list(man["warnings"])})
        for v in variant_names(L, s.name):  # a variant never blocks the pilot gate; a stale one is reported
            ok, why = _variant_current(L, cfg, v)
            if not ok:
                warnings.append({"stage": v, "warnings": [f"variant not current: {why}"]})
        item = {"stage": s.name, "status": (man or {}).get("status", "not run"), "gate": (man or {}).get("gate")}
        if manifest_passes(man):
            try:
                ok, why = stage_current(L, cfg, s.name)
            except Exception as e:  # noqa: BLE001 - a stage that cannot even be imported is NO-GO
                ok, why = False, f"{s.name} cannot be loaded: {type(e).__name__}: {e}"
            if ok:
                continue
            if role == "optional":
                warnings.append({"stage": s.name, "warnings": [f"optional stage not current: {why}"]})
                continue
            item.update(reason=why, failed_checks=[])
        else:
            item["reason"] = f"{s.name} has not passed"
            try:
                rep = json.loads(L.report_json(s.name).read_text(encoding="utf-8"))
                item["failed_checks"] = [c for c in rep.get("checks") or []
                                         if not c.get("ok") and not c.get("advisory")]
            except (OSError, ValueError):
                item["failed_checks"] = []
        failing.append(item)
    decision = "NO-GO" if failing else "GO"
    for w in warnings:  # advisory: printed first, never block the pilot gate
        for line in w["warnings"]:
            _say(f"WARN {w['stage']}: {line}")
    for f in failing:
        _say(f"{f['stage']}: {f['status']}, gate {f['gate']}; {f['reason']}"
             + "".join("; " + Check(c["name"], c["value"], c["threshold"], c["op"]).line()
                       for c in f["failed_checks"]))
    _say(decision)
    _print({"gate": a.which, "decision": decision, "build_id": cfg.get("build_id"),
            "stages": [s.name for s in registry()], "failing": failing, "warnings": warnings})
    return EXIT_OK if not failing else EXIT_GATE


def _tail(path: Path, n: int) -> bytes:
    try:
        lines = path.read_bytes().splitlines(keepends=True)
    except OSError:
        return b""
    return b"".join(lines[-n:])


def _add_bytes(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    ti = tarfile.TarInfo(name)
    ti.size = len(data)
    ti.mtime = int(time.time())
    ti.mode = 0o644
    tar.addfile(ti, io.BytesIO(data))


def _report(a) -> int:
    L = Layout(a.index)
    cfg = load_config(L)
    if not a.tar:
        reps = {}
        for s in registry():
            try:
                reps[s.name] = json.loads(L.report_json(s.name).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                reps[s.name] = None
        _print({"index": str(L.root), "build_id": cfg.get("build_id"), "reports": reps})
        return EXIT_OK
    name = f"reports-{cfg.get('build_id')}"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        _add_bytes(tar, f"{name}/index.json", L.config.read_bytes())
        for sub in (L.reports, L.state):
            if sub.is_dir():
                for f in sorted(sub.rglob("*")):
                    if f.is_file() and not f.name.startswith("."):
                        _add_bytes(tar, f"{name}/{f.relative_to(L.root).as_posix()}", f.read_bytes())
        if L.logs.is_dir():
            for f in sorted(L.logs.iterdir()):
                if f.is_file() and not f.name.startswith("."):
                    _add_bytes(tar, f"{name}/logs/{f.name}", _tail(f, LOG_TAIL_LINES))
    out = L.root / f"{name}.tar.gz"
    write_bytes_atomic(out, buf.getvalue())
    size = out.stat().st_size
    _say(f"wrote {out} ({size / 1e6:.2f} MB)")
    _print({"tar": str(out), "bytes": size})
    return EXIT_OK


def _verify(a) -> int:
    res = verify_stage(Layout(a.index), a.stage)  # an instance: --stage embed.<key>
    _say(f"{a.stage}: {res['shards_ok']} shards ok, {len(res['shards_bad'])} differ")
    if res.get("status") == "failed":  # the last run failed: whatever its files hash to, they are not a result
        _say(f"{a.stage}: the manifest says the last run failed; its files are not a verified result")
    _print(res)
    return EXIT_OK if not res["shards_bad"] and res.get("status") != "failed" else EXIT_GATE


def _refvec(a) -> int:
    from .refvec import make_refvec, make_refvec_transformers

    dest = Path(a.out) if a.out else None
    if a.backend == "transformers":
        if not a.weights:
            return _fail("usage", "refvec make --backend transformers needs --weights DIR", EXIT_USAGE)
        out = make_refvec_transformers(a.model, Path(a.weights), out=dest, device=a.device)
    else:
        if not a.endpoint:
            return _fail("usage", f"refvec make --backend {a.backend} needs --endpoint URL", EXIT_USAGE)
        out = make_refvec(a.model, a.endpoint, out=dest, backend=a.backend)
    _say(f"wrote {out['file']} ({out['n_texts']} texts, {out['n_queries']} queries, dim {out['dim']})")
    _print(out)
    return EXIT_OK


def _rerank_smoke(a) -> int:
    from ..corpus.rerank import EndpointReranker, RerankError, local_rerank_endpoints
    from .rerank_smoke import SmokeError, load_smoke, make_reference, rerank_profile, smoke

    try:
        prof = rerank_profile(a.profile)
    except SmokeError as e:
        return _fail(e.code, str(e), EXIT_USAGE)
    model_id = prof.get("model_id")
    if a.make_reference:
        if not a.weights:
            return _fail("usage", "rerank-smoke --make-reference needs --weights DIR", EXIT_USAGE)
        try:
            out = make_reference(model_id, Path(a.weights), device=a.device)
        except SmokeError as e:
            return _fail(e.code, str(e), EXIT_USAGE)
        if out.get("revision") != prof.get("revision"):
            _say(f"WARNING the weights are at revision {out.get('revision')}, the profile pins {prof.get('revision')}")
        _say(f"wrote the reference scores of {model_id} into {out['file']}")
        _print(out)
        return EXIT_OK
    index = a.index or os.environ.get("PP_INDEX")
    urls = local_rerank_endpoints(a.profile, endpoints=a.endpoint, index=index)
    if not urls:
        return _fail("no_endpoint", f"no running server of {a.profile} (scripts/serve-model.sh {a.profile} start, or "
                                    f"--endpoint URL)", EXIT_USAGE)
    try:
        rr = EndpointReranker(urls, model_id, api=prof.get("api", "rerank"), path=prof.get("path"),
                              served_model=prof.get("served_model_name"))
    except ValueError as e:
        return _fail("usage", str(e), EXIT_USAGE)
    data = load_smoke()
    try:
        res = smoke(rr, data, model_id)
    except SmokeError as e:
        return _fail(e.code, str(e), EXIT_USAGE)
    except RerankError as e:
        _say(f"rerank-smoke {a.profile}: FAILED, the server did not answer: {e}")
        _print({"profile": a.profile, "model_id": model_id, "endpoints": rr.bases, "ok": False,
                "error": {"code": "rerank_error", "message": str(e)}})
        return 5
    res = {"profile": a.profile, "endpoints": rr.bases, **res}
    ref = res["reference"]
    _say(f"rerank-smoke {a.profile}: {res['order_ok']}/{res['of']} {'ok' if res['ok'] else 'FAILED'}"
         + (f", reference max |diff| {ref['max_abs_diff']}, max logit diff {ref['max_logit_diff']}"
               + (" (served 0 / 1 against an interior reference)" if ref["boundary_values"] else "")
               + f" (tolerances {ref['tolerance']} / {ref['logit_tolerance']})" if ref else
            ", ORDER-ONLY: no reference implementation for this model"))
    _print(res)
    return EXIT_OK if res["ok"] else 5


def _mark_profile(a) -> int:
    from . import unsupported as U
    if not (Path(a.index) / "index.json").is_file():
        return _fail("not_found", f"no index.json in {a.index}", 3)
    try:
        if a.unsupported:
            if a.reason is None:
                return _fail("usage", "--unsupported needs --reason TEXT", EXIT_USAGE)
            out = U.mark(Path(a.index), a.profile, a.reason, sweeps_file=Path(a.sweeps) if a.sweeps else None)
        else:
            if a.reason is not None:
                return _fail("usage", "--supported takes no --reason", EXIT_USAGE)
            out = U.unmark(Path(a.index), a.profile)
    except U.MarkError as e:
        return _fail(e.code, str(e), EXIT_USAGE)
    _say(f"{out['profile']}: " + (f"unsupported ({out['source']}): {out['reason']}" if out["unsupported"] else
                                  "supported (no mark in index.json)") + ("" if out["changed"] else " (unchanged)"))
    _print(out)
    return EXIT_OK


def _compact(a) -> int:
    from .stage_ann import compact

    out = compact(a.index, a.model, text_form=a.text_form, variant=a.variant, log=_say)
    _say(f"compact {out['vector_set']}: {out['folded_rows']} delta rows folded, {out['dropped_rows']} dropped; "
         f"builds: {', '.join(b['type'] + '/' + b['key'] + ' ' + b['action'] for b in out['builds']) or 'none'}")
    _print(out)
    return EXIT_OK


def _log_crash(index: str | None, argv) -> str:
    """Write the traceback to ``<index>/logs/cli.log`` when possible; returns where it went."""
    tb = traceback.format_exc()
    if index:
        try:
            logs = Layout(index).logs
            if Layout(index).root.is_dir():
                logs.mkdir(parents=True, exist_ok=True)
                with open(logs / "cli.log", "a", encoding="utf-8") as f:
                    f.write(f"{now()} paperparse-index {' '.join(map(str, argv or sys.argv[1:]))}\n{tb}\n")
                return str(logs / "cli.log")
        except OSError:
            pass
    return "nowhere (no index directory)"


def main(argv: list[str] | None = None) -> int:
    try:
        a = _build().parse_args(argv)
    except _UsageError as e:
        return _fail("usage", str(e), EXIT_USAGE)
    try:
        if a.cmd == "init":
            return _init(a)
        if a.cmd == "preflight":
            return _preflight(a)
        if a.cmd == "run":
            return _run(a)
        if a.cmd == "status":
            return _status(a)
        if a.cmd == "gate":
            return _gate(a)
        if a.cmd == "report":
            return _report(a)
        if a.cmd == "refvec":
            return _refvec(a)
        if a.cmd == "rerank-smoke":
            return _rerank_smoke(a)
        if a.cmd == "compact":
            return _compact(a)
        if a.cmd == "mark-profile":
            return _mark_profile(a)
        if a.cmd == "embed-batch":
            return _embed_batch(a)
        if a.cmd in ("verify-release", "pull", "export", "defaults", "parity", "latency", "skill-text"):
            from . import release_cli
            return release_cli.dispatch(a, _print, _say, _fail)
        return _verify(a)
    except StageError as e:
        return _fail(e.code, str(e), e.exit_code, **e.extra)
    except Exception as e:  # noqa: BLE001 - one JSON object, traceback only in the log
        where = _log_crash(getattr(a, "index", None), argv)
        return _fail("error", f"{type(e).__name__}: {e} (traceback in {where})", EXIT_GATE)
