"""``paperparse-index`` / ``python -m paperparse_ext.index`` — staged build of a large corpus index.

Commands: ``init``, ``preflight``, ``run <stage>``, ``status``, ``gate pilot``, ``report [--tar]``,
``verify --stage NAME``. Each prints one JSON object on stdout; human-readable lines go to stderr
(and, for stages, to ``logs/<stage>.log``).

Exit codes: 0 pass, 1 a check failed (or a stage crashed), 2 usage / preflight / changed inputs /
missing prerequisite stage, 3 not found, 4 locked (another run is active), 5 a model server is not
answering (later stages).

Stages are discovered: every module ``paperparse_ext.index.stage_*`` with a ``STAGE`` object.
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
from pathlib import Path

from .layout import (DEFAULT_SEED, DEFAULT_SHARD_PAPERS, Layout, config_diff, new_config, read_config,
                     write_bytes_atomic, write_json_atomic)
from .stages import (Check, EXIT_GATE, EXIT_NOT_FOUND, EXIT_OK, EXIT_USAGE, StageError, load_manifest, manifest_passes,
                     registry, run_stage, verify_stage)

__all__ = ["main", "preflight"]

MIN_PYTHON = (3, 12)
MIN_SQLITE = (3, 38, 0)
MIN_FREE_GB_FULL = 300.0
MIN_FREE_GB_SAMPLE = 30.0
LOG_TAIL_LINES = 200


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

    p = cmd("init", "create the index directory and index.json")
    p.add_argument("--parsed", action="append", required=True, metavar="ROOT",
                   help="a root containing <stem>.chandra directories at depth ≤ 3 (repeatable)")
    p.add_argument("--expected", type=_positive, help="number of papers believed parsed (count check)")
    p.add_argument("--sample", type=_positive, help="keep only this many papers (seeded): a pilot build")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--workers", type=_positive, help="worker processes (default: CPU count)")
    p.add_argument("--shard-papers", type=_positive, default=DEFAULT_SHARD_PAPERS, help="papers per shard")
    p = cmd("preflight", "check tools, versions, disk, filesystem; exit 2 when a required check fails")
    p.add_argument("--min-free-gb", type=float, help=f"default {MIN_FREE_GB_FULL:g} (full) or "
                                                     f"{MIN_FREE_GB_SAMPLE:g} (sample)")
    p = cmd("run", "run one stage (resumable; --redo starts it over)")
    p.add_argument("stage")
    p.add_argument("--redo", action="store_true", help="delete this stage's outputs and manifest first")
    p.add_argument("--force", action="store_true", help="run although a needed stage has not passed")
    cmd("status", "every stage: status, gate, shard progress, seconds")
    p = cmd("gate", "GO when every registered stage passed, else NO-GO (exit 1)")
    p.add_argument("which", choices=["pilot"])
    p = cmd("report", "all stage reports as one JSON object; --tar writes reports-<build_id>.tar.gz")
    p.add_argument("--tar", action="store_true")
    p = cmd("verify", "re-hash a stage's shards against its manifest")
    p.add_argument("--stage", required=True)
    return ap


# --- init ---------------------------------------------------------------------------------------

def _init(a) -> int:
    L = Layout(a.index)
    cfg = new_config(parsed_roots=a.parsed, expected_papers=a.expected, sample=a.sample, seed=a.seed,
                     shard_papers=a.shard_papers, workers=a.workers)
    if L.config.exists():
        try:
            old = read_config(L.root)
        except ValueError as e:
            return _fail("usage", str(e), EXIT_USAGE)
        diff = config_diff(old, cfg)
        if diff:
            for k, v in diff.items():
                _say(f"differs: {k}: existing {json.dumps(v['existing'])}, given {json.dumps(v['given'])}")
            return _fail("config_differs", f"{L.config} exists with other values; use a new --index directory",
                         EXIT_USAGE, diff=diff)
        _say(f"ok: {L.config} exists with the same values (nothing changed)")
        _print({"index": str(L.root), "created": False, "config": old})
        return EXIT_OK
    L.ensure()
    write_json_atomic(L.config, cfg)
    _say(f"ok: wrote {L.config} (build {cfg['build_id']})")
    _print({"index": str(L.root), "created": True, "config": cfg})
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


def preflight(root: Path, cfg: dict, min_free_gb: float | None = None) -> list[dict]:
    """``[{name, ok, required, detail}]``; informational checks have ``required: False``."""
    out: list[dict] = []

    def add(name, ok, detail, required=True):
        out.append({"name": name, "ok": bool(ok), "required": required, "detail": detail})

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
    idx_dev = None
    try:
        idx_dev = os.stat(root).st_dev
    except OSError:
        pass
    for r in cfg.get("parsed_roots") or []:
        p = Path(r)
        ok = p.is_dir() and os.access(p, os.R_OK | os.X_OK)
        add(f"parsed_root {r}", ok, "exists, readable" if ok else "missing or not readable")
        if ok and idx_dev is not None:
            same = os.stat(p).st_dev == idx_dev
            add(f"same_filesystem {r}", True, "yes: bundles use hard links" if same else
                "no: bundles use symbolic links (the parse output must stay where it is)", required=False)
    try:
        probe = root / f".preflight.tmp-{os.getpid()}"
        probe.write_bytes(b"x")
        probe.unlink()
        add("index_writable", True, str(root))
    except OSError as e:
        add("index_writable", False, f"{root}: {e}")
    need = min_free_gb if min_free_gb is not None else (MIN_FREE_GB_SAMPLE if cfg.get("sample") else MIN_FREE_GB_FULL)
    try:
        free = shutil.disk_usage(root).free / 1e9
        add("free_space", free >= need, f"{free:.1f} GB free under the index (need ≥ {need:g} GB)")
    except OSError as e:
        add("free_space", False, f"cannot read: {e}")
    add("cpu_count", True, str(os.cpu_count()), required=False)
    ram = _ram_bytes()
    add("ram", True, f"{ram / 2**30:.1f} GiB" if ram else "unknown", required=False)
    g = _gpu_count()
    add("gpus", True, "nvidia-smi not found" if g is None else f"{g} (nvidia-smi -L)", required=False)
    return out


def _preflight(a) -> int:
    L = Layout(a.index)
    try:
        cfg = read_config(L.root)
    except FileNotFoundError:
        return _fail("not_found", f"no index.json in {L.root}; run init first", EXIT_NOT_FOUND)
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

def _run(a) -> int:
    code, report = run_stage(Layout(a.index), a.stage, redo=a.redo, force=a.force)
    _print(report)
    _say(f"gate: {report['gate']}")
    for c in report["checks"]:
        _say(f"  {Check(c['name'], c['value'], c['threshold'], c['op']).line()}")
    _say(f"next: {report['next']}")
    return code


def _status(a) -> int:
    L = Layout(a.index)
    try:
        cfg = read_config(L.root)
    except FileNotFoundError:
        return _fail("not_found", f"no index.json in {L.root}", EXIT_NOT_FOUND)
    rows = []
    for s in registry():
        man = load_manifest(L, s.name)
        shards = (man or {}).get("shards") or {}
        done = sum(1 for v in shards.values() if v.get("status") == "done")
        row = {"stage": s.name, "order": s.order, "needs": list(s.needs),
               "status": (man or {}).get("status", "not run"), "gate": (man or {}).get("gate"),
               "shards_done": done, "shards_total": (man or {}).get("shards_total"),
               "seconds": (man or {}).get("seconds"), "ended": (man or {}).get("ended")}
        rows.append(row)
        _say(f"{s.name:12} {row['status']:8} gate {row['gate'] or '-':5} shards {done}/{row['shards_total'] or '?'} "
             f"seconds {row['seconds'] if row['seconds'] is not None else '-'}")
    lock = None
    try:
        lock = json.loads(L.lock.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    _print({"index": str(L.root), "build_id": cfg.get("build_id"), "lock": lock, "stages": rows})
    return EXIT_OK


def _gate(a) -> int:
    L = Layout(a.index)
    try:
        cfg = read_config(L.root)
    except FileNotFoundError:
        return _fail("not_found", f"no index.json in {L.root}", EXIT_NOT_FOUND)
    failing = []
    for s in registry():
        man = load_manifest(L, s.name)
        if manifest_passes(man):
            continue
        item = {"stage": s.name, "status": (man or {}).get("status", "not run"), "gate": (man or {}).get("gate")}
        try:
            rep = json.loads(L.report_json(s.name).read_text(encoding="utf-8"))
            item["failed_checks"] = [c for c in rep.get("checks") or [] if not c.get("ok")]
        except (OSError, ValueError):
            item["failed_checks"] = []
        failing.append(item)
    decision = "NO-GO" if failing else "GO"
    for f in failing:
        _say(f"{f['stage']}: {f['status']}, gate {f['gate']}; "
             + "; ".join(Check(c["name"], c["value"], c["threshold"], c["op"]).line() for c in f["failed_checks"]))
    _say(decision)
    _print({"gate": a.which, "decision": decision, "build_id": cfg.get("build_id"),
            "stages": [s.name for s in registry()], "failing": failing})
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
    try:
        cfg = read_config(L.root)
    except FileNotFoundError:
        return _fail("not_found", f"no index.json in {L.root}", EXIT_NOT_FOUND)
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
    res = verify_stage(Layout(a.index), a.stage)
    _say(f"{a.stage}: {res['shards_ok']} shards ok, {len(res['shards_bad'])} differ")
    _print(res)
    return EXIT_OK if not res["shards_bad"] else EXIT_GATE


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
        return _verify(a)
    except StageError as e:
        return _fail(e.code, str(e), e.exit_code, **e.extra)
    except (OSError, ValueError) as e:
        return _fail("error", f"{type(e).__name__}: {e}", EXIT_GATE)
