"""Stage framework: registry, manifests, the build lock, temporary-file cleanup, reports, exit codes.

A stage is a module ``paperparse_ext.index.stage_<name>`` exposing ``STAGE`` (usually a ``Stage``
subclass instance) with ``name``, ``order``, ``needs``, ``run(ctx) -> StageResult`` and
``checks(ctx) -> [Check]`` (``ctx.result`` holds what ``run`` returned). ``run_stage`` wraps it:

1. take ``$PP_INDEX/.lock`` (a live holder → exit 4; a dead holder's lock is taken over);
2. remove temporary files (``.<name>.tmp-<pid>``) left by dead runs;
3. refuse (exit 2) when a stage in ``needs`` has no passing manifest, unless ``force``;
4. hash the inputs (named ``index.json`` keys + the shards of the input manifests) and the code;
   a finished manifest with other hashes stops the stage with "inputs changed; run with --redo";
   ``redo`` deletes the stage's outputs and manifest first;
5. run (the stage records each finished shard; a second run does only what is missing);
6. evaluate the checks, write ``reports/<stage>.{json,md}`` and the manifest; exit 0 pass, 1 fail.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import pkgutil
import re
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from .layout import Layout, dumps_line, read_config, write_json_atomic, write_text_atomic

__all__ = ["EXIT_OK", "EXIT_GATE", "EXIT_USAGE", "EXIT_NOT_FOUND", "EXIT_LOCKED", "EXIT_SERVICE", "Check",
           "StageResult", "StageError", "Locked", "Lock", "Context", "Stage", "registry", "run_stage",
           "load_manifest", "manifest_passes", "cleanup_tmp", "file_sha256", "code_sha256", "verify_stage",
           "parallel", "percentiles", "now"]

EXIT_OK, EXIT_GATE, EXIT_USAGE, EXIT_NOT_FOUND, EXIT_LOCKED, EXIT_SERVICE = 0, 1, 2, 3, 4, 5
REDO_MESSAGE = "inputs changed; run with --redo"
_OPS = {">=": "≥", "<=": "≤", "==": "="}
_TMP_RE = re.compile(r"^\..+\.tmp-(\d+)$")
MD_EXAMPLES = 50


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def code_sha256(paths) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).name.encode() + b"\0" + file_sha256(Path(p)).encode() + b"\n")
    return h.hexdigest()


def percentiles(values: list[int | float], qs=(50, 90, 99)) -> dict:
    """Nearest-rank percentiles plus mean and max (deterministic, no interpolation)."""
    if not values:
        return {"mean": 0.0, **{f"p{q}": 0 for q in qs}, "max": 0}
    s = sorted(values)
    out = {"mean": round(sum(s) / len(s), 3)}
    for q in qs:
        k = max(1, -(-q * len(s) // 100))  # ceil(q/100 * n), at least 1
        out[f"p{q}"] = s[k - 1]
    out["max"] = s[-1]
    return out


# --- results and checks -------------------------------------------------------------------------

@dataclass
class Check:
    name: str
    value: float | int | None
    threshold: float | int
    op: str  # ">=", "<=", "=="
    ok: bool = False

    def __post_init__(self):
        if self.op not in _OPS:
            raise ValueError(f"unknown check operator {self.op!r}")
        v = self.value
        if v is None:
            self.ok = False
        elif self.op == ">=":
            self.ok = v >= self.threshold
        elif self.op == "<=":
            self.ok = v <= self.threshold
        else:
            self.ok = v == self.threshold

    def as_dict(self) -> dict:
        return {"name": self.name, "value": self.value, "threshold": self.threshold, "op": self.op, "ok": self.ok}

    def line(self) -> str:
        return f"{self.name} {_OPS[self.op]} {_fmt(self.threshold)}: {'ok' if self.ok else 'FAIL'} " \
               f"(value {_fmt(self.value)})"


@dataclass
class StageResult:
    numbers: dict = field(default_factory=dict)
    examples: list = field(default_factory=list)
    summary: str = ""
    params: dict = field(default_factory=dict)
    errors_file: str | None = None


class StageError(Exception):
    def __init__(self, code: str, message: str, exit_code: int = EXIT_USAGE, **extra):
        super().__init__(message)
        self.code, self.exit_code, self.extra = code, exit_code, extra


class Locked(StageError):
    def __init__(self, info: dict, path: Path):
        super().__init__("locked", f"another run holds {path}: {json.dumps(info, sort_keys=True)}", EXIT_LOCKED,
                         lock=info)


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".") if v == v else "nan"
    return "—" if v is None else str(v)


# --- lock and temporary files -------------------------------------------------------------------

def pid_alive(pid) -> bool:
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class Lock:
    """``$PP_INDEX/.lock`` created with O_CREAT|O_EXCL; content ``{pid, stage, since}``."""

    def __init__(self, layout: Layout, stage: str):
        self.path = layout.lock
        self.stage = stage
        self.held = False

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(5):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                info = self.read()
                if info is None:  # being written right now, or garbage
                    try:
                        age = time.time() - self.path.stat().st_mtime
                    except FileNotFoundError:
                        continue
                    if age < 5:
                        raise Locked({"pid": None, "stage": None, "since": None}, self.path)
                elif pid_alive(info.get("pid")):
                    raise Locked(info, self.path)
                try:  # stale: its process is gone
                    self.path.unlink()
                except FileNotFoundError:
                    pass
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(json.dumps({"pid": os.getpid(), "stage": self.stage, "since": now()}, sort_keys=True))
            self.held = True
            return
        raise Locked(self.read() or {}, self.path)

    def read(self) -> dict | None:
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return d if isinstance(d, dict) else None

    def release(self) -> None:
        if not self.held:
            return
        info = self.read()
        if info is not None and info.get("pid") == os.getpid():
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
        self.held = False

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


def cleanup_tmp(layout: Layout) -> int:
    """Remove ``.<name>.tmp-<pid>`` files and directories of dead processes in the index directory
    and in its immediate subdirectories. Returns how many were removed."""
    removed = 0
    if not layout.root.is_dir():
        return 0
    dirs = [layout.root] + sorted(p for p in layout.root.iterdir() if p.is_dir() and not p.is_symlink())
    for d in dirs:
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        for e in entries:
            m = _TMP_RE.match(e.name)
            if not m or pid_alive(int(m.group(1))):
                continue
            p = Path(e.path)
            if e.is_dir(follow_symlinks=False):
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)
            removed += 1
    return removed


# --- manifests ----------------------------------------------------------------------------------

def load_manifest(layout: Layout, stage: str) -> dict | None:
    try:
        d = json.loads(layout.manifest(stage).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def manifest_passes(man: dict | None) -> bool:
    return bool(man) and man.get("status") == "done" and man.get("gate") == "pass"


# --- context and stage base ---------------------------------------------------------------------

class Context:
    def __init__(self, layout: Layout, cfg: dict, stage: "Stage", manifest: dict):
        self.layout = layout
        self.cfg = cfg
        self.stage = stage
        self.manifest = manifest
        self.result: StageResult | None = None
        self.workers = max(1, int(cfg.get("workers") or 1))

    @property
    def root(self) -> Path:
        return self.layout.root

    def log(self, msg: str) -> None:
        line = f"{now()} [{self.stage.name}] {msg}"
        print(line, file=sys.stderr, flush=True)
        self.layout.logs.mkdir(parents=True, exist_ok=True)
        with open(self.layout.log(self.stage.name), "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def save(self) -> None:
        write_json_atomic(self.layout.manifest(self.stage.name), self.manifest)

    def shard(self, name: str) -> dict | None:
        s = (self.manifest.get("shards") or {}).get(name)
        return s if s and s.get("status") == "done" else None

    def record_shard(self, name: str, sha256: str, n: int) -> None:
        self.manifest.setdefault("shards", {})[name] = {"status": "done", "sha256": sha256, "n": n}
        self.save()

    def set_shards_total(self, n: int) -> None:
        self.manifest["shards_total"] = n
        self.save()


class Stage:
    """Base class; a stage module sets ``STAGE = MyStage()``."""

    name = ""
    order = 0
    needs: list[str] = []
    config_keys: tuple[str, ...] = ()  # index.json keys that change this stage's output

    def code_files(self) -> list[Path]:
        return [Path(sys.modules[type(self).__module__].__file__)]

    def outputs(self, ctx: Context) -> list[Path]:
        """Files and directories ``--redo`` deletes (the manifest and report are added by the framework)."""
        return []

    def inputs(self, ctx: Context) -> dict:
        ins = {"config": {k: ctx.cfg.get(k) for k in self.config_keys}, "needs": {}}
        for n in self.needs:
            man = load_manifest(ctx.layout, n) or {}
            ins["needs"][n] = {k: {"sha256": v.get("sha256"), "n": v.get("n")}
                               for k, v in sorted((man.get("shards") or {}).items())}
        return ins

    def shard_sha256(self, ctx: Context, name: str) -> str | None:
        p = ctx.root / name
        return file_sha256(p) if p.is_file() else None

    def run(self, ctx: Context) -> StageResult:  # pragma: no cover - abstract
        raise NotImplementedError

    def checks(self, ctx: Context) -> list[Check]:
        return []

    def next_text(self, ctx: Context, gate: str) -> str:
        if gate != "pass":
            return "stop and send the report: scripts/paperparse-index report --tar --index DIR"
        later = [s.name for s in registry() if s.order > self.order]
        return f"continue: scripts/paperparse-index run {later[0]} --index DIR" if later else "all stages done"


_REGISTRY: list | None = None


def registry(reload: bool = False) -> list:
    """Every ``STAGE`` of the ``stage_*`` modules of this package, sorted by ``order``."""
    global _REGISTRY
    if _REGISTRY is not None and not reload:
        return _REGISTRY
    pkg = sys.modules[__package__]
    out = []
    for m in sorted(pkgutil.iter_modules(pkg.__path__), key=lambda m: m.name):
        if m.name.startswith("stage_"):
            mod = importlib.import_module(f"{__package__}.{m.name}")
            st = getattr(mod, "STAGE", None)
            if st is not None:
                out.append(st)
    _REGISTRY = sorted(out, key=lambda s: (s.order, s.name))
    return _REGISTRY


def get_stage(name: str):
    for s in registry():
        if s.name == name:
            return s
    raise StageError("usage", f"unknown stage {name!r}; known: {[s.name for s in registry()]}", EXIT_USAGE)


# --- running ------------------------------------------------------------------------------------

def _hash(obj) -> str:
    return hashlib.sha256(dumps_line(obj).encode("utf-8")).hexdigest()


def _remove(p: Path) -> None:
    if p.is_symlink() or p.is_file():
        p.unlink(missing_ok=True)
    elif p.is_dir():
        shutil.rmtree(p)


def run_stage(layout: Layout, name: str, *, redo: bool = False, force: bool = False) -> tuple[int, dict]:
    """Run one stage under the lock. Returns ``(exit code, report or error object)``."""
    stage = get_stage(name)
    try:
        cfg = read_config(layout.root)
    except FileNotFoundError:
        raise StageError("not_found", f"no index.json in {layout.root}; run init first", EXIT_NOT_FOUND)
    lock = Lock(layout, stage.name)
    lock.acquire()
    t0 = time.monotonic()
    ctx = None
    try:
        layout.ensure()
        cleanup_tmp(layout)
        missing = [n for n in stage.needs if not manifest_passes(load_manifest(layout, n))]
        if missing and not force:
            raise StageError("needs", f"stage {stage.name} needs a passing {', '.join(missing)} first "
                                      f"(or --force)", EXIT_USAGE, missing=missing)
        ctx = Context(layout, cfg, stage, {})
        inputs_sha = _hash(stage.inputs(ctx))
        code_sha = code_sha256(stage.code_files())
        old = load_manifest(layout, stage.name)
        if redo:
            for p in stage.outputs(ctx) + [layout.manifest(stage.name), layout.report_json(stage.name),
                                           layout.report_md(stage.name)]:
                _remove(p)
            old = None
        elif old and (old.get("inputs_sha256") != inputs_sha or old.get("code_sha256") != code_sha):
            if old.get("status") == "done" or old.get("shards"):
                which = [k for k, v in (("inputs", old.get("inputs_sha256") != inputs_sha),
                                        ("code", old.get("code_sha256") != code_sha)) if v]
                raise StageError("inputs_changed", REDO_MESSAGE, EXIT_USAGE, changed=which)
            old = None
        man = {"stage": stage.name, "inputs_sha256": inputs_sha, "code_sha256": code_sha, "started": now(),
               "ended": None, "status": "running", "shards": dict((old or {}).get("shards") or {}),
               "errors_file": (old or {}).get("errors_file")}
        if old and "shards_total" in old:
            man["shards_total"] = old["shards_total"]
        ctx.manifest = man
        ctx.save()
        ctx.log(f"start (git {cfg.get('git_commit') or '-'}, workers {ctx.workers})")
        try:
            ctx.result = stage.run(ctx) or StageResult()
            checks = stage.checks(ctx)
        except Exception as e:
            man["status"] = "failed"
            man["ended"] = now()
            man["error"] = f"{type(e).__name__}: {e}"
            ctx.save()
            ctx.log("failed: " + "".join(traceback.format_exception(e)).rstrip())
            raise StageError("stage_failed", f"stage {stage.name} failed: {type(e).__name__}: {e}; "
                                             f"fix the cause and rerun the same command", EXIT_GATE) from e
        gate = "pass" if all(c.ok for c in checks) else "fail"
        seconds = round(time.monotonic() - t0, 3)
        man.update(status="done", gate=gate, ended=now(), seconds=seconds, errors_file=ctx.result.errors_file)
        ctx.save()
        report = {"stage": stage.name, "build_id": cfg.get("build_id"), "gate": gate,
                  "checks": [c.as_dict() for c in checks], "numbers": ctx.result.numbers,
                  "params": ctx.result.params, "seconds": seconds, "next": stage.next_text(ctx, gate)}
        write_report(layout, report, checks, ctx.result)
        ctx.log(f"gate {gate} in {seconds} s")
        return (EXIT_OK if gate == "pass" else EXIT_GATE), report
    finally:
        lock.release()


# --- reports ------------------------------------------------------------------------------------

def _flatten(d, prefix=""):
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            yield from _flatten(v, key + ".")
        else:
            yield key, v


def _cell(v) -> str:
    s = _fmt(v) if not isinstance(v, (list, dict)) else json.dumps(v, ensure_ascii=False, sort_keys=True)
    return s.replace("|", "\\|").replace("\n", " ")


def write_report(layout: Layout, report: dict, checks: list[Check], result: StageResult) -> None:
    write_json_atomic(layout.report_json(report["stage"]), report)
    lines = [f"# Stage `{report['stage']}` — build {report['build_id']}", "",
             f"gate: {report['gate']}", ""]
    if result.summary:
        lines += [result.summary, ""]
    lines += ["## Checks", ""]
    lines += [f"- {c.line()}" for c in checks] or ["- (no checks)"]
    lines += ["", "| check | op | threshold | value | ok |", "|---|---|---|---|---|"]
    lines += [f"| {c.name} | {_OPS[c.op]} | {_fmt(c.threshold)} | {_fmt(c.value)} | {'ok' if c.ok else 'FAIL'} |"
              for c in checks]
    lines += ["", "## Numbers", "", "| name | value |", "|---|---|"]
    lines += [f"| {k} | {_cell(v)} |" for k, v in _flatten(report["numbers"])]
    if report.get("params"):
        lines += ["", "## Parameters", "", "| name | value |", "|---|---|"]
        lines += [f"| {k} | {_cell(v)} |" for k, v in _flatten(report["params"])]
    ex = result.examples[:MD_EXAMPLES]
    if ex:
        cols = list(dict.fromkeys(k for r in ex for k in r))
        lines += ["", f"## Examples ({len(ex)} of {len(result.examples)})", "",
                  "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join(_cell(r.get(c)) for c in cols) + " |" for r in ex]
    lines += ["", f"seconds: {report['seconds']}", "", f"next: {report['next']}", ""]
    write_text_atomic(layout.report_md(report["stage"]), "\n".join(lines))


# --- verify -------------------------------------------------------------------------------------

def verify_stage(layout: Layout, name: str) -> dict:
    stage = get_stage(name)
    man = load_manifest(layout, name)
    if man is None:
        raise StageError("not_found", f"no manifest for stage {name}", EXIT_NOT_FOUND)
    ctx = Context(layout, read_config(layout.root), stage, man)
    bad, ok = [], 0
    for shard, info in sorted((man.get("shards") or {}).items()):
        got = stage.shard_sha256(ctx, shard)
        if got != info.get("sha256"):
            bad.append({"shard": shard, "expected": info.get("sha256"), "found": got})
        else:
            ok += 1
    return {"stage": name, "shards_ok": ok, "shards_bad": bad, "status": man.get("status")}


# --- process pool -------------------------------------------------------------------------------

def parallel(fn, items: list, workers: int):
    """Yield ``(item, result)`` as each finishes. ``workers <= 1`` runs in this process in order
    (deterministic, and what tests use). An exception in ``fn`` propagates after the running
    tasks are allowed to finish (their results are yielded first)."""
    if workers <= 1 or len(items) <= 1:
        for it in items:
            yield it, fn(it)
        return
    err = None
    with ProcessPoolExecutor(max_workers=min(workers, len(items))) as ex:
        futs = {ex.submit(fn, it): it for it in items}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001 - re-raised below
                if err is None:
                    err = e
                    for g in futs:
                        g.cancel()
                continue
            yield futs[f], r
    if err is not None:
        raise err
