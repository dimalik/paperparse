"""Stage framework: registry, manifests, the build lock, temporary-file cleanup, reports, exit codes.

A stage is a module ``paperparse_ext.index.stage_<name>`` that declares, as plain literals at module
level, ``NAME = "<name>"``, ``ORDER = <int>`` and ``NEEDS = [<stage names>]``, and exposes ``STAGE``
(usually a ``Stage`` subclass instance) with ``run(ctx) -> StageResult`` and ``checks(ctx) -> [Check]``
(``ctx.result`` holds what ``run`` returned). The registry reads the three literals from the source
without importing the module, so a stage with heavy imports cannot break ``status`` or ``gate``;
the module is imported only when it is run, verified or hashed.

A stage that is run once per configuration (``embed``: per model, text form and chunk variant)
also declares ``INSTANCES = True``: it has no manifest of its own; ``Stage.instance(options, cfg)``
returns the copy for one configuration, named ``<stage>.<key>`` (``state/<stage>.<key>.json``,
which records the options under ``instance``). Such a stage passes (for ``gate``, ``status`` and
the stages that need it) when it has at least one instance, every instance passes and is current,
and every instance ``index.json`` requires (``Stage.required_instances``) exists.

``run_stage`` wraps a stage:

1. take ``$PP_INDEX/.lock`` (``flock``, held for the whole run; a live holder → exit 4; a dead
   holder's lock is released by the kernel, so it is taken over);
2. remove temporary files (``.<name>.tmp-<pid>``) left by dead runs;
3. every stage it needs, transitively, must have a passing manifest **that is current** (its inputs
   and code hashes recomputed now equal the recorded ones); otherwise exit 2, unless ``force``;
4. hash the inputs (named ``index.json`` keys + the shards of the input manifests) and the code;
   a finished manifest with other hashes stops the stage with "inputs changed; run with --redo";
   ``redo`` deletes the stage's outputs and manifest first;
5. run (the stage records each finished shard; a second run does only what is missing);
6. evaluate the checks, write ``reports/<stage>.{json,md}`` and the manifest; exit 0 pass, 1 fail.
   The gate is computed over blocking checks; a failed ``advisory`` check is a warning (``WARN``,
   ``warnings`` in the manifest and report): gate pass, exit 0, and later stages may run.
"""

from __future__ import annotations

import ast
import errno
import hashlib
import importlib
import json
import os
import pkgutil
import re
import shlex
import shutil
import socket
import sys
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from pathlib import Path

from . import layout as _layout
from .layout import Layout, dumps_line, git_commit, read_config, write_json_atomic, write_text_atomic

try:
    import fcntl
except ImportError:  # pragma: no cover - not Linux / macOS
    fcntl = None

__all__ = ["EXIT_OK", "EXIT_GATE", "EXIT_USAGE", "EXIT_NOT_FOUND", "EXIT_LOCKED", "EXIT_SERVICE", "Check",
           "StageResult", "StageError", "Locked", "Lock", "Context", "Stage", "StageInfo", "registry",
           "get_stage", "variant_names", "run_stage", "upstream",
           "load_config", "load_manifest", "manifest_passes", "stage_current",
           "lock_holder", "cleanup_tmp", "file_sha256", "code_sha256", "stage_code_sha256", "verify_stage",
           "parallel", "WorkerDied", "registry_errors", "instance_names", "stage_passes", "load_stage", "instance_warnings",
           "percentiles", "now"]

EXIT_OK, EXIT_GATE, EXIT_USAGE, EXIT_NOT_FOUND, EXIT_LOCKED, EXIT_SERVICE = 0, 1, 2, 3, 4, 5
REDO_MESSAGE = "inputs changed; run with --redo"
WORKER_DIED_MESSAGE = "a worker died, probably out of memory; lower --workers"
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
    """One check. An ``advisory`` check is reported (``WARN`` when it fails) but does not decide the
    gate: the gate is computed over blocking checks only. A ``str`` value is a note that the quantity
    could not be measured (e.g. ``"not measured (0 entries)"``): an advisory check passes with it, a
    blocking check fails."""
    name: str
    value: float | int | str | None
    threshold: float | int
    op: str  # ">=", "<=", "=="
    ok: bool = False
    advisory: bool = False

    def __post_init__(self):
        if self.op not in _OPS:
            raise ValueError(f"unknown check operator {self.op!r}")
        v = self.value
        if v is None:
            self.ok = False
        elif isinstance(v, str):
            self.ok = self.advisory
        elif self.op == ">=":
            self.ok = v >= self.threshold
        elif self.op == "<=":
            self.ok = v <= self.threshold
        else:
            self.ok = v == self.threshold

    def as_dict(self) -> dict:
        return {"name": self.name, "value": self.value, "threshold": self.threshold, "op": self.op, "ok": self.ok,
                "advisory": self.advisory}

    @property
    def verdict(self) -> str:
        return "ok" if self.ok else ("WARN" if self.advisory else "FAIL")

    def line(self) -> str:
        return f"{self.name} {_OPS[self.op]} {_fmt(self.threshold)}: {self.verdict} (value {_fmt(self.value)})"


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


class WorkerDied(RuntimeError):
    pass


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".") if v == v else "nan"
    return "—" if v is None else str(v)


def load_config(layout: Layout) -> dict:
    """``index.json``; missing → StageError exit 3, unreadable or foreign → exit 2."""
    try:
        return read_config(layout.root)
    except FileNotFoundError:
        raise StageError("not_found", f"no index.json in {layout.root}; run init first", EXIT_NOT_FOUND)
    except (ValueError, OSError) as e:
        raise StageError("bad_config", f"{layout.config} is unreadable or corrupt ({type(e).__name__}: {e}); "
                                       f"restore it or start a new index directory", EXIT_USAGE)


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
    try:  # a zombie is dead for our purposes
        with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as f:
            if f.read().rsplit(")", 1)[-1].split()[0] == "Z":
                return False
    except (OSError, IndexError):
        pass
    return True


class Lock:
    """``$PP_INDEX/.lock``: an exclusive ``flock`` on an open descriptor, held for the whole run and
    released by the kernel when the process dies. The JSON content ``{pid, host, stage, since}`` is
    information only."""

    def __init__(self, layout: Layout, stage: str):
        self.path = layout.lock
        self.stage = stage
        self.fd: int | None = None

    @property
    def held(self) -> bool:
        return self.fd is not None

    def acquire(self) -> None:
        if fcntl is None:  # pragma: no cover
            raise StageError("usage", "file locking (fcntl) is not available on this system", EXIT_USAGE)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(20):
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as e:
                os.close(fd)
                if e.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                    raise Locked(self.read() or {}, self.path)
                raise
            try:  # the file we locked must still be the one at the path (a releaser may have unlinked it)
                same = os.fstat(fd).st_ino == os.stat(self.path).st_ino
            except FileNotFoundError:
                same = False
            if not same:
                os.close(fd)
                continue
            info = {"pid": os.getpid(), "host": socket.gethostname(), "stage": self.stage, "since": now()}
            os.ftruncate(fd, 0)
            os.pwrite(fd, json.dumps(info, sort_keys=True).encode(), 0)
            self.fd = fd
            return
        raise Locked(self.read() or {}, self.path)

    def read(self) -> dict | None:
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return d if isinstance(d, dict) else None

    def release(self) -> None:
        if self.fd is None:
            return
        try:
            self.path.unlink()  # while still holding the lock; acquirers re-check the inode
        except FileNotFoundError:
            pass
        os.close(self.fd)
        self.fd = None

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


def lock_holder(layout: Layout) -> dict | None:
    """The lock's information when a live process on this host holds it, else None (no probing
    ``flock``, so asking never disturbs a run that is starting)."""
    try:
        info = json.loads(layout.lock.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(info, dict):
        return None
    if info.get("host") not in (None, socket.gethostname()):
        return info  # another host: cannot tell, assume live
    return info if pid_alive(info.get("pid")) else None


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
    def __init__(self, layout: Layout, cfg: dict, stage: "Stage", manifest: dict, *, workers: int | None = None,
                 previous: dict | None = None, options: dict | None = None):
        self.layout = layout
        self.options = dict(options or {})  # stage-specific command-line options (``Stage.options``)
        self.cfg = cfg
        self.stage = stage
        self.manifest = manifest
        self.previous = previous  # the manifest found at start (None after --redo or for a fresh stage)
        self.result: StageResult | None = None
        self.workers = max(1, int(workers or cfg.get("workers") or 1))

    @property
    def root(self) -> Path:
        return self.layout.root

    def gate(self, name: str, default: float | int) -> float | int:
        """A check threshold: ``index.json: gates.<name>`` when set, else the stage's default."""
        v = (self.cfg.get("gates") or {}).get(name)
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) else default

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
    """Base class; a stage module sets ``NAME``, ``ORDER``, ``NEEDS`` and ``STAGE = MyStage()``."""

    name = ""
    order = 0
    needs: list[str] = []
    config_keys: tuple[str, ...] = ()  # index.json keys that change this stage's output
    # Names of the format-version constants in ``layout`` this stage's output bytes depend on
    # (shared modules are versioned by hand there, not hashed as whole files).
    formats: tuple[str, ...] = ()
    # Names of the stage-specific ``run`` options it accepts (e.g. ``snapshot``); others are refused.
    options: tuple[str, ...] = ()

    def validate_options(self, options: dict, cfg: dict) -> None:
        """Raise ``StageError`` for option values this stage refuses; called before the lock is taken
        and before the manifest is set to ``running``."""

    def preflight(self, layout: Layout, cfg: dict, options: dict) -> None:
        """Raise ``StageError`` to refuse a run because of the index's state; called under the lock after
        the upstream checks and before ``--redo`` deletes anything, so a refused run leaves the previous
        manifest and outputs as they were. Default: nothing."""

    variant_of: str | None = None  # the registered stage a variant instance belongs to

    instance_options: dict | None = None  # an instance's identifying options (recorded in its manifest)

    def instance(self, options: dict, cfg: dict) -> "Stage":
        """The copy of this stage that ``run`` with these options builds (``INSTANCES`` stages:
        named ``<stage>.<key>``, ``variant_of`` = this stage). Default: the stage itself."""
        return self

    def required_instances(self, cfg: dict) -> list[str]:
        """Instance names ``index.json`` requires (``INSTANCES`` stages; e.g. ``embedders``)."""
        return []

    def gate_role(self, cfg: dict) -> str:
        """How ``gate pilot`` treats this stage: ``required`` (must pass and be current), ``ran`` (must
        have run to the end and be current; a failed gate is a warning — design §2.4, S10–S14) or
        ``optional`` (not run: nothing; failed or stale: a warning)."""
        return "required"

    def config_needs(self, cfg: dict) -> list[str]:
        """Stages needed only under some ``index.json`` settings, beyond the ``NEEDS`` literal (e.g.
        ``chunk`` needs ``refs`` when ``rich.cite_context`` is on). ``run_stage`` checks them and their
        ancestors like ``NEEDS``; the stage hashes their shards in ``inputs``."""
        return []

    def with_variant(self, variant: str, cfg: dict) -> "Stage":
        """``run <stage> --variant NAME``: a copy of this stage that builds the variant, named
        ``<stage>.<NAME>`` (own manifest, report, log; ``variant_of`` = this stage). Stages without
        variants refuse (exit 2)."""
        raise StageError("usage", f"stage {self.name} has no variants", EXIT_USAGE)

    def code_files(self) -> list[Path]:
        """Files hashed whole: the stage's own module (stages may add e.g. ``corpus/chunker.py``)."""
        return [Path(sys.modules[type(self).__module__].__file__)]

    def format_versions(self) -> dict:
        return {n: getattr(_layout, n) for n in sorted(self.formats)}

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

    def shard_sha256_all(self, ctx: Context, names: list[str]) -> dict[str, str | None]:
        return {n: self.shard_sha256(ctx, n) for n in names}

    def run(self, ctx: Context) -> StageResult:  # pragma: no cover - abstract
        raise NotImplementedError

    def checks(self, ctx: Context) -> list[Check]:
        return []

    def next_text(self, ctx: Context, gate: str) -> str:
        idx = shlex.quote(str(ctx.root))
        if gate != "pass":
            return f"stop and send the report: scripts/paperparse-index report --tar --index {idx}"
        later = [s.name for s in registry() if s.order > self.order]
        return f"continue: scripts/paperparse-index run {later[0]} --index {idx}" if later else "all stages done"


# --- registry (lazy) ----------------------------------------------------------------------------

@dataclass
class StageInfo:
    name: str
    order: int
    needs: list
    module: str
    instances: bool = False  # ``INSTANCES = True``: run per configuration, no manifest of its own

    def load(self) -> Stage:
        mod = importlib.import_module(f"{__package__}.{self.module}")
        return mod.STAGE


def _literal(tree: ast.Module, name: str):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            return ast.literal_eval(node.value)
    raise KeyError(name)


def _optional_literal(tree: ast.Module, name: str, default):
    try:
        return _literal(tree, name)
    except KeyError:
        return default


_REGISTRY: list | None = None
_REGISTRY_ERRORS: list[dict] = []


def registry_errors() -> list[dict]:
    """``[{module, error}]`` for every ``stage_*.py`` the last ``registry()`` load could not read."""
    registry()
    return list(_REGISTRY_ERRORS)


def registry(reload: bool = False) -> list[StageInfo]:
    """Every ``stage_*`` module of this package that declares ``NAME``/``ORDER``/``NEEDS``, sorted by
    ``ORDER``. Read from the sources; nothing is imported."""
    global _REGISTRY, _REGISTRY_ERRORS
    if _REGISTRY is not None and not reload:
        return _REGISTRY
    pkg = sys.modules[__package__]
    out, errors = [], []
    for m in sorted(pkgutil.iter_modules(pkg.__path__), key=lambda m: m.name):
        if not m.name.startswith("stage_"):
            continue
        path = Path(m.module_finder.path) / f"{m.name}.py"
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            out.append(StageInfo(str(_literal(tree, "NAME")), int(_literal(tree, "ORDER")),
                                 list(_literal(tree, "NEEDS")), m.name,
                                 bool(_optional_literal(tree, "INSTANCES", False))))
        except (OSError, SyntaxError, KeyError, ValueError, TypeError) as e:
            what = f"missing {e.args[0]}" if isinstance(e, KeyError) else f"{type(e).__name__}: {e}"
            errors.append({"module": m.name, "error": what})
            print(f"warning: cannot read stage module {m.name}.py ({what}); it counts as NO-GO",
                  file=sys.stderr, flush=True)
    _REGISTRY = sorted(out, key=lambda s: (s.order, s.name))
    _REGISTRY_ERRORS = errors
    return _REGISTRY


def get_info(name: str) -> StageInfo:
    for s in registry():
        if s.name == name:
            return s
    raise StageError("usage", f"unknown stage {name!r}; known: {[s.name for s in registry()]}", EXIT_USAGE)


def get_stage(name: str, cfg: dict | None = None) -> Stage:
    """A registered stage, or a variant ``<stage>.<NAME>`` of one (built from ``cfg``)."""
    if "." in name and name not in {s.name for s in registry()}:
        base, variant = name.split(".", 1)
        return get_info(base).load().with_variant(variant, cfg or {})
    return get_info(name).load()


def variant_names(layout: Layout, stage: str) -> list[str]:
    """``<stage>.<NAME>`` of every variant of ``stage`` that has a manifest, sorted."""
    return sorted(p.name[:-len(".json")] for p in layout.state.glob(f"{stage}.*.json")
                  if not p.name.startswith("."))


def _base_name(name: str) -> str:
    return name.split(".", 1)[0]


# Variants (``run <stage> --variant NAME``, built from ``index.json``) and instances (``INSTANCES``
# stages, rebuilt from the options their manifest recorded) share one naming rule, ``<stage>.<key>``,
# one manifest per name and one listing (``variant_names``).
instance_names = variant_names


def load_stage(layout: Layout, cfg: dict, name: str) -> Stage:
    """A registered stage, a variant ``<stage>.<NAME>`` (``with_variant``), or an instance
    ``<stage>.<key>`` of an ``INSTANCES`` stage rebuilt from the options its manifest recorded."""
    if any(s.name == name for s in registry()):
        return get_stage(name)
    base = _base_name(name)
    info = get_info(base)
    if not info.instances:
        return get_stage(name, cfg)
    man = load_manifest(layout, name)
    if man is None or not isinstance(man.get("instance"), dict):
        raise StageError("not_found", f"no manifest for stage {name}", EXIT_NOT_FOUND)
    st = info.load().instance(dict(man["instance"]), cfg)
    if st.name != name:
        raise StageError("bad_manifest", f"{layout.manifest(name)} describes {st.name}, not {name}", EXIT_USAGE)
    return st


def ancestors(name: str) -> list[str]:
    """Every stage ``name`` needs, transitively, in build order."""
    seen: set[str] = set()

    def walk(n):
        for p in get_info(n).needs:
            if p not in seen:
                seen.add(p)
                walk(p)

    walk(name)
    return [s.name for s in registry() if s.name in seen]


# --- currency -----------------------------------------------------------------------------------

def _hash(obj) -> str:
    return hashlib.sha256(dumps_line(obj).encode("utf-8")).hexdigest()


def stage_code_sha256(stage: Stage) -> str:
    """The stage's own files plus the format versions it declares."""
    return _hash({"files": code_sha256(stage.code_files()), "formats": stage.format_versions()})


def stage_hashes(layout: Layout, cfg: dict, stage: Stage) -> tuple[str, str]:
    ctx = Context(layout, cfg, stage, {})
    return _hash(stage.inputs(ctx)), stage_code_sha256(stage)


def _deciding_instances(layout: Layout, cfg: dict | None, name: str) -> tuple[list[str], list[str]]:
    """``(deciding, optional)``: with ``required_instances`` (e.g. ``index.json: embedders``) only
    those decide and every other instance is optional (a failure warns); without, every instance."""
    names = instance_names(layout, name)
    req = get_stage(name).required_instances(cfg) if cfg is not None else []
    if req:
        return list(req), [n for n in names if n not in req]
    return names, []


def instance_warnings(layout: Layout, cfg: dict, name: str) -> list[str]:
    """One line per optional instance that has not passed or is not current."""
    out = []
    for n in _deciding_instances(layout, cfg, name)[1]:
        try:
            ok, why = stage_current(layout, cfg, n)
        except StageError as e:
            ok, why = False, str(e)
        if not ok:
            out.append(f"{n} (not required by index.json): {why}")
    return out


def _instances_current(layout: Layout, cfg: dict, name: str) -> tuple[bool, str]:
    names = instance_names(layout, name)
    deciding, _ = _deciding_instances(layout, cfg, name)
    missing = [n for n in deciding if n not in names]
    if missing:
        return False, f"{name}: index.json requires {', '.join(missing)}, not run yet"
    if not deciding:
        return False, f"{name} has not run for any configuration"
    for n in deciding:
        ok, why = stage_current(layout, cfg, n)
        if not ok:
            return False, why
    return True, ""


def stage_passes(layout: Layout, name: str, cfg: dict | None = None) -> bool:
    """The manifest passes; for an ``INSTANCES`` stage: every deciding instance (``cfg`` given: the
    required ones when ``index.json`` names them) exists and passes."""
    info = next((s for s in registry() if s.name == name), None)
    if info is not None and info.instances:
        names = set(instance_names(layout, name))
        deciding, _ = _deciding_instances(layout, cfg, name)
        return bool(deciding) and all(n in names and manifest_passes(load_manifest(layout, n)) for n in deciding)
    return manifest_passes(load_manifest(layout, name))


def stage_current(layout: Layout, cfg: dict, name: str) -> tuple[bool, str]:
    """``(ok, why)``: the stage's manifest passes and its recorded hashes equal those computed now
    (an ``INSTANCES`` stage: every instance, see the module notes)."""
    info = next((s for s in registry() if s.name == name), None)
    if info is not None and info.instances:
        return _instances_current(layout, cfg, name)
    man = load_manifest(layout, name)
    if not manifest_passes(man):
        st = (man or {}).get("status", "not run")
        return False, f"{name} has not passed (status {st}, gate {(man or {}).get('gate')})"
    stage = load_stage(layout, cfg, name)
    ins, code = stage_hashes(layout, cfg, stage)
    if man.get("code_sha256") != code:
        return False, f"{name} is out of date with its code; run {name} --redo first"
    if man.get("inputs_sha256") != ins:
        src = ", ".join(stage.needs) if stage.needs else "index.json"
        return False, f"{name} is out of date with {src}; run {name} first"
    return True, ""


def upstream(cfg: dict, stage: Stage) -> list[str]:
    """Every stage ``stage`` needs, in build order: ``NEEDS`` transitively, closed over
    ``config_needs`` of the stage and of every stage reached (e.g. lex → chunk → refs when
    ``rich.cite_context`` is on)."""
    up: set[str] = set()
    todo = [*ancestors(stage.variant_of or stage.name), *stage.config_needs(cfg)]
    while todo:
        n = todo.pop()
        if n in up:
            continue
        up.add(n)
        todo += ancestors(n)
        todo += get_stage(n).config_needs(cfg)
    return [s.name for s in registry() if s.name in up]


def _check_upstream(layout: Layout, cfg: dict, stage: Stage) -> None:
    up = upstream(cfg, stage)
    missing = [n for n in up if not stage_passes(layout, n, cfg)]
    if missing:
        raise StageError("needs", f"stage {stage.name} needs a passing {', '.join(missing)} first (or --force)",
                         EXIT_USAGE, missing=missing)
    for n in up:
        ok, why = stage_current(layout, cfg, n)
        if not ok:
            raise StageError("stale", why, EXIT_USAGE, stale=n)


# --- running ------------------------------------------------------------------------------------

def _remove(p: Path) -> None:
    if p.is_symlink() or p.is_file():
        p.unlink(missing_ok=True)
    elif p.is_dir():
        shutil.rmtree(p)


def run_stage(layout: Layout, name: str, *, redo: bool = False, force: bool = False,
              workers: int | None = None, options: dict | None = None,
              variant: str | None = None) -> tuple[int, dict]:
    """Run one stage under the lock. Returns ``(exit code, report)``; raises StageError.
    ``options`` are stage-specific (``Stage.options``); a ``StageError`` raised by the stage keeps
    its code and exit code (e.g. 5, a service is not answering). ``variant``: build
    that variant of the stage (``Stage.with_variant``)."""
    stage = get_stage(name)
    options = {k: v for k, v in (options or {}).items() if v not in (None, False)}
    if variant is not None and "variant" in stage.options:  # an INSTANCES stage takes it as an option
        options["variant"], variant = variant, None
    unknown = sorted(set(options) - set(stage.options))
    if unknown:
        raise StageError("usage", f"stage {stage.name} does not take {', '.join('--' + u for u in unknown)}",
                         EXIT_USAGE)
    cfg = load_config(layout)
    if variant is not None:
        stage = stage.with_variant(variant, cfg)
    stage.validate_options(options, cfg)
    stage = stage.instance(options, cfg)
    lock = Lock(layout, stage.name)
    lock.acquire()
    t0 = time.monotonic()
    try:
        layout.ensure()
        cleanup_tmp(layout)
        if not force:
            _check_upstream(layout, cfg, stage)
        stage.preflight(layout, cfg, options)
        inputs_sha, code_sha = stage_hashes(layout, cfg, stage)
        old = load_manifest(layout, stage.name)
        if redo:
            for p in stage.outputs(Context(layout, cfg, stage, {})) + [
                    layout.manifest(stage.name), layout.report_json(stage.name), layout.report_md(stage.name)]:
                _remove(p)
            old = None
        elif old and (old.get("inputs_sha256") != inputs_sha or old.get("code_sha256") != code_sha):
            if old.get("status") == "done" or old.get("shards"):
                which = [k for k, v in (("inputs", old.get("inputs_sha256") != inputs_sha),
                                        ("code", old.get("code_sha256") != code_sha)) if v]
                raise StageError("inputs_changed", REDO_MESSAGE, EXIT_USAGE, changed=which)
            old = None
        man = {"stage": stage.name, "inputs_sha256": inputs_sha, "code_sha256": code_sha, "started": now(),
               "ended": None, "status": "running", "git_commit": git_commit(),
               "shards": dict((old or {}).get("shards") or {}), "errors_file": (old or {}).get("errors_file")}
        if old and "shards_total" in old:
            man["shards_total"] = old["shards_total"]
        if stage.instance_options is not None:
            man["instance"] = dict(stage.instance_options)
        ctx = Context(layout, cfg, stage, man, workers=workers, previous=old, options=options)
        ctx.save()
        ctx.log(f"start (git {man['git_commit'] or '-'}, workers {ctx.workers})")
        try:
            ctx.result = stage.run(ctx) or StageResult()
            checks = stage.checks(ctx)
        except StageError as e:
            man["status"] = "failed"
            man["ended"] = now()
            man["error"] = f"{e.code}: {e}"
            ctx.save()
            ctx.log(f"stopped: {e.code}: {e}")
            raise
        except Exception as e:
            man["status"] = "failed"
            man["ended"] = now()
            man["error"] = f"{type(e).__name__}: {e}"
            ctx.save()
            ctx.log("failed: " + "".join(traceback.format_exception(e)).rstrip())
            raise StageError("stage_failed", f"stage {stage.name} failed: {type(e).__name__}: {e}; "
                                             f"fix the cause and rerun the same command", EXIT_GATE) from e
        gate = "pass" if all(c.ok for c in checks if not c.advisory) else "fail"
        warnings = [c.line() for c in checks if c.advisory and not c.ok]
        seconds = round(time.monotonic() - t0, 3)
        man.update(status="done", gate=gate, ended=now(), seconds=seconds, errors_file=ctx.result.errors_file,
                   warnings=warnings)
        ctx.save()
        for w in warnings:
            ctx.log(f"warning (advisory, does not block): {w}")
        report = {"stage": stage.name, "build_id": cfg.get("build_id"), "gate": gate, "warnings": warnings,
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
    if report.get("warnings"):
        lines += ["## Warnings (advisory checks; they do not block)", ""]
        lines += [f"- WARN {w}" for w in report["warnings"]] + [""]
    lines += ["## Checks", ""]
    lines += [f"- {c.line()}" + (" (advisory)" if c.advisory else "") for c in checks] or ["- (no checks)"]
    lines += ["", "| check | op | threshold | value | ok | advisory |", "|---|---|---|---|---|---|"]
    lines += [f"| {c.name} | {_OPS[c.op]} | {_fmt(c.threshold)} | {_fmt(c.value)} | {c.verdict} | "
              f"{'yes' if c.advisory else 'no'} |" for c in checks]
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
    cfg = load_config(layout)
    man = load_manifest(layout, name)
    if man is None:
        raise StageError("not_found", f"no manifest for stage {name}", EXIT_NOT_FOUND)
    stage = load_stage(layout, cfg, name)
    ctx = Context(layout, cfg, stage, man)
    shards = sorted((man.get("shards") or {}).items())
    got = stage.shard_sha256_all(ctx, [s for s, _ in shards])
    bad, ok = [], 0
    for shard, info in shards:
        if got.get(shard) != info.get("sha256"):
            bad.append({"shard": shard, "expected": info.get("sha256"), "found": got.get(shard)})
        else:
            ok += 1
    return {"stage": name, "shards_ok": ok, "shards_bad": bad, "status": man.get("status")}


# --- process pool -------------------------------------------------------------------------------

PARENT_POLL_SECONDS = 1.0


def _worker_init(parent: int) -> None:
    """Make a worker exit when the run that started it dies (no orphan keeps writing)."""
    if sys.platform.startswith("linux"):
        try:
            import ctypes
            import signal
            ctypes.CDLL(None, use_errno=True).prctl(1, int(signal.SIGKILL))  # PR_SET_PDEATHSIG
        except (OSError, AttributeError):
            pass

    def watch():
        while True:
            if not pid_alive(parent):
                os._exit(1)
            time.sleep(PARENT_POLL_SECONDS)

    if not pid_alive(parent):
        os._exit(1)
    threading.Thread(target=watch, daemon=True, name="parent-watch").start()


def _mp_context():
    """``forkserver`` (else ``spawn``): never ``fork`` a process that may already run threads (BLAS,
    OpenMP, the exact-scan pool) — a forked child can deadlock on a lock another thread held."""
    import multiprocessing as mp
    methods = mp.get_all_start_methods()
    return mp.get_context("forkserver" if "forkserver" in methods else "spawn")


def parallel(fn, items: list, workers: int):
    """Yield ``(item, result)`` as each finishes (worker processes from ``forkserver`` / ``spawn``:
    ``fn`` and the items must be importable / picklable). ``workers <= 1`` runs in this process in order
    (deterministic, and what tests use). An exception in ``fn`` propagates after the running
    tasks finish (their results are yielded first); a worker that dies raises ``WorkerDied``."""
    if workers <= 1 or len(items) <= 1:
        for it in items:
            yield it, fn(it)
        return
    err = None
    ex = ProcessPoolExecutor(max_workers=min(workers, len(items)), initializer=_worker_init,
                             initargs=(os.getpid(),), mp_context=_mp_context())
    try:
        futs = {ex.submit(fn, it): it for it in items}
        for f in as_completed(futs):
            try:
                r = f.result()
            except BrokenProcessPool as e:
                raise WorkerDied(WORKER_DIED_MESSAGE) from e
            except Exception as e:  # noqa: BLE001 - re-raised below
                if err is None:
                    err = e
                    for g in futs:
                        g.cancel()
                continue
            yield futs[f], r
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
    if err is not None:
        raise err
