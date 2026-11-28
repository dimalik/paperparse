"""``paperparse-index pull`` and ``verify-release`` on the receiving side (design [D85] §8.1; PKG-20261127-184).

Two sources: ``pull --from-dir BUNDLE`` imports a transfer bundle written by ``export`` and carried by hand (no SSH,
no network; ``index.transfer``, PKG-20261128-189 — the runbook's form), and ``pull --from USER@HOST:DIR`` below
(rsync over SSH, for setups that have it). Both share the checks and bookkeeping of this module: ``check_release``,
``select``, ``_check_target``, ``check_space``, ``claim`` (``pulled.json`` state ``pulling``) and ``finish`` (verify,
unpack, ``pulled.json`` ``done``).

``pull --from USER@HOST:DIR --to DIR [--tier T]… [--model SET]… [--bwlimit KB]``:

1. fetch ``release.json`` (rsync over SSH into a temporary file in the target);
2. refuse a ``kind: "full"`` release unless ``--tier`` is given (prints the tier sizes and "the full release is
   meant to stay on the server"); refuse a target that holds another build (``build_id`` or ``release_sha256`` of
   its ``release.json`` / ``pulled.json`` differ) or unrelated files;
3. require free space ≥ bytes still missing × 1.1 + the unpacked size of the text tars to unpack;
   ``release.json`` is refused (``bad_release``) when it does not hash to its ``release_sha256`` or lists an
   unusable entry (absolute, ``..``, leading ``-``, control characters, a bad paper id): checked before any use;
4. ``rsync -a --partial --copy-links --protect-args --from0 --files-from=<NUL list>`` (``--bwlimit``; ssh with
   ``$PAPERPARSE_REMOTE_SSH_OPTS``) in three passes: plain files; mutable files with ``--ignore-existing`` (a local
   regress baseline is never overwritten); figure directories with ``--checksum``. The tiers being pulled are first
   removed from ``pulled.json`` (state ``pulling``), so an interrupted pull leaves none of them present (and
   ``corpus.sqlite`` is not opened, ``verify-release`` exits 1) until the same command completes it;
5. verify every file of the requested tiers by sha256; unpack the text and enrich tars whose tier verified
   (``tarfile`` "data" filter, members only under ``papers/<id>/`` or ``enrich/<id>/``);
6. write ``pulled.json``: the tiers present (a tier only when every one of its files verifies; T3 per vector set).

``rsync`` (and through it ``ssh``) is called through ``run_rsync``, which tests replace. The source's files are
never written. Figures (``T5``) are copied per paper (``papers/<id>/figures/``) and verified by tree hash.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

from .layout import write_json_atomic
from .release import (FULL_STAYS, PULLED_FILE, RELEASE_FILE, RELEASE_SCHEMA, _sha256_file, default_pull_set,
                      load_release, release_sha256, tier_key, unsafe_entry, verify)

__all__ = ["PullError", "pull", "run_rsync", "free_bytes", "present_tiers", "PULLED_SCHEMA", "SPACE_FACTOR",
           "check_release", "select", "check_space", "claim", "finish"]

PULLED_SCHEMA = "paperparse-pulled/1"
SPACE_FACTOR = 1.1
_SRC_RE = re.compile(r"^[A-Za-z0-9._@%+-]+:.+$")


class PullError(Exception):
    def __init__(self, code: str, message: str, exit_code: int = 2, **extra):
        super().__init__(message)
        self.code, self.exit_code, self.extra = code, exit_code, extra


def run_rsync(argv: list[str]) -> int:
    """Run ``rsync`` (tests replace this function). Returns its exit code."""
    try:
        return subprocess.run(argv, stdin=subprocess.DEVNULL).returncode
    except OSError as e:
        raise PullError("rsync_missing", f"cannot run rsync: {e}", 5)


def free_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free


def present_tiers(root: Path) -> set | None:
    """The tier keys ``pulled.json`` lists as present; None when the directory is not a pulled copy."""
    try:
        d = json.loads((Path(root) / PULLED_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return set(d.get("tiers_present") or []) if isinstance(d, dict) else None


def _read_pulled(root: Path) -> dict:
    try:
        d = json.loads((root / PULLED_FILE).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _ssh_command() -> str:
    """The ``-e`` command for rsync: ``ssh -o BatchMode=yes`` plus ``$PAPERPARSE_REMOTE_SSH_OPTS`` (split like a
    shell would, each word quoted again)."""
    import shlex
    opts = shlex.split(os.environ.get("PAPERPARSE_REMOTE_SSH_OPTS", ""))
    return " ".join(["ssh", "-o", "BatchMode=yes", *(shlex.quote(o) for o in opts)])


def _rsync_argv(src: str, dst: Path, list_file: Path, bwlimit: int | None, *, recursive: bool = False,
                checksum: bool = False, ignore_existing: bool = False) -> list[str]:
    """``rsync`` with a NUL-separated ``--files-from`` list (``--from0``) and ``--protect-args`` (names never split or
    expanded by the remote shell)."""
    argv = ["rsync", "-a", "--partial", "--copy-links", "--protect-args", "--from0", f"--files-from={list_file}"]
    if recursive:
        argv.append("-r")
    if checksum:
        argv.append("--checksum")
    if ignore_existing:
        argv.append("--ignore-existing")
    if bwlimit:
        argv.append(f"--bwlimit={int(bwlimit)}")
    return [*argv, "-e", _ssh_command(), "--", src.rstrip("/") + "/", str(dst) + "/"]


def _write_list(path: Path, names: list[str]) -> None:
    from .layout import write_bytes_atomic
    write_bytes_atomic(path, b"".join(n.encode("utf-8") + b"\0" for n in names))


def check_release(rel, where: str) -> dict:
    """Refuse (``bad_release``, exit 2) a ``release.json`` object that is not usable: wrong schema, not hashing to its
    ``release_sha256``, no file list, or an unusable entry (``unsafe_entry``). Checked before any use of it, by the
    SSH pull and by the import of a transfer bundle (``index.transfer``)."""
    if not isinstance(rel, dict) or rel.get("schema") != RELEASE_SCHEMA:
        raise PullError("bad_release", f"{where} is not a {RELEASE_SCHEMA} file", 2)
    if release_sha256(rel) != rel.get("release_sha256"):
        raise PullError("bad_release", f"{where} does not hash to its release_sha256: damaged or "
                                       f"edited outside 'defaults set'; refusing it", 2)
    files = rel.get("files")
    if not isinstance(files, list):
        raise PullError("bad_release", f"{where} has no file list", 2)
    unsafe = [w for w in (unsafe_entry(e) for e in files) if w]
    if unsafe:
        raise PullError("bad_release", f"{where} lists {len(unsafe)} unusable entries (first: "
                                       f"{unsafe[0]}); refusing it before any transfer", 2)
    return rel


def _fetch_release(src: str, to: Path, bwlimit) -> dict:
    tmp = to / f".release-fetch.tmp-{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        lst = tmp / "list.txt"
        _write_list(lst, [RELEASE_FILE])
        rc = run_rsync(_rsync_argv(src, tmp, lst, bwlimit))
        if rc != 0:
            raise PullError("rsync_failed", f"could not fetch {RELEASE_FILE} from {src} (rsync exit {rc}); check "
                                            f"SSH access and the directory", 5, rsync_exit=rc)
        try:
            rel = json.loads((tmp / RELEASE_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise PullError("bad_release", f"{src}/{RELEASE_FILE} is missing or unreadable ({e}); run the release "
                                           f"stage there first", 2)
        check_release(rel, f"{src}/{RELEASE_FILE}")
        rel["_raw"] = (tmp / RELEASE_FILE).read_bytes()
        return rel
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _sizes(rel: dict) -> dict:
    return {k: {"files": v.get("files"), "bytes": v.get("bytes"), "gb": round((v.get("bytes") or 0) / 1e9, 3)}
            for k, v in (rel.get("tiers") or {}).items()}


def _check_target(to: Path, rel: dict) -> None:
    mine = load_release(to)
    pulled = _read_pulled(to)
    for what, d in (("release.json", mine), ("pulled.json", pulled)):
        if d and (d.get("build_id") != rel.get("build_id") or d.get("release_sha256") != rel.get("release_sha256")):
            raise PullError("other_build", f"{to} holds another build ({what}: build {d.get('build_id')!r}, release "
                                           f"{str(d.get('release_sha256'))[:12]}); the source is build "
                                           f"{rel.get('build_id')!r}, release {str(rel.get('release_sha256'))[:12]}. "
                                           f"Pull into a new directory", 2, target_build=d.get("build_id"),
                            source_build=rel.get("build_id"))
    if mine is None and not pulled:
        other = [p.name for p in to.iterdir() if not p.name.startswith(".")] if to.is_dir() else []
        if other:
            raise PullError("target_not_empty", f"{to} is not empty and holds no release ({len(other)} entries, e.g. "
                                                f"{sorted(other)[0]}); pull into a new directory", 2)


def _missing_bytes(to: Path, e: dict) -> int:
    """Bytes the transfer may write for ``e``: all of it unless an identical copy is already there (same size and
    sha256); a mutable file that exists is never rewritten. Figure trees: all of it."""
    if e.get("kind") == "tree":
        return int(e["bytes"])
    p = to / e["path"]
    if not p.is_file():
        return int(e["bytes"])
    if e.get("mutable"):
        return 0
    if p.stat().st_size != e["bytes"] or _sha256_file(p) != e["sha256"]:
        return int(e["bytes"])
    return 0


def _unpack(to: Path, e: dict) -> int:
    """Extract a text / enrich tar into ``to``; members only under ``papers/<id>/`` or ``enrich/<id>/``."""
    top = "papers" if e["path"].startswith("text/") else "enrich"
    n = 0
    with tarfile.open(to / e["path"], "r") as tar:
        members = tar.getmembers()
        for m in members:
            parts = m.name.split("/")
            if not m.isfile() or len(parts) < 3 or parts[0] != top or any(x in ("", ".", "..") for x in parts):
                raise PullError("bad_tar", f"{e['path']}: unexpected member {m.name!r}", 1)
        tar.extractall(to, members=members, filter="data")
        n = len(members)
    return n


def select(rel: dict, tiers: list[str] | None, models: list[str] | None) -> tuple[list[str], list[dict]]:
    """``(tiers, entries)`` to copy: ``tiers`` (default: the release's ``default_pull``), T3 limited to ``models``'
    vector sets. An unknown or empty tier or vector set is a usage error (exit 2)."""
    want_tiers = list(tiers) if tiers else list(rel.get("default_pull") or [])
    bad_t = [t for t in want_tiers if t not in (rel.get("tiers") or {})]
    if bad_t:
        raise PullError("usage", f"unknown or empty tier(s) {bad_t}; this release has {sorted(rel.get('tiers') or {})}",
                        2)
    entries = default_pull_set(rel, want_tiers, models)
    if models:
        have = {e.get("slug") for e in rel.get("files") or [] if e["tier"] == "T3"}
        missing = sorted(set(models) - have)
        if missing:
            raise PullError("usage", f"no vector set {missing} in the release (sets: {sorted(have)})", 2)
    return want_tiers, entries


def check_space(to: Path, entries: list[dict], done_tars: set, *, what: str = "to transfer") -> int:
    """Refuse (``no_space``) unless the free space of ``to`` is ≥ the bytes still missing × ``SPACE_FACTOR`` + the
    unpacked size of the text tars to unpack. Missing, wrong-size and same-size wrong-hash files count. Returns the
    bytes still missing."""
    need = sum(_missing_bytes(to, e) for e in entries)
    unpacked = sum(int(e.get("unpacked_bytes") or 0) for e in entries
                   if e["path"].endswith(".tar") and e["sha256"] not in done_tars)
    need_total = int(need * SPACE_FACTOR) + unpacked
    avail = free_bytes(to)
    if avail < need_total:
        raise PullError("no_space", f"not enough free space in {to}: need {need_total} bytes ({need} {what} × "
                                    f"{SPACE_FACTOR} + {unpacked} unpacked text), {avail} available", 2,
                        needed=need_total, available=avail)
    return need


def claim(to: Path, rel: dict, raw: bytes, keys: list[str], src: str, pulled: dict, done_tars: set) -> dict:
    """Write ``release.json`` (when the target has none) and ``pulled.json`` in state ``pulling``, the tiers being
    copied removed from ``tiers_present`` until they verify."""
    if load_release(to) is None:
        from .layout import write_bytes_atomic
        write_bytes_atomic(to / RELEASE_FILE, raw)
    out = {"schema": PULLED_SCHEMA, "build_id": rel.get("build_id"), "release_sha256": rel.get("release_sha256"),
           "from": src, "tiers_present": sorted(set(pulled.get("tiers_present") or []) - set(keys)),
           "unpacked": sorted(done_tars), "state": "pulling", "pulling": keys, "updated": _now()}
    write_json_atomic(to / PULLED_FILE, out)
    return out


def finish(to: Path, rel: dict, entries: list[dict], keys: list[str], pulled: dict, done_tars: set,
           want_tiers: list[str], need: int) -> dict:
    """Steps 5 and 6: verify the copied tiers by sha256 (a file that does not verify is removed, so the next run
    copies it again), unpack the text / enrich tars of a verified T4, write ``pulled.json``. Raises ``not_verified``
    (exit 1) when a file differs."""
    res = verify(to, tiers=set(keys))
    bad_keys = {b["tier"] for b in res["bad"]}
    for b in res["bad"]:  # a damaged copy would pass rsync's quick check next time: remove it so it is fetched again
        p = to / b["path"]
        if p.is_file() and not b["path"].startswith("figures/"):
            p.unlink()
    ok_keys = [k for k in keys if k not in bad_keys]
    for e in entries:
        if e["path"].endswith(".tar") and e["tier"] == "T4" and "T4" in ok_keys and e["sha256"] not in done_tars:
            _unpack(to, e)
            done_tars.add(e["sha256"])
    pulled.update(tiers_present=sorted(set(pulled["tiers_present"]) | set(ok_keys)), unpacked=sorted(done_tars),
                  state="done" if not bad_keys else "incomplete", updated=_now(), pulling=[],
                  bad=res["bad"][:50])
    write_json_atomic(to / PULLED_FILE, pulled)
    out = {"to": str(to), "build_id": rel.get("build_id"), "kind": rel.get("kind"),
           "release_sha256": rel.get("release_sha256"), "tiers_requested": want_tiers, "tiers_present":
           pulled["tiers_present"], "files": len(entries), "transferred_bytes": need, "bad": res["bad"]}
    if bad_keys:
        raise PullError("not_verified", f"{len(res['bad'])} files did not verify (first {res['bad'][0]['path']}: "
                                        f"{res['bad'][0]['reason']}); run the same command again", 1, result=out)
    return out


def pull(src: str, to: Path, *, tiers: list[str] | None = None, models: list[str] | None = None,
         bwlimit: int | None = None, log=print) -> dict:
    """See the module notes. Raises ``PullError`` (``exit_code``: 2 refused, 5 transfer failed, 1 not verified)."""
    if not _SRC_RE.match(src or "") or src.startswith("-"):
        raise PullError("usage", f"--from must be USER@HOST:DIR (or HOST:DIR), not {src!r}", 2)
    to = Path(os.path.abspath(to))
    to.mkdir(parents=True, exist_ok=True)
    rel = _fetch_release(src, to, bwlimit)
    raw = rel.pop("_raw")
    if rel.get("kind") == "full" and not tiers:
        raise PullError("full_release", f"{FULL_STAYS}; give --tier explicitly to copy part of it. Tier sizes: "
                        + ", ".join(f"{k} {v['gb']} GB" for k, v in _sizes(rel).items()), 2, tiers=_sizes(rel))
    _check_target(to, rel)
    want_tiers, entries = select(rel, tiers, models)
    # every file goes into an rsync list (rsync skips what is already there)
    pulled = _read_pulled(to)
    done_tars = set(pulled.get("unpacked") or [])
    need = check_space(to, entries, done_tars)
    # claim the target and mark the tiers being pulled as not present until they verify
    keys = sorted({tier_key(e) for e in entries})
    pulled = claim(to, rel, raw, keys, src, pulled, done_tars)
    passes = [  # (what, names, rsync options)
        ("files", [e["path"] for e in entries if e.get("kind") != "tree" and not e.get("mutable")], {}),
        # files the local tools rewrite (the regress baseline, stage manifests): never overwritten once there
        ("mutable files", [e["path"] for e in entries if e.get("kind") != "tree" and e.get("mutable")],
         {"ignore_existing": True}),
        # figure directories: a retry compares content, not size and time
        ("figures", [f"papers/{p}/figures" for e in entries if e.get("kind") == "tree" for p in e.get("papers") or []],
         {"recursive": True, "checksum": True})]
    log(f"pull: {len(entries)} entries, {need / 1e9:.3f} GB to transfer from {src}")
    for what, names, opts in passes:
        if not names:
            continue
        lst = to / f".pull-list.tmp-{os.getpid()}"
        _write_list(lst, names)
        try:
            rc = run_rsync(_rsync_argv(src, to, lst, bwlimit, **opts))
        finally:
            lst.unlink(missing_ok=True)
        if rc != 0:
            raise PullError("rsync_failed", f"rsync exit {rc} ({what}): the pull is incomplete (no tier of it is "
                                            f"marked present); run the same command again to resume", 5,
                            rsync_exit=rc)
    return finish(to, rel, entries, keys, pulled, done_tars, want_tiers, need)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
