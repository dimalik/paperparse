"""Offline transfer bundles (PKG-20261128-189): ``paperparse-index export`` on the server, ``pull --from-dir`` on the
laptop. No SSH either way: the server writes a self-verifying directory, the owner carries it (any medium), the
laptop imports it with the integrity guarantees of the SSH pull (``index.pull``).

``export --index DIR --out BUNDLE [--tier T]… [--model SET]… [--add FILE]… [--part-bytes N]`` writes

- ``release.json`` — the release's own file, byte for byte;
- ``bundle.tar.0000``, ``bundle.tar.0001``, … — **one deterministic tar** of the selected entries (every file of the
  tiers, figure trees as their ``papers/<id>/figures/**`` files; names sorted, mtime 0, mode 0644, owner 0, PAX
  format, links followed) cut into parts of at most ``--part-bytes`` (default ``PART_BYTES`` = 4·10⁹ bytes, below
  the 4 GiB file limit of FAT32; exFAT takes them too). ``cat bundle.tar.* | tar -x`` unpacks it by hand;
- ``extra/<name>`` — the files given with ``--add`` (the report archive, the sweeps bundle, the reference files of
  the runbook's step 2.6), byte for byte;
- ``bundle.json`` — schema ``paperparse-bundle/1``: the release (``build_id``, ``release_sha256``), the selection
  (``tiers``, ``models``), the part size, every part and extra with bytes and sha256 (no wall-clock value);
- ``MANIFEST.sha256`` — ``<sha256>  <name>`` per file above (``sha256sum -c MANIFEST.sha256`` checks it by hand),
  written last: a bundle without it is incomplete;
- ``README.txt`` — what it is, the sizes, how to import.

The selection is the pull's (``pull.select``): default the release's ``default_pull`` (a sample: T1–T4 with every
vector set); a full release is refused without ``--tier`` (``full_release``, "the full release is meant to stay on
the server"). Refused as well: a release that does not verify on the selected tiers (``verify-release`` logic, code
``not_verified``, exit 1), a copy whose ``pulled.json`` is not ``done`` or lacks a selected tier, an output directory
inside the index, one holding another release's bundle (``other_build``) or unrelated files (``target_not_empty``),
and too little free space (``no_space``). Resumable: the same command again keeps every part (and extra) whose bytes
already equal what it would write (checked by sha256) and writes the others.

``pull --from-dir BUNDLE --to DIR [--tier T]… [--model SET]…`` checks, before writing anything into ``DIR``:
``MANIFEST.sha256`` names only bundle files (``release.json``, ``bundle.json``, ``bundle.tar.NNNN``,
``extra/<name>``; anything else is ``bad_release``); ``release.json`` and ``bundle.json`` hash to their manifest
lines and belong together (a stale or edited one is ``bad_release``); ``release.json`` passes ``pull.check_release``
(``release_sha256`` recomputed, every entry's path, reserved names); every part and extra is present, of its size
and hashes to its line (else ``not_verified``, exit 1, naming them: copy them again); the target holds no other
build (``other_build``, ``target_not_empty``); free space as the pull's (``no_space``). Default tiers: the bundle's;
``--tier`` / ``--model`` take a subset of it. Then, as the SSH pull: ``pulled.json`` state ``pulling`` with the tiers
removed, the stream unpacked member by member (each name must be one of the bundle's entries — anything else is
``bad_tar``; ``tarfile``'s ``data`` filter on top), a file the local tools rewrite (``mutable``) is never
overwritten once there, a file already present with the release's size and sha256 is kept (resume), every file
verified by sha256, the text tars of a verified T4 unpacked, ``pulled.json`` ``done``. An interrupted import leaves
the tiers absent until the same command completes it. ``extra/`` files stay in the bundle (the result lists them).
"""

from __future__ import annotations

import bisect
import hashlib
import json
import os
import re
import shutil
import tarfile
from pathlib import Path

from .layout import write_bytes_atomic, write_json_atomic, write_text_atomic
from .pull import (PullError, _check_target, _read_pulled, _sizes, check_release, check_space, claim,
                   finish, present_tiers, select)
from .release import (FULL_STAYS, PULLED_FILE, RELEASE_FILE, _figure_files, _sha256_file, load_release, tier_key,
                      verify)

__all__ = ["BUNDLE_SCHEMA", "BUNDLE_FILE", "MANIFEST", "README", "PART_BYTES", "PART_BYTES_MIN", "export",
           "pull_from_dir", "free_bytes", "part_name", "stream_layout", "read_manifest"]

BUNDLE_SCHEMA = "paperparse-bundle/1"
BUNDLE_FILE = "bundle.json"
MANIFEST = "MANIFEST.sha256"
README = "README.txt"
EXTRA_DIR = "extra"
PART_BYTES = 4_000_000_000  # below FAT32's 4 GiB - 1 file limit
PART_BYTES_MIN = 512
_PART_RE = re.compile(r"^bundle\.tar\.([0-9]{4,})$")
_EXTRA_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,127}$")
_MANIFEST_LINE = re.compile(r"^([0-9a-f]{64})  (\S(?:.*\S)?)$")
_BLOCK = tarfile.BLOCKSIZE
_RECORD = tarfile.RECORDSIZE
_CHUNK = 1 << 20


def free_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free


def part_name(i: int) -> str:
    return f"bundle.tar.{i:04d}"


def _src_name(bundle: Path) -> str:
    return f"dir:{bundle}"


# --- the deterministic tar stream ---------------------------------------------------------------------------

def _tarinfo(name: str, size: int) -> tarfile.TarInfo:
    ti = tarfile.TarInfo(name)
    ti.size, ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = size, 0, 0o644, 0, 0, "", ""
    ti.type = tarfile.REGTYPE
    return ti


def _members(root: Path, entries: list[dict]) -> list[tuple[str, Path]]:
    """``(name in the tar, file)`` of the entries: a file entry is its path, a figure tree its papers' figure files."""
    out = []
    for e in entries:
        if e.get("kind") == "tree":
            for pid in e.get("papers") or []:
                out += [(f.relative_to(root).as_posix(), f) for f in _figure_files(root, pid)]
        else:
            out.append((e["path"], root / e["path"]))
    out.sort()
    return out


class _Stream:
    """The tar of ``members`` as a list of segments, so that any byte range of it can be produced (and hashed)
    without writing the whole tar: a header, the file's bytes, the zero padding to 512, …, two zero blocks and the
    padding to tarfile's record size. Byte-identical to ``tarfile`` writing the same ``TarInfo`` objects (PAX,
    UTF-8)."""

    def __init__(self, members: list[tuple[str, Path]]):
        self.segments: list[tuple[int, int, str, object]] = []  # (start, length, kind, payload)
        self.sizes: dict[str, int] = {}
        off = 0
        for name, path in members:
            size = path.stat().st_size
            self.sizes[name] = size
            hdr = _tarinfo(name, size).tobuf(tarfile.PAX_FORMAT, "utf-8", "surrogateescape")
            self.segments.append((off, len(hdr), "bytes", hdr))
            off += len(hdr)
            if size:
                self.segments.append((off, size, "file", (path, size)))
                off += size
            pad = (-size) % _BLOCK
            if pad:
                self.segments.append((off, pad, "zero", None))
                off += pad
        end = 2 * _BLOCK
        end += (-(off + end)) % _RECORD
        self.segments.append((off, end, "zero", None))
        self.total = off + end
        self._starts = [s[0] for s in self.segments]

    def chunks(self, a: int, b: int):
        """The bytes ``[a, b)`` of the tar, in pieces of at most 1 MiB."""
        i = max(0, bisect.bisect_right(self._starts, a) - 1)
        pos = a
        while pos < b and i < len(self.segments):
            start, length, kind, payload = self.segments[i]
            lo, hi = pos - start, min(length, b - start)
            if kind == "bytes":
                yield payload[lo:hi]
            elif kind == "zero":
                n = hi - lo
                while n > 0:
                    k = min(n, _CHUNK)
                    yield bytes(k)
                    n -= k
            else:
                path, size = payload
                with open(path, "rb") as f:
                    if os.fstat(f.fileno()).st_size != size:
                        raise PullError("source_changed", f"{path} changed size while exporting; run the same "
                                                          f"command again", 1)
                    f.seek(lo)
                    n = hi - lo
                    while n > 0:
                        blk = f.read(min(n, _CHUNK))
                        if not blk:
                            raise PullError("source_changed", f"{path} became shorter while exporting; run the "
                                                              f"same command again", 1)
                        yield blk
                        n -= len(blk)
            pos = start + hi
            i += 1


def stream_layout(root: Path, entries: list[dict], part_bytes: int) -> tuple[_Stream, list[tuple[int, int]]]:
    """The tar stream of ``entries`` and its parts as ``(start, end)`` byte ranges, each at most ``part_bytes``."""
    st = _Stream(_members(Path(root), entries))
    parts = [(a, min(a + part_bytes, st.total)) for a in range(0, st.total, part_bytes)]
    return st, parts


def _range_sha(st: _Stream, a: int, b: int, out=None) -> str:
    h = hashlib.sha256()
    for blk in st.chunks(a, b):
        h.update(blk)
        if out is not None:
            out.write(blk)
    return h.hexdigest()


def _write_range(st: _Stream, a: int, b: int, path: Path) -> str:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            sha = _range_sha(st, a, b, f)
            f.flush()
            os.fsync(f.fileno())
        if tmp.stat().st_size != b - a:
            raise PullError("write_failed", f"{path}: wrote {tmp.stat().st_size} bytes, expected {b - a}", 1)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return sha


def _copy_file(src: Path, dst: Path) -> str:
    tmp = dst.with_name(f".{dst.name}.tmp-{os.getpid()}")
    h = hashlib.sha256()
    try:
        with open(src, "rb") as fi, open(tmp, "wb") as fo:
            for blk in iter(lambda: fi.read(_CHUNK), b""):
                h.update(blk)
                fo.write(blk)
            fo.flush()
            os.fsync(fo.fileno())
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return h.hexdigest()


# --- export -------------------------------------------------------------------------------------------------

def _inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _check_out(out: Path, rel: dict) -> dict | None:
    """The previous ``bundle.json`` of ``out`` when it is this release's bundle (a resume); refuses another release's
    bundle and a directory holding something else."""
    if not out.exists():
        return None
    if not out.is_dir():
        raise PullError("usage", f"--out {out} is not a directory", 2)
    prev = None
    try:
        prev = json.loads((out / BUNDLE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        prev = None
    if isinstance(prev, dict) and prev.get("schema") == BUNDLE_SCHEMA:
        if prev.get("release_sha256") != rel.get("release_sha256") or prev.get("build_id") != rel.get("build_id"):
            raise PullError("other_build", f"{out} holds the bundle of another release (build {prev.get('build_id')!r},"
                                           f" release {str(prev.get('release_sha256'))[:12]}); export into a new "
                                           f"directory", 2, target_build=prev.get("build_id"),
                            source_build=rel.get("build_id"))
        return prev
    other = [p.name for p in out.iterdir() if not p.name.startswith(".")]
    if other:
        raise PullError("target_not_empty", f"{out} is not empty and holds no bundle ({len(other)} entries, e.g. "
                                            f"{sorted(other)[0]}); export into a new directory", 2)
    return None


def _extras(add) -> list[tuple[str, Path]]:
    out, seen = [], set()
    for f in add or []:
        p = Path(f)
        if not p.is_file():
            raise PullError("usage", f"--add {f}: no such file", 2)
        if not _EXTRA_RE.match(p.name):
            raise PullError("usage", f"--add {f}: the name {p.name!r} is not usable in a bundle (letters, digits, "
                                     f"'.', '_', '+', '-')", 2)
        if p.name in seen:
            raise PullError("usage", f"--add: two files named {p.name}", 2)
        seen.add(p.name)
        out.append((p.name, p))
    return out


def _readme(rel: dict, b: dict) -> str:
    gb = b["total_bytes"] / 1e9
    lines = [
        "paperparse transfer bundle (paperparse-index export; PKG-20261128-189)",
        "",
        f"release   {rel.get('release') or rel.get('build_id')} (build {rel.get('build_id')}, kind {rel.get('kind')})",
        f"sha256    {rel.get('release_sha256')}",
        f"tiers     {' '.join(b['tier_keys'])}",
        f"content   {b['files']} release entries, {b['members']} files, {gb:.3f} GB in {len(b['parts'])} part(s) of "
        f"at most {b['part_bytes']} bytes",
        "",
        "Copy this whole directory (every file) to the owner's laptop; any medium works (parts are below 4 GB).",
        "On the laptop, from the paperparse checkout:",
        "",
        "    scripts/paperparse-index pull --from-dir <this directory> --to <a new, empty directory>",
        "    scripts/paperparse-index verify-release --index <that directory>",
        "",
        "The import checks MANIFEST.sha256 (by hand: sha256sum -c MANIFEST.sha256), release.json and every file;",
        "it needs no network and resumes when run again. bundle.tar.* is one tar cut into parts",
        "(cat bundle.tar.* | tar -x unpacks it by hand).",
        "",
        "parts:",
        *[f"    {p['name']}  {p['bytes']} bytes" for p in b["parts"]],
    ]
    if b["extras"]:
        lines += ["", f"extra files ({EXTRA_DIR}/; not part of the release, carried with it):",
                  *[f"    {EXTRA_DIR}/{x['name']}  {x['bytes']} bytes" for x in b["extras"]]]
    return "\n".join(lines) + "\n"


def export(index: Path, out: Path, *, tiers: list[str] | None = None, models: list[str] | None = None,
           add=(), part_bytes: int = PART_BYTES, log=print) -> dict:
    """See the module notes. Raises ``PullError`` (2 refused, 3 no release, 1 not verified)."""
    root = Path(os.path.abspath(index))
    out = Path(os.path.abspath(out))
    if not (PART_BYTES_MIN <= int(part_bytes) <= PART_BYTES):
        raise PullError("usage", f"--part-bytes must be between {PART_BYTES_MIN} and {PART_BYTES} "
                                 f"(FAT32 holds files below 4 GiB)", 2)
    part_bytes = int(part_bytes)
    rel = load_release(root)
    if rel is None:
        raise PullError("not_found", f"no {RELEASE_FILE} in {root} (run release there first)", 3)
    raw = (root / RELEASE_FILE).read_bytes()
    check_release(rel, f"{root}/{RELEASE_FILE}")
    if rel.get("kind") == "full" and not tiers:
        raise PullError("full_release", f"{FULL_STAYS}; give --tier explicitly to export part of it. Tier sizes: "
                        + ", ".join(f"{k} {v['gb']} GB" for k, v in _sizes(rel).items()), 2, tiers=_sizes(rel))
    want_tiers, entries = select(rel, tiers, models)
    keys = sorted({tier_key(e) for e in entries})
    if _inside(out, root) or _inside(root, out):
        raise PullError("usage", f"--out {out} must be outside the index directory {root} (and not contain it)", 2)
    extras = _extras(add)
    for name, p in extras:
        if _inside(p, out):
            raise PullError("usage", f"--add {p}: the file is inside --out", 2)
    # the release must verify on what is exported (a pulled copy: only finished pulls, only its present tiers)
    if (root / PULLED_FILE).exists():
        st = _read_pulled(root).get("state")
        if st != "done":
            raise PullError("not_verified", f"{root}/{PULLED_FILE} says the last pull did not finish (state {st}); "
                                            f"finish it before exporting", 1)
        absent = sorted(set(keys) - (present_tiers(root) or set()))
        if absent:
            raise PullError("usage", f"this copy does not hold the tier(s) {absent}", 2)
    prev = _check_out(out, rel)
    log(f"export: verifying {len(entries)} entries of {', '.join(keys)}")
    res = verify(root, tiers=set(keys))
    if not res["ok"]:
        first = res["bad"][0] if res["bad"] else {"path": RELEASE_FILE, "reason": "release_sha256 differs"}
        raise PullError("not_verified", f"the release does not verify ({len(res['bad'])} files differ, first "
                                        f"{first['path']}: {first['reason']}); run verify-release, then release "
                                        f"--redo, before exporting", 1, bad=res["bad"][:50])
    st, ranges = stream_layout(root, entries, part_bytes)
    names = [part_name(i) for i in range(len(ranges))]
    # space: parts (and extras) not already there at their size; one part more when an existing one is rewritten
    missing, maybe = 0, 0
    for name, (a, b) in zip(names, ranges):
        p = out / name
        if p.is_file() and p.stat().st_size == b - a:
            maybe = max(maybe, b - a)
        else:
            missing += b - a
    for name, p in extras:
        q = out / EXTRA_DIR / name
        if not (q.is_file() and q.stat().st_size == p.stat().st_size):
            missing += p.stat().st_size
    need = missing + maybe + len(raw) + (1 << 20)
    out.mkdir(parents=True, exist_ok=True)
    avail = free_bytes(out)
    if avail < need:
        raise PullError("no_space", f"not enough free space in {out}: need {need} bytes ({missing} to write + {maybe} "
                                    f"for a part rewritten in place + release.json and margin), {avail} available", 2,
                        needed=need, available=avail)
    # the manifest goes first: a bundle being (re)written is incomplete until it is written again, last
    (out / MANIFEST).unlink(missing_ok=True)
    head = {"schema": BUNDLE_SCHEMA, "build_id": rel.get("build_id"), "release_sha256": rel.get("release_sha256"),
            "state": "writing"}
    write_json_atomic(out / BUNDLE_FILE, head)
    for p in [*out.iterdir(), *((out / EXTRA_DIR).iterdir() if (out / EXTRA_DIR).is_dir() else [])]:
        if p.is_file() and re.fullmatch(r"\..+\.tmp-[0-9]+", p.name):  # an interrupted run's temporary file
            p.unlink()
    for p in out.iterdir():  # parts of an earlier selection beyond this one's count, extras no longer given
        if _PART_RE.match(p.name) and p.name not in names:
            p.unlink()
    if (out / EXTRA_DIR).is_dir():
        keep = {n for n, _ in extras}
        for p in (out / EXTRA_DIR).iterdir():
            if p.is_file() and _EXTRA_RE.match(p.name) and p.name not in keep:
                p.unlink()
    parts, kept, written = [], 0, 0
    log(f"export: {st.total / 1e9:.3f} GB in {len(ranges)} part(s) of at most {part_bytes} bytes into {out}")
    for name, (a, b) in zip(names, ranges):
        p = out / name
        if p.is_file() and p.stat().st_size == b - a:
            sha = _range_sha(st, a, b)
            if _sha256_file(p) == sha:
                kept += 1
                parts.append({"name": name, "bytes": b - a, "sha256": sha})
                continue
        sha = _write_range(st, a, b, p)
        written += 1
        parts.append({"name": name, "bytes": b - a, "sha256": sha})
        log(f"export: wrote {name} ({b - a} bytes)")
    xs = []
    for name, src in extras:
        q = out / EXTRA_DIR / name
        q.parent.mkdir(parents=True, exist_ok=True)
        sha = _sha256_file(src)
        if not (q.is_file() and q.stat().st_size == src.stat().st_size and _sha256_file(q) == sha):
            got = _copy_file(src, q)
            if got != sha:
                raise PullError("source_changed", f"--add {src} changed while copying; run the same command again", 1)
        xs.append({"name": name, "bytes": q.stat().st_size, "sha256": sha})
    write_bytes_atomic(out / RELEASE_FILE, raw)
    bundle = {"schema": BUNDLE_SCHEMA, "build_id": rel.get("build_id"), "kind": rel.get("kind"),
              "release": rel.get("release"), "release_sha256": rel.get("release_sha256"), "tiers": want_tiers,
              "models": sorted(models) if models else None, "tier_keys": keys, "files": len(entries),
              "members": len(st.sizes), "part_bytes": part_bytes, "total_bytes": st.total, "parts": parts,
              "extras": xs, "state": "complete"}
    write_json_atomic(out / BUNDLE_FILE, bundle)
    write_text_atomic(out / README, _readme(rel, bundle))
    lines = [(hashlib.sha256(raw).hexdigest(), RELEASE_FILE), (_sha256_file(out / BUNDLE_FILE), BUNDLE_FILE)]
    lines += [(x["sha256"], x["name"]) for x in parts] + [(x["sha256"], f"{EXTRA_DIR}/{x['name']}") for x in xs]
    write_text_atomic(out / MANIFEST, "".join(f"{s}  {n}\n" for s, n in lines))
    total = st.total + sum(x["bytes"] for x in xs)
    log(f"export: {len(parts)} part(s) ({kept} kept, {written} written), {len(xs)} extra file(s); "
        f"{total / 1e9:.3f} GB in {out}")
    return {"out": str(out), "build_id": rel.get("build_id"), "kind": rel.get("kind"),
            "release_sha256": rel.get("release_sha256"), "tiers": want_tiers, "tier_keys": keys,
            "files": len(entries), "members": len(st.sizes), "part_bytes": part_bytes, "parts": parts,
            "kept": kept, "written": written, "extras": xs, "total_bytes": total,
            "resumed": prev is not None}


# --- import (pull --from-dir) -------------------------------------------------------------------------------

def read_manifest(bundle: Path) -> dict[str, str]:
    """``{name: sha256}`` of ``MANIFEST.sha256``; only bundle names are accepted (``bad_release`` otherwise)."""
    p = bundle / MANIFEST
    try:
        text = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise PullError("not_verified", f"{bundle} has no {MANIFEST}: the export did not finish or not every file "
                                        f"was copied; copy the whole directory again", 1,
                        bad=[{"path": MANIFEST, "reason": "missing"}])
    except (OSError, UnicodeDecodeError) as e:
        raise PullError("bad_release", f"{p} is unreadable ({e})", 2)
    out: dict[str, str] = {}
    for i, ln in enumerate(text.splitlines(), 1):
        m = _MANIFEST_LINE.match(ln)
        name = m.group(2) if m else None
        ok = name is not None and (name in (RELEASE_FILE, BUNDLE_FILE) or _PART_RE.match(name) or (
            name.startswith(EXTRA_DIR + "/") and _EXTRA_RE.match(name[len(EXTRA_DIR) + 1:])))
        if not ok or name in out:
            raise PullError("bad_release", f"{p} line {i}: {ln[:80]!r} is not a bundle file line (unusable or repeated "
                                           f"name); refusing the bundle", 2)
        out[name] = m.group(1)
    for need in (RELEASE_FILE, BUNDLE_FILE):
        if need not in out:
            raise PullError("bad_release", f"{p} does not list {need}; refusing the bundle", 2)
    return out


def _checked_json(bundle: Path, name: str, manifest: dict) -> tuple[dict, bytes]:
    p = bundle / name
    try:
        raw = p.read_bytes()
    except OSError:
        raise PullError("not_verified", f"{p} is missing; copy the whole bundle directory again", 1,
                        bad=[{"path": name, "reason": "missing"}])
    if hashlib.sha256(raw).hexdigest() != manifest[name]:
        raise PullError("bad_release", f"{p} is not the file this bundle was exported with (sha256 differs from "
                                       f"{MANIFEST}): stale or edited; refusing the bundle", 2)
    try:
        return json.loads(raw.decode("utf-8")), raw
    except (UnicodeDecodeError, ValueError) as e:
        raise PullError("bad_release", f"{p} is unreadable ({e})", 2)


def _check_files(bundle: Path, manifest: dict, b: dict) -> list[dict]:
    """Every part and extra: present, of its size, hashing to its manifest line. Returns the bad ones."""
    listed = {x["name"]: x for x in b["parts"]} | {f"{EXTRA_DIR}/{x['name']}": x for x in b["extras"]}
    bad = []
    for name, sha in manifest.items():
        if name in (RELEASE_FILE, BUNDLE_FILE):
            continue
        p = bundle / name
        want = listed[name]
        if not p.is_file():
            bad.append({"path": name, "reason": "missing"})
        elif p.stat().st_size != want["bytes"]:
            bad.append({"path": name, "reason": f"size {p.stat().st_size}, the bundle says {want['bytes']}"})
        elif _sha256_file(p) != sha:
            bad.append({"path": name, "reason": "sha256 differs"})
    return bad


def _check_bundle(b, rel: dict, manifest: dict, where: Path) -> dict:
    if not isinstance(b, dict) or b.get("schema") != BUNDLE_SCHEMA or b.get("state") != "complete":
        raise PullError("bad_release", f"{where}/{BUNDLE_FILE} is not a complete {BUNDLE_SCHEMA} file", 2)
    if b.get("release_sha256") != rel.get("release_sha256") or b.get("build_id") != rel.get("build_id"):
        raise PullError("bad_release", f"{where}/{RELEASE_FILE} (release {str(rel.get('release_sha256'))[:12]}) is "
                                       f"not the release the bundle was exported from "
                                       f"({str(b.get('release_sha256'))[:12]}): stale; refusing the bundle", 2)
    parts, extras = b.get("parts"), b.get("extras")
    try:
        pb = int(b.get("part_bytes"))
        names = [x["name"] for x in parts]
        ok = (names == [part_name(i) for i in range(len(parts))] and 0 < pb <= PART_BYTES
              and all(isinstance(x["bytes"], int) and 0 < x["bytes"] <= pb for x in parts)
              and sum(x["bytes"] for x in parts) == b.get("total_bytes")
              and all(_EXTRA_RE.match(x["name"]) and isinstance(x["bytes"], int) for x in extras)
              and isinstance(b.get("tiers"), list))
    except (TypeError, KeyError, ValueError):
        ok = False
    if not ok:
        raise PullError("bad_release", f"{where}/{BUNDLE_FILE} has an unusable part or extra list", 2)
    listed = set(names) | {f"{EXTRA_DIR}/{x['name']}" for x in extras} | {RELEASE_FILE, BUNDLE_FILE}
    if listed != set(manifest):
        raise PullError("bad_release", f"{where}/{MANIFEST} and {BUNDLE_FILE} list different files; refusing the "
                                       f"bundle", 2)
    return b


class _Concat:
    """The parts read one after the other as one file (for ``tarfile`` stream mode)."""

    def __init__(self, paths: list[Path]):
        self.paths, self.i, self.f = list(paths), 0, None

    def read(self, n: int = -1) -> bytes:
        out = []
        while n != 0 and self.i < len(self.paths):
            if self.f is None:
                self.f = open(self.paths[self.i], "rb")
            blk = self.f.read(n if n > 0 else _CHUNK)
            if not blk:
                self.f.close()
                self.f, self.i = None, self.i + 1
                continue
            out.append(blk)
            if n > 0:
                n -= len(blk)
        return b"".join(out)

    def close(self) -> None:
        if self.f is not None:
            self.f.close()
            self.f = None


def _place(to: Path, name: str, f) -> None:
    """Write one member to ``to/name`` (temporary file beside it, then rename). Tests replace it."""
    dst = to / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp-{os.getpid()}")
    try:
        with open(tmp, "wb") as o:
            shutil.copyfileobj(f, o, _CHUNK)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def _unstream(bundle: Path, b: dict, to: Path, all_entries: list[dict], entries: list[dict], log) -> dict:
    """Unpack the members of ``entries`` from the parts; every member must be one of ``all_entries`` (the bundle)."""
    files = {e["path"]: e for e in all_entries if e.get("kind") != "tree"}
    trees = {pid for e in all_entries if e.get("kind") == "tree" for pid in e.get("papers") or []}
    want_files = {e["path"] for e in entries if e.get("kind") != "tree"}
    want_trees = {pid for e in entries if e.get("kind") == "tree" for pid in e.get("papers") or []}
    seen: set[str] = set()
    n = {"written": 0, "kept": 0, "skipped": 0}
    src = _Concat([bundle / x["name"] for x in b["parts"]])
    dest = str(to)
    try:
        with tarfile.open(fileobj=src, mode="r|", encoding="utf-8") as tar:
            for m in tar:
                name = m.name
                parts = name.split("/")
                tree = (len(parts) >= 4 and parts[0] == "papers" and parts[1] in trees and parts[2] == "figures")
                if (not m.isreg() or name in seen or any(x in ("", ".", "..") or x.startswith(".") for x in parts)
                        or not (name in files or tree)):
                    raise PullError("bad_tar", f"{bundle}: unexpected member {name[:120]!r} in the parts", 1)
                try:
                    tarfile.data_filter(m, dest)
                except tarfile.FilterError as e:
                    raise PullError("bad_tar", f"{bundle}: member {name[:120]!r} refused ({e})", 1)
                seen.add(name)
                e = files.get(name)
                if e is not None and e["bytes"] != m.size:
                    raise PullError("bad_tar", f"{bundle}: member {name!r} has {m.size} bytes, release.json says "
                                               f"{e['bytes']}", 1)
                if not (name in want_files or (tree and parts[1] in want_trees)):
                    n["skipped"] += 1
                    continue
                p = to / name
                if e is not None and p.is_file():
                    if e.get("mutable"):  # a file the local tools rewrite: never overwritten once there
                        n["kept"] += 1
                        continue
                    if p.stat().st_size == e["bytes"] and _sha256_file(p) == e["sha256"]:
                        n["kept"] += 1
                        continue
                _place(to, name, tar.extractfile(m))
                n["written"] += 1
    except tarfile.TarError as e:
        raise PullError("bad_tar", f"{bundle}: the parts do not read as one tar ({e})", 1)
    finally:
        src.close()
    log(f"pull: {n['written']} files written, {n['kept']} kept, {n['skipped']} of other tiers skipped")
    return n


def pull_from_dir(bundle: Path, to: Path, *, tiers: list[str] | None = None, models: list[str] | None = None,
                  log=print) -> dict:
    """See the module notes. Raises ``PullError`` (2 refused, 1 not verified)."""
    bundle = Path(os.path.abspath(bundle))
    to = Path(os.path.abspath(to))
    if not bundle.is_dir():
        raise PullError("usage", f"--from-dir {bundle} is not a directory", 2)
    if _inside(to, bundle) or _inside(bundle, to):
        raise PullError("usage", f"--to {to} must be outside the bundle directory {bundle} (and not contain it)", 2)
    manifest = read_manifest(bundle)
    rel, raw = _checked_json(bundle, RELEASE_FILE, manifest)
    check_release(rel, f"{bundle}/{RELEASE_FILE}")
    b, _ = _checked_json(bundle, BUNDLE_FILE, manifest)
    _check_bundle(b, rel, manifest, bundle)
    try:
        b_tiers, all_entries = select(rel, b["tiers"], b.get("models"))
    except PullError as e:
        raise PullError("bad_release", f"{bundle}/{BUNDLE_FILE}: {e}", 2)
    if tiers or models:
        want_tiers, entries = select(rel, tiers or b_tiers, models or b.get("models"))
        have = {e["path"] for e in all_entries}
        extra = sorted({tier_key(e) for e in entries if e["path"] not in have})
        if extra:
            raise PullError("usage", f"the bundle does not hold {extra} (it holds {', '.join(b['tier_keys'])}); export "
                                     f"them on the server", 2)
    else:
        want_tiers, entries = b_tiers, all_entries
    to.mkdir(parents=True, exist_ok=True)
    _check_target(to, rel)
    pulled = _read_pulled(to)
    done_tars = set(pulled.get("unpacked") or [])
    need = check_space(to, entries, done_tars, what="to unpack")
    log(f"pull: checking {len(b['parts'])} part(s) and {len(b['extras'])} extra file(s) of {bundle}")
    bad = _check_files(bundle, manifest, b)
    if bad:
        raise PullError("not_verified", f"{len(bad)} file(s) of the bundle do not verify (first {bad[0]['path']}: "
                                        f"{bad[0]['reason']}); copy them (or the whole directory) again and run the "
                                        f"same command", 1, bad=bad)
    keys = sorted({tier_key(e) for e in entries})
    pulled = claim(to, rel, raw, keys, _src_name(bundle), pulled, done_tars)
    log(f"pull: {len(entries)} entries from {bundle}")
    counts = _unstream(bundle, b, to, all_entries, entries, log)
    res = finish(to, rel, entries, keys, pulled, done_tars, want_tiers, need)
    res.update(from_dir=str(bundle), members=counts,
               extras=[{"name": x["name"], "path": str(bundle / EXTRA_DIR / x["name"]), "bytes": x["bytes"]}
                       for x in b["extras"]])
    return res

