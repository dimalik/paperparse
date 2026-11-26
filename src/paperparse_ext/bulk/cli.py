"""``paperparse-bulk`` / ``python -m paperparse_ext.bulk`` — one JSON object on stdout.

    paperparse-bulk [--corpus DIR] meta acl (--from DIR | --download)
    paperparse-bulk add-ids FILE [--set NAME] [--priority N]
    paperparse-bulk plan [--scope FILE] [--ppm 16] [--apply]
    paperparse-bulk fetch [--rule NAME]… [--limit N] [--max-gb G] [--min-free-gb 20] [--resume-host HOST]…
    paperparse-bulk status

Exit codes: 0 ok, 2 usage, 3 not found (no state database, missing file or directory).
Corpus directory: ``--corpus DIR``, else ``$PAPERPARSE_CORPUS``, else ``~/.local/share/paperparse/corpus``.
State: ``<corpus>/bulk/bulk.sqlite``.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

from ..corpus.bundle import corpus_dir
from . import acl, idlist
from .fetch import fetch, host_of
from .net import Client, NetError, spacing_for
from .plan import ScopeError, compute_plan, load_scope
from .state import State, StateError, state_path

__all__ = ["main"]


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=1))


class _UsageError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # JSON on stdout instead of argparse's usage text
        raise _UsageError(f"{self.prog}: {message}")


def _fail(code: str, message: str, exit_code: int, **extra) -> int:
    print(f"error: {message}", file=sys.stderr)
    _print({"error": {"code": code, "message": message, **extra}})
    return exit_code


def _build() -> argparse.ArgumentParser:
    ap = _Parser(prog="paperparse-bulk", description="Bulk corpus: metadata, plan, polite PDF download.")
    ap.add_argument("--corpus", help="corpus directory (default $PAPERPARSE_CORPUS or "
                                     "~/.local/share/paperparse/corpus)")
    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=_Parser)

    def cmd(name, help_):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--corpus", default=argparse.SUPPRESS, help="as the global --corpus")
        return p

    p = cmd("meta", "load ACL Anthology metadata into the state database")
    p.add_argument("source", choices=["acl"])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--from", dest="from_dir", metavar="DIR", help="directory of Anthology *.xml files")
    g.add_argument("--download", action="store_true",
                   help="download the acl-anthology tarball (one request) and extract data/xml/*.xml")
    p = cmd("add-ids", "load a text file of arXiv / Anthology references")
    p.add_argument("file")
    p.add_argument("--set", dest="set_name", default="seeds")
    p.add_argument("--priority", type=int, default=None,
                   help="override the matching rule's priority for these ids (default: the rule's)")
    p = cmd("plan", "assign scope rules, dedup, estimate; writes only with --apply")
    p.add_argument("--scope", help="scope file (default: the built-in scopes/default.json)")
    p.add_argument("--ppm", type=float, default=16.0, help="parse speed in pages per minute")
    p.add_argument("--apply", action="store_true")
    p = cmd("fetch", "download planned PDFs into <corpus>/pdfs/")
    p.add_argument("--rule", action="append", dest="rules", metavar="NAME")
    p.add_argument("--limit", type=int)
    p.add_argument("--max-gb", type=float)
    p.add_argument("--min-free-gb", type=float, default=20.0)
    p.add_argument("--resume-host", action="append", dest="resume_hosts", metavar="HOST")
    cmd("status", "counts by state, rule and host; remaining download time")
    return ap


def _open(corpus: Path, readonly: bool = False) -> State:
    return State(state_path(corpus), readonly=readonly)


def _meta(a, corpus: Path) -> int:
    meta_dir = corpus / "bulk" / "meta"
    if a.from_dir:
        d = Path(a.from_dir).expanduser()
        if not d.is_dir():
            return _fail("not_found", f"no such directory: {d}", 3)
        out = {"source": "acl", "from": str(d)}
    else:
        meta_dir.mkdir(parents=True, exist_ok=True)
        tar = meta_dir / f"acl-anthology-{time.strftime('%Y%m%d')}.tar.gz"
        part = tar.with_name(tar.name + ".part")
        try:
            status, n = Client().download(acl.TARBALL_URL, part, 4 * 1024 ** 3)
        except NetError as e:
            return _fail("network", f"tarball download failed: {e}", 1)
        if status != 200:
            part.unlink(missing_ok=True)
            return _fail("network", f"tarball download: status {status}", 1)
        part.replace(tar)
        d = meta_dir / "acl-xml"
        out = {"source": "acl", "tarball": str(tar), "bytes": n, "extract": acl.extract_xml(tar, d)}
    st = _open(corpus)
    try:
        stats = acl.load(d, st)
        st.set_meta("acl_load", json.dumps({k: v for k, v in stats.items() if k not in ("errors", "mismatches")}))
    finally:
        st.close()
    out.update(stats)
    _print(out)
    return 0


def _add_ids(a, corpus: Path) -> int:
    f = Path(a.file).expanduser()
    if not f.is_file():
        return _fail("not_found", f"no such file: {f}", 3)
    res = idlist.read_ids(f)
    st = _open(corpus)
    try:
        counts = st.upsert_ids(res["items"], a.set_name, a.priority)
    finally:
        st.close()
    _print({"set": a.set_name, "priority_override": a.priority, "accepted": len(res["items"]), **counts,
            "ids": [i["item_id"] for i in res["items"]], "rejected": res["rejected"]})
    return 0


def _plan(a, corpus: Path) -> int:
    try:
        scope = load_scope(Path(a.scope).expanduser() if a.scope else None)
    except FileNotFoundError:
        return _fail("not_found", f"no such scope file: {a.scope}", 3)
    except ScopeError as e:
        return _fail("bad_scope", str(e), 2)
    if a.ppm <= 0:
        return _fail("usage", "--ppm must be positive", 2)
    try:
        st = _open(corpus, readonly=not a.apply)
    except StateError as e:
        return _fail("not_found", str(e), 3)
    try:
        res = compute_plan(st.items(), scope, a.ppm)
        if a.apply:
            st.apply_plan(res["changes"])
        load_stats = st.get_meta("acl_load")
    finally:
        st.close()
    _print({"applied": bool(a.apply), "scope": str(a.scope or "default"), **res["report"],
            "acl_load": json.loads(load_stats) if load_stats else None})
    return 0


def _fetch(a, corpus: Path) -> int:
    try:
        st = _open(corpus)
    except StateError as e:
        return _fail("not_found", str(e), 3)
    stop = threading.Event()
    old = {}

    def handler(signum, frame):
        stop.set()
    for s in (signal.SIGINT, signal.SIGTERM):
        try:
            old[s] = signal.signal(s, handler)
        except ValueError:  # not the main thread
            pass
    try:
        out = fetch(st, corpus, Client(), rules=a.rules, limit=a.limit, max_gb=a.max_gb,
                    min_free_gb=a.min_free_gb, resume_hosts=a.resume_hosts, stop_event=stop)
    finally:
        for s, h in old.items():
            signal.signal(s, h)
        st.close()
    _print(out)
    return 0


def status_report(st: State) -> dict:
    rows = st.light_rows()
    by_state = Counter(r["state"] for r in rows)
    by_rule: dict[str, Counter] = defaultdict(Counter)
    by_host: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        by_rule[r["rule"] or "-"][r["state"]] += 1
        by_host[host_of(r["pdf_url"]) or "-"][r["state"]] += 1
    hosts = {h["host"]: h for h in st.hosts()}
    host_out = {}
    for h, c in sorted(by_host.items()):
        hr = hosts.get(h, {})
        planned = c.get("planned", 0)
        host_out[h] = {"by_state": dict(sorted(c.items())),
                       "consecutive_failures": hr.get("consecutive_failures", 0), "pauses": hr.get("pauses", 0),
                       "paused_until": hr.get("paused_until"), "halted": bool(hr.get("halted", 0)),
                       "remaining_download_seconds": planned * spacing_for(h) if h != "-" else 0}
    have = [r for r in rows if r["pdf_sha256"]]
    pages = [r["n_pages"] for r in have if r["n_pages"]]
    return {
        "items": len(rows), "by_state": dict(sorted(by_state.items())),
        "by_rule": {k: dict(sorted(v.items())) for k, v in sorted(by_rule.items())},
        "by_host": host_out, "bytes": sum(r["bytes"] or 0 for r in have),
        "mean_n_pages": round(sum(pages) / len(pages), 2) if pages else None,
        "remaining_download_seconds": max((v["remaining_download_seconds"] for v in host_out.values()),
                                          default=0),
    }


def _status(a, corpus: Path) -> int:
    try:
        st = _open(corpus, readonly=True)
    except StateError as e:
        return _fail("not_found", str(e), 3)
    try:
        _print(status_report(st))
    finally:
        st.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        a = _build().parse_args(argv)
    except _UsageError as e:
        return _fail("usage", str(e), 2)
    corpus = corpus_dir(a.corpus)
    try:
        return {"meta": _meta, "add-ids": _add_ids, "plan": _plan, "fetch": _fetch,
                "status": _status}[a.cmd](a, corpus)
    except StateError as e:
        return _fail("state", str(e), 2)
