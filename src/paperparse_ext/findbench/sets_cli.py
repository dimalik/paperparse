"""``paperparse-findbench sets build | status | fetch`` and ``gold sheet | apply`` (PKG-20261127-180).

- ``sets build --index DIR [--endpoint URL]… [--redo]``: runs the index stage ``benchsets`` (same as
  ``paperparse-index run benchsets``); the stage's exit code.
- ``sets status --index DIR``: the table of ``bench/sets/manifest.json`` (set, n, minimum, counts), G150
  and whether the stage is current.
- ``sets fetch --index DIR [--only NAME]…``: downloads the published sets into ``bench/sets/cache/``
  (Hugging Face and GitHub; ``HF_TOKEN`` for gated CiteME; the only command of this package that uses
  the network; ``--only litsearch_mteb`` for the 34 MB LitSearch corpus).
- ``gold sheet --index DIR``: rewrites ``bench/gold/audit-queries.tsv`` and ``results-labels.tsv``.
- ``gold apply --index DIR --sheet FILE``: applies a filled sheet's verdicts and re-freezes
  ``bench/gold/core.jsonl`` (exit 2 naming the row on an invalid verdict).
- ``agent-score (--sessions DIR | --run FILE) --queries FILE --judgments FILE [--baseline-run FILE]``:
  recall@50 / precision@20 of find sessions (or a run file) against gold ∪ pooled judgments; with a
  baseline run, gate G-AG (exit 1 when it fails; exit 4 ``gate_invalid`` when an arm misses a query or,
  with ``--judged``, the pool is incomplete). PKG-20261127-183, ``findbench.agentbench``.
  ``--baseline-sessions DIR [--gate]`` (PKG-20261128-187): gate G-AG-X of external candidates, arm C
  (``--sessions``) against arm B (sessions without external commands); advisory (exit 0, ``warnings``)
  unless ``--gate`` (exit 1 failed, exit 4 ``gate_invalid`` / ``gate_not_decided``).

One JSON object on stdout; messages on stderr. Exit codes: 0 ok, 1 gate failed, 2 usage / bad sheet,
3 not found, 5 service down.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

__all__ = ["main"]


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True))


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="paperparse-findbench", description="query sets and the core gold")
    sub = ap.add_subparsers(dest="group", required=True)
    s = sub.add_parser("sets").add_subparsers(dest="cmd", required=True)
    b = s.add_parser("build", help="run the benchsets stage")
    b.add_argument("--index", required=True, type=Path)
    b.add_argument("--endpoint", action="append", metavar="URL", help="a local OpenAI-compatible base URL")
    b.add_argument("--redo", action="store_true")
    st = s.add_parser("status", help="sets, sizes, minimums, G150")
    st.add_argument("--index", required=True, type=Path)
    f = s.add_parser("fetch", help="download the published sets into bench/sets/cache/")
    f.add_argument("--index", required=True, type=Path)
    f.add_argument("--only", action="append", metavar="NAME")
    g = sub.add_parser("gold").add_subparsers(dest="cmd", required=True)
    gs = g.add_parser("sheet", help="write the audit and results-label sheets")
    gs.add_argument("--index", required=True, type=Path)
    ga = g.add_parser("apply", help="apply a filled sheet and re-freeze core.jsonl")
    ga.add_argument("--index", required=True, type=Path)
    ga.add_argument("--sheet", required=True, type=Path)
    ag = sub.add_parser("agent-score", help="score find sessions (G-AG) against gold and pooled judgments")
    src = ag.add_mutually_exclusive_group(required=True)
    src.add_argument("--sessions", type=Path, metavar="DIR", help="DIR/<qid>/find.json or DIR/<qid>.json")
    src.add_argument("--run", type=Path, metavar="FILE", help="run lines {qid, hits: [{paper_id, rank}]}")
    ag.add_argument("--queries", required=True, type=Path, metavar="FILE", help="query lines {qid, gold.paper_ids}")
    ag.add_argument("--judgments", required=True, type=Path, metavar="FILE",
                    help="pooled judgment lines {qid, paper_id, grade | relevant}")
    ag.add_argument("--judged", type=Path, metavar="FILE",
                    help="every pooled pair {qid, paper_id} sent to the judges (required with --baseline-run): "
                         "the gate refuses an incomplete pool")
    base = ag.add_mutually_exclusive_group()
    base.add_argument("--baseline-run", type=Path, metavar="FILE", help="arm A run lines: adds the G-AG gate")
    base.add_argument("--baseline-sessions", type=Path, metavar="DIR",
                      help="arm B sessions (no external commands): adds the advisory G-AG-X gate for --sessions")
    ag.add_argument("--gate", action="store_true", help="make G-AG-X blocking (exit 1 / 4 instead of a warning)")
    ag.add_argument("--min-grade", type=int, default=2, choices=[1, 2], help="a judged grade >= this is relevant")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    if a.group == "agent-score":
        return _agent_score(a)
    from ..index.stage_benchsets import CACHE_DIR, GOLD_DIR, SETS_DIR
    root = Path(a.index)
    if a.group == "sets" and a.cmd == "build":
        from ..index.layout import Layout
        from ..index.stages import StageError, run_stage
        try:
            rc, rep = run_stage(Layout(root), "benchsets", redo=a.redo, options={"endpoint": a.endpoint})
        except StageError as e:
            _print({"error": {"code": e.code, "message": str(e), **e.extra}})
            return e.exit_code
        _print(rep)
        return rc
    if a.group == "sets" and a.cmd == "status":
        mp = root / SETS_DIR / "manifest.json"
        if not mp.is_file():
            _print({"error": {"code": "not_found", "message": f"{mp} missing; run sets build"}})
            return 3
        from .sets_common import read_text
        man = json.loads(read_text(mp))
        from ..index.layout import Layout
        from ..index.stages import StageError, load_config, stage_current
        try:
            ok, why = stage_current(Layout(root), load_config(Layout(root)), "benchsets")
        except StageError as e:
            ok, why = False, str(e)
        for k, v in man["sets"].items():
            print(f"{v['label']:<28} n {v['n']:>5}  minimum {v['minimum']:>5}  counts {str(v['counts']).lower()}",
                  file=sys.stderr)
        _print({"sets": {k: {"n": v["n"], "minimum": v["minimum"], "counts": v["counts"]} for k, v in man["sets"].items()},
                "core": man["core"], "current": ok, "why": why or None})
        return 0
    if a.group == "sets" and a.cmd == "fetch":
        from .sets_common import SourceFormatError
        from .sets_sources import SOURCES, fetch
        res, bad = {}, {}
        for name in a.only or [k for k in SOURCES if k != "litsearch_mteb"]:
            try:
                res[name] = fetch(name, root / CACHE_DIR, log=lambda s: print(s, file=sys.stderr))
            except KeyError:
                bad[name] = f"unknown source; known: {sorted(SOURCES)}"
            except (OSError, ValueError, SourceFormatError) as e:
                bad[name] = f"{type(e).__name__}: {e}"
        _print({"fetched": {k: len(v) for k, v in res.items()}, "failed": bad})
        return 1 if bad else 0
    from . import gold_core
    from .review import SheetError
    gdir = root / GOLD_DIR
    if a.cmd == "sheet":
        from .sets_common import Corpus, read_set
        if not (gdir / gold_core.BUILT).is_file():
            _print({"error": {"code": "not_found", "message": "run sets build first"}})
            return 3
        _print(gold_core.write_sheets(gdir, read_set(gdir / gold_core.CORE),
                                      Corpus(root)))
        return 0
    from ..index.stages import StageError
    try:
        res = gold_core.apply_sheet(root, a.sheet)
    except StageError as e:  # the index lock is held by a run
        _print({"error": {"code": e.code, "message": str(e)}})
        return e.exit_code
    except SheetError as e:
        _print({"error": {"code": "bad_sheet", "message": str(e)}})
        return 2
    except FileNotFoundError as e:
        _print({"error": {"code": "not_found", "message": str(e)}})
        return 3
    _print(res)
    return 0


def _agent_score(a) -> int:
    from .agentbench import agent_score
    from .sets_common import BlindPath
    try:
        res = agent_score(queries_path=a.queries, judgments_path=a.judgments, sessions_dir=a.sessions,
                          run_path=a.run, baseline_path=a.baseline_run, min_grade=a.min_grade,
                          judged_path=a.judged, baseline_sessions_dir=a.baseline_sessions, gate_blocking=a.gate)
    except FileNotFoundError as e:
        _print({"error": {"code": "not_found", "message": str(e)}})
        return 3
    except BlindPath as e:
        _print({"error": {"code": "blind_path", "message": str(e)}})
        return 2
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        _print({"error": {"code": "usage", "message": f"{type(e).__name__}: {e}"}})
        return 2
    gate = res.get("gate")
    if gate and gate["name"] == "G-AG-X":
        if gate["advisory"]:
            _print(res)
            return 0
        if gate["invalid"] or not gate["decided"]:
            code = "gate_invalid" if gate["invalid"] else "gate_not_decided"
            res["error"] = {"code": code, "message": gate["warning"]}
            _print(res)
            return 4
        _print(res)
        return 0 if gate["pass"] else 1
    if gate and gate["invalid"]:
        res["error"] = {"code": "gate_invalid", "message": f"G-AG cannot be decided: {gate['invalid']}"}
        _print(res)
        return 4
    _print(res)
    return 1 if gate and not gate["pass"] else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
