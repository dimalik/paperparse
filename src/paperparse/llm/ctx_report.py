"""Context-budget report over the LLM cache (no LLM calls; read-only).

    python -m paperparse.llm.ctx_report cache/llm [--ctx-size 65536] [--model-tag TAG]

llama.cpp's ``--parallel N`` splits ``--ctx-size`` across N slots, so a request needs
``prompt_tokens + max_tokens`` (strict: the answer may use its whole budget) to fit
``ctx_size / N``; ``prompt_tokens + completion_tokens`` is what cached answers actually
used (observed). Per stage and overall the report prints entry counts, max and p99 of
``prompt_tokens``, the strict and observed maxima, and for N in {1, 2, 4} the entries
whose strict / observed need exceeds the slot. Entries without usage are counted and
skipped; failure records (failed attempts, see `LLMCache.put_failure`) are not entries.
Recommendation: the largest N with zero strict overflows; stages that overflow
at the next larger N are named.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

__all__ = ["Entry", "scan", "build_report", "recommend", "format_report", "main"]

NS = (1, 2, 4)
ALL = "(all)"


@dataclass(frozen=True)
class Entry:
    stage: str
    prompt_tokens: int | None
    completion_tokens: int | None
    max_tokens: int

    @property
    def has_usage(self) -> bool:
        return self.prompt_tokens is not None

    @property
    def strict(self) -> int:
        return (self.prompt_tokens or 0) + self.max_tokens

    @property
    def observed(self) -> int:
        return (self.prompt_tokens or 0) + (self.completion_tokens or 0)


def _int(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def scan(cache_dir: str | Path, model_tag: str | None = None) -> tuple[list[Entry], int]:
    """(entries, unreadable files) of a cache directory ``<dir>/<xx>/<key>.json``;
    failure records are skipped (neither an entry nor unreadable)."""
    entries: list[Entry] = []
    bad = 0
    for p in sorted(Path(cache_dir).glob("*/*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            req, resp = d["request"], d["response"]
        except (OSError, ValueError, KeyError, TypeError):
            bad += 1
            continue
        if isinstance(d, dict) and "failure" in d:
            continue  # a failure record (failed attempt), not an answer entry
        if model_tag is not None and req.get("model_tag") != model_tag:
            continue
        usage = resp.get("usage") if isinstance(resp, dict) else None
        usage = usage if isinstance(usage, dict) else {}
        entries.append(Entry(stage=str(req.get("stage")),
                             prompt_tokens=_int(usage.get("prompt_tokens")),
                             completion_tokens=_int(usage.get("completion_tokens")),
                             max_tokens=_int(req.get("max_tokens")) or 0))
    return entries, bad


def _p99(values: list[int]) -> int | None:
    if not values:
        return None
    v = sorted(values)
    return v[max(0, math.ceil(0.99 * len(v)) - 1)]  # nearest rank


def _stats(es: list[Entry], ctx_size: int, ns: Iterable[int]) -> dict[str, Any]:
    used = [e for e in es if e.has_usage]
    out: dict[str, Any] = {
        "entries": len(es), "no_usage": len(es) - len(used),
        "max_prompt": max((e.prompt_tokens or 0 for e in used), default=None),
        "p99_prompt": _p99([e.prompt_tokens or 0 for e in used]),
        "max_strict": max((e.strict for e in used), default=None),
        "max_observed": max((e.observed for e in used), default=None),
        "overflow": {},
    }
    for n in ns:
        slot = ctx_size // n
        s = sum(1 for e in used if e.strict > slot)
        o = sum(1 for e in used if e.observed > slot)
        out["overflow"][n] = {"slot": slot, "strict": s, "observed": o,
                              "strict_share": s / len(used) if used else 0.0,
                              "observed_share": o / len(used) if used else 0.0}
    return out


def build_report(entries: list[Entry], ctx_size: int = 65536,
                 ns: Iterable[int] = NS) -> dict[str, Any]:
    """``{"ctx_size", "ns", "stages": {stage: stats}, "all": stats}``."""
    ns = tuple(ns)
    by: dict[str, list[Entry]] = {}
    for e in entries:
        by.setdefault(e.stage, []).append(e)
    return {"ctx_size": ctx_size, "ns": ns,
            "stages": {k: _stats(v, ctx_size, ns) for k, v in sorted(by.items())},
            "all": _stats(entries, ctx_size, ns)}


def recommend(rep: dict[str, Any]) -> tuple[int, dict[int, list[str]]]:
    """(largest N with zero strict overflows (1 if none), {larger N: overflowing stages})."""
    ns = sorted(rep["ns"])
    ok = [n for n in ns if rep["all"]["overflow"][n]["strict"] == 0]
    best = max(ok) if ok else 1
    over = {n: sorted(s for s, st in rep["stages"].items() if st["overflow"][n]["strict"])
            for n in ns if n > best}
    return best, over


def _f(x: Any) -> str:
    return "—" if x is None else str(x)


def format_report(rep: dict[str, Any]) -> str:
    ns = rep["ns"]
    head = ("| stage | entries | no usage | max prompt | p99 prompt | max strict | "
            "max observed | " + " | ".join(f"N={n} strict / observed" for n in ns) + " |")
    L = [f"Context-budget report (ctx-size {rep['ctx_size']}; slot = ctx-size / N: "
         + ", ".join(f"N={n} -> {rep['ctx_size'] // n}" for n in ns) + ")", "",
         head, "|---|" + "---:|" * (6 + len(ns))]
    rows = list(rep["stages"].items()) + [(ALL, rep["all"])]
    for name, st in rows:
        cells = [f"{st['overflow'][n]['strict']} ({100 * st['overflow'][n]['strict_share']:.1f}%)"
                 f" / {st['overflow'][n]['observed']} "
                 f"({100 * st['overflow'][n]['observed_share']:.1f}%)" for n in ns]
        L.append(f"| {name} | {st['entries']} | {st['no_usage']} | {_f(st['max_prompt'])} | "
                 f"{_f(st['p99_prompt'])} | {_f(st['max_strict'])} | "
                 f"{_f(st['max_observed'])} | " + " | ".join(cells) + " |")
    best, over = recommend(rep)
    L += ["", f"Recommendation: --parallel {best} (slot {rep['ctx_size'] // best} tokens): "
              f"the largest N without a strict overflow."]
    for n, stages in over.items():
        if stages:
            L.append(f"At --parallel {n} strict overflows only in: {', '.join(stages)}.")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m paperparse.llm.ctx_report",
                                 description=__doc__.splitlines()[0])
    ap.add_argument("cache_dir", type=Path)
    ap.add_argument("--ctx-size", type=int, default=65536)
    ap.add_argument("--model-tag", default=None, help="only entries of this model tag")
    args = ap.parse_args(argv)
    if not args.cache_dir.is_dir():
        print(f"error: {args.cache_dir} is not a directory", file=sys.stderr)
        return 2
    entries, bad = scan(args.cache_dir, args.model_tag)
    print(format_report(build_report(entries, args.ctx_size)))
    if bad:
        print(f"\n{bad} unreadable cache file(s) skipped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
