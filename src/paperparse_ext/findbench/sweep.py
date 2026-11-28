"""The sweep runner (design part 2 §15; PKG-20261127-186): every tunable is decided by a sweep written down
before the run in ``configs/sweeps-85k.json`` (schema ``paperparse-sweeps/1``).

- ``load(file)`` validates the file; ``knob(name)`` is the registry of what a sweep may vary: a search
  parameter of ``corpus.search`` (``params``; a dict parameter by ``<name>.<key>``), a field of a
  ``findbench-variants/3`` variant (``embedder``, ``dims``, ``precision``, ``query_template``, ``text_form``,
  ``card_profile``, ``pool``, ``first_stage``, ``rerank_model``, ``rerank_pool``, ``rerank_input``,
  ``lists.<list>``, ``kinds.<kind>``), an artefact of ``sweep_index`` (``tokenizer``, ``chunk.max_tokens``,
  ``chunk.overlap``, ``ann.<type>.<param>``) or a citation-expansion parameter (``graph.*``). A sweep naming
  anything else is ``blocked: knob missing <name>``; the run continues with the next sweep.
- ``expand(sweep, state)`` → arms: a non-joint sweep varies one parameter at a time around the current state
  (the adopted value, else the sweep's default: ``default arm + Σ (values − 1)``); a joint sweep is the
  Cartesian product. Arm names are ``<id>:<param>=<value>,…`` over every parameter of the sweep. The default
  arm (the current state) is always included; ``comparison`` arms (hosted embedders) are scored and shown,
  never selectable.
- ``select(sweep, ev, arms)`` (tuning split only: ``gates.Evidence.qids(role="select")``): the best arm by the
  primary metric; candidates = arms whose paired interval (over split units) against the best includes 0; the
  winner is the first candidate in ``tiebreak`` order (the default arm is always first). It replaces the default
  only with a gain ≥ ``min_gain`` points whose interval excludes 0, with ≥ ``gates.MIN_UNITS`` split units and
  fully judged pools; a ``must_not_lose`` set losing more than 1 point skips to the next candidate; a sweep with
  ``human_sign`` needs the gain's sign on the human-origin sets (addendum C-rules PKG-180). Rules ``noninferior``
  (S-B4: agreement with the ``reference`` arm ≥ 1 − ``max_loss``, then the lowest p95) and ``first_stage`` (S-N:
  the ann recall table) choose by cost among the arms that meet a floor.
- ``confirm(sweep, selection, ev)``: held-out split (G150 included); ``gates._confirm`` (≥ 10 held-out units,
  full judged coverage, same sign and ≥ half the tuning gain). A deciding held-out side that disagrees →
  ``not confirmed`` (default kept); too few units / unjudged → the tuning choice stands, labelled.
  Non-inferiority choices carry an advisory held-out check only.
- ``evaluate`` / ``drive``: see ``drive``. State: ``bench/sweeps/state.json`` (atomic writes), run lines
  ``bench/sweeps/runs/`` (fingerprinted, so a resumed run never re-runs a finished arm).
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

__all__ = ["SCHEMA", "load", "knob", "Knob", "expand", "select", "confirm", "load_state", "save_state",
           "STATE_FILE", "RUNS_DIR", "SweepError", "arm_name", "make_variant", "sweep_sha256", "FINAL", "drive",
           "evaluate", "Services", "plan", "METRICS", "file_sha256", "DEFAULT_FILE", "EXIT_PENDING", "EXIT_FAILED",
           "EXIT_USAGE", "HOSTED_CEILING_USD"]

SCHEMA = "paperparse-sweeps/1"
STATE_FILE = "bench/sweeps/state.json"
RUNS_DIR = "bench/sweeps/runs"
DEFAULT_FILE = "configs/sweeps-85k.json"
KINDS = ("search", "index", "first_stage", "graph", "check")
WHERE = ("L", "Lg", "S")
RULES = ("gain", "noninferior", "first_stage", "graph", "check")
FINAL = ("adopted", "not confirmed", "default kept", "blocked", "checked")  # checked: S-J (not a tunable)
STATUSES = FINAL + ("pending", "failed")
POINT = 0.01
BASE_DEFAULT = "@base"   # a default read from the current configuration (e.g. which lists it has)
MUST_NOT_LOSE_POINTS = 1.0
P95_TIE = 1.05          # noninferior / first-stage rules: p95 within 5 % of the lowest is a tie (tiebreak decides)
HOSTED_CEILING_USD = 56.0
EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_PENDING = 0, 1, 2, 5
# metric names a sweep may declare (``report.score_runs_v3`` / ``metrics.score_query`` / computed here)
METRICS = ("primary_ndcg@10", "ndcg@10", "paper_ndcg@10", "paper_recall@20", "recall@100", "recall@pool",
           "primary_hit@1", "primary_hit@5", "number_hit@5_shown", "fail@20", "judged_hit@5", "ref_agree@50",
           "ann_recall@100", "graph_recall@100", "graph_precision@20", "kappa")
LOWER_IS_BETTER = {"fail@20"}


class SweepError(ValueError):
    """The sweep file does not validate (exit 2)."""


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canon(obj) -> str:
    from paperparse_ext.index.layout import dumps_line
    return dumps_line(obj)


def sweep_sha256(sweep: dict) -> str:
    return hashlib.sha256(_canon(sweep).encode("utf-8")).hexdigest()


# --- knobs ----------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Knob:
    name: str
    kind: str            # param | variant | index | graph
    base: str            # the parameter / field it sets


VARIANT_FIELDS = ("embedder", "dims", "precision", "query_template", "text_form", "card_profile", "pool",
                  "first_stage", "rerank_model", "rerank_pool", "rerank_input")
INDEX_KNOBS = ("tokenizer", "chunk.max_tokens", "chunk.overlap")
ANN_KNOBS = ("ann.type", "ann.hnsw.M", "ann.hnsw.efConstruction", "ann.hnsw.efSearch", "ann.ivfpq.nlist",
             "ann.ivfpq.m", "ann.ivfpq.nprobe", "ann.binary.rescore", "ann.rescore")
GRAPH_KNOBS = ("graph.enabled", "graph.seeds", "graph.hops", "graph.per_seed", "graph.damping", "graph.hub_percentile")


def _dict_param_keys() -> dict[str, tuple]:
    from paperparse_ext.corpus import ftsplan
    from paperparse_ext.corpus.search import _FACET_KINDS, LISTS
    return {"bm25_weights": tuple(ftsplan.WEIGHT_COLUMNS), "list_weights": tuple(LISTS), "list_depth": tuple(LISTS),
            "facet_kind_weights": tuple(_FACET_KINDS)}


def knob(name: str) -> Knob | None:
    """The knob ``name`` or None (unknown: the sweep is blocked)."""
    from paperparse_ext.corpus.search import LISTS, PARAM_DEFAULTS, RERANK_KEYS
    if not isinstance(name, str):
        return None
    dicts = _dict_param_keys()
    if name in VARIANT_FIELDS:
        return Knob(name, "variant", name)
    if name in INDEX_KNOBS or name in ANN_KNOBS:
        return Knob(name, "index", name)
    if name in GRAPH_KNOBS:
        return Knob(name, "graph", name)
    head, dot, sub = name.partition(".")
    if dot and head == "lists" and sub in LISTS:
        return Knob(name, "variant", "lists")
    if dot and head == "kinds" and sub in ("section", "cite_context", "table_row"):
        return Knob(name, "variant", "add_kinds")
    if dot and head in dicts and sub in dicts[head]:
        return Knob(name, "param", head)
    if not dot and name in PARAM_DEFAULTS and name not in dicts and name not in ("pool", "agg") or name in RERANK_KEYS:
        return Knob(name, "param", name)
    if name == "agg":
        return Knob(name, "param", "agg")
    return None


# --- the sweep file -------------------------------------------------------------------------------

_REQUIRED = ("id", "title", "kind", "params", "joint", "default", "sets", "primary_metric", "secondary", "min_gain",
             "tiebreak", "needs", "where", "depends_on")
_NEEDS_RE = re.compile(r"^(none|llm|embed:[\w.@/+-]+|rerank:[\w.-]+|rebuild:(lex|chunk|ann)|hosted:[\w.@/+-]+)$")


def _check_sweep(s: dict, ids_before: set) -> list[str]:
    errs = []
    sid = s.get("id") if isinstance(s, dict) else None
    if not isinstance(s, dict):
        return ["a sweep must be an object"]
    miss = [k for k in _REQUIRED if k not in s]
    if miss:
        errs.append(f"{sid}: missing {miss}")
        return errs
    if not re.fullmatch(r"S-[A-Z][A-Z0-9]*", str(sid)):
        errs.append(f"{sid}: id must look like S-X")
    if s["kind"] not in KINDS:
        errs.append(f"{sid}: kind must be one of {KINDS}")
    if s.get("rule", "gain") not in RULES:
        errs.append(f"{sid}: rule must be one of {RULES}")
    if s["where"] not in WHERE:
        errs.append(f"{sid}: where must be one of {WHERE}")
    if not isinstance(s["params"], dict) or (not s["params"] and s["kind"] != "check"):
        errs.append(f"{sid}: params must be a non-empty object of lists")
    for p, vals in (s["params"] or {}).items():
        if not isinstance(vals, list) or not vals:
            errs.append(f"{sid}: params.{p} must be a non-empty list")
        elif len({_canon(v) for v in vals}) != len(vals):
            errs.append(f"{sid}: params.{p} has repeated values")
    if not isinstance(s["default"], dict) or set(s["default"]) != set(s["params"]):
        errs.append(f"{sid}: default must give one value for every parameter")
    else:
        for p, v in s["default"].items():
            if v == BASE_DEFAULT:
                continue  # the current configuration's value (base variant)
            if p in s["params"] and _canon(v) not in {_canon(x) for x in s["params"][p]}:
                errs.append(f"{sid}: default {p}={v!r} is not in its grid")
    sets = s["sets"]
    if not isinstance(sets, dict) or not isinstance(sets.get("primary"), list) or \
            not isinstance(sets.get("must_not_lose", []), list):
        errs.append(f"{sid}: sets must be {{primary: [...], must_not_lose: [...]}}")
    if s["primary_metric"] not in METRICS:
        errs.append(f"{sid}: primary_metric {s['primary_metric']!r} is not one of {METRICS}")
    if not isinstance(s["min_gain"], (int, float, dict)):
        errs.append(f"{sid}: min_gain must be points or {{param: points}}")
    if not isinstance(s["tiebreak"], list) or not all(isinstance(t, dict) for t in s["tiebreak"]):
        errs.append(f"{sid}: tiebreak must be a list of arm predicates (objects)")
    needs = s["needs"] if isinstance(s["needs"], list) else [s["needs"]]
    for n in needs:
        if not isinstance(n, str) or not _NEEDS_RE.match(n):
            errs.append(f"{sid}: needs {n!r} is not none | llm | embed:<arm> | rerank:<profile> | rebuild:<lex|chunk|ann>"
                        f" | hosted:<arm>")
    for d in s["depends_on"]:
        if d not in ids_before:
            errs.append(f"{sid}: depends_on {d} is not an earlier sweep")
    for c in s.get("comparison") or []:
        if not isinstance(c, dict) or set(c) - set(s["params"]):
            errs.append(f"{sid}: a comparison arm sets only the sweep's parameters")
    return errs


def load(path: Path) -> dict:
    """The validated sweep file (``SweepError`` names every problem). Unknown knobs are not an error here
    (the sweep is ``blocked`` at run time; ``unknown_knobs`` lists them)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SweepError(f"{path}: {type(e).__name__}: {e}")
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise SweepError(f"{path}: schema must be {SCHEMA!r}")
    sweeps = data.get("sweeps")
    if not isinstance(sweeps, list) or not sweeps:
        raise SweepError(f"{path}: sweeps must be a non-empty list")
    errs: list[str] = []
    seen: set = set()
    for s in sweeps:
        errs += _check_sweep(s, seen)
        sid = s.get("id") if isinstance(s, dict) else None
        if sid in seen:
            errs.append(f"{sid}: duplicate id")
        seen.add(sid)
    if errs:
        raise SweepError("; ".join(errs))
    data = dict(data)
    data["sha256"] = file_sha256(path)
    data["path"] = str(path)
    return data


def unknown_knobs(sweep: dict) -> list[str]:
    return [p for p in sweep.get("params") or {} if knob(p) is None]


# --- arms -----------------------------------------------------------------------------------------

def _fmt(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    if isinstance(v, (dict, list)):
        return _canon(v)
    return str(v)


def arm_name(sid: str, values: dict, order: Sequence[str]) -> str:
    """``<id>:<param>=<value>,…`` (parameters in the sweep's order), safe as a file name."""
    raw = sid + ":" + ",".join(f"{p}={_fmt(values[p])}" for p in order)
    return re.sub(r"[^A-Za-z0-9_.=@+,:~-]", "_", raw)[:200]


def base_value(p: str, base: dict | None, grid: list):
    """The value of knob ``p`` in the base variant (``@base`` defaults); without a base: the first grid value."""
    if base is None:
        return grid[0]
    k = knob(p)
    if k is None:
        return grid[0]
    if k.base == "lists":
        return p.split(".", 1)[1] in (base.get("lists") or [])
    if k.base == "add_kinds":
        return p.split(".", 1)[1] in (base.get("add_kinds") or [])
    if k.kind == "param":
        from paperparse_ext.corpus.search import resolve_params
        eff = resolve_params(base.get("params") or None)
        if "." in p:
            head, _, sub = p.partition(".")
            return (eff.get(head) or {}).get(sub, grid[0])
        return eff.get(p, grid[0])
    if p == "rerank_model":
        return (base.get("rerank") or {}).get("model") or "none"
    if p in ("text_form", "card_profile", "embedder", "query_template", "first_stage", "pool"):
        return base.get(p) if base.get(p) is not None else grid[0]
    return grid[0]


def reference_values(sweep: dict, state: dict, base: dict | None = None) -> dict:
    """The current state of the sweep's parameters: adopted by an earlier sweep, else its default (``@base``:
    the base variant's value)."""
    adopted = ((state or {}).get("adopted") or {}).get("values") or {}
    out = {}
    for p in sweep["params"]:
        if p in adopted:
            out[p] = copy.deepcopy(adopted[p])
        elif sweep["default"][p] == BASE_DEFAULT:
            out[p] = base_value(p, base, sweep["params"][p])
        else:
            out[p] = copy.deepcopy(sweep["default"][p])
    return out


def violates(sweep: dict, values: dict) -> str | None:
    """The first ``constraints`` entry (``{if: {p: v | [v]}, then: {p: [allowed]}}``) the values break."""
    for c in sweep.get("constraints") or []:
        cond = all(any(_canon(values.get(k)) == _canon(w) for w in (v if isinstance(v, list) else [v]))
                   for k, v in (c.get("if") or {}).items())
        if not cond:
            continue
        for k, allowed in (c.get("then") or {}).items():
            if not any(_canon(values.get(k)) == _canon(w) for w in allowed):
                return f"{k}={_fmt(values.get(k))} does not apply when {_canon(c['if'])}"
    return None


def expand(sweep: dict, state: dict | None = None, *, fix: dict | None = None, base: dict | None = None) -> list[dict]:
    """The sweep's arms: ``{name, values, changed, default, selectable, comparison}``; the default arm first.
    ``fix``: parameters held at a value (the re-check of S-E at the adopted dimension). Combinations breaking
    a ``constraints`` entry are left out (the default arm never is)."""
    order = list(sweep["params"])
    ref = reference_values(sweep, state or {}, base)
    ref.update(fix or {})
    grid = {p: ([fix[p]] if fix and p in fix else list(vals)) for p, vals in sweep["params"].items()}
    combos: list[dict] = [dict(ref)]
    if sweep.get("joint"):
        for prod in itertools.product(*(grid[p] for p in order)):
            combos.append(dict(zip(order, prod)))
    else:
        for p in order:
            for v in grid[p]:
                if _canon(v) != _canon(ref[p]):
                    combos.append({**ref, p: v})
    out, seen = [], set()
    for i, c in enumerate(combos):
        key = _canon(c)
        if key in seen or (i > 0 and violates(sweep, c)):
            continue
        seen.add(key)
        changed = [p for p in order if _canon(c[p]) != _canon(ref[p])]
        out.append({"name": arm_name(sweep["id"], c, order), "values": c, "changed": changed,
                    "default": not changed, "selectable": True, "comparison": False})
    for comp in sweep.get("comparison") or []:
        c = {**ref, **comp}
        out.append({"name": arm_name(sweep["id"], c, order), "values": c,
                    "changed": [p for p in order if _canon(c[p]) != _canon(ref[p])], "default": False,
                    "selectable": False, "comparison": True})
    if sweep.get("reference"):
        c = {**ref, **sweep["reference"]}
        same = next((a for a in out if _canon(a["values"]) == _canon(c)), None)
        if same is not None:  # an arm of the grid is the reference itself
            same["reference"] = True
        else:
            out.append({"name": f"{sweep['id']}:reference", "values": c, "changed": list(sweep["reference"]),
                        "default": False, "selectable": False, "comparison": False, "reference": True})
    return out


def tiebreak_index(sweep: dict, arm: dict, grid_pos: int) -> tuple:
    """Sort key of an arm in the sweep's declared order: the default arm first, then the first matching
    predicate (``{param: value | [values]}``, ``{"default": true}``), then the grid order."""
    if arm.get("default"):
        return (-1, (), grid_pos)
    for i, pred in enumerate(sweep.get("tiebreak") or []):
        ok = True
        for k, want in pred.items():
            if k in ("by", "orders"):
                continue
            if k == "default":
                ok = ok and bool(arm.get("default")) == bool(want)
                continue
            if k == "changed_to":  # every parameter the arm changes is set to this value (e.g. a list removed)
                ok = ok and bool(arm.get("changed")) and all(_canon(arm["values"][p]) == _canon(want)
                                                             for p in arm["changed"])
                continue
            have = arm["values"].get(k)
            wants = want if isinstance(want, list) else [want]
            ok = ok and any(_canon(have) == _canon(w) for w in wants)
        if ok and "by" in pred:  # lexicographic over parameters: rank in ``orders[p]`` if given, else the grid
            key = []
            for p in pred["by"]:
                seq = [_canon(x) for x in ((pred.get("orders") or {}).get(p) or sweep["params"].get(p) or [])]
                v = _canon(arm["values"].get(p))
                key.append(seq.index(v) if v in seq else len(seq))
            return (i, tuple(key), grid_pos)
        if ok:
            return (i, (), grid_pos)
    return (len(sweep.get("tiebreak") or []), (), grid_pos)


def min_gain_of(sweep: dict, arm: dict) -> float:
    """The arm's minimum gain (metric units): a number, or the largest ``{param: points}`` over the parameters
    it changes (``default`` key for the others)."""
    mg = sweep["min_gain"]
    if isinstance(mg, dict):
        pts = [float(mg.get(p, mg.get("default", 0.0))) for p in arm.get("changed") or []] or [0.0]
        return max(pts) * POINT
    return float(mg) * POINT


# --- the variant of an arm ------------------------------------------------------------------------

_LEX = {"chunk-bm25", "card-bm25", "cited-bm25", "row-bm25", "facet"}


def _mode(lists) -> str:
    lex = any(x in _LEX for x in lists)
    dense = any(x not in _LEX for x in lists)
    return "hybrid" if lex and dense else ("dense" if dense else "bm25")


def chunk_variant_name(max_tokens, overlap) -> str:
    return f"c{int(max_tokens)}-o{int(round(float(overlap) * 100))}"


def lex_variant_name(tokenizer: str) -> str | None:
    from paperparse_ext.corpus.ftsplan import DEFAULT_TOKENIZER
    if tokenizer == DEFAULT_TOKENIZER:
        return None
    if tokenizer.startswith("porter"):
        return "porter"
    if "tokenchars" in tokenizer:
        return "tokchars"
    return "tok-" + hashlib.sha256(tokenizer.encode()).hexdigest()[:8]


def make_variant(sweep: dict, arm: dict, base: dict, native: dict | None = None) -> tuple[dict | None, str | None]:
    """``(findbench-variants/3 variant, None)`` for an arm on top of ``base`` (the adopted configuration), or
    ``(None, why)`` when the combination does not apply (e.g. a width above the arm's native width).
    ``native``: ``{model_id: native width}``."""
    from paperparse_ext.corpus import models
    v = copy.deepcopy(base)
    v.update(copy.deepcopy(sweep.get("base") or {}))
    v["name"] = arm["name"]
    v["step"] = None
    v.pop("baseline", None)
    v.pop("derived_from", None)
    params = dict(v.get("params") or {})
    lists = list(v.get("lists") or [])
    add_kinds = list(v.get("add_kinds") or [])
    vals = arm["values"]
    rr = copy.deepcopy(v.get("rerank"))
    for p, val in vals.items():
        k = knob(p)
        if k is None:
            return None, f"knob missing {p}"
        if k.kind == "param":
            if "." in p:
                head, _, sub = p.partition(".")
                params[head] = {**(params.get(head) or {}), sub: val}
            else:
                params[p] = val
        elif k.base == "lists":
            name = p.split(".", 1)[1]
            if val and name not in lists:
                lists.append(name)
            if not val and name in lists:
                lists.remove(name)
        elif k.base == "add_kinds":
            name = p.split(".", 1)[1]
            if val and name not in add_kinds:
                add_kinds.append(name)
            if not val and name in add_kinds:
                add_kinds.remove(name)
        elif p == "embedder":
            v["embedder"] = val
        elif p in ("dims", "precision"):
            pass  # below, after the embedder is known
        elif p == "query_template":
            v["query_template"] = val
        elif p in ("text_form", "card_profile", "first_stage"):
            v[p] = val
        elif p == "pool":
            v["pool"] = int(val)
        elif p == "rerank_model":
            rr = None if val in (None, "none") else {**(rr or {}), "model": val}
        elif p == "rerank_pool":
            rr = None if rr is None else {**rr, "pool": int(val)}
        elif p == "rerank_input":
            rr = None if rr is None else {**rr, "input": val}
        elif p == "tokenizer":
            name = lex_variant_name(val)
            if name:
                v["db"] = name
            else:
                v.pop("db", None)
        elif p in ("chunk.max_tokens", "chunk.overlap"):
            pass  # below
        elif p.startswith("ann."):
            pass  # first-stage sweeps read the ann recall table (rule first_stage)
        elif p.startswith("graph."):
            pass  # citation expansion is scored from the base arm's run lines (rule graph)
    if "chunk.max_tokens" in vals or "chunk.overlap" in vals:
        mt = vals.get("chunk.max_tokens", 400)
        ov = vals.get("chunk.overlap", 0.0)
        if int(mt) == 400 and float(ov) == 0.0:
            v.pop("chunk_variant", None)
        else:
            v["chunk_variant"] = chunk_variant_name(mt, ov)
    if rr is not None:
        rr.setdefault("pool", 100)
        rr.setdefault("input", "plain")
        if not rr.get("endpoint_profile"):
            from paperparse_ext.corpus.rerank import RERANK_MODELS
            spec = RERANK_MODELS.get(rr["model"])
            if spec is None:
                return None, f"unknown rerank model {rr['model']!r}"
            rr["endpoint_profile"] = spec.serve_profile
    v["rerank"] = rr
    if "rerank_pool" in sweep["params"]:  # C-rules PKG-179: every arm (R-0 included) shares one first stage
        v["pool"] = max(int(x) for x in sweep["params"]["rerank_pool"])
    if any(x not in _LEX for x in lists) and not v.get("embedder"):
        return None, "dense lists need an embedder (no local arm adopted)"
    if v.get("embedder") and ("dims" in vals or "precision" in vals):
        mid = v["embedder"]
        sp = models.spec(mid)
        width = (native or {}).get(mid) or sp.out_dim
        dims = vals.get("dims", "native")
        prec = vals.get("precision", "float16")
        if not sp.local and (dims not in ("native", None) or prec != "float16"):
            return None, f"{mid} is a comparison arm at its stored width and precision only"
        if dims not in ("native", None):
            if width and int(dims) > int(width):
                return None, f"{mid}: {dims} dimensions above its {width}"
            if width and int(dims) == int(width):
                dims = None
        else:
            dims = None
        v["vector_form"] = None if (dims is None and prec != "int8") else {
            "dims": None if dims is None else int(dims), "dtype": "int8" if prec == "int8" else "float16"}
        if prec == "binary":
            v["first_stage"] = "binary"
            params["rescore"] = int((sweep.get("binary_rescore") or 1000))
        elif v.get("first_stage") == "binary":
            v["first_stage"] = "exact"
    v["lists"] = lists
    v["add_kinds"] = add_kinds
    v["mode"] = _mode(lists)
    if not any(x not in _LEX for x in lists):
        v["embedder"] = None
        v["vector_form"] = None
        v["first_stage"] = None
        v.pop("query_template", None)
    if params:
        v["params"] = params
    else:
        v.pop("params", None)
    return v, None


# --- selection ------------------------------------------------------------------------------------

def _sets_qids(ev, sets, role, *, human=False):
    return ev.qids(tuple(sets), role=role, human=human)


def _primary_qids(sweep, ev):
    return _sets_qids(ev, sweep["sets"]["primary"], "select", human=bool(sweep["sets"].get("human_only")))


def _p95(ev, name: str, stage: str = "total") -> float | None:
    return (((ev.ops.get(name) or {}).get("latency") or {}).get(stage) or {}).get("p95")


def _row(ev, sweep, arm, default_name, metric, qids) -> dict:
    m = ev.mean(arm["name"], metric, qids) if ev.has(arm["name"]) else {"mean": None, "n": 0}
    c = ev.cmp(arm["name"], default_name, metric, qids) if (ev.has(arm["name"]) and ev.has(default_name)) else {}
    sec = {}
    for s in sweep.get("secondary") or []:
        if s.startswith("p95"):
            stage = s.split(":", 1)[1] if ":" in s else "total"
            sec[s] = _p95(ev, arm["name"], stage)
        elif s in METRICS:
            sec[s] = (ev.mean(arm["name"], s, qids) if ev.has(arm["name"]) else {}).get("mean")
    return {"arm": arm["name"], "values": arm["values"], "default": bool(arm.get("default")),
            "selectable": bool(arm.get("selectable")), "comparison": bool(arm.get("comparison")),
            "status": (ev.ops.get(arm["name"]) or {}).get("status", "absent") if not ev.has(arm["name"]) else "ok",
            "mean": m.get("mean"), "ci": [m.get("lo"), m.get("hi")] if m.get("lo") is not None else None,
            "n": m.get("n"), "n_units": m.get("n_units"),
            "vs_default": None if not c else {"diff": c.get("diff"), "interval": [c.get("lo"), c.get("hi")]
                                               if c.get("lo") is not None else None, "excludes_zero":
                                               c.get("excludes_zero"), "n_units": c.get("n_units")},
            "secondary": sec}


def _better(metric: str, d: float) -> float:
    return -d if metric in LOWER_IS_BETTER else d


def select(sweep: dict, ev, arms: Sequence[dict]) -> dict:
    """Selection on the tuning split (see the module notes). Returns ``{status: selected | default | not
    decided, winner, default, metric, gain, interval, n, n_units, why, tiebreak_step, table}``."""
    rule = sweep.get("rule", "gain")
    if rule == "noninferior":
        return _select_noninferior(sweep, ev, arms)
    metric = sweep["primary_metric"]
    default = next(a for a in arms if a.get("default"))
    dn = default["name"]
    qids = _primary_qids(sweep, ev)
    table = [_row(ev, sweep, a, dn, metric, qids) for a in arms]
    out = {"rule": rule, "metric": metric, "default": dn, "winner": dn, "table": table, "gain": None,
           "interval": None, "n": None, "n_units": None, "tiebreak_step": None, "skipped": []}
    if not ev.has(dn):
        st = (ev.ops.get(dn) or {}).get("status")
        return {**out, "status": "not decided", "why": f"the default arm did not run to the end ({st or 'absent'})"}
    pos = {a["name"]: i for i, a in enumerate(arms)}
    ok = [a for a in arms if a.get("selectable") and ev.has(a["name"])]
    means = {a["name"]: ev.mean(a["name"], metric, qids)["mean"] for a in ok}
    ok = [a for a in ok if means.get(a["name"]) is not None]
    if not ok:
        return {**out, "status": "not decided", "why": "not decided: no counting selection query in "
                                                      f"{sweep['sets']['primary']} (sets below their minimum, or no "
                                                      "selection side of the split)"}
    best = max(ok, key=lambda a: (_better(metric, means[a["name"]]), -tiebreak_index(sweep, a, pos[a["name"]])[0]))
    cands = []
    for a in ok:
        if a is best:
            cands.append(a)
            continue
        c = ev.cmp(a["name"], best["name"], metric, qids)
        if c.get("lo") is not None and c["lo"] <= 0 <= c["hi"]:
            cands.append(a)
    cands.sort(key=lambda a: tiebreak_index(sweep, a, pos[a["name"]]))
    out["best"] = best["name"]
    out["candidates"] = [a["name"] for a in cands]
    gb = ev.cmp(best["name"], dn, metric, qids)
    prob = ev.problem([best["name"], dn], metric, gb, qids) if best["name"] != dn else \
        ev.problem([dn], metric, {"n": gb.get("n") or ev.mean(dn, metric, qids)["n"],
                                  "n_units": ev.mean(dn, metric, qids)["n_units"]}, qids)
    if prob:
        return {**out, "status": "not decided", "why": f"not decided: {prob}", "n": gb.get("n"),
                "n_units": gb.get("n_units")}
    for step, a in enumerate(cands):
        if a["name"] == dn:
            return {**out, "status": "default", "tiebreak_step": step, "n": gb.get("n"), "n_units": gb.get("n_units"),
                    "why": "the default arm is among the arms tied with the best (tie-break: default first)"
                    if best["name"] != dn else "the default arm is the best"}
        c = ev.cmp(a["name"], dn, metric, qids)
        gain = _better(metric, c["diff"])
        lo = _better(metric, c["hi"] if metric in LOWER_IS_BETTER else c["lo"])
        mg = min_gain_of(sweep, a)
        if not (gain >= mg - 1e-12 and c["excludes_zero"] and lo > 0):
            return {**out, "status": "default", "tiebreak_step": step, "gain": gain,
                    "interval": [c["lo"], c["hi"]], "n": c["n"], "n_units": c["n_units"],
                    "why": f"{a['name']} (first in the tie-break order) gains {gain:+.4f} < {mg:.4f} or its interval "
                           f"includes 0: default kept"}
        cap = sweep.get("max_added_p95_ms")
        if cap is not None:
            pa, pd = _p95(ev, a["name"], sweep.get("p95_stage", "total")), _p95(ev, dn, sweep.get("p95_stage", "total"))
            if pa is None or pd is None or pa - pd > float(cap):
                out["skipped"].append({"arm": a["name"], "why": f"added p95 {None if pa is None or pd is None else round(pa - pd, 1)} ms > {cap} ms"})
                continue
        losers = _must_not_lose(sweep, ev, a["name"], dn)
        if losers:
            out["skipped"].append({"arm": a["name"], "why": f"must not lose: {losers}"})
            continue
        if sweep.get("human_sign"):
            from .gates import _human_sign
            hs = _human_sign(ev, a["name"], dn)
            if hs["agrees"] is not True:
                out["skipped"].append({"arm": a["name"], "why": "human-origin sign does not agree" if hs["agrees"]
                                       is False else "no human-origin query to check the sign"})
                continue
        return {**out, "status": "selected", "winner": a["name"], "tiebreak_step": step, "gain": gain,
                "interval": [c["lo"], c["hi"]], "n": c["n"], "n_units": c["n_units"],
                "why": f"gain {gain:+.4f} ≥ {mg:.4f} on {metric}, interval excludes 0; tie-break step {step}"}
    return {**out, "status": "default", "why": "every candidate was skipped (must-not-lose / human-origin sign)",
            "n": gb.get("n"), "n_units": gb.get("n_units")}


def _must_not_lose(sweep, ev, a: str, d: str) -> dict:
    out = {}
    for item in sweep["sets"].get("must_not_lose") or []:
        if isinstance(item, dict):
            sets, metric = item.get("sets") or [item.get("set")], item.get("metric") or sweep["primary_metric"]
        else:
            sets, metric = [item], sweep["primary_metric"]
        qids = _sets_qids(ev, sets, "select")
        if not qids:
            continue
        c = ev.cmp(a, d, metric, qids)
        pts = float(item.get("points", MUST_NOT_LOSE_POINTS)) if isinstance(item, dict) else MUST_NOT_LOSE_POINTS
        if c.get("n") and _better(metric, c["diff"]) < -pts * POINT - 1e-12:
            out[f"{'+'.join(sets)}/{metric}"] = round(c["diff"], 4)
    return out


def _select_noninferior(sweep: dict, ev, arms: Sequence[dict]) -> dict:
    """S-B4: among selectable arms whose mean ``primary_metric`` (agreement with the reference arm) is ≥
    1 − ``max_loss`` points, the lowest p95; p95 within ``P95_TIE`` of the lowest is a tie (tiebreak)."""
    metric = sweep["primary_metric"]
    default = next(a for a in arms if a.get("default"))
    dn = default["name"]
    qids = _primary_qids(sweep, ev)
    table = [_row(ev, sweep, a, dn, metric, qids) for a in arms]
    out = {"rule": "noninferior", "metric": metric, "default": dn, "winner": dn, "table": table, "gain": None,
           "interval": None, "tiebreak_step": None, "skipped": []}
    floor = 1.0 - float(sweep.get("max_loss", 1.0)) * POINT
    pos = {a["name"]: i for i, a in enumerate(arms)}
    ok = []
    for a in arms:
        if not (a.get("selectable") and ev.has(a["name"])):
            continue
        m = ev.mean(a["name"], metric, qids)
        if m["mean"] is not None and m["mean"] >= floor - 1e-12 and _p95(ev, a["name"]) is not None:
            ok.append(a)
    if not ev.has(dn):
        return {**out, "status": "not decided", "why": "the default arm did not run to the end"}
    m0 = ev.mean(dn, metric, qids)
    from .gates import MIN_UNITS
    if not m0["n"] or m0["n_units"] < MIN_UNITS:
        return {**out, "status": "not decided", "why": f"not decided: only {m0['n_units']} split unit(s) "
                                                        f"({MIN_UNITS} needed)", "n": m0["n"], "n_units": m0["n_units"]}
    if not ok:
        return {**out, "status": "default", "why": f"no arm meets the floor {floor:.3f} on {metric}",
                "n": m0["n"], "n_units": m0["n_units"]}
    low = min(_p95(ev, a["name"]) for a in ok)
    tied = sorted((a for a in ok if _p95(ev, a["name"]) <= low * P95_TIE + 1e-9),
                  key=lambda a: tiebreak_index(sweep, a, pos[a["name"]]))
    w = tied[0]
    return {**out, "status": "default" if w["name"] == dn else "selected", "winner": w["name"],
            "n": m0["n"], "n_units": m0["n_units"], "tiebreak_step": 0,
            "why": f"meets the floor {floor:.3f} with the lowest p95 ({_p95(ev, w['name']):.1f} ms; ties within "
                   f"{int((P95_TIE - 1) * 100)} % go to the tie-break order)"}


def confirm(sweep: dict, sel: dict, ev) -> dict:
    """``{status: adopted | not confirmed | default kept, confirmation, held_out}`` (module notes)."""
    if sel["status"] != "selected":
        why = sel.get("why") or ""
        return {"status": "default kept", "confirmation": None, "held_out": None, "why": why}
    if sweep.get("rule") in ("noninferior", "first_stage"):
        from .gates import _noninferiority
        chk = _noninferiority(ev, sel["winner"], sel["default"], tuple(sweep["sets"].get("confirm")
                                                                         or sweep["sets"]["primary"]),
                              float(sweep.get("max_loss", 1.0)) * POINT) if ev.split is not None else None
        return {"status": "adopted", "confirmation": "advisory (non-inferiority choice)", "held_out": chk,
                "why": sel["why"]}
    from .gates import _confirm
    sets = tuple(sweep["sets"].get("confirm") or sweep["sets"]["primary"])
    rejected, det = _confirm(ev, sel["winner"], sel["default"], sel["metric"], sets, sel["gain"],
                             human=bool(sweep["sets"].get("human_only")))
    if ev.split is None:
        return {"status": "adopted", "confirmation": "not confirmed (no split.json)", "held_out": None,
                "why": sel["why"]}
    if rejected:
        return {"status": "not confirmed", "confirmation": "rejected", "held_out": det.get("held_out"),
                "why": sel["why"] + "; rejected on the held-out split (default kept)"}
    return {"status": "adopted", "confirmation": det.get("confirmation") or "confirmed",
            "held_out": det.get("held_out"), "why": sel["why"]}


# --- state ----------------------------------------------------------------------------------------

def load_state(root: Path) -> dict:
    from .sets_common import read_text
    p = Path(root) / STATE_FILE
    d = json.loads(read_text(p)) if p.is_file() else {}
    d.setdefault("schema", "paperparse-sweeps-state/1")
    d.setdefault("sweeps", {})
    d.setdefault("adopted", {"values": {}, "params": {}, "variant": {}})
    return d


def save_state(root: Path, state: dict) -> None:
    from paperparse_ext.index.layout import write_json_atomic

    from .sets_common import guard_path
    p = Path(root) / STATE_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(guard_path(p), state)


def adopted_params(values: dict) -> dict:
    """The ``search()`` params implied by adopted knob values (what ``ladder._base`` and a release read)."""
    out: dict = {}
    for p, v in values.items():
        k = knob(p)
        if k is None or k.kind != "param":
            continue
        if "." in p:
            head, _, sub = p.partition(".")
            out.setdefault(head, {})[sub] = v
        else:
            out[p] = v
    return out


def adopted_variant(values: dict) -> dict:
    """Variant fields implied by adopted values (embedder, form, lists, …), as a partial variant."""
    return {p: v for p, v in values.items() if (knob(p) or Knob(p, "", "")).kind in ("variant", "index", "graph")}


def __getattr__(name):  # the runner lives in ``sweep_run`` (imported lazily: it imports this module)
    if name in ("Services", "drive", "evaluate", "plan"):
        from . import sweep_run
        return getattr(sweep_run, name)
    raise AttributeError(name)
