"""The benchmark ladder (design [D85] §9.4, part 2 §15.1; PKG-20261127-181): one variable per step.

``inventory(root, store)`` lists what an index holds (vector sets per model and text form, first-stage
builds, card profiles and card vectors, rich record kinds, facets, cached query vectors, query sets).
``plan_step(step, inv, state)`` turns it into the step's ``findbench-variants/3`` variants; a step (or a
variant) whose inputs do not exist is skipped with a note. ``run_ladder`` runs the requested steps in
order: each step uses the arms chosen by the earlier ones (``bench/ladder.json``: ``chosen``), and the
choices are made mechanically by the gates and keep rules (``findbench.gates``) on the numbers available
when the step finishes (gold plus whatever judgments exist); the ``report`` step re-decides every choice
on the judged numbers and names a choice that changed (rerun the later steps).

Steps (variant names): 1 ``bm25-raw`` (planner off), ``bm25``; 2 ``dense-exact-<arm>`` per arm with query
vectors, plus the derived ``…@<dims>`` (Matryoshka cut to ``DERIVED_DIMS`` and renormalised) when the arm is
stored wider, and ``…@int8`` (per-dimension int8 fitted on a seeded ``INT8_SAMPLE``-row sample, stored
dequantised in float16 so ``FlatShards`` reads it; the quality of int8, not its bytes); 3 ``nohdr`` /
``hdr`` / ``hdr_llm`` on the chosen local arm; 4 ``dense-ann-<type>`` per built first stage; 5 ``hybrid``;
6 ``+section``, ``+context`` (the ``hdr_ctx`` vector set), ``+row-bm25``, ``+row-dense``; 7 ``+card0``,
``+cited``; 8 ``+card1``, ``+facet``; 9 ``agg-sum3``, ``prior`` (no paper prior exists in ``search()``:
always skipped with a note); 10 ``R-0`` and ``rerank-<model>@{50,100,200}`` for the rerank profile given,
all with the first-stage pool 200 (addendum C-rules PKG-179: the arms share one first stage). Derived
in-paper variants ``bm25@paper`` / ``hybrid@paper`` search evidence queries (QS-Q, G-c) inside their gold
paper. QS-L′ (LitSearch's own corpus) is not searchable through this index and is skipped with a note.
11 (PKG-182) ``rows`` / ``find-results`` on the results queries, run by ``findbench.results_bench`` (own run
files under ``bench/runs/results/``; CPU, no model); G-RES2 decides ``chosen.results`` (``tuples`` | ``rows``).

Every file is opened through the blind-path guard (``sets_common``).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .run import QvecCache, vector_set_of
from .sets_common import guard_path, read_jsonl, read_text

__all__ = ["STEPS", "inventory", "plan_step", "load_bench", "run_ladder", "derive_vector_set", "load_state",
           "save_state", "parse_steps", "RUNS_DIR", "STATE_FILE", "QVECS_DIR", "DERIVED_DIMS", "INT8_SAMPLE",
           "RERANK_POOLS", "R0_POOL", "embed_qvecs", "query_texts", "arm_label", "SET_FILES", "decide"]

RUNS_DIR = "bench/runs"
STATE_FILE = "bench/ladder.json"
QVECS_DIR = "bench/sets/qvecs"
ADDED_DIR = "bench/sets/added"
SWEEPS_STATE = "bench/sweeps/state.json"
SPLIT_FILE = "bench/sets/split.json"
DERIVED_DIMS = 1024
INT8_SAMPLE = 100_000
INT8_SEED = 20261127
RERANK_POOLS = (50, 100, 200)
R0_POOL = max(RERANK_POOLS)
BASE_POOL = 100
STEPS = {1: "lexical (planner loss)", 2: "dense exact: bake-off (G4), storage form", 3: "header form (C31)",
         4: "first stage (G-ANN2)", 5: "hybrid (G1, G2)", 6: "rich records (keep rules)",
         7: "paper lists (+card0, G-CC)", 8: "keywords (G-KW2)", 9: "aggregation, prior", 10: "rerank (G-RR)",
         11: "results layer: rows vs find-results (G-RES2)"}
MAX_STEP = max(STEPS)
SET_FILES = ("qs-k", "qs-c", "qs-l", "qs-g", "qs-q", "qs-s", "qs-r", "qs-u")
NOT_RUN_SETS = {"qs-l-prime": "QS-L′ is searched on LitSearch's own corpus, not through this index (not run)",
                "qs-l-any": "information only (not run)"}
TEXT_FORM_SETS = {"nohdr": "~nohdr", "hdr_llm": "~hdr_llm", "hdr_ctx": "~hdr_ctx"}
ANN_TYPES = ("binary", "ivfpq", "hnsw")  # simpler / smaller first (tie-break order of S-N)
EVIDENCE_SETS = ["qs-q", "G-c"]


def _slug(model_id: str) -> str:
    from paperparse_ext.corpus.vectors import slug
    return slug(model_id)


def arm_label(model_id: str) -> str:
    """The variant label of an embedding arm: its slug without the provider part."""
    return _slug(model_id).split("--")[-1]


def parse_steps(text: str | None) -> list:
    """``"1-9,judge,report"`` → ``[1, …, 9, "judge", "report"]`` (order kept, numbers 1–``MAX_STEP``)."""
    out: list = []
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(\d+)-(\d+)", part)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if not (1 <= a <= b <= MAX_STEP):
                raise ValueError(f"bad step range {part!r}")
            out += [i for i in range(a, b + 1) if i not in out]
        elif part.isdigit():
            if not 1 <= int(part) <= MAX_STEP:
                raise ValueError(f"bad step {part!r}")
            if int(part) not in out:
                out.append(int(part))
        elif part in ("qvecs", "judge", "report"):
            if part not in out:
                out.append(part)
        else:
            raise ValueError(f"unknown step {part!r}; steps are 1-{MAX_STEP}, qvecs, judge, report")
    return out


# --- queries -------------------------------------------------------------------------------------

def load_bench(root: Path) -> tuple[list[dict], dict]:
    """``(queries, info)``: every query of the sets present (``bench/sets/<set>.jsonl``), the core gold
    (``bench/gold/core.jsonl`` wins over its set record: fixes applied) and the added sets
    (``bench/sets/added/``). Each query gets ``_sets`` (its set, ``core`` and its bucket). ``info``:
    ``{sets: {name: {label, n, counts, minimum, source}}, skipped: {name: why}, core: {...}}``."""
    root = Path(root)
    sdir = root / "bench" / "sets"
    man = json.loads(read_text(sdir / "manifest.json")) if (sdir / "manifest.json").is_file() else {}
    info: dict = {"sets": {}, "skipped": {}, "core": {}}
    qmap: dict[str, dict] = {}
    for name, why in NOT_RUN_SETS.items():
        if (man.get("sets") or {}).get(name, {}).get("n"):
            info["skipped"][name] = why
    for name in SET_FILES:
        p = sdir / f"{name}.jsonl"
        recs = read_jsonl(p) if p.is_file() else []
        m = (man.get("sets") or {}).get(name) or {}
        if not recs:
            info["skipped"][name] = "absent (no queries)"
            continue
        from .sets_common import SETS
        info["sets"][name] = {"label": m.get("label", name.upper()), "n": len(recs), "counts": bool(m.get("counts")),
                              "minimum": m.get("minimum"), "source": "benchsets",
                              "held_out_only": bool(m.get("held_out_only", (SETS.get(name) or {}).get("held_out_only")))}
        for q in recs:
            q = dict(q)
            q["_sets"] = [name]
            qmap[q["qid"]] = q
    adir = root / ADDED_DIR
    if (adir / "manifest.json").is_file():
        am = json.loads(read_text(adir / "manifest.json"))
        for name, e in sorted((am.get("sets") or {}).items()):
            recs = read_jsonl(adir / f"{name}.jsonl")
            info["sets"][name] = {"label": e.get("label", name.upper()), "n": len(recs), "counts": bool(e.get("counts")),
                                  "minimum": e.get("minimum"), "source": "add-set", "sha256": e.get("sha256"),
                                  "held_out_only": bool(e.get("held_out_only", True))}
            info["skipped"].pop(name, None)
            for q in recs:
                q = dict(q)
                q["_sets"] = [name]
                qmap[q["qid"]] = q
    core_p = root / "bench" / "gold" / "core.jsonl"
    core = read_jsonl(core_p) if core_p.is_file() else []
    buckets = ((man.get("core") or {}).get("buckets")) or {}
    for q in core:
        q = dict(q)
        prev = qmap.get(q["qid"])
        q["_sets"] = list(dict.fromkeys((prev or {}).get("_sets", []) + ([q["set"]] if q.get("set") and not prev else [])
                                        + ["core", q.get("bucket") or "core"]))
        qmap[q["qid"]] = q
    for b, e in sorted(buckets.items()):
        n = sum(1 for q in core if q.get("bucket") == b)
        info["sets"][b] = {"label": b, "n": n, "counts": bool(e.get("complete")) and n > 0, "minimum": e.get("size"),
                           "source": "core", "held_out_only": True}
    if not core:
        info["skipped"]["core"] = "absent (no G150)"
    info["core"] = {"n": len(core), "complete": bool((man.get("core") or {}).get("complete"))}
    qs = [qmap[k] for k in sorted(qmap) if qmap[k].get("status") != "dropped"]
    return qs, info


def query_texts(queries: Sequence[dict]) -> list[str]:
    """The distinct query texts the ladder sends (the raw ``query`` field)."""
    return sorted({q["query"] for q in queries if q.get("query")})


# --- inventory -----------------------------------------------------------------------------------

def _json(p: Path) -> dict:
    try:
        d = json.loads(read_text(p))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def inventory(root: Path, store) -> dict:
    """What the index holds for the ladder."""
    from paperparse_ext.corpus import models
    root = Path(root)
    arms: dict[str, dict] = {}
    vdir = root / "vectors"
    for d in sorted(vdir.iterdir()) if vdir.is_dir() else []:
        m = _json(d / "meta.json")
        mid = m.get("model_id")
        if not mid or not m.get("n"):
            continue
        sp = models.spec(mid)
        a = arms.setdefault(mid, {"model_id": mid, "local": sp.local, "native_dim": sp.native_dim,
                                  "dim": None, "sets": {}, "derived": {}})
        name = d.name
        own = _slug(mid)
        if name == own:
            a["dim"] = int(m.get("dim") or 0)
            a["sets"]["hdr"] = name
            if m.get("papers"):  # PKG-191: a hosted set of the hosted subset only (run embed --papers)
                a["subset_only"] = True
        elif name.startswith(own + "~") and "@" not in name and "+" not in name and not name.endswith(".i8"):
            a["sets"][name[len(own) + 1:]] = name
        elif name.startswith(own) and (name[len(own):].startswith("@") or name[len(own):] == ".i8"):
            a["derived"][name[len(own):]] = name

    ann: dict[str, list[str]] = {}
    adir = root / "ann"
    for d in sorted(adir.iterdir()) if adir.is_dir() else []:
        types = [t for t in ANN_TYPES if (d / t).is_dir() and any((d / t).iterdir())]
        if types:
            ann[d.name] = types
    cards = list(store.card_profiles()) if hasattr(store, "card_profiles") else []
    card_vecs: dict[str, list[str]] = {}
    for prof in cards:
        try:
            from paperparse_ext.corpus.cards import card_vector_dir
            card_vecs[prof] = [mid for mid in arms if card_vector_dir(root, prof, mid).is_dir()]
        except Exception:  # noqa: BLE001 - no card vectors: the dense card list is absent
            card_vecs[prof] = []
    kinds = {k: bool(store.has_kind(k)) for k in ("section", "cite_context", "table_row")} \
        if hasattr(store, "has_kind") else {}
    facets = False
    try:
        from paperparse_ext.corpus import facetmatch
        facets = facetmatch.match(store, "probe") is not None
    except Exception:  # noqa: BLE001 - no facet table
        facets = False
    cache = QvecCache(root / QVECS_DIR)
    qvecs = {mid: cache.has(mid) for mid in arms}
    for mid, a in arms.items():
        a["dense_kinds"] = _dense_kinds(store, mid, a.get("dim")) if "hdr" in a["sets"] else {}
    qsr = root / "bench" / "sets" / "qs-r.jsonl"
    n_qsr = len(read_jsonl(qsr)) if qsr.is_file() else 0
    try:
        from paperparse_ext.enrich.run import facts_table_digest
        tuples = facts_table_digest(root)["rows"]
    except Exception:  # noqa: BLE001 - no tuple table
        tuples = 0
    return {"arms": arms, "ann": ann, "cards": cards, "card_vectors": card_vecs, "kinds": kinds, "facets": facets,
            "qvecs": qvecs, "sweeps": _json(root / SWEEPS_STATE) if (root / SWEEPS_STATE).is_file() else None,
            "results_queries": n_qsr, "tuples": tuples}  # PKG-182 (step 11)


def _dense_kinds(store, model_id: str, dim: int | None) -> dict:
    """Which rich record kinds the arm's default vector set holds (a one-row probe per kind)."""
    out = {}
    if not dim or not hasattr(store, "dense_search"):
        return out
    q = np.ones(int(dim), dtype=np.float32) / np.sqrt(int(dim))
    for k in ("section", "cite_context", "table_row"):
        try:
            info: dict = {}
            got = store.dense_search(model_id, q, kinds=[k], limit=1, params={"first_stage": "flat"}, info=info)
            out[k] = bool(got) and not info.get("unavailable")
        except Exception:  # noqa: BLE001 - a set that cannot be searched holds nothing usable
            out[k] = False
    return out


# --- state ---------------------------------------------------------------------------------------

def load_state(root: Path) -> dict:
    p = Path(root) / STATE_FILE
    d = _json(p) if p.is_file() else {}
    d.setdefault("schema", "findbench-ladder/1")
    d.setdefault("chosen", {})
    d.setdefault("steps", {})
    return d


def save_state(root: Path, state: dict) -> None:
    from paperparse_ext.index.layout import write_json_atomic
    p = Path(root) / STATE_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(guard_path(p), state)


# --- plan ----------------------------------------------------------------------------------------

def _v(name: str, step, lists, mode, **kw) -> dict:
    v = {"name": name, "step": step, "target_from_query": True, "lists": list(lists), "mode": mode,
         "embedder": None, "vector_form": None, "text_form": "hdr", "first_stage": None, "card_profile": None,
         "agg": None, "rerank": None, "sets": None, "baseline": None, "pool": BASE_POOL}
    v.update(kw)
    return v


def _local_arms(inv: dict) -> list[dict]:
    """Local arms with their default vector set, smallest native width first."""
    return sorted((a for a in inv["arms"].values() if a["local"] and "hdr" in a["sets"]),
                  key=lambda a: (a["native_dim"] or a["dim"] or 0, a["model_id"]))


def _base(state: dict, inv: dict) -> dict:
    """The adopted configuration so far (``chosen``): the lists, kinds, arm, form and first stage."""
    c = state.get("chosen") or {}
    arm = c.get("arm")
    # PKG-186: build-specific first-stage tuning (ann_key, ef_search, nprobe) is never carried into the base
    return {"arm": arm, "text_form": c.get("text_form") or "hdr", "first_stage": c.get("first_stage"),
            "lists": list(c.get("lists") or (["chunk-bm25", "chunk-dense"] if arm else ["chunk-bm25"])),
            "add_kinds": list(c.get("add_kinds") or []), "card_profile": c.get("card_profile"),
            "agg": c.get("agg"), "params": {k: v for k, v in (((inv.get("sweeps") or {}).get("adopted") or {})
                                                              .get("params") or {}).items()
                                            if k not in ("ann_key", "ef_search", "nprobe")}}


def _from_base(b: dict, name: str, step: int, **over) -> dict:
    lists = over.pop("lists", b["lists"])
    lex = any(x in ("chunk-bm25", "card-bm25", "cited-bm25", "row-bm25", "facet") for x in lists)
    dense = any(x in ("chunk-dense", "card-dense", "cited-dense", "row-dense") for x in lists)
    mode = "hybrid" if lex and dense else ("dense" if dense else "bm25")
    kw = {"embedder": b["arm"] if dense else None, "text_form": b["text_form"] if dense else "hdr",
          "first_stage": b["first_stage"] if dense else None, "card_profile": b["card_profile"], "agg": b["agg"],
          "add_kinds": list(b["add_kinds"])}
    if b["params"]:
        kw["params"] = dict(b["params"])
    kw.update(over)
    return _v(name, step, lists, mode, **kw)


def plan_step(step: int, inv: dict, state: dict, *, rerank_profile: str | None = None,
              subset_arms: bool = False) -> tuple[list[dict], list[str]]:
    """``(variants, notes)`` for one step; skipped variants and steps are named in ``notes``."""
    notes: list[str] = []
    out: list[dict] = []
    b = _base(state, inv)
    have_q = {mid for mid, n in inv["qvecs"].items() if n}
    if step == 1:
        out = [_v("bm25-raw", 1, ["chunk-bm25"], "bm25", planner="off"), _v("bm25", 1, ["chunk-bm25"], "bm25")]
        out.append(dict(_v("bm25@paper", 1, ["chunk-bm25"], "bm25"), paper_mode=True, sets=list(EVIDENCE_SETS),
                        derived_from="bm25"))
        return out, notes
    if step == 2:
        if not inv["arms"]:
            return [], ["step 2 skipped: no vector set in vectors/ (run embed)"]
        for a in sorted(inv["arms"].values(), key=lambda a: (not a["local"], a["native_dim"] or 0, a["model_id"])):
            mid, lab = a["model_id"], arm_label(a["model_id"])
            if "hdr" not in a["sets"]:
                notes.append(f"dense-exact-{lab} skipped: no default (hdr) vector set")
                continue
            if a.get("subset_only") and not subset_arms:  # PKG-191: never scored on the full pilot
                notes.append(f"dense-exact-{lab} not in the ladder: its vectors cover the hosted subset only (the "
                             f"bake-off scores it there, beside the local arms re-scored on it)")
                continue
            if mid not in have_q:
                notes.append(f"dense-exact-{lab} skipped: no cached query vectors"
                             + (" (run bench --steps qvecs --model " + mid + ")" if a["local"]
                                else " (hosted arm: query vectors come from `paperparse-findbench bakeoff`)"))
                continue
            out.append(_v(f"dense-exact-{lab}", 2, ["chunk-dense"], "dense", embedder=mid, first_stage="exact",
                          note="local" if a["local"] else "hosted comparison arm"))
            if a["local"]:
                width = a["dim"] or a["native_dim"] or 0
                if width > DERIVED_DIMS:
                    out.append(_v(f"dense-exact-{lab}@{DERIVED_DIMS}", 2, ["chunk-dense"], "dense", embedder=mid,
                                  first_stage="exact", vector_form={"dims": DERIVED_DIMS, "dtype": "float16"},
                                  derived_from=f"dense-exact-{lab}"))
                out.append(_v(f"dense-exact-{lab}@int8", 2, ["chunk-dense"], "dense", embedder=mid, first_stage="exact",
                              vector_form={"dims": None, "dtype": "int8"}, derived_from=f"dense-exact-{lab}"))
                if width > DERIVED_DIMS:  # both: the smallest stored form
                    out.append(_v(f"dense-exact-{lab}@{DERIVED_DIMS}@int8", 2, ["chunk-dense"], "dense", embedder=mid,
                                  first_stage="exact", vector_form={"dims": DERIVED_DIMS, "dtype": "int8"},
                                  derived_from=f"dense-exact-{lab}"))
        notes.append("QS-L′ rows of the bake-off: not run (LitSearch's own corpus is not searchable through this index)")
        return out, notes
    if step == 3:
        arm = (state.get("chosen") or {}).get("arm")
        if not arm:
            return [], ["step 3 skipped: no local arm chosen by step 2"]
        a = inv["arms"].get(arm) or {}
        lab = arm_label(arm)
        for form in ("nohdr", "hdr", "hdr_llm"):
            if form in (a.get("sets") or {}):
                out.append(_v(form, 3, ["chunk-dense"], "dense", embedder=arm, text_form=form, first_stage="exact"))
            else:
                notes.append(f"{form} skipped: no vector set {_slug(arm)}{TEXT_FORM_SETS.get(form, '')} for {lab}")
        if len(out) < 2:
            notes.append("step 3: fewer than two header forms embedded; nothing to compare")
        return out, notes
    if step == 4:
        arm = (state.get("chosen") or {}).get("arm")
        if not arm:
            return [], ["step 4 skipped: no local arm chosen by step 2"]
        vs = vector_set_of({"embedder": arm, "text_form": b["text_form"]})
        types = inv["ann"].get(vs) or []
        if not types:
            return [], [f"step 4 skipped: no first-stage build under ann/{vs}/ (run ann)"]
        out.append(_v("dense-exact", 4, ["chunk-dense"], "dense", embedder=arm, text_form=b["text_form"],
                      first_stage="exact"))
        for t in types:
            out.append(_v(f"dense-ann-{t}", 4, ["chunk-dense"], "dense", embedder=arm, text_form=b["text_form"],
                          first_stage=t))
        return out, notes
    if step == 5:
        if not b["arm"]:
            return [], ["step 5 skipped: no local arm chosen by step 2 (hybrid needs a dense list)"]
        h = _from_base(dict(b, lists=["chunk-bm25", "chunk-dense"]), "hybrid", 5, lists=["chunk-bm25", "chunk-dense"])
        out = [h, dict(h, name="hybrid@paper", paper_mode=True, sets=list(EVIDENCE_SETS), derived_from="hybrid")]
        return out, notes
    if 6 <= step <= 9:
        out, notes = _plan_additions(step, inv, b)
        base = _from_base(b, f"base@{step}", step)
        out = [dict(v, baseline=base["name"]) for v in out]
        return ([base] + out if out else []), notes
    if step == 11:  # PKG-182: run by findbench.results_bench, not by run_variants
        from .results_bench import VARIANTS as RV
        if not inv.get("results_queries"):
            return [], ["step 11 skipped: no results query (QS-R) in bench/sets"]
        if not inv.get("tuples"):
            notes.append("step 11: no result tuples in enrich.sqlite (run results): find-results answers from rows")
        return [{"name": v, "step": 11, "kind": "results", "lists": [], "mode": "bm25"} for v in RV], notes
    if step == 10:
        if not rerank_profile:
            return [], ["step 10 skipped: no --rerank-profile given"]
        from paperparse_ext.corpus.rerank import RERANK_MODELS
        model = next((m for m, s in RERANK_MODELS.items() if s.serve_profile == rerank_profile), None)
        if model is None:
            return [], [f"step 10 skipped: unknown rerank profile {rerank_profile!r}"]
        r0 = _from_base(b, "R-0", 10, pool=R0_POOL)
        out.append(r0)
        for p in RERANK_POOLS:
            out.append(dict(r0, name=f"rerank-{model}@{p}", rerank={"model": model, "endpoint_profile": rerank_profile,
                                                                    "pool": p, "input": "plain"}, baseline="R-0"))
        return out, notes
    raise ValueError(f"unknown step {step}")


def _plan_additions(step: int, inv: dict, b: dict) -> tuple[list[dict], list[str]]:
    """Steps 6–9: one addition per variant on top of the adopted configuration ``b``."""
    out: list[dict] = []
    notes: list[str] = []
    if step == 6:
        k = inv["kinds"]
        dense = bool(b["arm"])
        if k.get("section"):
            out.append(_from_base(b, "+section", 6, add_kinds=sorted(set(b["add_kinds"]) | {"section"})))
        else:
            notes.append("+section skipped: no section records")
        if dense and "hdr_ctx" in ((inv["arms"].get(b["arm"]) or {}).get("sets") or {}):
            out.append(_from_base(b, "+context", 6, text_form="hdr_ctx"))
        else:
            notes.append("+context skipped: no hdr_ctx vector set for the chosen arm" if dense
                         else "+context skipped: no dense arm")
        if k.get("table_row"):
            out.append(_from_base(b, "+row-bm25", 6, lists=b["lists"] + ["row-bm25"]))
            if dense and ((inv["arms"].get(b["arm"]) or {}).get("dense_kinds") or {}).get("table_row"):
                out.append(_from_base(b, "+row-dense", 6, lists=b["lists"] + ["row-dense"]))
            else:
                notes.append("+row-dense skipped: " + ("no table_row vectors for the chosen arm" if dense
                                                       else "no dense arm"))
        else:
            notes += ["+row-bm25 skipped: no table_row records", "+row-dense skipped: no table_row records"]
        return out, notes
    if step == 7:
        if "card0" in inv["cards"]:
            add = ["card-bm25"] + (["card-dense"] if b["arm"] and b["arm"] in inv["card_vectors"].get("card0", []) else [])
            if len(add) == 1:
                notes.append("+card0: card-dense absent (no card0 vectors for the chosen arm); card-bm25 only")
            out.append(_from_base(b, "+card0", 7, lists=b["lists"] + add, card_profile="card0"))
        else:
            notes.append("+card0 skipped: no card0 cards (run cards)")
        if inv["kinds"].get("cite_context"):
            cd = bool(b["arm"]) and ((inv["arms"].get(b["arm"]) or {}).get("dense_kinds") or {}).get("cite_context")
            add = ["cited-bm25"] + (["cited-dense"] if cd else [])
            if b["arm"] and not cd:
                notes.append("+cited: cited-dense absent (no cite_context vectors for the chosen arm); cited-bm25 only")
            out.append(_from_base(b, "+cited", 7, lists=b["lists"] + add))
        else:
            notes.append("+cited skipped: no citation contexts")
        return out, notes
    if step == 8:
        cards_in = [x for x in b["lists"] if x.startswith("card-")]
        if "card1" in inv["cards"]:
            add = [] if cards_in else ["card-bm25"] + (["card-dense"] if b["arm"] and b["arm"] in
                                                       inv["card_vectors"].get("card1", []) else [])
            lists = b["lists"] + add
            if "card-dense" in lists and b["arm"] not in inv["card_vectors"].get("card1", []):
                lists = [x for x in lists if x != "card-dense"]
                notes.append("+card1: card-dense dropped (no card1 vectors for the chosen arm)")
            out.append(_from_base(b, "+card1", 8, lists=lists, card_profile="card1"))
        else:
            notes.append("+card1 skipped: no card1 cards (enrich + cards)")
        if inv["facets"]:
            out.append(_from_base(b, "+facet", 8, lists=b["lists"] + ["facet"]))
        else:
            notes.append("+facet skipped: no facet table (enrich)")
        return out, notes
    if step == 9:
        out.append(_from_base(b, "agg-sum3", 9, agg="sum3"))
        notes.append("prior skipped: search() has no paper prior (design §5.2 lists it; not implemented)")
    return out, notes


# --- derived vector sets ---------------------------------------------------------------------------

def derive_vector_set(root: Path, src_set: str, *, dims: int | None = None, int8: bool = False,
                      sample: int = INT8_SAMPLE, seed: int = INT8_SEED) -> str:
    """Write ``vectors/<src>[@dims][.i8]/`` from ``vectors/<src>/`` (same rows, ids and meta): the first
    ``dims`` columns renormalised; ``int8``: per-dimension symmetric scales (max |x| / 127 over a seeded
    sample of ``sample`` rows), quantised, dequantised and renormalised, stored as float16. Idempotent: an
    existing set whose ``derived_from`` matches the source's shards is kept. Returns the set's name."""
    from paperparse_ext.corpus.vecstore import VecStore
    root = Path(root)
    src = VecStore(root / "vectors" / src_set)
    sm = src.meta()
    if not sm.get("shards"):
        raise ValueError(f"no vector set vectors/{src_set}")
    name = src_set + (f"@{dims}" if dims else "") + (".i8" if int8 else "")
    dst_dir = root / "vectors" / name
    origin = {"set": src_set, "shards": [(s["name"], s["sha256"]) for s in sm["shards"]], "dims": dims,
              "int8": bool(int8), "sample": sample if int8 else None, "seed": seed if int8 else None}
    dm = VecStore(dst_dir).meta() if dst_dir.is_dir() else {}
    # compared in JSON form (the stored origin has lists where ``origin`` has tuples: PKG-186 found it rebuilt)
    if dm.get("derived_from") == json.loads(json.dumps(origin)) and len(dm.get("shards") or []) == len(sm["shards"]):
        return name
    width = int(sm.get("dim") or 0)
    if dims and dims > width:
        raise ValueError(f"{src_set}: cannot cut {width} dimensions to {dims}")
    scales = None
    if int8:
        n_total = int(sm.get("n") or 0)
        rng = np.random.default_rng(seed)
        pick = np.sort(rng.choice(n_total, size=min(sample, n_total), replace=False)) if n_total else np.zeros(0, int)
        rows, start = [], 0
        for s in sorted(sm["shards"], key=lambda s: s["name"]):
            _, m = src.open_shard(s["name"])
            sel = pick[(pick >= start) & (pick < start + int(s["n"]))] - start
            if sel.size:
                x = np.asarray(m[sel], dtype=np.float32)[:, :dims or width]
                if dims:
                    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
                rows.append(x)
            start += int(s["n"])
        fit = np.concatenate(rows) if rows else np.ones((1, dims or width), np.float32)
        scales = np.maximum(np.abs(fit).max(axis=0), 1e-12) / 127.0
    dst = VecStore(dst_dir, create=True)
    keep = {k: v for k, v in sm.items() if k not in ("shards", "n", "dim", "deltas", "extra", "tombstones")}
    keep.update(derived_from=origin, derived_note=(
        ("Matryoshka cut to %d dimensions, renormalised; " % dims if dims else "")
        + ("int8 per-dimension symmetric quantisation (scales fitted on a seeded sample), stored dequantised as "
           "float16 and renormalised: the quality of int8, not its bytes" if int8 else "")).strip("; "))
    dst.set_meta(**keep, shards=[])
    for s in sorted(sm["shards"], key=lambda s: s["name"]):
        ids, m = src.open_shard(s["name"])
        x = np.asarray(m, dtype=np.float32)
        if dims:
            x = x[:, :dims]
            x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        if scales is not None:
            qz = np.clip(np.rint(x / scales), -127, 127).astype(np.int8)
            x = qz.astype(np.float32) * scales
            x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        info = {k: v for k, v in s.items() if k not in ("name", "n", "sha256", "ids_sha256")}
        dst.write_shard(s["name"], [bytes(i) for i in ids], x, **info)
    if scales is not None:
        from paperparse_ext.corpus.vecstore import npy_bytes
        from paperparse_ext.index.layout import write_bytes_atomic
        write_bytes_atomic(dst_dir / "int8-scales.npy", npy_bytes(scales.astype(np.float32)))
    return name


# --- query vectors -------------------------------------------------------------------------------

def embed_qvecs(root: Path, model_id: str, queries: Sequence[dict], *, endpoints: Sequence[str] | None = None,
                index: str | None = None, transport=None, budget=None, allow_hosted: bool = False, log=None,
                template: str | None = None, direct: str | None = None, direct_transport=None) -> dict:
    """Embed the queries' texts for ``model_id`` into ``bench/sets/qvecs`` (only the missing ones).
    Local arms: a local endpoint only (``endpoints`` or the serve profile's running servers); a hosted
    fallback is refused (no substituted model). Hosted arms only with ``allow_hosted`` (the bake-off,
    under its budget). Returns ``{model, source, embedded, cached, cost_usd}``."""
    from paperparse_ext.corpus import models
    from paperparse_ext.corpus.embed import EmbedConfig, Embedder, EndpointClient, query_embedder
    cache = QvecCache(Path(root) / QVECS_DIR)
    sp = models.spec(model_id)
    texts = query_texts(queries)
    sent = {cache.key(sp.query_text(t, template), model_id): sp.query_text(t, template) for t in texts}  # S-Q: template
    idx, _ = cache.load(model_id)
    todo = [(k, t) for k, t in sorted(sent.items()) if k not in idx]
    res = {"model": model_id, "source": None, "embedded": 0, "cached": len(sent) - len(todo), "cost_usd": 0.0}
    if not todo:
        return res
    if sp.local:
        if endpoints:
            emb = Embedder(EmbedConfig(*models.split_id(model_id)), EndpointClient(endpoints[0], None, transport), None)
            if not emb.local:
                raise ValueError(f"{endpoints[0]} is not a local endpoint")
            res["source"] = f"local {endpoints[0]}"
        else:
            qe = query_embedder(model_id, index=index, transport=transport)
            if qe.embedder is None or qe.source != "local":
                raise LookupError(f"no local endpoint for {model_id}: {qe.detail}" if qe.embedder is None else
                                  f"{model_id}: only a {qe.source} embedder ({qe.detail}); a local one is required")
            emb, res["source"] = qe.embedder, f"local {qe.detail}"
    else:
        if not allow_hosted:
            raise ValueError(f"{model_id} is a hosted arm: its query vectors come from the bake-off (--max-usd)")
        qe = query_embedder(model_id, budget=budget, transport=transport, direct=direct,
                            direct_transport=direct_transport)
        if qe.embedder is None or qe.source != "hosted":
            raise LookupError(f"{model_id}: {qe.detail}")
        emb, res["source"] = qe.embedder, "hosted"
    got = emb.embed(todo, purpose="query")
    cache.add(model_id, {k: np.asarray(v, dtype=np.float32) for k, v in got.items()})
    res["embedded"] = len(got)
    res["cost_usd"] = round(float(emb.stats.get("cost_usd", 0.0)), 8)
    if log:
        log(f"qvecs {model_id}: {len(got)} embedded, {res['cached']} cached ({res['source']})")
    return res


# --- decisions -----------------------------------------------------------------------------------

def decide(step: int, ev, chosen_in: dict, inv: dict, variants: Sequence[dict]) -> tuple[list[dict], dict]:
    """Apply the step's gates / keep rules to ``ev`` (``gates.Evidence``) starting from the choices the step
    was planned on (``chosen_in``); ``(gate results, choices after the step)``. Only a ``pass`` adopts; a
    rerun of a step can therefore also drop an earlier adoption (C-rules PKG-181)."""
    import copy

    from . import gates as G
    c = copy.deepcopy(chosen_in or {})
    names = {v["name"] for v in variants}
    res: list[dict] = []
    if step == 1:
        res.append(G.planner_loss(ev))
        res.append(G.g0(ev))
    elif step == 2:
        local = [f"dense-exact-{arm_label(a['model_id'])}" for a in _local_arms(inv)
                 if f"dense-exact-{arm_label(a['model_id'])}" in names]
        hosted = [v["name"] for v in variants if v.get("note") == "hosted comparison arm"]
        g4 = G.g4(ev, local, hosted)
        res.append(g4)
        chosen = g4.get("choice") or (local[0] if local else None)
        if chosen:
            c["arm"] = next(v["embedder"] for v in variants if v["name"] == chosen)
            forms = [v["name"] for v in variants if v.get("derived_from") == chosen]
            sf = G.storage_form(ev, chosen, forms)
            res.append(sf)
            c["storage_form"] = sf.get("choice") or chosen
    elif step == 3:
        h = G.header(ev)
        res.append(h)
        c["text_form"] = "hdr_llm" if h["verdict"] == "pass" else (c.get("text_form") or "hdr")
    elif step == 4:
        types = [v["first_stage"] for v in variants if v["name"].startswith("dense-ann-")]
        g = G.g_ann2(ev, types)
        res.append(g)
        c["first_stage"] = g.get("choice") or "exact"
    elif step == 5:
        res += [G.g1(ev), G.g2(ev)]
        if res[-1]["verdict"] != "fail":  # hybrid is the design default; only a failed G2 drops the dense list
            c["lists"] = ["chunk-bm25", "chunk-dense"]
            c.pop("note_g2", None)
        else:
            c["lists"] = ["chunk-bm25"]
            c["note_g2"] = "G2 failed: later steps build on BM25 only"
    elif step == 6:
        for name, fn in (("+section", G.keep_section), ("+context", G.keep_context), ("+row-bm25", G.keep_row_bm25),
                         ("+row-dense", G.keep_row_dense)):
            if name in names:
                r = fn(ev)
                res.append(r)
                if r["verdict"] == "pass":
                    v = next(x for x in variants if x["name"] == name)
                    if name == "+section":
                        c["add_kinds"] = sorted(set(c.get("add_kinds") or []) | {"section"})
                    elif name == "+context":
                        c["text_form"] = "hdr_ctx"
                    else:
                        c["lists"] = list(dict.fromkeys((c.get("lists") or []) + v["lists"]))
    elif step == 7:
        if "+card0" in names:
            r = G.keep_card0(ev)
            res.append(r)
            if r["verdict"] == "pass":
                v = next(x for x in variants if x["name"] == "+card0")
                c["lists"], c["card_profile"] = v["lists"], "card0"
        if "+cited" in names:
            r = G.g_cc(ev)
            res.append(r)
            if r["verdict"] == "pass":
                v = next(x for x in variants if x["name"] == "+cited")
                c["lists"] = list(dict.fromkeys((c.get("lists") or []) + v["lists"]))
    elif step == 8:
        for name in ("+card1", "+facet"):
            if name in names:
                r = G.g_kw2(ev, name)
                res.append(r)
                if r["verdict"] == "pass":
                    v = next(x for x in variants if x["name"] == name)
                    c["lists"] = list(dict.fromkeys((c.get("lists") or []) + v["lists"]))
                    if name == "+card1":
                        c["card_profile"] = "card1"
    elif step == 9:
        if "agg-sum3" in names:
            r = G.agg_default(ev)
            res.append(r)
            c["agg"] = "sum3" if r["verdict"] == "pass" else None
    elif step == 10:
        arms = [v["name"] for v in variants if v.get("rerank")]
        r = G.g_rr(ev, arms)
        res.append(r)
        c["rerank"] = r.get("choice")
    elif step == 11:
        r = G.g_res2(ev)
        res.append(r)
        c["results"] = r.get("choice") or "rows"
    return res, c


def chosen_before(state: dict, step: int) -> dict:
    """The choices a step is planned on: those after the nearest earlier step that ran (else none)."""
    import copy
    prev = [int(k) for k in (state.get("steps") or {}) if int(k) < step]
    if not prev:
        return {}
    return copy.deepcopy(state["steps"][str(max(prev))].get("chosen_after") or {})


def published_choices(state: dict) -> dict:
    """The choices after the last step that is not stale (a stale step's choices are never published)."""
    import copy
    ok = [int(k) for k, st in (state.get("steps") or {}).items() if not st.get("stale")]
    return copy.deepcopy(state["steps"][str(max(ok))].get("chosen_after") or {}) if ok else {}


def replay(ev, state: dict, inv: dict) -> tuple[list[str], list[int]]:
    """Re-decide every step in order on ``ev``; a step planned on other choices than the chain now gives is
    stale (its adoptions are not applied; rerun it). Updates ``state`` (gates, ``chosen_after``, ``chosen``,
    ``stale_steps``); returns ``(changed choices, stale steps)``."""
    from .report import gate_flips
    prev: dict = {}
    changes: list[str] = []
    stale: list[int] = []
    for k in sorted((state.get("steps") or {}), key=int):
        st = state["steps"][k]
        variants = st.get("variants") or []
        if (st.get("chosen_in") or {}) != prev:
            stale.append(int(k))
            st["stale"] = True
            continue
        st.pop("stale", None)
        gres, after = decide(int(k), ev, prev, inv, variants) if variants else ([], dict(prev))
        changes += [f"step {k}: {x}" for x in gate_flips(st.get("gates") or [], gres)]
        if (st.get("chosen_after") or {}) != after:
            changes.append(f"step {k}: choices {st.get('chosen_after')} → {after}")
        st["gates"], st["chosen_after"] = gres, after
        prev = after
    state["chosen"] = prev
    state["stale_steps"] = stale
    return changes, stale


# --- the run -------------------------------------------------------------------------------------

def _embedders(root: Path, variants: Sequence[dict], inv: dict) -> dict:
    from .run import CachedEmbedder
    cache = QvecCache(Path(root) / QVECS_DIR)
    out = {}
    for v in variants:
        if v.get("embedder"):
            if not inv["qvecs"].get(v["embedder"]):
                out[v["name"]] = (None, f"no cached query vectors for {v['embedder']}")
            else:
                out[v["name"]] = (CachedEmbedder(cache, v["embedder"], dims=(v.get("vector_form") or {}).get("dims")), "")
    return out


def _rerankers(variants: Sequence[dict], *, endpoints=None, index=None, transport=None) -> dict:
    from paperparse_ext.corpus.rerank import query_reranker
    out, made = {}, {}
    for v in variants:
        rr = v.get("rerank")
        if not rr:
            continue
        if rr["model"] not in made:
            made[rr["model"]] = query_reranker(rr["model"], allow_fallback=False, endpoints=endpoints, index=index,
                                               transport=transport)
        out[v["name"]] = made[rr["model"]]
    return out


def run_ladder(root: Path, store, steps: Sequence[int], *, queries: Sequence[dict] | None = None, judged=None,
               rerank_profile: str | None = None, rerank_endpoints=None, rerank_transport=None, links=None,
               log: Callable | None = None, clock=None) -> dict:
    """Run the numbered ``steps`` in order; each is planned on the choices after the previous step
    (``chosen_before``) and records ``chosen_in`` / ``chosen_after``; later steps planned on other choices are
    marked stale. Step 10 keeps the rerank arms of other profiles that share the same ``R-0``. Returns
    ``{step: {variants, notes, gates, …}}`` (also kept in ``bench/ladder.json``)."""
    from . import gates as G
    from .run import run_variants
    root = Path(root)
    if queries is None:
        queries, _ = load_bench(root)
    inv = inventory(root, store)
    state = load_state(root)
    out: dict = {}
    for step in [s for s in steps if isinstance(s, int)]:
        prev = [int(k) for k in state["steps"] if int(k) < step]
        if prev and state["steps"][str(max(prev))].get("stale"):
            note = f"step {step} refused: step {max(prev)} is stale (planned on choices since changed); rerun it first"
            if log:
                log(note)
            out[step] = {"refused": note, "variants": [], "notes": [note], "gates": [], "status": {}}
            continue
        cin = chosen_before(state, step)
        variants, notes = plan_step(step, inv, {"chosen": cin}, rerank_profile=rerank_profile)
        if step == 10 and variants:
            old = (state["steps"].get("10") or {})
            r0 = next(v for v in variants if v["name"] == "R-0")
            r0_old = next((v for v in old.get("variants") or [] if v["name"] == "R-0"), None)
            names = {v["name"] for v in variants}
            if r0_old is not None and old.get("chosen_in") == cin and \
                    {k: x for k, x in r0_old.items()} == {k: x for k, x in r0.items()}:
                variants += [v for v in old.get("variants") or [] if v["name"] not in names]
            elif r0_old is not None:
                notes.append("rerank arms of other profiles dropped: their R-0 differs (rerun those profiles)")
        for n in notes:
            if log:
                log(f"step {step}: {n}")
        if step == 2:
            for v in variants:
                vf = v.get("vector_form")
                if vf:
                    src = vector_set_of({"embedder": v["embedder"]})
                    derive_vector_set(root, src, dims=vf.get("dims"), int8=vf.get("dtype") == "int8")
        if step == 11 and variants:  # PKG-182: its own runner and run files (bench/runs/results/)
            from .results_bench import run_step11
            cfgp = root / "index.json"
            seed11 = int((json.loads(cfgp.read_text(encoding="utf-8")).get("seed") or 0) if cfgp.is_file() else 0)
            meta11 = run_step11(root, store, queries, log=log, clock=clock, seed=seed11)
            ev = G.Evidence.load(root, queries, judged=judged, links=links)
            gres, after = decide(step, ev, cin, inv, variants)
            state["steps"][str(step)] = {"title": STEPS[step], "variants": variants, "notes": notes, "gates": gres,
                                         "status": {k: m["status"] for k, m in meta11.items()}, "chosen_in": cin,
                                         "chosen_after": after}
            state["chosen"] = published_choices(state)
            save_state(root, state)
            out[step] = state["steps"][str(step)]
            continue
        run_now = [v for v in variants if step != 10 or not v.get("rerank")
                   or (v["rerank"].get("endpoint_profile") == rerank_profile)]
        from .run import open_space_stores
        spaces = {v["db"] if v.get("db") else f"chunk:{v['chunk_variant']}" for v in run_now
                  if v.get("db") or v.get("chunk_variant")}
        vstores = open_space_stores(root, spaces)  # chunk / db variant arms (findbench.run.space_db)
        try:
            meta = run_variants(store, queries, run_now, root / RUNS_DIR, embedders=_embedders(root, run_now, inv),
                                rerankers=_rerankers(run_now, endpoints=rerank_endpoints, index=str(root),
                                                     transport=rerank_transport), stores=vstores, log=log,
                                clock=clock) if run_now else {}
        finally:
            for st_ in vstores.values():
                st_.close()
        ev = G.Evidence.load(root, queries, judged=judged, links=links)
        gres, after = decide(step, ev, cin, inv, variants) if variants else ([], dict(cin))
        prev_status = (state["steps"].get(str(step)) or {}).get("status") or {}
        status = {**{k: x for k, x in prev_status.items() if k in {v["name"] for v in variants}},
                  **{k: v.get("status") for k, v in meta.items()}}
        state["steps"][str(step)] = {"title": STEPS[step], "variants": variants, "notes": notes, "gates": gres,
                                     "status": status, "chosen_in": cin, "chosen_after": after}
        stale = [int(k) for k in state["steps"] if int(k) > step and
                 state["steps"][k].get("chosen_in") != chosen_before(state, int(k))]
        for k in stale:
            state["steps"][str(k)]["stale"] = True
        state["stale_steps"] = sorted(set(stale))
        state["chosen"] = published_choices(state)
        save_state(root, state)
        out[step] = state["steps"][str(step)]
    return out


# --- add-set -------------------------------------------------------------------------------------

ADDED_REPORT = "bench/added-sets.json"
ADDED_MARK = "<!-- added sets -->"


def added_gates(before: Sequence[dict], after: Sequence[dict]) -> list[dict]:
    """Side by side: ``{gate, before, with, flipped}`` (verdict and choice)."""
    b = {g["gate"]: g for g in before}
    out = []
    for g in after:
        o = b.get(g["gate"]) or {"verdict": "absent"}

        def show(x):
            return x["verdict"] + (f" / {x.get('choice')}" if x.get("choice") is not None else "")
        out.append({"gate": g["gate"], "before": show(o), "with": show(g),
                    "flipped": o["verdict"] != g["verdict"] or o.get("choice") != g.get("choice")})
    return out


def add_set(root: Path, store, file: Path, name: str, *, embed_endpoints=None, embed_transport=None,
            judge_endpoints=None, judge_transport=None, links=None, log: Callable | None = None) -> tuple[int, dict]:
    """``paperparse-findbench add-set``: validate a user query file (PKG-180's validator), freeze it with its
    sha256 into ``bench/sets/added/<set>.jsonl`` (+ ``manifest.json``; ``bench/sets/`` itself belongs to the
    ``benchsets`` stage), embed its queries for the arms in use when a local endpoint is available, run the
    ladder's non-rerank variants on it, pool and judge their top results, and recompute every gate before /
    with the set (``bench/added-sets.json``; a section of ``reports/bench.md``). Changes no default."""
    from paperparse_ext.index.layout import Layout
    from paperparse_ext.index.stage_bench import refresh_manifest
    from paperparse_ext.index.stages import Lock
    with Lock(Layout(root), "add-set"):
        code, rep = _add_set(root, store, file, name, embed_endpoints=embed_endpoints, embed_transport=embed_transport,
                             judge_endpoints=judge_endpoints, judge_transport=judge_transport, links=links, log=log)
        if code == 0:
            refresh_manifest(root)
    return code, rep


def _add_set(root: Path, store, file: Path, name: str, *, embed_endpoints, embed_transport, judge_endpoints,
             judge_transport, links, log) -> tuple[int, dict]:
    from paperparse_ext.index.layout import write_json_atomic, write_text_atomic

    from . import set_user
    from .gates import Evidence, all_gates
    from .judge import build_pool, judge_pool, load_all_judgments, load_runs
    from .run import run_variants
    from .sets_common import SETS, file_sha256, write_set
    root = Path(root)
    slug_name = name.strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", slug_name):
        return 2, {"error": f"bad set name {name!r}"}
    rows, probs = set_user.validate(guard_path(file))
    if probs:
        return 2, {"error": "the query file does not validate", "problems": probs}
    recs = set_user.build(rows)
    for r in recs:
        r["set"] = slug_name
    man_p = root / "bench" / "sets" / "manifest.json"
    man = json.loads(read_text(man_p)) if man_p.is_file() else {}
    if ((man.get("sets") or {}).get(slug_name) or {}).get("n"):
        return 2, {"error": f"set {slug_name} already has queries from the benchsets stage"}
    adir = root / ADDED_DIR
    adir.mkdir(parents=True, exist_ok=True)
    d = write_set(adir / f"{slug_name}.jsonl", recs)
    minimum = (SETS.get(slug_name) or {}).get("minimum", 30)
    am = _json(adir / "manifest.json") if (adir / "manifest.json").is_file() else {"schema": "findbench-added/1",
                                                                                     "sets": {}}
    am["sets"][slug_name] = {"label": name, "n": d["n"], "sha256": d["sha256"], "qids_sha256": d["qids_sha256"],
                             "file_sha256": file_sha256(file), "minimum": minimum, "counts": d["n"] >= minimum,
                             "held_out_only": True}
    write_json_atomic(adir / "manifest.json", am)
    queries, info = load_bench(root)
    added = [q for q in queries if slug_name in (q.get("_sets") or [])]
    qids = {q["qid"] for q in added}
    state = load_state(root)
    variants = [v for st in (state.get("steps") or {}).values() for v in st.get("variants") or []
                if not v.get("rerank") and not v.get("paper_mode")]
    notes: list[str] = []
    for model in sorted({v["embedder"] for v in variants if v.get("embedder")}):
        try:
            embed_qvecs(root, model, added, endpoints=embed_endpoints, transport=embed_transport, index=str(root),
                        log=log)
        except (LookupError, ValueError, OSError) as e:
            notes.append(f"{model}: no query vectors for {name} ({type(e).__name__}: {e}); its dense variants fail")
    inv = inventory(root, store)
    run_variants(store, queries, variants, root / RUNS_DIR, embedders=_embedders(root, variants, inv), log=log,
                 only_qids=qids)
    pool = build_pool(root / RUNS_DIR, added, depth=10)
    try:
        from .judge import QWEN_URL
        jr = judge_pool(pool, store, root / "bench" / "judgments.jsonl", transport=judge_transport,
                        endpoints=judge_endpoints or [QWEN_URL], log=log)
        if jr.get("errors"):
            notes.append(f"judge: {jr['errors']} pair(s) failed")
    except OSError as e:
        notes.append(f"judge unavailable ({e}); {name} is scored without judgments")
    judged = load_all_judgments(root / "bench")
    runs = load_runs(root / RUNS_DIR)
    info_without = {**info, "sets": {k: v for k, v in info["sets"].items() if k != slug_name}}
    without = [q for q in queries if q["qid"] not in qids]
    ev0 = Evidence.load(root, without, judged=judged, runs=runs, info=info_without, links=links, store=store)
    ev1 = Evidence.load(root, queries, judged=judged, runs=runs, info=info, links=links, store=store)
    side = added_gates(all_gates(ev0, state), all_gates(ev1, state))
    rep_p = root / ADDED_REPORT
    allrep = _json(rep_p) if rep_p.is_file() else {}
    allrep[name] = {"set": slug_name, "n": d["n"], "counts": d["n"] >= minimum, "sha256": d["sha256"],
                    "gates": side, "notes": notes}
    write_json_atomic(rep_p, allrep)
    md_p = root / "reports" / "bench.md"
    from .report import render_bench_md
    sect = render_bench_md({"label": "unreviewed", "gates": [], "added": allrep, "ops": {}}).split("## Added sets", 1)
    text = "## Added sets" + sect[1] if len(sect) > 1 else ""
    if md_p.is_file():
        base = read_text(md_p).split(ADDED_MARK, 1)[0].rstrip("\n")
        write_text_atomic(md_p, base + "\n\n" + ADDED_MARK + "\n" + text)
    return 0, {"set": slug_name, "n": d["n"], "sha256": d["sha256"], "gates": side, "notes": notes,
               "flipped": [g["gate"] for g in side if g["flipped"]]}
