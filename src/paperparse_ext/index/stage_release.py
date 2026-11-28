"""S15 ``release``: the build becomes a versioned, checksummed release (design [D85] §8; PKG-20261127-184).

``run release --index DIR [--allow-incomplete-sweeps] [--workers N]``:

1. refuses (exit 2, ``sweeps_not_final``) while ``bench/sweeps/state.json`` has a sweep that is not final, or when
   no sweep ran and ``index.json`` carries no emitted sweep values — unless ``--allow-incomplete-sweeps`` (the
   release then says so under ``defaults.source.sweeps_status``);
2. builds ``text/shard-NNNN.tar`` and ``enrich/shard-NNNN.tar`` (``index.release``; deterministic, rebuilt each run,
   unchanged bytes are not rewritten);
3. lists and hashes every file of the index directory with its tier (threads), the figure trees per paper shard;
4. ``defaults`` from the bench choices, the regression pack's ``adopted`` variant and the sweeps' adopted params
   (``release.release_defaults``); ``stages``: every stage's gate (missing stages are simply absent);
5. writes ``release.json`` (and, for a sample, ``release-files-sample.txt``: the default pull set as an
   ``rsync --files-from`` list for a push from the server) and checks it (sizes and mtimes unchanged since hashing,
   ``release_sha256`` recomputed);
6. on a **full** build with the ``query`` serve profile up (a local query embedder for ``defaults.embedder``):
   ``parity --serving`` and ``latency`` are run and recorded as ``gates.G-PAR`` / ``gates.G-REL``; with it down
   they are recorded ``not run`` and ``next`` names the two commands. A sample's gates are measured on the laptop.

``defaults`` also records ``build`` (what the default output really is: the tokenizer and chunking of the ``lex`` /
``chunk`` reports, the default vector set when it has shards, the first stage built for it — the exact
``<type>/<ann_key>`` build when the params name one) and ``not_applied`` (every adopted value the build does not
apply, and ``card-dense`` in the default lists with a cut vector form: card vectors stay at the native width;
PKG-20261128-188, R8 and review). ``release.json: sweeps`` (only with content) lists the
sweeps' dropped arms, blocked sweeps and unsupported profiles (``release.sweeps_record``); the report prints them.

Blocking checks: ``defaults_not_applied`` = 0 when ``index.json`` carries ``sweeps_adopted`` (a full build, the sample
S2; advisory otherwise — the pilot S1's default output is by construction the pre-sweep one), ``files_unverified`` = 0 (every listed file present, hashed and unchanged), ``release_sha256_ok`` =
1, ``catalog_stray_versions`` = 0 (no catalog version of a dropped paper: ``in_corpus`` would count it; addendum
C-rules PKG-175 — ``identity`` removes them, rerun ``identity`` then ``refs``; ``preflight`` already refuses, exit 2,
before anything is written). Advisory: ``files_tier_x`` = 0 (files
no tier rule names), ``G-PAR`` / ``G-REL`` failures. Gate role ``optional``: ``gate pilot`` never waits for it.
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path

from .stages import EXIT_USAGE, Check, Context, Stage, StageError, StageResult

__all__ = ["STAGE"]

NAME = "release"
ORDER = 98
NEEDS = ["lex"]


def _papers(ctx: Context) -> list[str]:
    from .stage_inventory import kept_rows
    return sorted(r["paper_id"] for r in kept_rows(ctx))


class ReleaseStage(Stage):
    name = NAME
    order = ORDER
    needs = NEEDS
    options = ("allow_incomplete_sweeps",)

    def code_files(self) -> list[Path]:
        """This module and its private library ``index/release.py`` (tiers, tars, release.json)."""
        from . import release
        return [*super().code_files(), Path(release.__file__)]

    def gate_role(self, cfg: dict) -> str:
        return "optional"

    def preflight(self, layout, cfg: dict, options: dict) -> None:
        from .release import stray_versions, sweeps_status
        from .stage_inventory import kept_rows
        stray = stray_versions(layout.root, {r["paper_id"] for r in kept_rows(layout.root)})
        if stray:  # before any tar or release.json is written (review item 11)
            raise StageError("catalog_stray_versions", f"catalog.sqlite holds local versions of {len(stray)} papers that "
                                                       f"are no longer kept (first {stray[0]}): in_corpus would count "
                                                       f"them. Run identity --redo, then refs, then release",
                             EXIT_USAGE, stray=stray[:50])
        st, why = sweeps_status(layout.root, cfg)
        if st in ("not final", "absent") and not options.get("allow_incomplete_sweeps"):
            raise StageError("sweeps_not_final", f"{why}: the release's defaults would not be the adopted ones. "
                                                 f"Finish the sweeps (scripts/paperparse-index run sweeps --index "
                                                 f"{shlex.quote(str(layout.root))}), or give --allow-incomplete-sweeps",
                             EXIT_USAGE, sweeps_status=st)

    def inputs(self, ctx: Context) -> dict:
        """lex's shards, plus every other stage manifest's shard digests: a release is out of date when any
        stage changed after it (``run release --redo`` makes a new one)."""
        from .stages import load_manifest
        ins = super().inputs(ctx)
        others = {}
        for p in sorted(ctx.layout.state.glob("*.json")) if ctx.layout.state.is_dir() else []:
            n = p.name[:-len(".json")]
            if n == NAME or n.startswith("."):
                continue
            man = load_manifest(ctx.layout, n) or {}
            others[n] = {k: v.get("sha256") for k, v in sorted((man.get("shards") or {}).items())}
        ins["stages"] = others
        return ins

    def outputs(self, ctx: Context) -> list[Path]:
        r = ctx.root
        return [r / "release.json", r / "release-files-sample.txt"]

    def shard_sha256(self, ctx: Context, name: str):
        if name == "release.json":
            from .release import load_release, release_sha256
            rel = load_release(ctx.root)
            return release_sha256(rel) if rel else None
        return super().shard_sha256(ctx, name)

    def run(self, ctx: Context) -> StageResult:
        from . import release as R
        root = ctx.root
        papers = _papers(ctx)
        pset = set(papers)
        stray = R.stray_versions(root, pset)  # 0 after preflight; kept as the blocking check of the report
        ctx.log(f"text tars for {len(papers)} papers")
        text = R.build_text_tars(root, papers, workers=ctx.workers)
        enrich = R.build_enrich_tars(root, papers, workers=ctx.workers)
        tars = {t["path"]: t for t in text + enrich}
        ctx.log("hashing files")
        stamps: dict = {}
        files = R.list_files(root, pset, workers=max(4, ctx.workers), stamps=stamps, warn=ctx.log)
        for e in files:
            if e["path"] in tars:
                e["unpacked_bytes"] = tars[e["path"]]["unpacked_bytes"]
                e["papers"] = tars[e["path"]]["papers"]
        trees = R.figure_trees(root, papers, workers=max(4, ctx.workers))
        files = sorted(files + trees, key=lambda e: e["path"])
        sw_status, sw_why = R.sweeps_status(root, ctx.cfg)
        defaults = R.release_defaults(root, ctx.cfg)
        defaults["source"]["sweeps_status"] = sw_status
        counts = {"papers": len(papers), "files": len(files), "bytes": sum(int(e["bytes"]) for e in files),
                  "text_tars": len(text), "enrich_tars": len(enrich), "figure_shards": len(trees),
                  "result_tuples": R.tuple_count(root)}
        sweeps = R.sweeps_record(root, ctx.cfg)
        rel = R.build_release(root, ctx.cfg, files=files, defaults=defaults, counts=counts, sweeps=sweeps)
        R.write_release(root, rel)
        check = R.verify(root, stamps=stamps, workers=max(4, ctx.workers))
        ctx.record_shard("release.json", rel["release_sha256"], len(files))
        gates, next_cmds = self._gates(ctx, rel)
        if gates:
            for k, v in gates.items():
                R.record_gate(root, k, v)
        tier_x = [e["path"] for e in files if e["tier"] == "X"]
        not_applied = defaults.get("not_applied") or []
        blocking = [x for x in not_applied if x.get("severity") != "advisory"]
        ctx.result_numbers = {"unverified": len(check["bad"]), "sha_ok": int(bool(check["release_sha256_ok"])),
                              "stray": len(stray), "tier_x": len(tier_x), "gates": gates,
                              "not_applied": len(blocking), "not_applied_advisory": len(not_applied) - len(blocking)}
        ctx.next_cmds = next_cmds
        lines = [f"release {rel['release']} ({rel['kind']}): {len(files)} files, {counts['bytes'] / 1e9:.3f} GB; "
                 f"tiers " + ", ".join(f"{k} {v['bytes'] / 1e9:.3f} GB" for k, v in rel["tiers"].items()),
                 f"sweeps: {sw_status} ({sw_why})"]
        b = defaults.get("build") or {}
        lines.append(f"default output: tokenizer {b.get('tokenizer')!r}, chunking {b.get('chunking')}, vector set "
                     f"{b.get('vector_set') or 'none'}, first stage build {b.get('first_stage_build') or 'none'}")
        for x in not_applied:
            lines.append(f"not applied ({x.get('severity', 'blocking')}): {x['field']} adopted "
                         f"{json.dumps(x['adopted'])}, effective {json.dumps(x['effective'])} — {x['why']}")
        if sweeps:
            for sid, arms in (sweeps.get("dropped_arms") or {}).items():
                for arm, d in arms.items():
                    lines.append(f"sweep {sid}: arm {arm} dropped (profile {d.get('profile')} unsupported: "
                                 f"{d.get('reason')})")
            for sid, why in (sweeps.get("blocked") or {}).items():
                lines.append(f"sweep {sid}: blocked — {why}")
            for p, d in (sweeps.get("unsupported_profiles") or {}).items():
                lines.append(f"unsupported profile {p} ({d.get('source')}): {d.get('reason')}")
        for g in ("G-PAR", "G-REL"):
            lines.append(f"{g}: {_gate_line(g, gates.get(g))}")
        if stray:
            lines.append(f"catalog: {len(stray)} versions of dropped papers (first {stray[0]}): run identity --redo "
                         f"then refs")
        return StageResult(numbers={"release": rel["release"], "release_sha256": rel["release_sha256"],
                                    "kind": rel["kind"], "counts": counts,
                                    "tiers": {k: {"files": v["files"], "bytes": v["bytes"]} for k, v in
                                              rel["tiers"].items()},
                                    "defaults": defaults, "gates": gates, "verify": {k: check[k] for k in (
                                        "checked", "release_sha256_ok")} | {"bad": check["bad"][:50]},
                                    "catalog_stray_versions": stray[:50], "files_tier_x": tier_x[:50],
                                    "defaults_not_applied": len(not_applied), "not_applied": not_applied,
                                    "sweeps": sweeps},
                           summary="\n\n".join(lines),
                           params={"workers": ctx.workers, "allow_incomplete_sweeps":
                                   bool((ctx.options or {}).get("allow_incomplete_sweeps"))})

    def _gates(self, ctx: Context, rel: dict) -> tuple[dict, list[str]]:
        idx = shlex.quote(str(ctx.root))
        cmds = [f"scripts/paperparse-index parity --index {idx} --serving",
                f"scripts/paperparse-index latency --index {idx}"]
        if rel["kind"] != "full":
            return {}, []
        model = (rel.get("defaults") or {}).get("embedder")
        from .release_cli import resolve_local_embedder, resolve_local_reranker
        emb = resolve_local_embedder(ctx.root, model)[0] if model else None
        if emb is None:
            why = "not run: the query profile is not up (scripts/serve-model.sh query start)" if model else \
                "not run: no default embedder"
            return {"G-PAR": why, "G-REL": why}, cmds
        from .parity import latency, serving_parity
        rr = resolve_local_reranker(ctx.root)
        par = serving_parity(ctx.root, emb, kind="full", reranker=rr)
        lat = latency(ctx.root, kind="full", local_qe=True, rerank_local=rr is not None)
        return {"G-PAR": {"where": "server", **par}, "G-REL": {"where": "server", **lat}}, []

    def checks(self, ctx: Context) -> list[Check]:
        n = getattr(ctx, "result_numbers", None) or {}
        gates = n.get("gates") or {}
        out = [Check("files_unverified", n.get("unverified"), 0, "=="),
               Check("release_sha256_ok", n.get("sha_ok"), 1, "=="),
               Check("catalog_stray_versions", n.get("stray"), 0, "=="),
               Check("files_tier_x", n.get("tier_x"), 0, "==", advisory=True),
               # R8: blocking on a build that carries sweeps_adopted (full build, sample S2), advisory on the pilot
               Check("defaults_not_applied", n.get("not_applied"), 0, "==",
                     advisory=not bool(ctx.cfg.get("sweeps_adopted"))),
               # entries of severity advisory (a tuned IVF build clamped for the sample's size): a warning only
               Check("defaults_not_applied_advisory", n.get("not_applied_advisory"), 0, "==", advisory=True)]
        for g in ("G-PAR", "G-REL"):
            v = gates.get(g)
            if isinstance(v, dict):
                out.append(Check(g.lower().replace("-", "_") + "_ok", int(bool(v.get("ok"))), 1, "==", advisory=True))
        return out

    def next_text(self, ctx: Context, gate: str) -> str:
        idx = shlex.quote(str(ctx.root))
        if gate != "pass":
            return f"stop and send the report: scripts/paperparse-index report --tar --index {idx}"
        cmds = getattr(ctx, "next_cmds", None) or []
        if cmds:
            return ("start the query profile (PP_GPUS=0 scripts/serve-model.sh query start), then: " + "; ".join(cmds)
                    + f"; then scripts/paperparse-index verify-release --index {idx}")
        return f"scripts/paperparse-index verify-release --index {idx}"


def _gate_line(name: str, v) -> str:
    if v is None:
        return "measured on the laptop (sample release)"
    if isinstance(v, str):
        return v
    if name == "G-PAR":
        cos = v.get("cosine") or {}
        return f"{'ok' if v.get('ok') else 'FAIL'} (median cosine {cos.get('median')}, min {cos.get('min')})"
    return f"{'ok' if v.get('ok') else 'FAIL'} (p50 {v.get('p50_s')} s, p95 {v.get('p95_s')} s)"


STAGE = ReleaseStage()
