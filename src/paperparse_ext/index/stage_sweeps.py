"""S15 ``sweeps``: every tunable decided by a pre-registered sweep (design part 2 §15; PKG-20261127-186).

``paperparse-index run sweeps --index DIR [--only ID]… [--where L|Lg|S] [--judge auto|require|off]
[--endpoint URL]… [--allow-hosted --max-usd X] [--sweeps-file F]`` is the one command: it runs
``findbench.sweep_run.drive`` — rounds of this stage (the evaluation, under the index lock) and, between them,
the builds the sweeps asked for through their own stages (``run lex --variant``, ``run chunk --variant``,
``run embed --variant`` when the model's server is up, ``run ann`` with the sweep's grid). Resumable with the
same command (finished sweeps are kept while current; run lines are reused by fingerprint).

This stage (one evaluation round) reads ``configs/sweeps-85k.json`` (or ``--sweeps-file``), writes
``bench/sets/split.json``, ``bench/sweeps/state.json``, ``bench/sweeps/runs/``, ``reports/sweeps-detail.json``
and the tunables table of ``reports/bench.md``; its own report ``reports/sweeps.{json,md}`` carries the sweep
summary (the sweep-file sha256 and the counts line first). ``bench/sets/split.json`` has one writer,
``findbench.split`` (the only consumer of its prior); ``benchsets`` reads it as information only, so writing it
leaves benchsets current. Gate role ``optional``: a pending or failed sweep is
a warning, never a NO-GO of ``gate pilot``. Blocking check: every sweep in scope has a recorded status.

Exit codes of the command (``drive``): 0 every sweep in scope final; 5 a sweep waits for a server (the summary
names the next one to start); 1 an arm, build or sweep failed (fix, rerun); 2 usage or preflight (missing
reference vectors / rerank references, vLLM lock, disk, hosted spend without ``--allow-hosted``).
"""

from __future__ import annotations

from pathlib import Path

from .stages import EXIT_USAGE, Check, Context, Stage, StageError, StageResult, load_manifest

__all__ = ["STAGE"]

NAME = "sweeps"
ORDER = 96
NEEDS = ["benchsets"]  # passed and current (split.json is not one of its inputs: findbench.split owns it)


class SweepsStage(Stage):
    name = NAME
    order = ORDER
    needs = NEEDS
    options = ("file", "only", "where", "judge", "endpoint", "allow_hosted", "max_usd")

    def gate_role(self, cfg: dict) -> str:
        return "optional"

    def validate_options(self, options: dict, cfg: dict) -> None:
        if options.get("where", "S") not in ("L", "Lg", "S"):
            raise StageError("usage", "--where must be L, Lg or S", EXIT_USAGE)
        if options.get("judge") not in (None, "auto", "require", "off"):
            raise StageError("usage", "--judge must be auto, require or off", EXIT_USAGE)
        if options.get("allow_hosted"):
            from ..findbench.sweep import HOSTED_CEILING_USD
            mu = options.get("max_usd")
            if mu is None or not (0 < float(mu) <= HOSTED_CEILING_USD):
                raise StageError("usage", f"--allow-hosted needs 0 < --max-usd ≤ {HOSTED_CEILING_USD:g}", EXIT_USAGE)

    def preflight(self, layout, cfg: dict, options: dict) -> None:
        man = load_manifest(layout, "benchsets")
        if not man or man.get("status") != "done":
            raise StageError("needs", "stage sweeps needs a finished benchsets run (run benchsets)", EXIT_USAGE,
                             missing=["benchsets"])

    def _file(self, options: dict) -> Path:
        from ..findbench.sweep import DEFAULT_FILE
        from .layout import repo_root
        return Path(options.get("file") or (repo_root() / DEFAULT_FILE))

    def inputs(self, ctx: Context) -> dict:
        ins = super().inputs(ctx)
        from ..findbench.sweep import file_sha256
        f = self._file(ctx.options or {})
        ins["sweeps_sha256"] = file_sha256(f) if f.is_file() else None
        return ins

    def outputs(self, ctx: Context) -> list[Path]:
        return []  # the state and run lines survive a redo (each run line carries its fingerprint)

    def run(self, ctx: Context) -> StageResult:
        from ..corpus.db import open_db
        from ..findbench import sweep as S
        from ..findbench import sweep_report as R
        from ..findbench import sweep_run as SR
        o = ctx.options or {}
        try:
            cfg = S.load(self._file(o))
        except S.SweepError as e:
            raise StageError("usage", str(e), EXIT_USAGE)
        where = o.get("where") or "S"
        kw = dict(where=where, judge=o.get("judge") or SR.default_judge(where), judge_endpoints=o.get("endpoint"),
                  allow_hosted=bool(o.get("allow_hosted")), max_usd=float(o.get("max_usd") or 0.0), log=ctx.log)
        services = SR.Services(ctx.root, **{**kw, **(SR.TEST_SERVICES or {})})  # tests: fakes override
        store = open_db(ctx.root / "corpus.sqlite")
        try:
            res = SR.evaluate(ctx.root, store, cfg, services, only=o.get("only"))
        finally:
            store.close()
        state = res["state"]
        cfg = res["cfg"]  # with a full build's resweep grids (visit 2)
        R.write(ctx.root, cfg, state, res["split"])
        rep = R.build(cfg, state)
        md = R.render_md(rep, res["split"])
        scope = [s["id"] for s in cfg["sweeps"] if not o.get("only") or s["id"] in o["only"]]
        statuses = {sid: (state["sweeps"].get(sid) or {}).get("status") for sid in scope}
        ctx.result_numbers = statuses
        return StageResult(numbers={"sweeps_sha256": cfg.get("sha256"), "statuses": statuses,
                                    "counts": rep["counts"], "builds": res["builds"],
                                    "split": res["split"], "adopted": state.get("adopted")},
                           summary=md, params={"where": services.where, "judge": services.judge,
                                               "only": o.get("only"), "allow_hosted": services.allow_hosted})

    def checks(self, ctx: Context) -> list[Check]:
        st = getattr(ctx, "result_numbers", None) or {}
        return [Check("sweeps_without_status", sum(1 for v in st.values() if not v), 0, "=="),
                Check("sweeps_pending", sum(1 for v in st.values() if v == "pending"), 0, "==", advisory=True),
                Check("sweeps_failed", sum(1 for v in st.values() if v == "failed"), 0, "==", advisory=True)]


STAGE = SweepsStage()
