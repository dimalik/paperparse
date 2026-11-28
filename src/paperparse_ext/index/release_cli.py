"""The release commands of ``paperparse-index`` (PKG-20261127-184): ``verify-release``, ``pull`` (``--from-dir``: a
transfer bundle, PKG-20261128-189), ``export`` (the bundle, ``index.transfer``), ``defaults set``,
``parity``, ``latency``, ``skill-text``. Exit codes as the CLI's: 0 ok, 1 a check failed, 2 usage / refused,
3 not found, 5 a service (SSH / rsync, the local query embedder) is not answering."""

from __future__ import annotations

from pathlib import Path

from .stages import EXIT_GATE, EXIT_NOT_FOUND, EXIT_OK, EXIT_SERVICE, EXIT_USAGE

RERANK_PARITY_MAX_CALLS = 20  # rerank-parity's own default: ≈ $0.07 at qwen3-reranker-8b prices

__all__ = ["RERANK_PARITY_MAX_CALLS", "dispatch", "resolve_local_embedder", "resolve_hosted_fallback", "resolve_local_reranker"]


def resolve_local_embedder(root: Path, model: str):
    """``(embedder | None, detail)``: the local query embedder of ``model`` (a hosted one is never returned)."""
    from ..corpus.embed import query_embedder
    try:
        qe = query_embedder(model, index=str(root))
    except ValueError as e:
        return None, str(e)
    if qe.source != "local":
        return None, f"no local endpoint for {model} (scripts/serve-model.sh query start)"
    return qe.embedder, qe.detail


def resolve_hosted_fallback(root: Path, model: str):
    """``(embedder | None, fallback model id | None, detail)``: the registry's hosted fallback of ``model``."""
    from ..corpus import models
    from ..corpus.embed import EmbedConfig, Embedder, OpenRouterClient, load_key
    from ..corpus.spend import Budget
    try:
        sp = models.spec(model)
    except ValueError as e:
        return None, None, str(e)
    fb = sp.hosted_fallback if sp.local else None
    if not fb:
        return None, None, f"{model} has no hosted fallback in the registry"
    key = load_key()
    if not key:
        return None, fb, "no OpenRouter key"
    base, dims = models.split_id(fb)
    _, mdims = models.split_id(model)
    return Embedder(EmbedConfig(base, dims or mdims), OpenRouterClient(key), Budget()), fb, f"hosted fallback {fb}"


def resolve_local_reranker(root: Path):
    from ..corpus.rerank import query_reranker
    try:
        rr, src, _ = query_reranker(None, index=root, allow_fallback=False)
    except ValueError:
        return None
    return rr if src == "local" else None


def _pulled_state(root: Path):
    import json
    try:
        d = json.loads((root / "pulled.json").read_text(encoding="utf-8"))
    except OSError:
        return None
    except ValueError:
        return "unreadable"
    return d.get("state") if isinstance(d, dict) else "unreadable"


def _verify_release(a, out, say, fail) -> int:
    from .pull import present_tiers
    from .release import load_release, verify
    root = Path(a.index)
    if load_release(root) is None:
        return fail("not_found", f"no release.json in {root} (run release there first)", EXIT_NOT_FOUND)
    tiers = present_tiers(root)
    pulled_state = _pulled_state(root)
    if a.quick:
        res = verify(root, tiers=tiers, sizes_only=True)
        res["mode"] = "sizes only"
    else:
        res = verify(root, tiers=tiers)
    for b in res["bad"][:50]:
        say(f"BAD {b['path']} ({b['tier']}): {b['reason']}")
    for c in res.get("notes") or []:
        say(f"note: {c['path']} changed ({c['reason']}; a report, log or file the local tools rewrite)")
    if not res["release_sha256_ok"]:
        say("BAD release.json: its content does not hash to release_sha256")
    if pulled_state not in (None, "done"):
        res["ok"] = False
        res["pulled_state"] = pulled_state
        say(f"FAILED: pulled.json says the last pull did not finish (state {pulled_state}); run the same pull again")
    say("ok" if res["ok"] else f"FAILED: {len(res['bad'])} files differ")
    out(res)
    return EXIT_OK if res["ok"] else EXIT_GATE


def _pull(a, out, say, fail) -> int:
    from .pull import PullError, pull
    from .transfer import pull_from_dir
    try:
        if a.from_dir:
            if a.bwlimit:
                return fail("usage", "--bwlimit is an rsync option (--from); a bundle is read from disk", EXIT_USAGE)
            res = pull_from_dir(Path(a.from_dir), Path(a.to), tiers=a.tier, models=a.model, log=say)
        else:
            res = pull(a.src, Path(a.to), tiers=a.tier, models=a.model, bwlimit=a.bwlimit, log=say)
    except PullError as e:
        return fail(e.code, str(e), e.exit_code, **e.extra)
    say(f"pulled {res['files']} files; tiers present: {', '.join(res['tiers_present'])}")
    for x in res.get("extras") or []:
        say(f"extra file (verified, left in the bundle): {x['path']}")
    out(res)
    return EXIT_OK


def _export(a, out, say, fail) -> int:
    from .pull import PullError
    from .transfer import PART_BYTES, export
    try:
        res = export(Path(a.index), Path(a.out), tiers=a.tier, models=a.model, add=a.add,
                     part_bytes=a.part_bytes or PART_BYTES, log=say)
    except PullError as e:
        return fail(e.code, str(e), e.exit_code, **e.extra)
    say(f"bundle: {res['out']} ({res['total_bytes'] / 1e9:.3f} GB, {len(res['parts'])} part(s), "
        f"{len(res['extras'])} extra file(s)); give this directory to the owner")
    out(res)
    return EXIT_OK


def _defaults(a, out, say, fail) -> int:
    from .release import set_default
    try:
        res = set_default(Path(a.index), a.key, a.value)
    except FileNotFoundError as e:
        return fail("not_found", str(e), EXIT_NOT_FOUND)
    except ValueError as e:
        return fail("usage", str(e), EXIT_USAGE)
    say(f"defaults.{res['key']}: {res['from']!r} -> {res['to']!r} (release_sha256 kept)")
    out(res)
    return EXIT_OK


def _parity(a, out, say, fail) -> int:
    from .parity import release_kind, serving_parity
    from .release import load_release, record_gate, set_default
    root = Path(a.index)
    rel = load_release(root)
    if rel is None:
        return fail("not_found", f"no release.json in {root}", EXIT_NOT_FOUND)
    model = (rel.get("defaults") or {}).get("embedder")
    if not model:
        return fail("no_embedder", "release.json names no default embedder (defaults.embedder)", EXIT_USAGE)
    kind = release_kind(root)
    if a.rerank_fallback:
        if kind != "sample":
            return fail("usage", "--rerank-fallback is a laptop check on a sample release", EXIT_USAGE)
        res = _rerank_fallback(a, root, rel, say, fail)
        if isinstance(res, int):
            return res
        say(f"G-PAR-rerank-fallback: {'ok' if res.get('ok') else 'FAIL'} (mean top-10 overlap "
            f"{res.get('mean_top10_overlap')})")
        out(res)
        return EXIT_OK if res.get("ok") else EXIT_GATE
    if a.serving:
        emb, detail = resolve_local_embedder(root, model)
        if emb is None:
            res = {"ok": False, "not_run": f"no local query embedder: {detail}"}
            record_gate(root, "G-PAR", {"where": _where(kind), **res})
            return fail("no_local_embedder", f"parity --serving needs the local query embedder: {detail}", EXIT_SERVICE)
        res = serving_parity(root, emb, kind=kind, model_id=model, reranker=resolve_local_reranker(root), n=a.n,
                             n_queries=a.queries)
        record_gate(root, "G-PAR", {"where": _where(kind), **res})
        name = "G-PAR"
    else:
        if kind != "sample":
            return fail("usage", "--hosted-fallback is a laptop check on a sample release", EXIT_USAGE)
        emb, fb, detail = resolve_hosted_fallback(root, model)
        if emb is None and fb is not None:
            return fail("no_key", f"parity --hosted-fallback needs the OpenRouter key ({detail})", EXIT_SERVICE)
        if emb is None:
            res = {"ok": False, "fallback_ok": False, "hosted_fallback": None, "detail": detail}
        else:
            try:
                res = serving_parity(root, emb, kind="sample", model_id=model, n=a.n, n_queries=a.queries)
            except Exception as e:  # noqa: BLE001 - a failed hosted call is a failed fallback, recorded
                res = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            res.update(fallback_ok=bool(res.get("ok")), hosted_fallback=fb,
                       cost_usd=round(getattr(getattr(emb, "budget", None), "spent", 0.0) or 0.0, 6))
        record_gate(root, "G-PAR-fallback", res)
        if not res["fallback_ok"]:
            set_default(root, "hosted_fallback", None, reason="parity --hosted-fallback failed")
            res["removed_from_resolution"] = True
        else:
            res["note"] = (f"passed; a hosted query embedder is still used only after a human enables it on this copy: "
                           f"paperparse-index defaults set hosted_fallback {fb} --index DIR")
        name = "G-PAR-fallback"
    cos = res.get("cosine") or {}
    say(f"{name}: {'ok' if res.get('ok') else 'FAIL'} (median cosine {cos.get('median')}, p5 {cos.get('p5')}, "
        f"min {cos.get('min')}, top-10 overlap {res.get('overlap')})")
    out(res)
    return EXIT_OK if res.get("ok") else EXIT_GATE


def run_rerank_parity(root: Path, files: dict, hosted: str, n: int) -> tuple[int, dict]:
    """``paperparse-corpus rerank-parity`` in process (PKG-179; at most ``n`` hosted calls). Tests replace it."""
    import io
    import json
    from contextlib import redirect_stdout

    from ..corpus import cli as corpus_cli
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = corpus_cli.main(["rerank-parity", "--corpus", str(root), "--queries", files["queries"], "--local-scores",
                              files["local_scores"], "--hosted", hosted, "--n", str(n)])
    try:
        return rc, json.loads(buf.getvalue())
    except ValueError:
        return rc, {}


def _rerank_fallback(a, root: Path, rel: dict, say, fail) -> int:
    import tempfile

    from ..corpus.rerank import RERANK_MODELS
    from .parity import rerank_parity_inputs
    from .release import record_gate, set_default
    rr = (rel.get("defaults") or {}).get("rerank") or {}
    model = rr.get("model")
    spec = RERANK_MODELS.get(model) if model else None
    if not model:
        res = {"ok": True, "not_run": "the release has no default reranker (defaults.rerank is null)"}
    elif spec is None or not spec.hosted_fallback:
        res = {"ok": False, "fallback_ok": False, "detail": f"{model} has no hosted fallback in the registry"}
    else:
        with tempfile.TemporaryDirectory(prefix="pp-rerank-parity-") as tmp:
            files = rerank_parity_inputs(root, model, rr.get("pool"), Path(tmp))
            if files.get("error") or not files.get("n"):
                return fail("not_found", files.get("error") or "no record-unit rerank lines with more than 10 hits",
                            EXIT_NOT_FOUND)
            rc, out = run_rerank_parity(root, files, spec.hosted_fallback, min(a.queries, RERANK_PARITY_MAX_CALLS))
        if rc in (4, 5) or not isinstance(out, dict) or "pass" not in out:  # no usable hosted answer: deny
            err = (out or {}).get("error") or {}
            res = {"ok": False, "fallback_ok": False, "hosted_fallback": spec.hosted_fallback,
                   "error": {"code": err.get("code") or "hosted_failed",
                             "message": err.get("message") or f"rerank-parity exit {rc}"}}
            record_gate(root, "G-PAR-rerank-fallback", res)
            set_default(root, "rerank_hosted_fallback", None, reason=f"parity --rerank-fallback: exit {rc}")
            return fail(res["error"]["code"], res["error"]["message"] + "; rerank_hosted_fallback set to null",
                        EXIT_SERVICE)
        res = {"ok": bool(out["pass"]), "fallback_ok": bool(out["pass"]), "hosted_fallback": spec.hosted_fallback,
               "variant": files["variant"], **{k: out.get(k) for k in ("queries", "mean_top10_overlap",
                                                                        "mean_kendall_tau", "pass_rule", "cost_usd")}}
    record_gate(root, "G-PAR-rerank-fallback", res)
    if res.get("fallback_ok") is False:
        set_default(root, "rerank_hosted_fallback", None, reason="parity --rerank-fallback failed")
        res["removed_from_resolution"] = True
    return res


def _where(kind: str) -> str:
    return "server" if kind == "full" else "laptop"


def _latency(a, out, say, fail) -> int:
    from .parity import latency, release_kind
    from .release import load_release, record_gate
    root = Path(a.index)
    rel = load_release(root)
    if rel is None:
        return fail("not_found", f"no release.json in {root}", EXIT_NOT_FOUND)
    model = (rel.get("defaults") or {}).get("embedder")
    emb = resolve_local_embedder(root, model)[0] if model else None
    rr = resolve_local_reranker(root) if emb is not None else None
    kind = release_kind(root)
    res = latency(root, n=a.n, kind=kind, local_qe=emb is not None, rerank_local=rr is not None)
    record_gate(root, "G-REL", {"where": _where(kind), **res})
    if res.get("error"):
        return fail("not_found", res["error"], EXIT_NOT_FOUND)
    say(f"G-REL ({res['path']}): {'ok' if res['ok'] else 'FAIL'} (p50 {res['p50_s']} s, p95 {res['p95_s']} s; "
        f"thresholds {res['thresholds_s']}); dense: {res['dense']}")
    out(res)
    if res.get("gated") is False:
        return EXIT_OK
    return EXIT_OK if res["ok"] else EXIT_GATE


def _skill_text(a, out, say, fail) -> int:
    from .layout import write_text_atomic
    from .skilltext import generate
    res = generate(Path(a.repo) if a.repo else None)
    for p in res["problems"]:
        say(f"problem: {p}")
    if a.out and res["ok"]:
        write_text_atomic(Path(a.out), res["text"])
        say(f"wrote {a.out}")
    out({"ok": res["ok"], "problems": res["problems"], "commands": res["commands"], "written": bool(a.out and res["ok"]),
         **({} if a.out else {"text": res["text"]})})
    return EXIT_OK if res["ok"] else EXIT_GATE


def dispatch(a, out, say, fail) -> int:
    fn = {"verify-release": _verify_release, "pull": _pull, "export": _export, "defaults": _defaults,
          "parity": _parity, "latency": _latency, "skill-text": _skill_text}[a.cmd]
    return fn(a, out, say, fail)
