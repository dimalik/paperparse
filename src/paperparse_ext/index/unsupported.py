"""Serve profiles marked unsupported (PKG-20261128-188, rulings R9–R10): one reader for both places.

- ``serve/profiles.json: profiles.<P>.status`` starting with ``unsupported`` (committed; ``scripts/serve-model.sh``
  already refuses to start such a profile), reason = ``status_note``;
- ``index.json: unsupported_profiles = {P: {"reason": TEXT}}``, written by ``paperparse-index mark-profile`` (or
  carried over from the pilot by ``sweep emit-config``).

The repository's entry wins when both exist. No stage hashes either: marking changes no stage's currency; the sweep
runner drops the arms that wait for a marked profile (``findbench.sweep_run``).

``mark`` / ``unmark`` validate (R10): only ``embed`` and ``rerank`` profiles may be marked (``llm`` and ``composite``
are refused: the judge and the LLM passes have no alternative), never a profile that serves a sweep's default
``embedder`` / ``rerank_model`` (the sweeps file; ``@base`` defaults are skipped) or the build's adopted one
(``sweeps_adopted.values``). The reason is one line of 1–500 characters (no control characters). Both take the
index lock (``stages.Lock``) for the write, write ``index.json`` atomically, are idempotent and record no wall-clock
value.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

__all__ = ["unsupported_profiles", "repo_marks", "index_marks", "mark", "unmark", "MarkError", "check_reason",
           "check_config_entry", "MARKABLE_ROLES", "REPO_SOURCE", "INDEX_SOURCE", "default_profiles"]

MARKABLE_ROLES = ("embed", "rerank")
REPO_SOURCE = "serve/profiles.json"
INDEX_SOURCE = "index.json"
MAX_REASON = 500
_CTRL = re.compile(r"[\x00-\x1f\x7f]")


class MarkError(ValueError):
    """A refused mark; ``code`` is the ``error.code`` of the command (exit 2)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _profiles() -> dict:
    from .layout import repo_root
    try:
        return json.loads((repo_root() / "serve" / "profiles.json").read_text(encoding="utf-8"))["profiles"]
    except (OSError, ValueError, KeyError):
        return {}


def repo_marks(profiles: dict | None = None) -> dict:
    """``{P: {reason, source}}`` of the profiles ``serve/profiles.json`` marks ``unsupported…``."""
    out = {}
    for name, p in sorted((profiles if profiles is not None else _profiles()).items()):
        st = (p or {}).get("status")
        if isinstance(st, str) and st.startswith("unsupported"):
            out[name] = {"reason": (p.get("status_note") or st), "source": REPO_SOURCE}
    return out


def index_marks(cfg: dict) -> dict:
    """``{P: {reason, source}}`` of ``index.json: unsupported_profiles``."""
    up = (cfg or {}).get("unsupported_profiles")
    if not isinstance(up, dict):
        return {}
    return {p: {"reason": str((v or {}).get("reason") or ""), "source": INDEX_SOURCE}
            for p, v in sorted(up.items()) if isinstance(v, dict)}


def unsupported_profiles(root: Path | None = None, cfg: dict | None = None) -> dict:
    """The union of both places, sorted by profile; the repository's entry wins."""
    if cfg is None and root is not None:
        from .layout import read_config
        try:
            cfg = read_config(Path(root))
        except (OSError, ValueError):
            cfg = {}
    merged = {**index_marks(cfg or {}), **repo_marks()}
    return {k: merged[k] for k in sorted(merged)}


def check_reason(reason) -> str:
    if not isinstance(reason, str):
        raise MarkError("usage", "--reason must be text")
    r = reason.strip()
    if not 1 <= len(r) <= MAX_REASON:
        raise MarkError("usage", f"--reason must be 1–{MAX_REASON} characters (got {len(r)})")
    if _CTRL.search(r):
        raise MarkError("usage", "--reason must be one line without control characters")
    return r


def _role_check(profile: str, profiles: dict) -> dict:
    p = profiles.get(profile)
    if not isinstance(p, dict):
        raise MarkError("unknown_profile", f"{profile!r} is not a profile of serve/profiles.json (known: "
                                           f"{sorted(profiles)})")
    if p.get("role") not in MARKABLE_ROLES:
        raise MarkError("role_refused", f"{profile} has role {p.get('role')!r}: only {list(MARKABLE_ROLES)} profiles "
                                        f"may be marked unsupported (the judge and the LLM passes have no alternative)")
    return p


def check_config_entry(v) -> dict:
    """``index.json`` / config-file shape of ``unsupported_profiles`` (``{P: {"reason": TEXT}}``, P an embed or rerank
    profile); ValueError names the problem."""
    if not isinstance(v, dict):
        raise ValueError("unsupported_profiles must be a JSON object {profile: {\"reason\": TEXT}}")
    profs = _profiles()
    for p, e in v.items():
        if not isinstance(e, dict) or set(e) != {"reason"}:
            raise ValueError(f"unsupported_profiles.{p} must be {{\"reason\": TEXT}}")
        try:
            check_reason(e["reason"])
            _role_check(p, profs)
        except MarkError as err:
            raise ValueError(f"unsupported_profiles.{p}: {err}") from None
    return v


def default_profiles(cfg: dict, sweeps_file: Path | None = None) -> dict:
    """``{profile: what}`` of the profiles no mark may name (R10): those serving a sweep's default ``embedder`` /
    ``rerank_model`` and the build's adopted ones."""
    from ..corpus import models
    from ..corpus.rerank import RERANK_MODELS
    from ..findbench import sweep as S
    from .layout import repo_root

    def emb_prof(m):
        try:
            sp = models.spec(m)
        except ValueError:
            return None
        return sp.serve_profile if sp.local else None

    def rr_prof(m):
        spec = RERANK_MODELS.get(m) if isinstance(m, str) else None
        return getattr(spec, "serve_profile", None)

    out: dict = {}
    path = Path(sweeps_file) if sweeps_file else repo_root() / S.DEFAULT_FILE
    sw = S.load(path)
    for s in sw["sweeps"]:
        d = s.get("default") or {}
        e, r = d.get("embedder"), d.get("rerank_model")
        if isinstance(e, str) and e != S.BASE_DEFAULT and emb_prof(e):
            out.setdefault(emb_prof(e), f"the default embedder of sweep {s['id']} ({e})")
        if isinstance(r, str) and r not in (S.BASE_DEFAULT, "none") and rr_prof(r):
            out.setdefault(rr_prof(r), f"the default rerank_model of sweep {s['id']} ({r})")
    from .adopted import build_settings
    try:  # the build's adopted embedder: sweeps_adopted.values.embedder, else embedders[0] (index.adopted)
        emb = build_settings(cfg or {})["embedder"]
    except ValueError:
        emb = None
    if emb and emb_prof(emb):
        out[emb_prof(emb)] = f"the adopted embedder of this build ({emb}; sweeps_adopted / embedders)"
    vals = (((cfg or {}).get("sweeps_adopted") or {}).get("values") or {}) \
        if isinstance((cfg or {}).get("sweeps_adopted"), dict) else {}
    for key, rr in (("reranker", (cfg or {}).get("reranker")), ("sweeps_adopted.values.rerank_model",
                                                                vals.get("rerank_model"))):
        if rr not in (None, "none") and rr_prof(rr):
            out.setdefault(rr_prof(rr), f"the adopted reranker of this build ({key} = {rr})")
    return out


def _write(root: Path, fn) -> tuple[dict, bool]:
    """Under the index lock: read ``index.json``, ``fn(cfg) -> changed``, write it back when changed."""
    from .layout import Layout, read_config, write_json_atomic
    from .stages import Lock
    L = Layout(root)
    with Lock(L, "mark-profile"):
        cfg = read_config(L.root)
        changed = fn(cfg)
        if changed:
            write_json_atomic(L.config, cfg)
    return cfg, changed


def mark(root: Path, profile: str, reason: str, *, sweeps_file: Path | None = None) -> dict:
    """Mark ``profile`` unsupported in ``index.json`` (module notes). MarkError on a refusal."""
    r = check_reason(reason)
    _role_check(profile, _profiles())

    def put(cfg):  # under the lock: the default-arm check reads the index.json that is written
        try:
            dflt = default_profiles(cfg, sweeps_file)
        except (OSError, ValueError) as e:
            raise MarkError("usage", f"cannot read the sweeps file: {e}") from None
        if profile in dflt:
            raise MarkError("default_arm", f"{profile} serves {dflt[profile]}: a default arm is never dropped; it "
                                           f"cannot be marked unsupported")
        cur = dict(cfg.get("unsupported_profiles") or {})
        if (cur.get(profile) or {}).get("reason") == r:
            return False
        cur[profile] = {"reason": r}
        cfg["unsupported_profiles"] = {k: cur[k] for k in sorted(cur)}
        return True
    cfg, changed = _write(Path(root), put)
    eff = unsupported_profiles(cfg=cfg).get(profile) or {}
    return {"profile": profile, "unsupported": True, "reason": eff.get("reason", r),
            "source": eff.get("source", INDEX_SOURCE), "changed": changed}


def unmark(root: Path, profile: str) -> dict:
    """Remove ``profile`` from ``index.json: unsupported_profiles`` (the key goes when it is empty)."""
    profs = _profiles()
    if profile not in profs:
        raise MarkError("unknown_profile", f"{profile!r} is not a profile of serve/profiles.json")
    if profile in repo_marks(profs):
        raise MarkError("marked_in_repo", f"{profile} is marked {profs[profile].get('status')!r} in serve/profiles.json "
                                          f"(committed); it cannot be marked supported here")

    def drop(cfg):
        cur = dict(cfg.get("unsupported_profiles") or {})
        if profile not in cur:
            return False
        cur.pop(profile)
        if cur:
            cfg["unsupported_profiles"] = cur
        else:
            cfg.pop("unsupported_profiles", None)
        return True
    _, changed = _write(Path(root), drop)
    return {"profile": profile, "unsupported": False, "reason": None, "source": None, "changed": changed}
