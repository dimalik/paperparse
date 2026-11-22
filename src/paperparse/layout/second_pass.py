"""Second focused VLM pass (DESIGN §22, §32.2): order check and role check.

Called by stage 4 (`stages.page_layout.run`) between validation and `apply`. It spends
extra VLM calls only where the first layout pass is uncertain, and it never adds a rule:

1. **Order check** (`second_pass.order_check`) — on a page with a multi-column zone whose
   first-pass flow order differs from the rule order: the page image, the flow blocks and
   the two candidate orders (A = first pass, B = rules). A valid permutation of exactly
   those ids replaces the flow order; anything else leaves it unchanged.
2. **Role check** (`second_pass.role_check`) — target blocks are first-pass role `other`,
   ids repaired as missing, and rule/VLM flow-vs-non-flow disagreements, minus protected
   blocks. Targets are grouped by proximity into at most `max_regions_per_page` crops;
   one call per crop answers roles (+ level, cont) for the targets; that answer is final
   (the role policy and protection still apply in `apply`).
3. **Caption adjudication** (`page_layout.caption_policy: adjudicate`, PKG-128) — a rule
   `figure_caption` / `table_caption` at >= `protect_conf` whose first-pass VLM role is a
   flow role and that no first-pass float lists as a caption. The caption regex only says
   that the text begins with a float label; whether the block is a caption is the model's
   call. These targets are grouped among themselves (same grouping, margin and dpi) and
   asked after the role-check groups of the page, under the same budget, with one extra
   sentence (prompt version `CAPTION_VERSION`). The answer is final: a flow role wins over
   the protection (`Validated.caption_flow`); a caption role keeps the rule role; anything
   else keeps it with `caption_unadjudicated`.

Calls are capped per paper (`second_pass.max_calls_per_paper`; failed calls count).
LLM errors leave the first-pass result unchanged for that call. Block ids, texts and
geometry are never changed here; the VLM refers to blocks by id only.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from paperparse.geometry import clip, intersect, to_norm1000, union
from paperparse.llm import CacheMiss, LLMBadOutput, LLMError, LLMUnavailable, concurrency
from paperparse.llm.concurrency import ChatRequest
from paperparse.llm.prompts import second_pass as prompt
from paperparse.llm.prompts.page_layout import ROLES, short_id
from paperparse.model import FLOW_ROLES, BBox, Block
from paperparse.pdf.render import render_crop, render_page

if TYPE_CHECKING:
    from paperparse.context import ParseContext
    from paperparse.stages.page_layout import Signals, Validated

__all__ = ["STAGE", "refine_page", "order_check", "role_check", "role_targets",
           "group_targets", "order_request", "roles_request", "plan_budget", "plan_page",
           "caption_targets", "caption_check", "CAPTION_PV_KEY"]

STAGE = "second_pass"          # llm stage name (stats, cache key)
_DIAG_STAGE = "page_layout"    # pipeline stage that owns the diagnostics
_STATE_ATTR = "_second_pass_state"
_VALID_ROLES = frozenset(ROLES)
_CAPTION_ROLES = frozenset({"figure_caption", "table_caption"})
CAPTION_PV_KEY = "second_pass_caption"   # prompt_versions key of the adjudication calls


@dataclass
class _State:
    calls: int = 0
    budget_reported: bool = False
    unavailable: bool = False


def _state(ctx: ParseContext) -> _State:
    st = getattr(ctx, _STATE_ATTR, None)
    if st is None:
        st = _State()
        setattr(ctx, _STATE_ATTR, st)
    return st


def _take_call(ctx: ParseContext, page: int, caption: bool = False) -> bool:
    """Reserve one call of the per-paper budget; emit `second_pass_budget` once when out.
    `caption`: an adjudication call (records `CAPTION_VERSION`, not `VERSION`)."""
    st = _state(ctx)
    if st.unavailable:
        return False
    cap = ctx.config.second_pass.max_calls_per_paper
    if st.calls >= cap:
        if not st.budget_reported:
            st.budget_reported = True
            ctx.diag("info", "second_pass_budget",
                     f"second-pass call budget of {cap} per paper reached; "
                     f"further checks skipped", stage=_DIAG_STAGE, page=page)
        return False
    st.calls += 1
    if caption:
        ctx.prompt_versions[CAPTION_PV_KEY] = prompt.CAPTION_VERSION
    else:
        ctx.prompt_versions[STAGE] = prompt.VERSION
    return True


def _request(messages: list[dict], max_tokens: int, schema: dict,
             version: str = prompt.VERSION) -> ChatRequest:
    return ChatRequest(messages, stage=STAGE, prompt_version=version,
                       max_tokens=max_tokens, json_schema=schema)


def _chat_request(ctx: ParseContext, req: ChatRequest) -> Any:
    """One call; returns the parsed answer or raises LLMError / CacheMiss."""
    assert ctx.llm is not None
    res = ctx.llm.chat(req.messages, **req.kwargs())
    if res.finish == "length":
        raise LLMBadOutput("second_pass answer truncated (finish=length)")
    return res.parsed


def _copy(v: Validated) -> Validated:
    return copy.deepcopy(v)


# ---------------------------------------------------------------- order check

def _order_flow(ctx: ParseContext, page: int, first: Validated) -> tuple[list[str], list[str]]:
    """(first-pass flow ids, rule flow ids) of `page`."""
    flow = [i for i in first.order if first.roles.get(i) in FLOW_ROLES]
    fset = set(flow)
    rule = [i for i in ctx.rule_order.get(page, []) if i in fset]
    rule += [i for i in flow if i not in set(rule)]
    return flow, rule


def order_request(ctx: ParseContext, page: int, flow: list[str],
                  rule: list[str]) -> ChatRequest:
    """The order-check request (the one builder of the serial call and the plan)."""
    doc = ctx.doc
    assert doc is not None
    pg = doc.pages[page]
    a = [short_id(i) for i in flow]
    b = [short_id(i) for i in rule]
    blocks = [(short_id(i), to_norm1000(doc.block(i).bbox, pg.width, pg.height),
               prompt.head(doc.block(i).text)) for i in sorted(flow, key=_reading_key(ctx))]
    dpi = ctx.config.layout_dpi
    png, _, _ = concurrency.render_memo(ctx, ("page", page, dpi),
                                        lambda: render_page(ctx.pdf_path, page, dpi))
    return _request(prompt.build_order_messages(png, blocks, a, b),
                    prompt.order_max_tokens(len(a)), prompt.order_schema(a))


def order_check(ctx: ParseContext, page: int, first: Validated) -> Validated:
    """Ask the VLM to choose between the first-pass and the rule flow order (§22)."""
    flow, rule = _order_flow(ctx, page, first)
    fset = set(flow)
    if len(flow) < 2 or not _take_call(ctx, page):
        return first
    sid = {i: short_id(i) for i in flow}
    back = {s: i for i, s in sid.items()}
    a = [sid[i] for i in flow]
    b = [sid[i] for i in rule]
    req = order_request(ctx, page, flow, rule)
    try:
        parsed = _chat_request(ctx, req)
    except LLMUnavailable as e:
        _state(ctx).unavailable = True
        _diag_order(ctx, page, f"other: LLM unavailable ({str(e)[:120]}); first-pass order kept")
        return first
    except (LLMError, CacheMiss) as e:
        _diag_order(ctx, page, f"other: {type(e).__name__}: {str(e)[:120]}; "
                               f"first-pass order kept")
        return first
    ans = parsed.get("order") if isinstance(parsed, dict) else None
    if (not isinstance(ans, list) or len(ans) != len(a)
            or set(ans) != set(a) or len(set(ans)) != len(ans)):
        _diag_order(ctx, page, "other: answer is not a permutation of the flow ids; "
                               "first-pass order kept")
        return first
    tag = "A" if ans == a else "B" if ans == b else "other"
    _diag_order(ctx, page, tag)
    if ans == a:
        return first
    new_flow = iter(back[s] for s in ans)
    out = _copy(first)
    # the slots of the flow ids are refilled in the new order; non-flow ids keep theirs
    out.order = [next(new_flow) if i in fset else i for i in first.order]
    return out


def _diag_order(ctx: ParseContext, page: int, msg: str) -> None:
    ctx.diag("info", "order_second_pass", msg, stage=_DIAG_STAGE, page=page)


def _reading_key(ctx: ParseContext):
    """Neutral listing order for the prompt: top to bottom, then left to right."""
    assert ctx.doc is not None

    def key(i: str) -> tuple[float, float]:
        b = ctx.doc.block(i)  # type: ignore[union-attr]
        return (round(b.bbox[1], 1), b.bbox[0])
    return key


# ---------------------------------------------------------------- role check

def _protected(ctx: ParseContext, b: Block) -> bool:
    from paperparse.stages.page_layout import protected_roles
    return (b.role in protected_roles(ctx.config) and b.role_conf is not None
            and b.role_conf >= ctx.config.page_layout.protect_conf)


def role_targets(ctx: ParseContext, first: Validated, signals: Signals) -> list[str]:
    """`other` ∪ repaired ∪ disagreements, minus protected blocks, in list order."""
    assert ctx.doc is not None
    cand = ({i for i in first.order if first.roles.get(i) == "other"}
            | set(signals.repaired_ids) | set(signals.disagreements))
    return [i for i in first.order
            if i in cand and not _protected(ctx, ctx.doc.block(i))]


def group_targets(ctx: ParseContext, page: int, targets: list[str]) -> list[list[str]]:
    """Proximity groups: sorted by (column or 0, top y); a new group starts when the
    column differs or the vertical gap to the group exceeds `crop_margin_frac` × page
    height. Only the first `max_regions_per_page` groups are kept."""
    doc = ctx.doc
    assert doc is not None
    sp = ctx.config.second_pass
    gap = sp.crop_margin_frac * doc.pages[page].height
    blocks = sorted((doc.block(i) for i in targets),
                    key=lambda b: (b.column or 0, b.bbox[1], b.bbox[0]))
    groups: list[list[Block]] = []
    bottom = 0.0
    for b in blocks:
        if (groups and (groups[-1][-1].column or 0) == (b.column or 0)
                and b.bbox[1] - bottom <= gap):
            groups[-1].append(b)
            bottom = max(bottom, b.bbox[3])
        else:
            groups.append([b])
            bottom = b.bbox[3]
    return [[b.id for b in g] for g in groups[: max(0, sp.max_regions_per_page)]]


def _crop_box(ctx: ParseContext, page: int, ids: list[str]) -> BBox:
    doc = ctx.doc
    assert doc is not None
    pg = doc.pages[page]
    m = ctx.config.second_pass.crop_margin_frac
    x0, y0, x1, y1 = union(*(doc.block(i).bbox for i in ids))
    box = (x0 - m * pg.width, y0 - m * pg.height, x1 + m * pg.width, y1 + m * pg.height)
    return clip(box, (0.0, 0.0, pg.width, pg.height))


def _rel_box(b: BBox, crop: BBox) -> tuple[int, int, int, int]:
    w, h = crop[2] - crop[0], crop[3] - crop[1]
    return to_norm1000((b[0] - crop[0], b[1] - crop[1], b[2] - crop[0], b[3] - crop[1]), w, h)


def roles_request(ctx: ParseContext, page: int, group: list[str],
                  page_ids: list[str], caption: bool = False) -> ChatRequest:
    """The role-check crop request of `group` (the one builder of the serial call and
    the plan). ValueError when the crop is empty. `caption`: the adjudication request of
    a caption group (one added sentence, version `CAPTION_VERSION`); otherwise unchanged."""
    doc = ctx.doc
    assert doc is not None
    crop = _crop_box(ctx, page, group)
    dpi = ctx.config.second_pass.dpi
    png, _, used_box, _ = concurrency.render_memo(
        ctx, ("crop", page, tuple(crop), dpi),
        lambda: render_crop(ctx.pdf_path, page, crop, dpi=dpi))
    gset = set(group)
    inside = [i for i in page_ids if intersect(doc.block(i).bbox, used_box) is not None
              or i in gset]
    inside.sort(key=_reading_key(ctx))
    listed = [(short_id(i), _rel_box(doc.block(i).bbox, used_box),
               prompt.head(doc.block(i).text), i in gset) for i in inside]
    tsid = [short_id(i) for i in group]
    if caption:
        return _request(prompt.build_role_messages(png, listed, tsid, caption=True),
                        prompt.role_max_tokens(len(tsid)), prompt.role_schema(tsid),
                        prompt.CAPTION_VERSION)
    return _request(prompt.build_role_messages(png, listed, tsid),
                    prompt.role_max_tokens(len(tsid)), prompt.role_schema(tsid))


def _ask_roles(ctx: ParseContext, page: int, group: list[str],
               page_ids: list[str],
               caption: bool = False) -> dict[str, tuple[str, int | None, bool]] | None:
    """One crop call for `group`; {full id: (role, level, cont)} or None on failure."""
    back = {short_id(i): i for i in group}
    parsed = _chat_request(ctx, roles_request(ctx, page, group, page_ids, caption))
    out: dict[str, tuple[str, int | None, bool]] = {}
    items = parsed.get("blocks") if isinstance(parsed, dict) else None
    for d in items or []:
        if not isinstance(d, dict):
            continue
        fid = back.get(d.get("id"))  # ids outside the targets are ignored
        role = d.get("role")
        if fid is None or fid in out or role not in _VALID_ROLES:
            continue
        lv = d.get("level")
        level = lv if (role == "heading" and isinstance(lv, int)
                       and not isinstance(lv, bool) and 1 <= lv <= 4) else None
        out[fid] = (role, level, d.get("cont") is True)
    return out


def role_check(ctx: ParseContext, page: int, first: Validated,
               signals: Signals) -> Validated:
    """Re-ask the roles of uncertain blocks on higher-resolution crops (§22)."""
    targets = role_targets(ctx, first, signals)
    if not targets:
        return first
    out: Validated | None = None
    changed = calls = failed = 0
    for group in group_targets(ctx, page, targets):
        if not _take_call(ctx, page):
            break
        calls += 1
        try:
            ans = _ask_roles(ctx, page, group, list(first.order))
        except LLMUnavailable:
            _state(ctx).unavailable = True
            failed += 1
            break
        except (LLMError, CacheMiss, ValueError):
            failed += 1
            continue
        if not ans:
            continue
        if out is None:
            out = _copy(first)
        for fid, (role, level, cont) in ans.items():
            if out.roles.get(fid) != role:
                changed += 1
                # a changed role keeps a run-in flag only on paragraph / list_item (PKG-58)
                if role not in ("paragraph", "list_item"):
                    out.runin.discard(fid)
            out.roles[fid] = role
            out.levels[fid] = level
            if cont:
                out.cont.add(fid)
            else:
                out.cont.discard(fid)
            # the id now has a VLM answer: no longer a rule-filled repair
            if fid in out.missing:
                out.missing.remove(fid)
            # the second answer is final: a flow role takes the block out of float content
            if role in FLOW_ROLES:
                for f in out.floats:
                    if fid in f.content_ids:
                        f.content_ids.remove(fid)
    if calls:
        msg = f"{changed} roles changed ({len(targets)} targets, {calls} calls"
        msg += f", {failed} failed)" if failed else ")"
        ctx.diag("info", "role_second_pass", msg, stage=_DIAG_STAGE, page=page)
    if out is None:
        return first
    n = len(out.order)
    out.missing_frac = (len(out.missing) / n) if n else 0.0
    return out


# ---------------------------------------------------------------- caption adjudication

def caption_targets(ctx: ParseContext, first: Validated) -> list[str]:
    """PKG-128 adjudication targets of a page, in list order: rule role `figure_caption` /
    `table_caption` at >= `protect_conf`, first-pass VLM role in FLOW_ROLES, not repaired,
    in no first-pass float's `caption_ids`. Empty unless `page_layout.caption_policy` is
    `adjudicate` and `role_policy` is `vlm`. Read before `apply` (block roles = rule roles)."""
    cfg = ctx.config
    if cfg.page_layout.caption_policy != "adjudicate" or cfg.role_policy != "vlm":
        return []
    doc = ctx.doc
    assert doc is not None
    pc = cfg.page_layout.protect_conf
    claimed = {c for f in first.floats for c in f.caption_ids}
    missing = set(first.missing)
    out: list[str] = []
    for i in first.order:
        b = doc.block(i)
        if (b.role in _CAPTION_ROLES and b.role_conf is not None and b.role_conf >= pc
                and i not in missing and i not in claimed
                and first.roles.get(i) in FLOW_ROLES):
            out.append(i)
    return out


def _caption_report(ctx: ParseContext, page: int, targets: list[str], to_flow: int,
                    kept: int, same: int, reasons: dict[str, str]) -> None:
    for i in targets:
        if i in reasons:
            ctx.diag("info", "caption_unadjudicated",
                     f"rule caption kept without an adjudication ({reasons[i]})",
                     stage=_DIAG_STAGE, page=page, block_id=i)
    ctx.diag("info", "caption_adjudicated",
             f"{len(targets)} targets, {to_flow} to flow, {kept} kept as caption, "
             f"{len(reasons)} unadjudicated; {same} answers equal the first-pass role",
             stage=_DIAG_STAGE, page=page)


def caption_check(ctx: ParseContext, page: int, first: Validated,
                  targets: list[str]) -> Validated:
    """Adjudicate rule captions the first pass called running text (PKG-128).

    `targets` (from `caption_targets`) are grouped among themselves and asked on crops with
    the caption question, after the role-check groups, under the per-paper budget. The
    answer is final for the block: a flow role -> that role (+ level, `cont`), recorded in
    `caption_flow` so `apply` lets it win; `figure_caption` / `table_caption` -> the rule
    role stands; another role (`other_role`), no answer / failed call / LLM unavailable
    (`no_answer`) or no call left (`budget`: per-paper budget or region cap) -> the rule role
    stands with `caption_unadjudicated`. One `caption_adjudicated` per page with targets."""
    st = _state(ctx)
    out: Validated | None = None
    to_flow = kept = same = 0
    reasons: dict[str, str] = {}
    groups = group_targets(ctx, page, targets)
    grouped = {i for g in groups for i in g}
    for i in targets:
        if i not in grouped:
            reasons[i] = "budget"
    for group in groups:
        if not _take_call(ctx, page, caption=True):
            for i in group:
                reasons[i] = "no_answer" if st.unavailable else "budget"
            continue
        try:
            ans = _ask_roles(ctx, page, group, list(first.order), caption=True)
        except LLMUnavailable:
            st.unavailable = True
            ans = None
        except (LLMError, CacheMiss, ValueError):
            ans = None
        for fid in group:
            a = (ans or {}).get(fid)
            if a is None:
                reasons[fid] = "no_answer"
                continue
            role, level, cont = a
            if role == first.roles.get(fid):
                same += 1
            if role in _CAPTION_ROLES:
                kept += 1
                continue
            if role not in FLOW_ROLES:
                reasons[fid] = "other_role"
                continue
            if out is None:
                out = _copy(first)
            to_flow += 1
            if out.roles.get(fid) != role and role not in ("paragraph", "list_item"):
                out.runin.discard(fid)
            out.roles[fid] = role
            out.levels[fid] = level
            if cont:
                out.cont.add(fid)
            else:
                out.cont.discard(fid)
            out.caption_flow.add(fid)
            for f in out.floats:
                if fid in f.content_ids:
                    f.content_ids.remove(fid)
    _caption_report(ctx, page, targets, to_flow, kept, same, reasons)
    return first if out is None else out


# ---------------------------------------------------------------- prefetch plan

def plan_budget(ctx: ParseContext) -> int | None:
    """Calls left in the per-paper budget for a prefetch plan; None when the second pass
    will not run. Read-only (never `_take_call`)."""
    sp = ctx.config.second_pass
    st = getattr(ctx, _STATE_ATTR, None)
    if ctx.llm is None or not sp.enabled or (st is not None and st.unavailable):
        return None
    return max(0, sp.max_calls_per_paper - (st.calls if st is not None else 0))


def plan_page(ctx: ParseContext, page: int, first: Validated, signals: Signals,
              budget: int) -> tuple[list[ChatRequest], int]:
    """The requests `refine_page` would issue for `page` given `first`, under the local
    `budget` (failed calls count, as in the serial path); returns (requests, budget left).
    Side-effect free. Role-check requests are built from the first-pass order: when the
    order check reorders the page, a request that depends on that order (sort ties only)
    simply misses and is issued inline."""
    sp = ctx.config.second_pass
    reqs: list[ChatRequest] = []
    if sp.order_check and signals.multi_column and signals.order_differs_from_rules:
        flow, rule = _order_flow(ctx, page, first)
        if len(flow) >= 2:
            if budget <= 0:
                return reqs, budget
            budget -= 1
            reqs.append(order_request(ctx, page, flow, rule))
    if sp.role_check:
        targets = role_targets(ctx, first, signals)
        if targets:
            for group in group_targets(ctx, page, targets):
                if budget <= 0:
                    break
                budget -= 1
                try:
                    reqs.append(roles_request(ctx, page, group, list(first.order)))
                except ValueError:
                    continue
        # PKG-128: the caption groups after the role-check groups (empty with the key off)
        for group in group_targets(ctx, page, caption_targets(ctx, first)):
            if budget <= 0:
                break
            budget -= 1
            try:
                reqs.append(roles_request(ctx, page, group, list(first.order), caption=True))
            except ValueError:
                continue
    return reqs, budget


# ---------------------------------------------------------------- entry point

def refine_page(ctx: ParseContext, page: int, first: Validated,
                signals: Signals) -> Validated:
    """Return the refined validated layout of `page` (`first` when nothing applies)."""
    sp = ctx.config.second_pass
    ctargets = caption_targets(ctx, first)    # PKG-128; [] with the key off
    if ctx.llm is None or not sp.enabled or _state(ctx).unavailable:
        if ctargets:
            _caption_report(ctx, page, ctargets, 0, 0, 0, {i: "no_answer" for i in ctargets})
        return first
    v = first
    if sp.order_check and signals.multi_column and signals.order_differs_from_rules:
        v = order_check(ctx, page, v)
    if sp.role_check:
        v = role_check(ctx, page, v, signals)
        if ctargets:
            v = caption_check(ctx, page, v, ctargets)
    elif ctargets:
        _caption_report(ctx, page, ctargets, 0, 0, 0, {i: "no_answer" for i in ctargets})
    return v
