"""Stage `page_layout`: the per-page VLM layout pass (DESIGN §21, §20 P4′/P7/P8/P11).

One cached VLM call per page with a native text layer and at least one block (two calls
at a zone boundary above `page_layout.max_blocks_per_call`). The VLM sees the page image
and the page's block list and answers with ids only: roles, reading order, continuation
flags and floats. The answer is validated and repaired (`validate`), may be refined by
the second pass (`layout.second_pass.refine_page`), and is applied under the role and
order policies (`apply`). Without an LLM, or when the answer stays unusable after one
retry, the page falls back to the rule roles and rule order (`fallback_page`).

Block ids, block texts and line assignments are never changed here; no geometry is
computed for figures or tables (P11). VLM strings (float labels) are never stored: a
region label comes from the caption block's text-layer text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from paperparse.config import Config
from paperparse.context import ParseContext
from paperparse.geometry import from_norm1000
from paperparse.layout import rules, runin, second_pass
from paperparse.layout.regions import Region
from paperparse.llm import CacheMiss, LLMBadOutput, LLMError, LLMUnavailable, concurrency
from paperparse.llm.concurrency import ChatRequest
from paperparse.llm.prompts import page_layout as prompt
from paperparse.llm.prompts import runin_head as head_prompt
from paperparse.model import FLOW_ROLES, Block
from paperparse.pdf.render import render_page

__all__ = [
    "NAME", "PROTECTED_ROLES", "RUNIN_ROLES", "FLOAT_CONTENT_ROLE", "protected_roles",
    "runin_levels", "RawFloat", "Raw", "Validated",
    "Signals", "block_hints", "parse_response", "validate", "compute_signals", "apply",
    "fallback_page", "part_request", "runin_head_request", "RUNIN_HEAD_STAGE", "run",
]

NAME = "page_layout"
RUNIN_HEAD_STAGE = "runin_head"   # llm stage of the run-in head request (PKG-67)

# P7: rule decisions that override the VLM at role_conf >= page_layout.protect_conf
PROTECTED_ROLES = frozenset({"watermark", "page_number", "page_header", "page_footer",
                             "figure_caption", "table_caption", "heading"})
# `page_layout.heading_policy: vlm` (PKG-58 behaviour 2): a rule heading is a guess
_PROTECTED_NO_HEADING = PROTECTED_ROLES - {"heading"}
# roles on which a VLM `runin` flag is honoured (PKG-58 behaviour 1)
RUNIN_ROLES = frozenset({"paragraph", "list_item"})
FLOAT_CONTENT_ROLE = {"figure": "figure_text", "table": "table_body",
                      "algorithm": "algorithm"}
_CAPTION_KIND = {"figure_caption": "figure", "table_caption": "table"}
_VALID_ROLES = frozenset(prompt.ROLES)


# ---------------------------------------------------------------- data

@dataclass
class RawFloat:
    kind: str
    caption_ids: list[str]
    content_ids: list[str]
    label: str | None = None          # VLM text: never stored in the document
    panels: list[str] = field(default_factory=list)
    bbox_2d: list[float] | None = None


@dataclass
class Raw:
    """Both output variants normalized: ordered (id, role, level, cont) + floats; `runin`
    = the ids flagged as starting with a run-in head (only with `page_layout.runin`)."""
    entries: list[tuple[str, str, int | None, bool]]
    floats: list[RawFloat]
    runin: set[str] = field(default_factory=set)


@dataclass
class Validated:
    order: list[str]                  # every id of the page exactly once (list order)
    roles: dict[str, str]
    levels: dict[str, int | None]
    cont: set[str]
    floats: list[RawFloat]
    missing: list[str]
    problems: list[str]
    missing_frac: float
    n_dropped: int = 0
    runin: set[str] = field(default_factory=set)              # full ids flagged runin
    runin_levels: dict[str, int | None] = field(default_factory=dict)
    # PKG-128 (`page_layout.caption_policy: adjudicate`): rule-caption ids the second pass
    # adjudicated to a flow role; `apply` lets their VLM role win over the protection
    caption_flow: set[str] = field(default_factory=set)


@dataclass
class Signals:
    repaired_ids: list[str]
    order_differs_from_rules: bool
    multi_column: bool
    disagreements: list[str]


# ---------------------------------------------------------------- hints / prompt lines

def block_hints(ctx: ParseContext, block: Block) -> list[str]:
    out: list[str] = []
    if rules.math_share(block, ctx) >= ctx.config.layout.equation_math_share:
        out.append("math")
    if block.line_ids:
        first = ctx.line(block.line_ids[0])
        spans = [sp for sp in first.spans if sp.text.strip()]
        if spans and spans[0].superscript:
            out.append("sup-start")
    return out


def _block_lines(ctx: ParseContext, page: int, ids: list[str]) -> list[str]:
    cfg = ctx.config
    doc = ctx.doc
    assert doc is not None
    pg = doc.pages[page]
    body = rules._body_size(ctx)
    with_guess = prompt.check_variant(cfg.page_layout.variant) == "prior=role+order"
    blocks = [doc.block(i) for i in ids]
    if not with_guess:
        blocks.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
    return [prompt.format_block_line(
        b, pg.width, pg.height, body, block_hints(ctx, b), with_guess,
        head_chars=cfg.page_layout.text_head_chars, tail_chars=cfg.page_layout.text_tail_chars,
        size_tol=cfg.layout.body_size_tol, n_cols=_zone_columns(ctx, b)) for b in blocks]


def _zone_columns(ctx: ParseContext, b: Block) -> int:
    assert ctx.doc is not None
    k = _zone_index(ctx, b)
    return len(ctx.doc.pages[b.page].zones[k].columns) if k >= 0 else 0


# ---------------------------------------------------------------- parsing

def _float_from(d: Any) -> RawFloat | None:
    if not isinstance(d, dict) or d.get("kind") not in FLOAT_CONTENT_ROLE:
        return None
    box = d.get("bbox_2d")
    ok_box = (isinstance(box, list) and len(box) == 4
              and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in box))
    label = d.get("label")
    return RawFloat(
        kind=d["kind"],
        caption_ids=[str(x) for x in d.get("caption_ids") or [] if isinstance(x, str)],
        content_ids=[str(x) for x in d.get("content_ids") or [] if isinstance(x, str)],
        label=label if isinstance(label, str) else None,
        panels=[p for p in d.get("panels") or [] if isinstance(p, str)],
        bbox_2d=[float(v) for v in box] if ok_box else None,
    )


def _level(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 4 else None


def parse_response(parsed: Any, output: str, runin: bool = False) -> Raw:
    """Normalize a `per_block` or `split` answer (ids as given, not yet validated).
    `runin` flags are read only when `runin` is on."""
    if not isinstance(parsed, dict):
        raise LLMBadOutput("page_layout answer is not a JSON object")
    floats = [f for f in (_float_from(d) for d in parsed.get("floats") or []) if f]
    entries: list[tuple[str, str, int | None, bool]] = []
    flagged: set[str] = set()
    if output == "per_block":
        for d in parsed.get("blocks") or []:
            if isinstance(d, dict) and isinstance(d.get("id"), str):
                entries.append((d["id"], str(d.get("role")), _level(d.get("level")),
                                d.get("cont") is True))
                if runin and d.get("runin") is True:
                    flagged.add(d["id"])
        return Raw(entries, floats, flagged)
    if output != "split":
        raise ValueError(f"unknown page_layout output {output!r}")
    roles: dict[str, tuple[str, int | None]] = {}
    role_ids: list[str] = []
    for d in parsed.get("roles") or []:
        if isinstance(d, dict) and isinstance(d.get("id"), str) and d["id"] not in roles:
            roles[d["id"]] = (str(d.get("role")), _level(d.get("level")))
            role_ids.append(d["id"])
    cont = {x for x in parsed.get("cont") or [] if isinstance(x, str)}
    in_order: set[str] = set()
    for i in parsed.get("order") or []:
        if not isinstance(i, str):
            continue
        role, level = roles.get(i, ("paragraph", None))
        entries.append((i, role, level, i in cont))
        in_order.add(i)
    for i in role_ids:
        if i not in in_order:
            role, level = roles[i]
            entries.append((i, role, level, i in cont))
    if runin:
        flagged = {x for x in parsed.get("runin") or [] if isinstance(x, str)}
    return Raw(entries, floats, flagged)


# ---------------------------------------------------------------- validation

def validate(raw: Raw, page_block_ids: list[str], rule_order: list[str],
             rule_roles: dict[str, str], cfg: Config | None = None) -> Validated:
    """Check every id against THIS page's ids and repair (P8, §21).

    Unknown or foreign ids are dropped, a duplicate keeps its first occurrence, a missing
    id gets its rule role (`unknown` -> `paragraph`) and is inserted right after its
    rule-order predecessor. Float ids are restricted to the page; an id is content of
    at most one float (first float wins). `cfg` is accepted for interface stability.
    """
    page_set = set(page_block_ids)
    resolve: dict[str, str] = {}
    for full in page_block_ids:
        resolve[full] = full
        resolve.setdefault(prompt.short_id(full), full)
    problems: list[str] = []
    dropped = 0
    seen: set[str] = set()
    order: list[str] = []
    roles: dict[str, str] = {}
    levels: dict[str, int | None] = {}
    cont: set[str] = set()
    flagged: set[str] = set()
    runin_levels: dict[str, int | None] = {}
    for rid, role, level, c in raw.entries:
        fid = resolve.get(rid)
        if fid is None:
            problems.append(f"unknown id {rid!r} dropped")
            dropped += 1
            continue
        if fid in seen:
            problems.append(f"duplicate id {rid!r} dropped")
            dropped += 1
            continue
        seen.add(fid)
        order.append(fid)
        if role not in _VALID_ROLES:
            problems.append(f"invalid role {role!r} for {rid!r}; rule role used")
            role = rule_roles.get(fid, "paragraph")
            role = "paragraph" if role == "unknown" else role
        roles[fid] = role
        levels[fid] = level if role == "heading" else None
        if c:
            cont.add(fid)
        if rid in raw.runin:
            flagged.add(fid)
            runin_levels[fid] = level

    full_rule = [i for i in rule_order if i in page_set]
    full_rule += [i for i in page_block_ids if i not in set(full_rule)]
    missing = [i for i in full_rule if i not in seen]
    for m in missing:
        k = full_rule.index(m)
        pos = 0
        for j in range(k - 1, -1, -1):
            if full_rule[j] in seen:
                pos = order.index(full_rule[j]) + 1
                break
        order.insert(pos, m)
        seen.add(m)
        r = rule_roles.get(m, "unknown")
        roles[m] = "paragraph" if r == "unknown" else r
        levels[m] = None
    if missing:
        problems.append(f"{len(missing)} missing ids inserted")

    floats: list[RawFloat] = []
    used_content: set[str] = set()
    for f in raw.floats:
        caps: list[str] = []
        for rid in f.caption_ids:
            fid = resolve.get(rid)
            if fid is None:
                problems.append(f"float caption id {rid!r} not on this page; dropped")
                dropped += 1
            elif fid not in caps:
                caps.append(fid)
        content: list[str] = []
        for rid in f.content_ids:
            fid = resolve.get(rid)
            if fid is None:
                problems.append(f"float content id {rid!r} not on this page; dropped")
                dropped += 1
            elif fid in used_content:
                problems.append(f"float content id {rid!r} already in another float; dropped")
                dropped += 1
            else:
                content.append(fid)
                used_content.add(fid)
        floats.append(RawFloat(kind=f.kind, caption_ids=caps, content_ids=content,
                               label=f.label, panels=list(f.panels), bbox_2d=f.bbox_2d))

    n = len(page_block_ids)
    return Validated(order=order, roles=roles, levels=levels, cont=cont, floats=floats,
                     missing=missing, problems=problems,
                     missing_frac=(len(missing) / n) if n else 0.0, n_dropped=dropped,
                     runin=flagged, runin_levels=runin_levels)


# ---------------------------------------------------------------- signals

def _zone_index(ctx: ParseContext, b: Block) -> int:
    assert ctx.doc is not None
    tol = ctx.config.layout.zone_tol
    cx, cy = (b.bbox[0] + b.bbox[2]) / 2, (b.bbox[1] + b.bbox[3]) / 2
    for k, z in enumerate(ctx.doc.pages[b.page].zones):
        if z.bbox[0] - tol <= cx <= z.bbox[2] + tol and z.bbox[1] - tol <= cy <= z.bbox[3] + tol:
            return k
    return -1


def _vlm_flow(v: Validated) -> list[str]:
    return [i for i in v.order if v.roles[i] in FLOW_ROLES]


def compute_signals(ctx: ParseContext, page: int, v: Validated) -> Signals:
    doc = ctx.doc
    assert doc is not None
    flow = _vlm_flow(v)
    fset = set(flow)
    rule_flow = [i for i in ctx.rule_order.get(page, []) if i in fset]
    thr = ctx.config.second_pass.disagree_conf
    dis: list[str] = []
    for i in v.order:
        b = doc.block(i)
        if _protected(ctx, b) or b.role == "unknown" or b.role_conf is None:
            continue
        if b.role_conf >= thr and (b.role in FLOW_ROLES) != (v.roles[i] in FLOW_ROLES):
            dis.append(i)
    return Signals(
        repaired_ids=list(v.missing),
        order_differs_from_rules=flow != rule_flow,
        multi_column=any(len(z.columns) >= 2 for z in doc.pages[page].zones),
        disagreements=dis,
    )


# ---------------------------------------------------------------- apply

def protected_roles(cfg: Config) -> frozenset[str]:
    """The rule roles that override the VLM at `protect_conf` (P7); `heading` only under
    `page_layout.heading_policy: protected`."""
    return PROTECTED_ROLES if cfg.page_layout.heading_policy == "protected" \
        else _PROTECTED_NO_HEADING


def _protected_rc(ctx: ParseContext, role: str, conf: float | None) -> bool:
    return (role in protected_roles(ctx.config) and conf is not None
            and conf >= ctx.config.page_layout.protect_conf)


def _protected(ctx: ParseContext, b: Block) -> bool:
    return _protected_rc(ctx, b.role, b.role_conf)


def _vlm_may_win(ctx: ParseContext, role: str, conf: float | None) -> bool:
    """True where the role policy lets a VLM decision replace the rule role `role`."""
    if _protected_rc(ctx, role, conf):
        return False
    if role == "unknown" or conf is None:
        return True
    policy = ctx.config.role_policy
    if policy == "vlm":
        return True
    if policy == "hybrid":
        return conf < ctx.config.page_layout.hybrid_conf
    return False  # "rules"


def _columns_monotone(ctx: ParseContext, flow: list[str]) -> bool:
    """Non-decreasing top y within each (zone, column) in the order `flow`."""
    assert ctx.doc is not None
    last: dict[tuple[int, int], float] = {}
    for i in flow:
        b = ctx.doc.block(i)
        if b.column is None:
            continue
        key = (_zone_index(ctx, b), b.column)
        if key in last and b.bbox[1] < last[key]:
            return False
        last[key] = b.bbox[1]
    return True


def _region_label(ctx: ParseContext, caption_ids: list[str]) -> str | None:
    assert ctx.doc is not None
    for cid in caption_ids:
        ck = rules.caption_kind(ctx.doc.block(cid).text)
        if ck is not None:
            return ck[1]
    return None


def _layout_source(cfg: Config) -> str:
    if cfg.role_policy == "vlm" and cfg.order_policy == "vlm":
        return "vlm"
    if cfg.role_policy == "rules" and cfg.order_policy == "rules":
        return "rules"
    return "hybrid"


def _list_orders(ctx: ParseContext) -> dict[int, list[str]]:
    return ctx.scratch.setdefault("page_layout.list_order", {})


def _write_page_order(ctx: ParseContext, page: int, flow: list[str]) -> None:
    doc = ctx.doc
    assert doc is not None
    page_flow = {b.id for b in doc.blocks if b.page == page and b.role in FLOW_ROLES}
    assert len(flow) == len(set(flow)), f"page {page}: duplicate ids in page order"
    assert all(doc.block(i).page == page for i in flow), f"page {page}: foreign id in order"
    assert set(flow) == page_flow, f"page {page}: page order is not the page's flow blocks"
    ctx.page_order[page] = list(flow)


def apply(ctx: ParseContext, page: int, v: Validated) -> None:
    """Apply roles, order, continuations and floats of `v` to `page` (§21 policies)."""
    doc = ctx.doc
    assert doc is not None
    cfg = ctx.config
    missing = set(v.missing)
    thr = cfg.second_pass.disagree_conf

    # roles (rule roles are the blocks' current roles, set by stage rule_roles)
    rule_state = {i: (doc.block(i).role, doc.block(i).role_conf, doc.block(i).level)
                  for i in v.order}
    for i in v.order:
        b = doc.block(i)
        r_role, r_conf, r_level = rule_state[i]
        if i in missing:
            b.role = "paragraph" if r_role == "unknown" else r_role  # type: ignore[assignment]
            b.role_source = "rules"
            b.role_alt = None
            b.level = r_level if b.role == "heading" else None
            continue
        vrole, vlevel = v.roles[i], v.levels.get(i)
        # a rule caption adjudicated to a flow role (PKG-128) is not protected
        if i in v.caption_flow or _vlm_may_win(ctx, r_role, r_conf):
            win, lose, src = vrole, r_role, "vlm"
            level = vlevel if vlevel is not None else (r_level if r_role == "heading" else None)
            if lose != win and lose != "unknown" and r_conf is not None and r_conf >= thr:
                ctx.diag("info", "role_disagreement",
                         f"VLM role {win!r} replaces rule role {lose!r} "
                         f"(conf {r_conf:g})", stage=NAME, page=page, block_id=i)
        else:
            win, lose, src = r_role, vrole, "rules"
            level = r_level if r_level is not None else vlevel
        b.role = win  # type: ignore[assignment]
        b.role_source = src  # type: ignore[assignment]
        alt = lose if (lose != win and lose != "unknown") else None
        b.role_alt = alt  # type: ignore[assignment]
        b.level = level if win == "heading" else None

    # float content
    for f in v.floats:
        target = FLOAT_CONTENT_ROLE[f.kind]
        for cid in f.content_ids:
            b = doc.block(cid)
            r_role, r_conf, _ = rule_state[cid]
            # gated on the rule state (protection, policy), not on the role just applied
            if b.role not in FLOW_ROLES or b.role == target:
                continue
            if not _vlm_may_win(ctx, r_role, r_conf):
                continue
            prev = b.role
            b.role = target  # type: ignore[assignment]
            b.role_source = "merged"
            b.role_alt = prev  # type: ignore[assignment]
            b.level = None

    # run-in heads (PKG-58): the title span is cut from the text layer
    if cfg.page_layout.runin:
        _apply_runin(ctx, page, v, missing)

    # order
    final_flow = [i for i in v.order if doc.block(i).role in FLOW_ROLES]
    rule_flow = [i for i in ctx.rule_order.get(page, []) if doc.block(i).role in FLOW_ROLES]
    if cfg.order_policy == "rules":
        flow = rule_flow
    elif cfg.order_policy == "hybrid" and not _columns_monotone(ctx, final_flow):
        flow = rule_flow
    else:
        flow = final_flow
    _write_page_order(ctx, page, flow)
    _list_orders(ctx)[page] = list(v.order)

    # continuation flags (§21 `cont` semantics; decision Q1 = A)
    prev_list = _list_orders(ctx).get(page - 1, ctx.rule_order.get(page - 1, []))
    prev_roles = {doc.block(i).role for i in prev_list}
    for k, i in enumerate(v.order):
        if i not in v.cont or i in missing:
            continue
        role = doc.block(i).role
        anchored = any(doc.block(j).role == role for j in v.order[:k]) or role in prev_roles
        if anchored:
            ctx.cont[i] = True

    # regions
    pg = doc.pages[page]
    regions: list[Region] = []
    for f in v.floats:
        box = None
        if f.bbox_2d is not None:
            x0, y0, x1, y1 = (min(1000.0, max(0.0, c)) for c in f.bbox_2d)
            if x1 > x0 and y1 > y0:
                box = from_norm1000((x0, y0, x1, y1), pg.width, pg.height)
        regions.append(Region(kind=f.kind,  # type: ignore[arg-type]
                              label=_region_label(ctx, f.caption_ids), page=page,
                              bbox_vlm=box, candidate_ids=[], caption_ids=list(f.caption_ids),
                              content_ids=list(f.content_ids), panels=list(f.panels)))
    ctx.regions[page] = regions
    pg.layout_source = _layout_source(cfg)  # type: ignore[assignment]


def runin_levels(ctx: ParseContext) -> dict[str, int | None]:
    """VLM level of each block that got a run-in title span ({block id: level|None})."""
    return ctx.scratch.setdefault("page_layout.runin_level", {})


def _runin_targets(ctx: ParseContext, v: Validated, missing: set[str]) -> list[str]:
    """Ids (in `v.order`) for which `_apply_runin` reaches the title-span step."""
    doc = ctx.doc
    assert doc is not None
    return [i for i in v.order if i in v.runin and i not in missing
            and (doc.block(i).role in RUNIN_ROLES or doc.block(i).role == "heading")]


def runin_head_request(ctx: ParseContext, page: int, png: bytes,
                       ids: list[str]) -> ChatRequest:
    """The run-in head request of `page` for the blocks `ids` (PKG-67, page order)."""
    doc = ctx.doc
    assert doc is not None
    rows = [(prompt.short_id(i), head_prompt.row_text(doc.block(i).text)) for i in ids]
    sids = [sid for sid, _ in rows]
    return ChatRequest(head_prompt.build_messages(png, rows), stage=RUNIN_HEAD_STAGE,
                       prompt_version=head_prompt.VERSION,
                       max_tokens=head_prompt.max_tokens(len(ids)),
                       json_schema=head_prompt.schema(sids))


def _ask_runin_heads(ctx: ParseContext, page: int, ids: list[str]) -> dict[str, str] | None:
    """{full id: head} of the page's run-in head request, or None when it failed
    (`runin_head_failed`, info; no retry)."""
    assert ctx.llm is not None
    ctx.prompt_versions[RUNIN_HEAD_STAGE] = head_prompt.VERSION
    req = runin_head_request(ctx, page, _page_png(ctx, page), ids)
    try:
        res = ctx.llm.chat(req.messages, **req.kwargs())
        if res.finish == "length":
            raise LLMBadOutput("runin_head answer truncated (finish=length)")
        parsed = res.parsed
        if not isinstance(parsed, dict):
            raise LLMBadOutput("runin_head answer is not an object")
    except (LLMError, CacheMiss) as e:  # LLMUnavailable is an LLMError
        ctx.diag("info", "runin_head_failed",
                 f"run-in head request failed ({type(e).__name__}: {str(e)[:120]}); "
                 f"style run for the page's run-in heads", stage=NAME, page=page)
        return None
    back = {prompt.short_id(i): i for i in ids}
    out: dict[str, str] = {}
    items = parsed.get("heads")
    for d in items if isinstance(items, list) else []:
        if not isinstance(d, dict):
            continue
        fid = back.get(d.get("id"))  # type: ignore[arg-type]
        h = d.get("head")
        if fid is None or fid in out or not isinstance(h, str):
            continue
        out[fid] = h
    return out


def _head_span(ctx: ParseContext, page: int, b: Block,
               heads: dict[str, str]) -> runin.TitleSpan | None:
    """The grounded span of the VLM head of `b`, or None (with its info diagnostic)."""
    h = heads.get(b.id)
    if h is None:
        code, msg = "runin_head_missing", "no head returned for a run-in block"
    elif not h.strip():
        code, msg = "runin_head_empty", "empty head returned for a run-in block"
    else:
        ts = runin.grounded_span(ctx, b, h)
        if ts is not None:
            return ts
        code, msg = "runin_head_ungrounded", "head is not a prefix of the block text"
    ctx.diag("info", code, f"{msg}; style run used", stage=NAME, page=page, block_id=b.id)
    return None


def _apply_runin(ctx: ParseContext, page: int, v: Validated, missing: set[str]) -> None:
    """Honour the `runin` flags of `v` on the final roles (decisions 2–3, behaviour 1)."""
    doc = ctx.doc
    assert doc is not None
    levels = runin_levels(ctx)
    heads: dict[str, str] | None = None   # None: no head request (key off, or it failed)
    if ctx.config.page_layout.runin_extent == "vlm" and ctx.llm is not None:
        targets = _runin_targets(ctx, v, missing)
        if targets:
            heads = _ask_runin_heads(ctx, page, targets)
    for i in v.order:
        if i not in v.runin or i in missing:
            continue
        b = doc.block(i)
        if b.role not in RUNIN_ROLES and b.role != "heading":
            ctx.diag("info", "runin_wrong_role",
                     f"runin flag on a {b.role} block dropped", stage=NAME, page=page,
                     block_id=i)
            continue
        ts = _head_span(ctx, page, b, heads) if heads is not None else None
        if ts is None:
            ts = runin.title_span(ctx, b)
        # a heading block needs a style boundary inside it (the head swallowed its
        # paragraph); a heading that is one style run stays a heading
        if ts is not None and b.role == "heading" and ts.whole_block:
            ts = None
        if ts is None:
            ctx.diag("info", "runin_no_style_boundary",
                     f"runin flag on a {b.role} block ignored: no leading style run "
                     f"ends inside it", stage=NAME, page=page, block_id=i)
            continue
        if b.role == "heading":
            b.role = "paragraph"
            b.role_source = "vlm"
            b.role_alt = "heading"
            b.level = None
            ctx.diag("info", "runin_heading_split",
                     "heading block with runin: the title span opens a section, the block "
                     "is a paragraph", stage=NAME, page=page, block_id=i)
        b.runin_span = (ts.start, ts.end)
        levels[i] = v.runin_levels.get(i)


def fallback_page(ctx: ParseContext, page: int) -> None:
    """Rule roles (`unknown` -> `paragraph`), rule order, one region per caption block."""
    doc = ctx.doc
    assert doc is not None
    ids = list(ctx.rule_order.get(page, []))
    for i in ids:
        b = doc.block(i)
        if b.role == "unknown":
            b.role = "paragraph"
            b.role_source = "rules"
    _write_page_order(ctx, page, [i for i in ids if doc.block(i).role in FLOW_ROLES])
    _list_orders(ctx)[page] = ids
    regions: list[Region] = []
    for i in ids:
        b = doc.block(i)
        kind = _CAPTION_KIND.get(b.role)
        if kind is None:
            continue
        regions.append(Region(kind=kind,  # type: ignore[arg-type]
                              label=_region_label(ctx, [i]), page=page,
                              bbox_vlm=None, candidate_ids=[], caption_ids=[i],
                              content_ids=[], panels=[]))
    ctx.regions[page] = regions
    doc.pages[page].layout_source = "rules"


# ---------------------------------------------------------------- calls

def _split_parts(ctx: ParseContext, ids: list[str]) -> list[list[str]]:
    """One part, or two parts cut at the zone boundary nearest the middle (Q3)."""
    limit = ctx.config.page_layout.max_blocks_per_call
    if len(ids) <= limit:
        return [ids]
    assert ctx.doc is not None
    zones = [_zone_index(ctx, ctx.doc.block(i)) for i in ids]
    cuts = [k for k in range(1, len(ids)) if zones[k] != zones[k - 1]]
    mid = len(ids) / 2
    cut = min(cuts, key=lambda k: (abs(k - mid), k)) if cuts else len(ids) // 2
    return [ids[:cut], ids[cut:]]


def part_request(ctx: ParseContext, page: int, png: bytes, part: list[str],
                 k: int, n: int, attempt: int) -> ChatRequest:
    """The request of part `k` of `n` of `page` (the one builder of the serial call and
    the prefetch plan)."""
    cfg = ctx.config.page_layout
    assert ctx.doc is not None
    msgs = prompt.build_messages(png, page, len(ctx.doc.pages), _block_lines(ctx, page, part),
                                 cfg.output, variant=cfg.variant,
                                 part=(k + 1, n) if n > 1 else None, runin=cfg.runin)
    return ChatRequest(msgs, stage=NAME,
                       prompt_version=prompt.prompt_version(cfg.variant, cfg.output, cfg.runin),
                       max_tokens=prompt.max_tokens(len(part), cfg.output, cfg.max_tokens_base,
                                                    cfg.max_tokens_per_block) * (2 if attempt else 1),
                       json_schema=prompt.schema([prompt.short_id(i) for i in part], cfg.output,
                                                 cfg.runin),
                       attempt=attempt)


def _page_png(ctx: ParseContext, page: int) -> bytes:
    dpi = ctx.config.layout_dpi
    return concurrency.render_memo(ctx, ("page", page, dpi),
                                   lambda: render_page(ctx.pdf_path, page, dpi))[0]


def _part_raw(res: Any, output: str, runin_on: bool = False) -> Raw:
    if res.finish == "length":
        raise LLMBadOutput("page_layout answer truncated (finish=length)")
    return parse_response(res.parsed, output, runin_on)


def _call_part(ctx: ParseContext, page: int, png: bytes, part: list[str],
               k: int, n: int, attempt: int) -> Raw:
    assert ctx.llm is not None
    req = part_request(ctx, page, png, part, k, n, attempt)
    res = ctx.llm.chat(req.messages, **req.kwargs())
    return _part_raw(res, ctx.config.page_layout.output, ctx.config.page_layout.runin)


def _vlm_page(ctx: ParseContext, page: int) -> tuple[Validated | None, str]:
    """Validated VLM layout of `page`, or (None, reason). LLMUnavailable propagates."""
    doc = ctx.doc
    assert doc is not None
    cfg = ctx.config
    ids = list(ctx.rule_order.get(page, []))
    rule_roles = {i: doc.block(i).role for i in ids}
    png = _page_png(ctx, page)
    parts = _split_parts(ctx, ids)
    reason = ""
    for attempt in (0, 1):
        try:
            raws = [_call_part(ctx, page, png, p, k, len(parts), attempt)
                    for k, p in enumerate(parts)]
        except LLMUnavailable:
            raise
        except (LLMError, CacheMiss) as e:
            reason = f"attempt {attempt}: {type(e).__name__}: {str(e)[:200]}"
            continue
        raw = Raw([e for r in raws for e in r.entries], [f for r in raws for f in r.floats],
                  {x for r in raws for x in r.runin})
        v = validate(raw, ids, ids, rule_roles, cfg)
        if v.missing_frac > cfg.page_layout.max_missing_frac:
            reason = (f"attempt {attempt}: {len(v.missing)} of {len(ids)} ids missing "
                      f"(> {cfg.page_layout.max_missing_frac:g})")
            continue
        return v, ""
    return None, reason


def _vlm_pages(ctx: ParseContext) -> list[int]:
    """Pages the serial loop sends to the VLM (when the LLM stays available)."""
    assert ctx.doc is not None
    return [pg.index for pg in ctx.doc.pages
            if ctx.rule_order.get(pg.index) and pg.text_layer == "native"]


def _prefetch(ctx: ParseContext) -> None:
    """Prefetch waves (only when the client prefetches; no side effects on ctx/doc).

    Wave 1: the attempt-0 part requests of every VLM page. Wave 2, pages in order: the
    page's wave-1 answers are peeked, validated and their signals computed exactly as the
    serial loop will, and the second-pass requests it would issue are prefetched under a
    local copy of the per-paper budget. Pages whose answer would need a retry are left to
    the serial loop.
    """
    llm = ctx.llm
    if not concurrency.active(llm):
        return
    assert ctx.doc is not None and llm is not None
    cfg = ctx.config
    plans: list[tuple[int, list[str], bytes, list[list[str]], list[ChatRequest]]] = []
    for page in _vlm_pages(ctx):
        ids = list(ctx.rule_order.get(page, []))
        png = _page_png(ctx, page)
        parts = _split_parts(ctx, ids)
        reqs = [part_request(ctx, page, png, p, k, len(parts), 0) for k, p in enumerate(parts)]
        plans.append((page, ids, png, parts, reqs))
    llm.prefetch([r for *_, reqs in plans for r in reqs])
    budget = second_pass.plan_budget(ctx)
    if budget is None:
        return
    for page, ids, _png, _parts, reqs in plans:
        if budget <= 0:
            break
        results = [llm.peek(r) for r in reqs]
        if any(r is None for r in results):
            continue
        try:
            raws = [_part_raw(r, cfg.page_layout.output, cfg.page_layout.runin)
                    for r in results]
        except LLMError:
            continue
        raw = Raw([e for r in raws for e in r.entries], [f for r in raws for f in r.floats],
                  {x for r in raws for x in r.runin})
        rule_roles = {i: ctx.doc.block(i).role for i in ids}
        v = validate(raw, ids, ids, rule_roles, cfg)
        if v.missing_frac > cfg.page_layout.max_missing_frac:
            continue
        sp_reqs, budget = second_pass.plan_page(ctx, page, v, compute_signals(ctx, page, v),
                                                budget)
        llm.prefetch(sp_reqs)


def run(ctx: ParseContext) -> None:
    doc = ctx.doc
    assert doc is not None
    cfg = ctx.config
    pv = prompt.prompt_version(cfg.page_layout.variant, cfg.page_layout.output,
                               cfg.page_layout.runin)
    llm = ctx.llm
    if llm is not None:
        ctx.prompt_versions[NAME] = pv
    _prefetch(ctx)
    unavailable = llm is None
    used_vlm = fell_back = False
    for pg in doc.pages:
        page = pg.index
        ids = ctx.rule_order.get(page, [])
        if not ids:
            continue
        if pg.text_layer != "native" or unavailable:
            fallback_page(ctx, page)
            continue
        try:
            v, reason = _vlm_page(ctx, page)
        except LLMUnavailable as e:
            unavailable = True
            ctx.diag("warn", "page_layout_fallback",
                     f"LLM unavailable ({str(e)[:120]}); rule layout for this and all "
                     f"later pages", stage=NAME, page=page)
            fallback_page(ctx, page)
            fell_back = True
            continue
        if v is None:
            ctx.diag("warn", "page_layout_fallback",
                     f"no usable VLM layout after retry ({reason}); rule layout",
                     stage=NAME, page=page)
            fallback_page(ctx, page)
            fell_back = True
            continue
        if v.n_dropped or v.missing:
            ctx.diag("info", "layout_ids_repaired",
                     f"dropped {v.n_dropped} ids, inserted {len(v.missing)} missing ids"
                     + (f": {'; '.join(v.problems[:5])}" if v.problems else ""),
                     stage=NAME, page=page)
        signals = compute_signals(ctx, page, v)
        v = second_pass.refine_page(ctx, page, v, signals)
        signals = compute_signals(ctx, page, v)
        if signals.order_differs_from_rules:
            ctx.diag("info", "order_disagreement",
                     "VLM reading order differs from the rule order "
                     f"(order_policy={cfg.order_policy})", stage=NAME, page=page)
        apply(ctx, page, v)
        used_vlm = True
    if llm is None:
        ctx.stage_methods[NAME] = "rules"
    elif used_vlm:
        ctx.stage_methods[NAME] = "vlm"
    else:
        ctx.stage_methods[NAME] = "fallback" if fell_back else "rules"
