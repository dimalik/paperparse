"""Stage `rule_roles`: rule-based block roles (DESIGN §6.4, §20 P4′).

Sets `role`, `role_conf`, `role_source="rules"` and heading `level` on every block
(`layout.rules.classify_blocks`, thresholds from `ctx.config.layout`) and sets
`ctx.page_order[p]` to the rule order filtered to flow roles (the VLM page-layout
stage overwrites it when it runs).
"""

from __future__ import annotations

from paperparse.context import ParseContext
from paperparse.layout.rules import classify_blocks
from paperparse.model import FLOW_ROLES

NAME = "rule_roles"


def run(ctx: ParseContext) -> None:
    doc = ctx.doc
    assert doc is not None
    classify_blocks(ctx)
    for p, ids in ctx.rule_order.items():
        ctx.page_order[p] = [bid for bid in ids if doc.block(bid).role in FLOW_ROLES]
    ctx.stage_methods[NAME] = "rules"
