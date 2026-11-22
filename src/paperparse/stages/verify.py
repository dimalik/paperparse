"""Stage `verify`: invariants -> diagnostics, plus the quality summary (DESIGN §12)."""

from __future__ import annotations

import json

from paperparse import verify as _verify
from paperparse.context import ParseContext

NAME = "verify"


def run(ctx: ParseContext) -> None:
    assert ctx.doc is not None and ctx.atoms is not None
    doc = ctx.doc
    doc.diagnostics.extend(_verify.verify(doc, ctx.atoms, ctx.lexicon or None))
    summary = _verify.quality_summary(doc)
    ctx.diag("info", "quality_summary", json.dumps(summary, sort_keys=True), stage=NAME)
    ctx.stage_methods[NAME] = "rules"
