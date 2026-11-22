"""Stage `extract`: text-layer atoms, links, images, drawings (DESIGN §4)."""

from __future__ import annotations

from paperparse.context import ParseContext
from paperparse.pdf.extract import extract

NAME = "extract"


def run(ctx: ParseContext) -> None:
    ctx.atoms = extract(ctx.pdf_path)
    for p in ctx.atoms.pages:
        if p.dropped_atoms:
            ctx.diag("warn", "atoms_dropped",
                     f"page {p.index}: {p.dropped_atoms} atoms with non-finite coordinates "
                     "dropped", stage=NAME, page=p.index)
        if p.text_layer == "none":
            ctx.diag("warn", "no_text_layer", f"page {p.index} has no text layer",
                     stage=NAME, page=p.index)
        elif p.text_layer == "suspect":
            ctx.diag("warn", "suspect_text_layer", f"page {p.index} has a suspect text layer",
                     stage=NAME, page=p.index)
    ctx.stage_methods[NAME] = "rules"
