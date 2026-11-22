"""Apply the stage `inline_math` to stored documents (PKG-116 phase X).

``python -m paperparse_ext.proposer.apply --config <cfg.yaml> --docs-root IN --out-root OUT``

Every `IN/<a>/<b>/document.json` is loaded, the stage function
`paperparse.stages.inline_math.run` is called on it with the config's `inline_math` section
(proposals read from disk; no model, no LLM, no PDF), and the document is written to
`OUT/<a>/<b>/document.json`. Any other file of those directories (e.g. `status.json`) is copied.
`pipeline.config_hash` is left as stored. Prints aggregate counts only.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

from paperparse.config import Config
from paperparse.context import ParseContext
from paperparse.model import Document
from paperparse.stages import inline_math

__all__ = ["apply_document", "main"]


def apply_document(doc: Document, config: Config) -> Document:
    """Run the stage on `doc` (in place) and return it. A no-op with `source: off`."""
    ctx = ParseContext(pdf_path=Path(doc.source.path), config=config, llm=None)
    ctx.doc = doc
    inline_math.run(ctx)
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m paperparse_ext.proposer.apply",
                                 description="Inline-math proposals -> stored documents.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--docs-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    a = ap.parse_args(argv)
    cfg = Config.load(a.config)
    if cfg.inline_math.source != "proposal":
        raise SystemExit("inline_math.source must be 'proposal'")
    tot: Counter = Counter()
    for d in sorted(p for p in a.docs_root.glob("*/*") if p.is_dir()):
        dst = a.out_root / d.relative_to(a.docs_root)
        dst.mkdir(parents=True, exist_ok=True)
        for f in d.iterdir():
            if f.name != "document.json" and f.is_file():
                shutil.copy2(f, dst / f.name)
        src = d / "document.json"
        if not src.is_file():
            tot["without_document"] += 1
            continue
        doc = apply_document(Document.from_json(src), cfg)
        doc.to_json(dst / "document.json")
        tot["documents"] += 1
        n = sum(1 for b in doc.blocks for x in b.anns if x.latex is not None)
        tot["latex_strings"] += n
        tot["documents_with_latex"] += n > 0
        for g in doc.diagnostics:
            if g.code == "inline_math_overlay":
                tot.update({f"class_{k}": v for k, v in json.loads(g.message).items()})
            elif g.code in ("inline_math_no_proposal", "inline_math_no_manifest"):
                tot[g.code] += 1
    print(json.dumps(dict(sorted(tot.items()))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
