"""``python -m paperparse_ext.hardpages DOCUMENT_JSON PDF --out DIR`` ."""

from __future__ import annotations

import argparse
import sys

import yaml

from pydantic import ValidationError

from paperparse.model import Document

from .artifacts import paper_dir, write_artifacts
from .config import HardPageConfig
from .flag import flag


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m paperparse_ext.hardpages",
                                 description="Flag hard pages/regions and store artefacts.")
    ap.add_argument("document_json")
    ap.add_argument("pdf")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--allow-sha-mismatch", action="store_true")
    args = ap.parse_args(argv)

    try:
        cfg = HardPageConfig.load(args.config)
        doc = Document.from_json(open(args.document_json, encoding="utf-8").read())
        items = flag(doc, cfg)
        manifest = write_artifacts(doc, args.pdf, items, args.out, cfg,
                                   images=not args.no_images,
                                   allow_sha_mismatch=args.allow_sha_mismatch)
    except (OSError, ValueError, ValidationError, yaml.YAMLError) as exc:
        msg = " ".join(str(exc).split())
        print(f"error: {msg}", file=sys.stderr)
        return 2

    for it in manifest.items:
        codes = ",".join(r.code for r in it.difficulty)
        print(f"{it.item_id}  {it.priority}  {codes}")
    print(f"{len(manifest.items)} items on {len(manifest.pages)} pages -> "
          f"{paper_dir(args.out, manifest.source_sha256)}")
    return 0
