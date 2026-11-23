"""Write proposal records from PKG-114-style raw page files (PKG-116 decision 1, 10a-2).

``python -m paperparse_ext.proposer.convert --card <card.yaml> --out <proposal_dir>
    --doc <raw_dir> <pdf> [--doc <raw_dir> <pdf> ...]``

`raw_dir` holds one document's native page files `pNNNN.json` (written by the PKG-114
`infer.py`); the PDF gives the sha256 that keys the output directory. Every raw page that
exists and is not an error record gives `pNNNN.json` with the same page number; the card
(`key`, `display_name`, `components[0].hf_repo` / `.revision`, `license[0].name` / `.url` /
`.sha256`) gives `manifest.json`. The output is built in a staging directory and replaces
an earlier conversion of the same PDF and model only when every page was read, so the
directory never mixes runs and a failed run leaves the earlier output as it was (also when
moving the new output into place fails after the earlier one was moved aside: it is moved
back). Prints counts only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import yaml

from paperparse_ext.proposer.frontends import page_elements

__all__ = ["MANIFEST_FIELDS", "REQUIRED_FIELDS", "check_manifest", "manifest_from_card",
           "proposal_elements", "convert_document", "main"]

MANIFEST_FIELDS = ("model", "display_name", "source", "revision", "license_name",
                   "license_url", "license_sha256")
# the fields without which the pipeline stage takes nothing (`inline_math_no_manifest`)
REQUIRED_FIELDS = ("model", "license_name", "license_url")
_PAGE_FILE = re.compile(r"^p(\d{4,})\.json$")


def manifest_from_card(card: dict[str, Any]) -> dict[str, Any]:
    comp = (card.get("components") or [{}])[0]
    lic = (card.get("license") or [{}])[0]
    return {"model": card["key"], "display_name": card.get("display_name"),
            "source": comp.get("hf_repo"), "revision": comp.get("revision"),
            "license_name": lic.get("name"), "license_url": lic.get("url"),
            "license_sha256": lic.get("sha256")}


def check_manifest(m: dict[str, Any]) -> None:
    """Raise ValueError unless the manifest is one the pipeline stage accepts."""
    bad = [k for k in REQUIRED_FIELDS if not isinstance(m.get(k), str) or not m[k].strip()]
    bad += [k for k in MANIFEST_FIELDS if m.get(k) is not None and not isinstance(m[k], str)]
    if bad:
        raise ValueError(f"card gives no usable manifest field(s): {', '.join(sorted(set(bad)))}")


def proposal_elements(rec: dict | None, front_end: str) -> list[dict[str, str]]:
    """(cat, text) of each front-end element; elements without text get ""."""
    return [{"cat": e["cat"], "text": e.get("text") or ""} for e in page_elements(rec, front_end)]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert_document(raw_dir: str | Path, pdf: str | Path, card: dict[str, Any],
                     out_root: str | Path) -> dict[str, int]:
    """Write one document's proposal records and manifest; returns counts."""
    front_end = card["output"]["front_end"]
    key = card["key"]
    revision = (card.get("components") or [{}])[0].get("revision")
    manifest = manifest_from_card(card)
    check_manifest(manifest)  # before anything is written or replaced
    out = Path(out_root) / _sha256(Path(pdf)) / key
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = out.parent / f".{key}.staging-{os.getpid()}"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir()
    try:
        counts = _write_pages(Path(raw_dir), stage, front_end, key, revision)
        (stage / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
        old = {f.name for f in out.iterdir() if _PAGE_FILE.match(f.name)} if out.is_dir() else set()
        counts["stale_removed"] = len(old - {f.name for f in stage.iterdir()})
        if out.exists():
            backup = out.parent / f".{key}.old-{os.getpid()}"
            out.rename(backup)
            try:
                stage.rename(out)
            except BaseException:
                backup.rename(out)  # the earlier output goes back in place
                raise
            shutil.rmtree(backup)
        else:
            stage.rename(out)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return counts


def _write_pages(raw_dir: Path, out: Path, front_end: str, key: str,
                 revision: str | None) -> dict[str, int]:
    counts = {"pages_written": 0, "error_records": 0, "elements": 0, "stale_removed": 0}
    for f in sorted(raw_dir.iterdir()):
        m = _PAGE_FILE.match(f.name)
        if not m:
            continue
        rec = json.loads(f.read_text(encoding="utf-8"))
        if not rec or rec.get("error"):
            counts["error_records"] += 1
            continue
        page = int(m.group(1))
        els = proposal_elements(rec, front_end)
        body = {"model": key, "revision": revision, "page": page, "elements": els}
        (out / f"p{page:04d}.json").write_text(json.dumps(body, ensure_ascii=False),
                                               encoding="utf-8")
        counts["pages_written"] += 1
        counts["elements"] += len(els)
    return counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m paperparse_ext.proposer.convert",
                                 description="Raw OCR page files -> inline-math proposals.")
    ap.add_argument("--card", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--doc", nargs=2, action="append", metavar=("RAW_DIR", "PDF"), required=True)
    a = ap.parse_args(argv)
    card = yaml.safe_load(a.card.read_text(encoding="utf-8"))
    total = {"documents": 0, "pages_written": 0, "error_records": 0, "elements": 0,
             "stale_removed": 0}
    for raw_dir, pdf in a.doc:
        c = convert_document(raw_dir, pdf, card, a.out)
        total["documents"] += 1
        for k, v in c.items():
            total[k] += v
    print(json.dumps(total, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
