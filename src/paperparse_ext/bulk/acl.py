"""ACL Anthology metadata (``data/xml/*.xml`` of github.com/acl-org/acl-anthology) -> bulk items.

Layout (verified on ``2020.bea.xml`` and ``P19.xml``, 2026-11-26)::

    <collection id="2020.bea">                 new style (id contains "."), or id="P19" (old style)
      <volume id="1">
        <meta> <booktitle/> <year/> <venue/>… </meta>
        <frontmatter> …                         not a paper
        <paper id="1">
          <!-- https://aclanthology.org/2020.bea-1.1/ -->
          <title/> <author><first/><last/></author>… <abstract/> <pdf hash="…"/> <doi/>

Anthology id: new style ``<collection>-<volume>.<paper>``; old style ``W`` collections
``{coll}-{vol:02d}{paper:02d}`` (W19-5001), all others ``{coll}-{vol}{paper:03d}`` (P19-1001).
Where the ``aclanthology.org`` comment is present it is the cross-check: on a mismatch the comment
id wins and the paper is counted in ``id_mismatch``. A paper without ``<pdf>`` is ``no_pdf``; a
paper with a ``<removed>`` or ``<retracted>`` child is ``removed``; neither is loaded.
"""

from __future__ import annotations

import re
import shutil
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

__all__ = ["SET_NAME", "parse_file", "parse_dir", "load", "anthology_id", "extract_xml", "TARBALL_URL"]

SET_NAME = "acl"
TARBALL_URL = "https://api.github.com/repos/acl-org/acl-anthology/tarball"
_COMMENT_ID = re.compile(r"https?://(?:www\.)?aclanthology\.org/([^/\s]+?)/?\s*$")
_WS = re.compile(r"\s+")


def _text(el) -> str | None:
    if el is None:
        return None
    t = _WS.sub(" ", "".join(el.itertext())).strip()
    return t or None


def _comment_id(el) -> str | None:
    for ch in el:
        if ch.tag is ET.Comment:
            m = _COMMENT_ID.search((ch.text or "").strip())
            if m:
                return m.group(1)
    return None


def anthology_id(coll: str, vol: str, paper: str) -> str | None:
    """The Anthology's own id rule; None when an old-style volume / paper id is not numeric."""
    if "." in coll:
        return f"{coll}-{vol}.{paper}"
    try:
        v, p = int(vol), int(paper)
    except ValueError:
        return None
    if coll.startswith("W"):
        return f"{coll}-{v:02d}{p:02d}"
    return f"{coll}-{v}{p:03d}"


def _fallback_venue(coll: str) -> str:
    if "." in coll:
        return coll.split(".", 1)[1]
    m = re.match(r"[A-Za-z]+", coll)
    return m.group(0) if m else coll


def _license(year: int | None) -> str | None:
    if year is None:
        return None
    return "cc-by-4.0" if year >= 2016 else "cc-by-nc-sa-3.0"


def _new_stats() -> dict:
    return {"files": 0, "papers": 0, "loaded": 0, "no_pdf": 0, "no_id": 0, "removed": 0, "id_mismatch": 0,
            "parse_errors": 0, "errors": [], "mismatches": []}


def parse_file(path: Path, stats: dict | None = None) -> list[dict]:
    stats = stats if stats is not None else _new_stats()
    stats["files"] += 1
    try:
        root = ET.parse(path, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))).getroot()
    except (ET.ParseError, OSError) as e:
        stats["parse_errors"] += 1
        if len(stats["errors"]) < 20:
            stats["errors"].append({"file": str(path), "error": f"{type(e).__name__}: {e}"})
        return []
    coll = root.get("id") or Path(path).stem
    out = []
    for vol in root.iter("volume"):
        vid = vol.get("id") or ""
        meta = vol.find("meta")
        venues = [v for v in (_text(e) for e in (meta.findall("venue") if meta is not None else [])) if v]
        primary = next((v for v in venues if v != "ws"), None) or _fallback_venue(coll)
        year = None
        ytxt = _text(meta.find("year")) if meta is not None else None
        if ytxt and re.fullmatch(r"\d{4}", ytxt):
            year = int(ytxt)
        elif re.match(r"\d{4}\.", coll):
            year = int(coll[:4])
        for paper in vol.findall("paper"):
            stats["papers"] += 1
            if paper.find("removed") is not None or paper.find("retracted") is not None:
                stats["removed"] += 1
                continue
            computed = anthology_id(coll, vid, paper.get("id") or "")
            cid = _comment_id(paper)
            aid = computed
            if cid and computed and cid != computed:
                stats["id_mismatch"] += 1
                if len(stats["mismatches"]) < 20:
                    stats["mismatches"].append({"file": str(path), "computed": computed, "comment": cid})
                aid = cid
            elif not computed:
                aid = cid
            if not aid:
                stats["no_id"] += 1
                continue
            pdf = paper.find("pdf")
            if pdf is None:
                stats["no_pdf"] += 1
                continue
            authors = []
            for a in paper.findall("author"):
                name = " ".join(x for x in (_text(a.find("first")), _text(a.find("last"))) if x)
                if name:
                    authors.append(name)
            doi = _text(paper.find("doi"))
            out.append({
                "item_id": f"acl:{aid}", "source": "acl", "source_id": aid,
                "title": _text(paper.find("title")), "year": year, "venue": primary,
                "venues": venues or None, "volume": f"{coll}-{vid}", "authors": authors,
                "abstract": _text(paper.find("abstract")), "doi": doi.lower() if doi else None,
                "arxiv_id": None, "pdf_url": f"https://aclanthology.org/{aid}.pdf",
                "pdf_hash": pdf.get("hash"), "license": _license(year),
            })
            stats["loaded"] += 1
    return out


def parse_dir(directory: Path) -> tuple[list[dict], dict]:
    stats = _new_stats()
    items: list[dict] = []
    for p in sorted(Path(directory).glob("*.xml")):
        items.extend(parse_file(p, stats))
    return items, stats


def load(directory: Path, state=None) -> dict:
    """Parse every ``*.xml`` of ``directory``; with a ``State``, upsert the items (set ``acl``).
    Returns ``{files, papers, loaded, no_pdf, no_id, removed, id_mismatch, parse_errors, …}``."""
    items, stats = parse_dir(directory)
    if state is not None:
        stats.update(state.upsert_metadata(items, SET_NAME))
    return stats


# ---- tarball -------------------------------------------------------------------------------------
def _wanted(name: str) -> bool:
    parts = name.split("/")
    return len(parts) == 4 and parts[1] == "data" and parts[2] == "xml" and parts[3].endswith(".xml") \
        and not parts[3].startswith(".")


def extract_xml(tar_path: Path, out_dir: Path) -> dict:
    """Extract ``*/data/xml/*.xml`` plain files into ``out_dir`` (replaced as a whole). Member
    names with ``..`` or a leading ``/`` are refused. Returns ``{extracted, refused, ignored}``."""
    out_dir = Path(out_dir)
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    res = {"extracted": 0, "refused": 0, "ignored": 0}
    with tarfile.open(tar_path, "r:*") as tf:
        for m in tf:
            name = m.name
            if ".." in name or name.startswith("/") or "\\" in name:
                res["refused"] += 1
                continue
            if not m.isfile() or not _wanted(name):
                res["ignored"] += 1
                continue
            src = tf.extractfile(m)
            if src is None:
                res["ignored"] += 1
                continue
            with src, open(tmp / name.rsplit("/", 1)[1], "wb") as dst:
                shutil.copyfileobj(src, dst)
            res["extracted"] += 1
    shutil.rmtree(out_dir, ignore_errors=True)
    tmp.rename(out_dir)
    return res
