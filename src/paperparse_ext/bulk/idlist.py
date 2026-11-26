"""A text file of references -> bulk items. One reference per line, ``#`` starts a comment.

Accepted: ``arxiv:<id>``, ``https://arxiv.org/abs/<id>``, ``https://arxiv.org/pdf/<id>`` (version
suffix ``vN`` and ``.pdf`` stripped), ``acl:<id>``, ``https://aclanthology.org/<id>`` (trailing
``/`` or ``.pdf`` stripped). Anything else is returned in ``rejected``.
"""

from __future__ import annotations

import re
from pathlib import Path

__all__ = ["parse_ref", "item_for", "read_ids"]

_ARXIV_ID = re.compile(r"^(\d{4}\.\d{4,5}|[a-z][a-z.-]*(?:\.[A-Z]{2})?/\d{7})$")
_ACL_ID = re.compile(r"^(\d{4}\.[A-Za-z0-9-]+\.\d+|[A-Z]\d{2}-\d{4})$")
_ARXIV_URL = re.compile(r"^https?://(?:www\.|export\.)?arxiv\.org/(?:abs|pdf)/(.+)$", re.I)
_ACL_URL = re.compile(r"^https?://(?:www\.)?aclanthology\.org/(.+)$", re.I)


def _arxiv(raw: str) -> str | None:
    s = raw.strip().rstrip("/")
    if s.lower().endswith(".pdf"):
        s = s[:-4]
    s = re.sub(r"v\d+$", "", s)
    return s if _ARXIV_ID.match(s) else None


def _acl(raw: str) -> str | None:
    s = raw.strip().rstrip("/")
    if s.lower().endswith(".pdf"):
        s = s[:-4]
    return s if _ACL_ID.match(s) else None


def parse_ref(text: str) -> tuple[str, str] | None:
    """``("arxiv" | "acl", id)`` or None."""
    s = text.strip()
    low = s.lower()
    if low.startswith("arxiv:"):
        i = _arxiv(s[6:])
        return ("arxiv", i) if i else None
    if low.startswith("acl:"):
        i = _acl(s[4:])
        return ("acl", i) if i else None
    m = _ARXIV_URL.match(s)
    if m:
        i = _arxiv(m.group(1))
        return ("arxiv", i) if i else None
    m = _ACL_URL.match(s)
    if m:
        i = _acl(m.group(1))
        return ("acl", i) if i else None
    return None


def item_for(source: str, sid: str) -> dict:
    if source == "arxiv":
        return {"item_id": f"arxiv:{sid}", "source": "arxiv", "source_id": sid, "arxiv_id": sid,
                "pdf_url": f"https://arxiv.org/pdf/{sid}", "license": None}
    return {"item_id": f"acl:{sid}", "source": "acl", "source_id": sid,
            "pdf_url": f"https://aclanthology.org/{sid}.pdf", "license": None}


def read_ids(path: Path) -> dict:
    """``{items, rejected: [{line, text}]}``; duplicates within the file are kept once."""
    items: dict[str, dict] = {}
    rejected = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            s = line.split("#", 1)[0].strip() if not line.lstrip().startswith("#") else ""
            if line.lstrip().startswith("#") or not s:
                continue
            ref = parse_ref(s)
            if ref is None:
                rejected.append({"line": n, "text": s})
                continue
            it = item_for(*ref)
            items.setdefault(it["item_id"], it)
    return {"items": list(items.values()), "rejected": rejected}
