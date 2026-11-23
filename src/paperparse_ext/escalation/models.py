"""Request/result types of the escalation interface and the request builder (design §4.4)."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Annotated, Literal, get_args

from PIL import Image
from pydantic import BaseModel, Field

from paperparse_ext.hardpages import load_manifest

__all__ = [
    "Task", "TASK_OF_KIND", "KIND_OF_TASK", "PROMPT_VERSION", "OUTPUT_SCHEMAS",
    "ImageRef", "BasedOn", "EscalationRequest", "Usage", "EscalationResult", "SubmitHandle",
    "canonical_json", "requests_from_manifest", "NonNegInt", "Money",
]

# Finite, non-negative numbers for token counts and money (R4-2).
NonNegInt = Annotated[int, Field(ge=0)]
# Strict: an int is accepted, a bool or a numeric string is not (gate "Before N5").
Money = Annotated[float, Field(ge=0, allow_inf_nan=False, strict=True)]  # finite, >= 0

Task = Literal["equation_latex", "table_grid", "page_transcribe"]
Priority = Literal["high", "normal", "low"]
Mode = Literal["batch", "sync"]

TASK_OF_KIND: dict[str, str] = {"equation": "equation_latex", "table": "table_grid",
                                "page": "page_transcribe"}
KIND_OF_TASK: dict[str, str] = {v: k for k, v in TASK_OF_KIND.items()}
PROMPT_VERSION: dict[str, str] = {t: f"escalate/{t}/v0" for t in get_args(Task)}

_PRIORITY_RANK = {"low": 0, "normal": 1, "high": 2}


def canonical_json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class _Model(BaseModel, extra="forbid"):
    pass


class ImageRef(_Model):
    path: str
    sha256: str
    width_px: int
    height_px: int


class BasedOn(_Model):
    source_sha256: str
    model_tag: str | None
    config_hash: str
    local_output_sha256: str


class EscalationRequest(_Model):
    request_id: str
    source_sha256: str
    item_id: str
    target_id: str | None
    task: Task
    prompt_version: str
    priority: Priority
    images: list[ImageRef]
    text_layer: str
    local_output: dict
    reasons: list[str]
    based_on: BasedOn


class Usage(_Model):
    input_tokens: NonNegInt
    output_tokens: NonNegInt
    cost_usd: Money


class EscalationResult(_Model):
    request_id: str
    provider: str
    model: str
    mode: Mode
    status: Literal["ok", "error", "refused"]
    output: dict | None
    error: str | None
    usage: Usage
    received_at: str
    # Set by the runner when the result is stored; a provider leaves them at their default.
    attempt: Annotated[int, Field(ge=1)] | None = None
    stale: bool = False  # the request is no longer produced (the paper was re-parsed)


class SubmitHandle(_Model):
    provider: str
    model: str
    mode: Mode
    handle_id: str
    request_ids: list[str]
    submitted_at: str


# --- output schemas -------------------------------------------------------------------

_EQUATION_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "latex": {"type": "string"},
        "number": {"type": ["string", "null"]},
    },
    "required": ["latex", "number"],
}

_CELL_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "r": {"type": "integer"},
        "c": {"type": "integer"},
        "rs": {"type": "integer"},
        "cs": {"type": "integer"},
        "text": {"type": "string"},
    },
    "required": ["r", "c", "rs", "cs", "text"],
}

_TABLE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "n_rows": {"type": "integer"},
        "n_cols": {"type": "integer"},
        "header_rows": {"type": "integer"},
        "cells": {"type": "array", "items": _CELL_SCHEMA},
    },
    "required": ["n_rows", "n_cols", "header_rows", "cells"],
}

_PAGE_TABLE_SCHEMA: dict = {
    "type": "object",
    "properties": {**_TABLE_SCHEMA["properties"], "label": {"type": ["string", "null"]}},
    "required": [*_TABLE_SCHEMA["required"], "label"],
}

OUTPUT_SCHEMAS: dict[str, dict] = {
    "equation_latex": _EQUATION_SCHEMA,
    "table_grid": _TABLE_SCHEMA,
    "page_transcribe": {
        "type": "object",
        "properties": {
            "equations": {"type": "array", "items": _EQUATION_SCHEMA},
            "tables": {"type": "array", "items": _PAGE_TABLE_SCHEMA},
        },
        "required": ["equations", "tables"],
    },
}


# --- request builder ------------------------------------------------------------------

def _image_ref(root: Path, rel: str, sha256: str, *, item_id: str) -> ImageRef:
    """Read the image once, check its bytes against the manifest sha256, take its size."""
    path = (root / rel).resolve()
    try:
        data = path.read_bytes()
    except OSError:
        raise ValueError(f"item {item_id}: image {rel} cannot be read") from None
    actual = hashlib.sha256(data).hexdigest()
    if actual != sha256:
        raise ValueError(f"item {item_id}: image {rel} sha256 mismatch "
                         f"(manifest {sha256[:12]}, file {actual[:12]})")
    with Image.open(io.BytesIO(data)) as im:
        w, h = im.size
    return ImageRef(path=str(path), sha256=sha256, width_px=w, height_px=h)


def requests_from_manifest(paper_dir: Path, *, include_page_for_crops: bool = False,
                           min_priority: Priority = "low") -> list[EscalationRequest]:
    """One request per manifest item of at least `min_priority`, in manifest order."""
    root = Path(paper_dir)
    m = load_manifest(root)
    pages = {p.page: p for p in m.pages}
    floor = _PRIORITY_RANK[min_priority]
    out: list[EscalationRequest] = []
    for it in m.items:
        if _PRIORITY_RANK[it.priority] < floor:
            continue
        task = TASK_OF_KIND[it.kind]
        page = pages.get(it.page)
        if page is None:
            raise ValueError(f"item {it.item_id}: page {it.page} missing from the manifest")

        def page_image() -> ImageRef:
            if page.image is None or page.image_sha256 is None:
                raise ValueError(f"item {it.item_id}: page image of page {it.page} is "
                                 f"missing (manifest written without images)")
            return _image_ref(root, page.image, page.image_sha256, item_id=it.item_id)

        if it.kind in ("equation", "table") and it.crop is not None:
            if it.crop_sha256 is None:
                raise ValueError(f"item {it.item_id}: crop has no sha256")
            images = [_image_ref(root, it.crop, it.crop_sha256, item_id=it.item_id)]
            if include_page_for_crops:
                images.insert(0, page_image())
        else:
            images = [page_image()]

        text_layer = (root / page.text).read_text(encoding="utf-8")
        local_bytes = (root / it.local_output).read_bytes()
        local = json.loads(local_bytes.decode("utf-8"))
        if local is None:
            local = {}
        if not isinstance(local, dict):
            raise ValueError(f"item {it.item_id}: local output is not a JSON object")

        prompt_version = PROMPT_VERSION[task]
        based_on = BasedOn(source_sha256=m.source_sha256, model_tag=m.model_tag,
                           config_hash=m.config_hash,
                           local_output_sha256=hashlib.sha256(local_bytes).hexdigest())
        # `based_on` is part of the id: a re-parse (new model tag, config or local answer)
        # yields a new request, so an obsolete result never blocks it (gate "Before N5").
        rid = hashlib.sha256(canonical_json({
            "source_sha256": m.source_sha256, "item_id": it.item_id, "task": task,
            "prompt_version": prompt_version, "images": [i.sha256 for i in images],
            "based_on": based_on.model_dump(mode="json"),
        }).encode("utf-8")).hexdigest()[:24]

        out.append(EscalationRequest(
            request_id=rid, source_sha256=m.source_sha256, item_id=it.item_id,
            target_id=it.target_id, task=task, prompt_version=prompt_version,
            priority=it.priority, images=images, text_layer=text_layer, local_output=local,
            reasons=[r.code for r in it.difficulty] + [r.code for r in it.importance],
            based_on=based_on,
        ))
    return out
