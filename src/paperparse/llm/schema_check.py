"""Local validation of schema-constrained LLM answers (PKG-30).

The server's grammar-constrained decoding is not trusted blindly: every parsed answer is
checked against the request's JSON Schema before it is used or cached. Only the subset
of JSON Schema the project's prompts use is implemented:

``type`` (a string or a list of strings, including ``"null"``), ``properties``,
``required``, ``additionalProperties: false``, ``items``, ``enum``, ``minimum`` and
``anyOf``. Unknown keywords are ignored.
"""
from __future__ import annotations

import json
from typing import Any

__all__ = ["validate"]

_TYPES: dict[str, Any] = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: (isinstance(v, int) and not isinstance(v, bool))
    or (isinstance(v, float) and v.is_integer()),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def _show(v: Any) -> str:
    s = json.dumps(v, ensure_ascii=False)
    return s if len(s) <= 60 else s[:57] + "..."


def _json_eq(a: Any, b: Any) -> bool:
    """JSON equality: booleans never equal numbers (``True != 1``)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_eq(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_eq(x, y) for x, y in zip(a, b))
    return a == b


def _check(inst: Any, schema: Any, path: str, out: list[str]) -> None:
    if not isinstance(schema, dict):
        return  # ``true`` / unknown forms: no constraint

    if "type" in schema:
        types = schema["type"]
        types = [types] if isinstance(types, str) else list(types)
        if not any(_TYPES.get(t, lambda v: True)(inst) for t in types):
            out.append(f"{path}: expected type {'|'.join(types)}, got {_show(inst)}")
            return

    if "enum" in schema and not any(_json_eq(inst, e) for e in schema["enum"]):
        out.append(f"{path}: {_show(inst)} not in enum")

    if "minimum" in schema and isinstance(inst, (int, float)) and not isinstance(inst, bool):
        if inst < schema["minimum"]:
            out.append(f"{path}: {inst} < minimum {schema['minimum']}")

    if "anyOf" in schema:
        branches = schema["anyOf"]
        if not any(not validate(inst, b) for b in branches):
            out.append(f"{path}: matches none of anyOf")

    if isinstance(inst, dict):
        props = schema.get("properties") or {}
        for name in schema.get("required") or []:
            if name not in inst:
                out.append(f"{path}: missing required key {name!r}")
        for name, value in inst.items():
            if name in props:
                _check(value, props[name], f"{path}.{name}", out)
            elif schema.get("additionalProperties") is False:
                out.append(f"{path}: unexpected key {name!r}")
            elif isinstance(schema.get("additionalProperties"), dict):
                _check(value, schema["additionalProperties"], f"{path}.{name}", out)

    if isinstance(inst, list) and isinstance(schema.get("items"), dict):
        for i, value in enumerate(inst):
            _check(value, schema["items"], f"{path}[{i}]", out)


def validate(instance: Any, schema: dict) -> list[str]:
    """Problems of ``instance`` against ``schema`` (empty list = valid)."""
    out: list[str] = []
    _check(instance, schema, "$", out)
    return out
