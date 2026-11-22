"""Tests for the local JSON-Schema subset validator (PKG-30)."""
from __future__ import annotations

import pytest

from paperparse.llm.schema_check import validate


def ok(inst, schema) -> bool:
    return validate(inst, schema) == []


@pytest.mark.parametrize("t,good,bad", [
    ("object", {}, []),
    ("array", [], {}),
    ("string", "x", 1),
    ("integer", 3, 3.5),
    ("integer", 3.0, "3"),
    ("number", 2.5, "2.5"),
    ("boolean", False, 0),
    ("null", None, 0),
])
def test_type(t, good, bad):
    assert ok(good, {"type": t})
    assert not ok(bad, {"type": t})


def test_bool_is_not_a_number():
    assert not ok(True, {"type": "integer"})
    assert not ok(True, {"type": "number"})


def test_type_list_with_null():
    s = {"type": ["string", "null"]}
    assert ok("a", s) and ok(None, s)
    assert not ok(1, s)


def test_properties_required_additional():
    s = {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
         "required": ["a"], "additionalProperties": False}
    assert ok({"a": 1}, s) and ok({"a": 1, "b": "x"}, s)
    assert any("missing required key 'a'" in p for p in validate({"b": "x"}, s))
    assert any("unexpected key 'c'" in p for p in validate({"a": 1, "c": 2}, s))
    assert any("$.a" in p for p in validate({"a": "1"}, s))
    # additionalProperties not false: extra keys allowed
    assert ok({"a": 1, "c": 2}, {**s, "additionalProperties": True})
    assert ok({"a": 1, "c": 2}, {k: v for k, v in s.items() if k != "additionalProperties"})


def test_items_and_paths():
    s = {"type": "array", "items": {"type": "object", "properties": {"x": {"minimum": 0}}}}
    assert ok([{"x": 0}, {"x": 5}], s)
    probs = validate([{"x": 1}, {"x": -1}], s)
    assert probs == ["$[1].x: -1 < minimum 0"]


def test_enum():
    s = {"enum": ["a", 1, None]}
    assert ok("a", s) and ok(1, s) and ok(None, s) and ok(1.0, s)
    assert not ok("b", s) and not ok(True, s)
    assert not ok(1, {"enum": [True]})


def test_minimum():
    assert ok(0, {"type": "integer", "minimum": 0})
    assert not ok(-1, {"type": "integer", "minimum": 0})
    assert ok("x", {"minimum": 0})  # minimum only constrains numbers


def test_any_of():
    s = {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "integer"}}]}
    assert ok("x", s) and ok([1, 2], s)
    assert not ok([1, "2"], s) and not ok(None, s)


def test_unknown_keywords_ignored():
    s = {"type": "string", "maxLength": 1, "pattern": "^a$", "format": "email"}
    assert ok("hello", s)


def test_many_problems_reported():
    s = {"type": "array", "items": {"enum": ["a"]}}
    assert len(validate(["b", "c", "d", "e"], s)) == 4


def test_type_mismatch_stops_descent():
    s = {"type": "object", "required": ["a"]}
    assert len(validate([], s)) == 1
