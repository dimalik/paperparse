import importlib

import pytest

import paperparse

SUBPACKAGES = [
    "paperparse.pdf",
    "paperparse.layout",
    "paperparse.llm",
    "paperparse.llm.prompts",
    "paperparse.stages",
    "paperparse.bench",
]


def test_version() -> None:
    assert paperparse.__version__ == "0.1.0"


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name: str) -> None:
    assert importlib.import_module(name) is not None


def test_design_doc_present(repo_root) -> None:
    text = (repo_root / "docs" / "DESIGN.md").read_text(encoding="utf-8")
    assert "§19" in text
