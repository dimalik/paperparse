from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
ATTENTION_PDF = REPO_ROOT / "papers" / "attention.pdf"


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def attention_pdf(repo_root: Path) -> Path:
    path = repo_root / "papers/attention.pdf"
    if not path.exists():
        pytest.skip("papers/attention.pdf is missing")
    return path


def pytest_collection_modifyitems(config, items):
    if ATTENTION_PDF.exists():
        return
    skip = pytest.mark.skip(reason="papers/attention.pdf is missing")
    for item in items:
        if "needs_paper" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def synth_two_col(tmp_path_factory):
    """(path, spec) of the deterministic two-column synthetic PDF (2 pages)."""
    from fixtures.synth import make_two_column_pdf

    path = tmp_path_factory.mktemp("synth") / "two_col.pdf"
    spec = make_two_column_pdf(path)
    return path, spec


@pytest.fixture(scope="session")
def synth_single(tmp_path_factory):
    """(path, spec) of the deterministic single-column synthetic PDF (1 page)."""
    from fixtures.synth import make_single_column_pdf

    path = tmp_path_factory.mktemp("synth") / "single_col.pdf"
    spec = make_single_column_pdf(path)
    return path, spec


@pytest.fixture(autouse=True)
def _reset_llm_limiters():
    """Every test starts without shared LLM limiters (one limit per base_url and process)."""
    from paperparse.llm.concurrency import reset_limiters

    reset_limiters()
    yield
    reset_limiters()


@pytest.fixture(autouse=True)
def _no_home_cache(monkeypatch, tmp_path_factory):
    """PKG-191 review: the embedding cache and the spend ledger are temporary files in every test (the code refuses
    the real ~/.cache/paperparse under pytest)."""
    d = tmp_path_factory.mktemp("no-home-cache")
    monkeypatch.setenv("PAPERPARSE_EMBED_CACHE", str(d / "embed-cache.sqlite"))
    monkeypatch.setenv("PAPERPARSE_SPEND_LEDGER", str(d / "ledger.jsonl"))
