from pathlib import Path

import pytest
from ext_factories import make_document, make_pdf

from paperparse.model import Document


@pytest.fixture(scope="session")
def synth_pdf(tmp_path_factory) -> Path:
    return make_pdf(tmp_path_factory.mktemp("synth") / "synthetic.pdf")


@pytest.fixture(scope="session")
def synth_doc(synth_pdf) -> Document:
    return make_document(synth_pdf, hard=True)


_HOME_CACHE = [Path.home() / ".cache/paperparse/corpus" / n for n in ("embed-cache.sqlite", "spend-ledger.jsonl")]


def _stamp(p: Path):
    try:
        st = p.stat()
        return (st.st_size, st.st_mtime_ns)
    except OSError:
        return None


@pytest.fixture(scope="session", autouse=True)
def _home_cache_untouched():
    """PKG-191 review: no test writes the real embedding cache or spend ledger (checked over the whole session; the
    code also refuses a default path under pytest: spend.refuse_home_under_tests)."""
    before = {p: _stamp(p) for p in _HOME_CACHE}
    yield
    changed = [str(p) for p in _HOME_CACHE if _stamp(p) != before[p]]
    assert not changed, f"tests touched the real home cache: {changed}"


@pytest.fixture(autouse=True)
def _corpus_offline(monkeypatch, tmp_path_factory):
    """Corpus tests never see the real OpenRouter key, ledger or embedding cache."""
    import paperparse_ext.corpus.embed as embed_mod
    d = tmp_path_factory.mktemp("corpus-offline")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("PAPERPARSE_EMBED_MODEL", raising=False)
    monkeypatch.delenv("PAPERPARSE_EMBED_DIM", raising=False)
    monkeypatch.delenv("PAPERPARSE_RERANK_MODEL", raising=False)
    monkeypatch.delenv("PAPERPARSE_EMBED_ENDPOINT", raising=False)
    monkeypatch.delenv("PAPERPARSE_RERANK_ENDPOINT", raising=False)
    monkeypatch.delenv("PAPERPARSE_RERANK_SMOKE", raising=False)
    monkeypatch.delenv("PAPERPARSE_REFVEC_DIR", raising=False)
    monkeypatch.delenv("PAPERPARSE_SERVE_DIR", raising=False)
    monkeypatch.delenv("PP_INDEX", raising=False)
    monkeypatch.delenv("PP_VLLM", raising=False)
    monkeypatch.setattr(embed_mod, "KEY_FILE", d / "no-key.env")
    monkeypatch.setenv("PAPERPARSE_SPEND_LEDGER", str(d / "ledger.jsonl"))
    monkeypatch.setenv("PAPERPARSE_EMBED_CACHE", str(d / "embed-cache.sqlite"))


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: opt-in scale measurements (PKG-172; skipped unless PP_LEX_SCALE is set)")
