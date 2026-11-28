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


@pytest.fixture(autouse=True)
def _corpus_offline(monkeypatch, tmp_path_factory):
    """Corpus tests never see the real OpenRouter key, ledger or embedding cache."""
    import paperparse_ext.corpus.embed as embed_mod
    d = tmp_path_factory.mktemp("corpus-offline")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    for k in ("OPENAI_API_KEY", "GEMINI_API_KEY", "OPENAI_BASE_URL", "GEMINI_BASE_URL"):  # PKG-191 batch providers
        monkeypatch.delenv(k, raising=False)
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
