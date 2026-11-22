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
