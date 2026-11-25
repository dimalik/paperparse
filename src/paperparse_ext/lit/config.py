"""Corpus paths of the literature layer and the credentials loader (design §2.1).

Credentials are loaded only here. Their values never appear in ``repr``/``str``, output, logs or
error messages.
"""

from __future__ import annotations

import os
from pathlib import Path

from ..corpus.bundle import corpus_dir, default_corpus

__all__ = ["CATALOG_NAME", "CRED_NAMES", "Credentials", "catalog_path", "corpus_dir", "credentials",
           "default_corpus", "env_file", "log_dir", "pdfs_dir", "quick_dir", "sessions_dir"]

CATALOG_NAME = "catalog.sqlite"
CRED_NAMES = ("S2_API_KEY", "OPENALEX_API_KEY", "UNPAYWALL_EMAIL")
_ALIASES = {"SEMANTIC_SCHOLAR_API_KEY": "S2_API_KEY"}


def catalog_path(corpus: Path) -> Path:
    return Path(corpus) / CATALOG_NAME


def pdfs_dir(corpus: Path) -> Path:
    return Path(corpus) / "pdfs"


def quick_dir(corpus: Path) -> Path:
    return Path(corpus) / "quick"


def sessions_dir(corpus: Path) -> Path:
    return Path(corpus) / "sessions"


def log_dir(corpus: Path) -> Path:
    return Path(corpus) / "log"


def env_file() -> Path:
    p = os.environ.get("PAPERPARSE_LIT_ENV")
    return Path(p).expanduser() if p else Path.home() / ".config/paperparse/literature.env"


class Credentials(dict):
    """A dict of credential values whose ``repr``/``str`` name only the keys that are present."""

    def __repr__(self) -> str:
        return f"Credentials(present={sorted(self)})"

    __str__ = __repr__

    def present(self) -> dict:
        return {n: n in self for n in CRED_NAMES}


def _read_env_file(path: Path) -> dict:
    out: dict = {}
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        name = name.strip()
        if name.startswith("export "):
            name = name[len("export "):].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        name = _ALIASES.get(name, name)
        if name in CRED_NAMES and value and name not in out:
            out[name] = value
    return out


def credentials() -> Credentials:
    """``S2_API_KEY``, ``OPENALEX_API_KEY``, ``UNPAYWALL_EMAIL``: environment first
    (``SEMANTIC_SCHOLAR_API_KEY`` accepted as an alias), else ``NAME=value`` lines of
    ``$PAPERPARSE_LIT_ENV`` or ``~/.config/paperparse/literature.env``. A missing file is not an error."""
    out = Credentials()
    for name in CRED_NAMES:
        v = os.environ.get(name)
        if not v:
            v = next((os.environ[a] for a, n in _ALIASES.items() if n == name and os.environ.get(a)), None)
        if v:
            out[name] = v
    if len(out) < len(CRED_NAMES):
        for name, v in _read_env_file(env_file()).items():
            out.setdefault(name, v)
    return out
