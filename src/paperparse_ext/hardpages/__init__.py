"""Flag hard pages/regions of a parsed document and persist their artefacts (design §4.2–4.3).

A post-pass over a finished Document and its PDF: no LLM call, no network, and the
document is never modified.
"""

from .artifacts import (
    ItemArtifact, Manifest, PageArtifact, is_stale, load_manifest, paper_dir, write_artifacts,
)
from .config import HardPageConfig
from .flag import flag
from .signals import FlagItem, Reason

__all__ = [
    "HardPageConfig", "Reason", "FlagItem", "flag",
    "PageArtifact", "ItemArtifact", "Manifest",
    "write_artifacts", "load_manifest", "is_stale", "paper_dir",
]
