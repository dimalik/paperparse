"""Thresholds and rendering settings of the hard-page flagger (design §4.2, §4.3)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml
from pydantic import BaseModel

__all__ = ["HardPageConfig"]


class HardPageConfig(BaseModel, extra="forbid"):
    eq_min_score: float = 0.6              # mirrors equations.min_validation
    tbl_max_ungrounded_frac: float = 0.05  # mirrors 1 - tables.agree_frac
    eq_dense_count: int = 8                # equations on one page
    tbl_dense_cells: int = 150             # table cells on one page
    eq_diag_codes: list[str] = ["equation_latex_failed", "equation_unvalidated"]
    page_diag_codes: list[str] = ["page_layout_fallback", "tables_failed",
                                  "table_invalid", "table_missing"]
    high_xref_count: int = 2
    page_dpi: int = 200
    page_max_side_px: int = 2576
    crop_dpi: int = 300
    crop_pad_pt: float = 12.0
    crop_max_side_px: int = 2576

    @classmethod
    def load(cls, path: str | Path | None) -> "HardPageConfig":
        """Load from a YAML mapping; ``None`` (or an empty file) gives the defaults."""
        if path is None:
            return cls()
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a YAML mapping, got {type(data).__name__}")
        return cls.model_validate(data)

    def config_hash(self) -> str:
        """First 12 hex digits of sha256 over the canonical JSON dump."""
        canon = json.dumps(self.model_dump(mode="json"), sort_keys=True,
                           separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:12]
