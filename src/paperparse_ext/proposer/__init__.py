"""Inline-math proposals (PKG-116): native OCR-model page output -> proposal records.

A proposal record is `<proposal_dir>/<pdf sha256>/<model key>/pNNNN.json` =
``{"model", "revision", "page", "elements": [{"cat", "text"}]}`` with inline math in `text`
as ``$...$``, plus one `manifest.json` per PDF and model (model, display_name, source,
revision, license_name, license_url, license_sha256). The pipeline stage `inline_math`
reads them from disk only; it never calls a model.
"""

from paperparse_ext.proposer.convert import MANIFEST_FIELDS, convert_document, manifest_from_card

__all__ = ["MANIFEST_FIELDS", "convert_document", "manifest_from_card"]
