# paperparse

Hybrid academic-paper PDF parser. The PDF text layer is the only source of
characters; a local vision-language model (llama.cpp, OpenAI-compatible server
at `localhost:9931`) supplies roles, reading order, table structure, bounding
boxes and math LaTeX by ID. Output is one typed JSON `Document`.

## Install

    uv pip install --python .venv/bin/python -e ".[dev]"

## Tests

Unit tests (no LLM server, no network):

    .venv/bin/python -m pytest -q

Integration tests (need the LLM server at localhost:9931):

    .venv/bin/python -m pytest -q -m integration

Extension tests (`src/paperparse_ext`: retrieval store, hard pages, escalation, inline-math
proposer) live in `tests_ext/`, which a plain `pytest` does not collect (`testpaths` is
`tests`). Run them explicitly:

    .venv/bin/python -m pytest -q tests_ext

The one PostgreSQL test runs only with `PAPERPARSE_TEST_DSN` set and `psycopg` installed
(`uv pip install --python .venv/bin/python -e ".[store]"`); otherwise it is skipped.

## Inline-math proposals

The stage `inline_math` is on by default (`inline_math.source: proposal`,
`proposal_model: chandra-2`). It never calls an OCR model: it reads page transcripts written
beforehand by a pre-pass outside this repo (Chandra OCR 2 run on the page images with the
pipeline's VLM stopped), converted with

    .venv/bin/python -m paperparse_ext.proposer.convert --card <card.yaml> --out cache/proposals \
        --doc <raw_dir> <pdf>

into `<proposal_dir>/<pdf sha256>/<model>/`. `proposal_dir` defaults to `cache/proposals`,
**relative to the working directory** and git-ignored. The same config hash therefore gives
documents with or without inline LaTeX depending on what that directory holds; a PDF without
proposals parses as before (one `inline_math_no_proposal` info diagnostic). Documents that
carry model LaTeX name the model and its licence in `pipeline.inline_math`, and their
Markdown ends with a credit line. See `docs/DESIGN.md` §35 and `docs/TUNING.md` §7.

## Design

See `docs/DESIGN.md` for the full system design.
