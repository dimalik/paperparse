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

## Design

See `docs/DESIGN.md` for the full system design.
