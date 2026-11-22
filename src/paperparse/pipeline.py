"""Stage orchestration (DESIGN §2, §15).

`STAGES` fixes the stage order. Each stage module exposes `NAME` and
`run(ctx: ParseContext) -> None`; later packages replace only their own stage file.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Literal

import paperparse
from paperparse import textnorm
from paperparse.config import Config
from paperparse.context import ParseContext
from paperparse.llm import FakeLLM, LLMCache, LLMClient
from paperparse.llm.concurrency import RENDER_MEMO
from paperparse.model import Document, Page, PipelineInfo, SourceInfo
from paperparse.stages import (
    citations,
    equations,
    extract,
    figures,
    flow,
    footnotes,
    inline_math,
    insights,
    metadata,
    page_layout,
    references,
    rule_roles,
    segment,
    tables,
    verify,
)

__all__ = ["STAGES", "UNSKIPPABLE", "build_llm", "parse"]

STAGES: list[tuple[str, ModuleType]] = [
    ("extract", extract),
    ("segment", segment),
    ("rule_roles", rule_roles),
    ("page_layout", page_layout),
    ("figures", figures),
    ("tables", tables),
    ("equations", equations),
    ("footnotes", footnotes),
    ("flow", flow),
    ("references", references),
    ("citations", citations),
    ("metadata", metadata),
    ("insights", insights),
    ("inline_math", inline_math),  # PKG-116: after every LLM stage, so none reads its output
    ("verify", verify),
]

UNSKIPPABLE = frozenset({"extract", "segment", "flow"})

Progress = Callable[[str, float, str], None]


def build_llm(config: Config) -> tuple[LLMClient | None, str | None]:
    """(client, reason): reason is None, or "llm_unavailable" when the server does not answer.

    LLM disabled -> (None, None). Server down -> the client is still returned (with the
    reason) unless `cache_mode == "off"`, so cached answers keep being served; a cache miss
    then raises `LLMUnavailable` from the client and the stage falls back. A "ro" cache
    never talks to the server, so it is not pinged.
    """
    if not config.use_llm:
        return None, None
    c = config.llm
    if c.provider == "openrouter":
        client = LLMClient.from_config(c, LLMCache(c.cache_dir, c.cache_mode))
    else:
        client = LLMClient(c.base_url, c.model_tag, LLMCache(c.cache_dir, c.cache_mode),
                           max_concurrency=c.max_concurrency, context_size=c.context_size)
    if c.cache_mode == "ro" or client.ping():
        return client, None
    if c.cache_mode == "off":
        return None, "llm_unavailable"
    return client, "llm_unavailable"


def _new_document(ctx: ParseContext) -> Document:
    atoms = ctx.atoms
    assert atoms is not None
    source = SourceInfo(
        path=str(atoms.path),
        sha256=atoms.sha256,
        n_pages=len(atoms.pages),
        pdf_metadata={str(k): str(v) for k, v in (atoms.pdf_metadata or {}).items()
                      if v is not None},
        has_text_layer=any(p.text_layer == "native" for p in atoms.pages),
    )
    pipeline = PipelineInfo(version=paperparse.__version__, model_tag=None,
                            config_hash=ctx.config.config_hash(), prompt_versions={},
                            stage_methods={}, llm_stats={})
    doc = Document.empty(source, pipeline)
    doc.pages = [Page(index=p.index, width=p.width, height=p.height, rotation=p.rotation,
                      text_layer=p.text_layer, zones=[], layout_source="rules")
                 for p in atoms.pages]
    return doc


def parse(pdf_path: str | Path, config: Config | None = None,
          llm: LLMClient | FakeLLM | None | Literal["auto"] = "auto",
          progress: Progress | None = None, *,
          on_client: Callable[[LLMClient | FakeLLM], None] | None = None) -> Document:
    """Parse `pdf_path` into a Document by running `STAGES` in order.

    A given client is used as is (its stats become `pipeline.llm_stats`). With
    ``llm="auto"`` a client is built from `config` (`build_llm`); `on_client`, when
    given, receives the client actually used (the bench runner reads its
    ``unconsumed`` prefetch stats, which never enter the document). After every stage,
    prefetched calls the stage did not consume are discarded."""
    config = config or Config()
    skip = set(config.stages.skip)
    bad = sorted(skip & UNSKIPPABLE)
    if bad:
        raise ValueError(f"stages cannot be skipped: {', '.join(bad)}")

    reason: str | None = None
    if isinstance(llm, str):
        if llm != "auto":
            raise ValueError(f"llm must be a client, None or 'auto', not {llm!r}")
        client, reason = build_llm(config)
    else:
        client = llm

    if client is not None and on_client is not None:
        on_client(client)
    discard = getattr(client, "discard_prefetched", None)

    ctx = ParseContext(pdf_path=Path(pdf_path), config=config, llm=client)
    if reason is not None:
        ctx.diag("warn", "llm_unavailable",
                 f"LLM server at {config.llm.base_url} is not reachable; "
                 + ("serving cached answers, rule fallbacks on cache misses"
                    if client is not None else "using rule fallbacks"),
                 stage="pipeline")

    for name, mod in STAGES:
        if name in skip:
            ctx.stage_methods[name] = "skipped"
            if progress is not None:
                progress(name, 0.0, "skipped")
            continue
        t0 = time.perf_counter()
        try:
            mod.run(ctx)
        except Exception as exc:
            if name == "extract":
                raise
            ctx.diag("error", "stage_crashed", f"{name}: {exc!r}", stage=name)
            ctx.stage_methods[name] = "crashed"
        finally:
            if discard is not None:
                discard()
            if ctx.scratch:
                ctx.scratch.pop(RENDER_MEMO, None)
        secs = time.perf_counter() - t0
        if name == "extract":
            assert ctx.atoms is not None
            ctx.lexicon = textnorm.build_lexicon(
                ln.text for p in ctx.atoms.pages for ln in p.lines)
            ctx.doc = _new_document(ctx)
        if progress is not None:
            progress(name, secs, ctx.stage_methods.get(name, ""))

    doc = ctx.doc
    assert doc is not None
    doc.pipeline = PipelineInfo(
        version=paperparse.__version__,
        model_tag=config.llm.effective_model_tag() if client is not None else None,
        config_hash=config.config_hash(),
        prompt_versions=dict(ctx.prompt_versions),
        stage_methods=dict(ctx.stage_methods),
        llm_stats=dict(client.stats) if client is not None else {},
        inline_math=doc.pipeline.inline_math,
    )
    return doc
