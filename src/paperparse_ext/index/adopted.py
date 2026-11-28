"""The build settings a sweep adoption asks for (PKG-20261128-188, ruling R1): the one reader of
``index.json: sweeps_adopted.values`` for the stages.

``build_settings(cfg)`` → ``{tokenizer, chunking: {max_tokens, overlap}, embedder, text_form, dims, int8, precision,
source: {field: "sweeps_adopted" | "default"}}``: what the build's **default** output is made with. Without
``sweeps_adopted`` (or with today's values) every field is today's default: tokenizer ``unicode61 remove_diacritics
2``, chunking 400 / 0.0, the first ``embedders`` entry, text form ``hdr``, native width (``dims`` None), float16
(``int8`` False). The ``info`` keys of ``index.json`` (``vector_form``, ``text_form``, …) are never read here.

Rules: ``dims`` equal to the model's native width, ``"native"`` or null resolve to None (no cut, as
``findbench.sweep.make_variant``); ``precision: binary`` is the sign-bit first stage on float vectors, so it derives
nothing (``int8`` False; ruling R4). A bad value raises ``ValueError`` naming the key. Pure: no file is read (the
model registry and the tokenizer list are code).

``vector_set(cfg)``: the adopted set's directory name, ``<slug>[~form][@dims][.i8]`` (the rule of
``findbench.run.vector_set_of`` and of ``corpus.cli._release_defaults``; a test keeps the three equal);
``source_set(cfg)``: the embedded set it derives from (``stage_embed.vector_dir_name(model, text_form)``);
``derived(cfg)``: whether the adopted form is a derived set (a width cut or int8).
"""

from __future__ import annotations

__all__ = ["build_settings", "vector_set", "source_set", "derived", "set_name", "DEFAULT_CHUNKING", "PRECISIONS"]

DEFAULT_CHUNKING = {"max_tokens": 400, "overlap": 0.0}
PRECISIONS = ("float16", "int8", "binary")


def _values(cfg: dict) -> dict:
    sa = (cfg or {}).get("sweeps_adopted")
    if sa is None:
        return {}
    if not isinstance(sa, dict):
        raise ValueError("sweeps_adopted must be a JSON object")
    vals = sa.get("values") or {}
    if not isinstance(vals, dict):
        raise ValueError("sweeps_adopted.values must be a JSON object")
    return vals


def _slug(model_id: str) -> str:
    # the rule of ``corpus.vectors.slug`` / ``index.refvec.slug`` (no NumPy here)
    return model_id.replace("/", "--").replace(":", "_")


def set_name(model_id: str, text_form: str = "hdr", dims: int | None = None, int8: bool = False,
             variant: str | None = None) -> str:
    """``<slug>[~form][+variant][@dims][.i8]``."""
    name = _slug(model_id)
    if text_form and text_form != "hdr":
        name += f"~{text_form}"
    if variant:
        name += f"+{variant}"
    if dims:
        name += f"@{int(dims)}"
    if int8:
        name += ".i8"
    return name


def build_settings(cfg: dict) -> dict:
    """The effective build settings (module notes). ValueError names the key of a bad value."""
    from ..corpus import chunker, models
    from ..corpus.ftsplan import DEFAULT_TOKENIZER, TOKENIZERS
    from .config import TEXT_FORMS
    vals = _values(cfg)
    src = {}

    def source(*keys):
        return "sweeps_adopted" if any(k in vals for k in keys) else "default"

    tok = vals.get("tokenizer")
    if tok is None:
        tok = DEFAULT_TOKENIZER
    if tok not in TOKENIZERS:
        raise ValueError(f"sweeps_adopted.values.tokenizer {tok!r} is not one of {list(TOKENIZERS)}")
    src["tokenizer"] = source("tokenizer")

    mt = vals.get("chunk.max_tokens", DEFAULT_CHUNKING["max_tokens"])
    ov = vals.get("chunk.overlap", DEFAULT_CHUNKING["overlap"])
    if isinstance(mt, bool) or not isinstance(mt, int):
        raise ValueError(f"sweeps_adopted.values.chunk.max_tokens must be an integer, not {mt!r}")
    try:
        ck = chunker.ChunkConfig.from_dict({"max_tokens": mt, "overlap": ov})
    except (TypeError, ValueError) as e:
        key = "chunk.overlap" if "overlap" in str(e) else "chunk.max_tokens"
        raise ValueError(f"sweeps_adopted.values.{key}: {e}") from None
    src["chunking"] = source("chunk.max_tokens", "chunk.overlap")

    emb = vals.get("embedder")
    src["embedder"] = "sweeps_adopted" if emb else "default"
    if not emb:
        lst = (cfg or {}).get("embedders") or []
        emb = lst[0] if lst and isinstance(lst[0], str) else None
    native = None
    if emb:
        try:
            sp = models.spec(emb)
        except ValueError as e:
            raise ValueError(f"sweeps_adopted.values.embedder: {e}") from None
        if vals.get("embedder") and not sp.known:
            raise ValueError(f"sweeps_adopted.values.embedder {emb!r} is not in the model registry")
        emb = sp.model_id
        native = sp.native_dim

    form = vals.get("text_form")
    if form is None:
        form = "hdr"
    if form not in TEXT_FORMS:
        raise ValueError(f"sweeps_adopted.values.text_form {form!r} is not one of {list(TEXT_FORMS)}")
    src["text_form"] = source("text_form")

    dims = vals.get("dims")
    if dims in (None, "native"):
        dims = None
    elif isinstance(dims, bool) or not isinstance(dims, int) or dims <= 0:
        raise ValueError(f"sweeps_adopted.values.dims must be a positive integer, \"native\" or null, not {dims!r}")
    elif native and dims > native:
        raise ValueError(f"sweeps_adopted.values.dims {dims} is above the native width {native} of {emb}")
    elif native and dims == native:
        dims = None
    src["dims"] = source("dims")

    prec = vals.get("precision")
    if prec is None:
        prec = "float16"
    if prec not in PRECISIONS:
        raise ValueError(f"sweeps_adopted.values.precision {prec!r} is not one of {list(PRECISIONS)}")
    src["precision"] = source("precision")
    return {"tokenizer": tok, "chunking": {"max_tokens": ck.max_tokens, "overlap": ck.overlap}, "embedder": emb,
            "text_form": form, "dims": dims, "int8": prec == "int8", "precision": prec, "source": src}


def derived(cfg: dict) -> bool:
    s = build_settings(cfg)
    return bool(s["embedder"]) and bool(s["dims"] or s["int8"])


def vector_set(cfg: dict) -> str | None:
    """The adopted vector set's directory name (None without an embedder)."""
    s = build_settings(cfg)
    if not s["embedder"]:
        return None
    return set_name(s["embedder"], s["text_form"], s["dims"], s["int8"])


def source_set(cfg: dict) -> str | None:
    """The embedded set the adopted set is (or derives from)."""
    s = build_settings(cfg)
    if not s["embedder"]:
        return None
    return set_name(s["embedder"], s["text_form"])
