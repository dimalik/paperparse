"""Embedder registry: every embedding model is one ``ModelSpec`` (design §4.1, PKG-173).

A *model id* is ``<base>`` or ``<base>@<dims>``: ``<base>`` names a registry entry, ``@<dims>``
stores the vectors at a smaller (Matryoshka) width. ``spec(model_id)`` resolves an id to a spec with
``dims`` set; an id that is not in the registry falls back to today's behaviour (a hosted
OpenRouter model, raw query text, today's character cut and the conservative unknown price).

Fields: ``provider`` is ``local`` (an OpenAI-compatible endpoint we serve, vLLM or llama.cpp; no
key, $0) or ``openrouter`` (hosted, paid, comparison arms only). ``api_model`` is the ``model``
string sent in the request body (for local servers the served model name). ``native_dim`` is the
model's own width, ``dims`` the stored width (``None`` = native, for the default model: no
``dimensions`` parameter). ``query_templates`` maps a template name to a format string with
``{q}`` (and, for ``per_target``, ``{task}`` chosen by target); ``query_template`` is the default
name. Documents use ``doc_template`` (``{d}``; plain for every model here). ``max_tokens`` is the
input limit used as the endpoint's truncation parameter (local) or, times 3 and never above
today's 16 000, as a character cut (hosted). ``send_dimensions``: the endpoint truncates when
asked (OpenAI); otherwise a wider response is cut and re-normalised here.

Model facts were checked on the model cards on 2026-11-27 (Qwen3-Embedding: last-token pooling,
MRL support, instruction-aware queries ``Instruct: {task}\\nQuery:{q}`` (no space, as the card's code
and ``config_sentence_transformers.json``), documents plain, EOS appended by the tokenizer,
widths 1024 / 2560 / 4096, 32k context; OpenAI text-embedding-3: ``dimensions``, 8 191 tokens;
gemini-embedding-001: 2 048 tokens, 3072 / 1536 / 768).

PKG-20261128-191 (hosted comparison arms, cheaply): ``direct_provider`` (``openai`` | ``gemini`` | None) and
``direct_model`` name the provider's own API (batch processing at half price, ``corpus/batch_embed.py``, and its
direct interactive endpoint for query vectors and the parity check); ``batch_price_per_token`` is the batch price
and ``price_checked`` says when and where the prices were last checked. ``doc_task_type`` / ``query_task_type``
(Gemini: ``RETRIEVAL_DOCUMENT`` / ``RETRIEVAL_QUERY``) change the vectors: the document task type is hashed with the
arm (``stage_embed.HASHED_SPEC_FIELDS``; left out when ``None``, so arms without one keep their input hash) and is
part of the embedding cache's id (``cache_id``); the query task type is part of the query vectors' model tag
(``findbench.run._model_tag``): a vector made without the task type
(e.g. through OpenRouter, which has no task-type field) is never reused for the arm. OpenRouter cannot send a task
type, so an arm with one runs only through its direct provider.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

__all__ = ["ModelSpec", "MODELS", "ARMS", "LOCAL_ARMS", "HOSTED_ARMS", "DEFAULT_MODEL_ID", "spec", "split_id",
           "QUERY_TEMPLATE_NAMES", "UNKNOWN_PRICE", "DEFAULT_MAX_CHARS", "TARGET_TASKS", "PRICES_CHECKED",
           "DIRECT_PROVIDERS"]

UNKNOWN_PRICE = 0.20e-6           # conservative worst case for a model not in the registry (as before)
DEFAULT_MAX_CHARS = 16_000        # today's character cut for hosted inputs
DEFAULT_MODEL_ID = "openai/text-embedding-3-small"
DIRECT_PROVIDERS = ("openai", "gemini")
# Standard and batch prices of the direct providers (per input token). Checked 2026-11-28 against the providers'
# pricing pages as quoted by the PKG-191 research report (OpenAI embeddings: 3-small $0.02 / batch $0.01 per M,
# 3-large $0.13 / batch $0.065 per M; Gemini API: gemini-embedding-001 $0.15 / batch $0.075 per M) [re-check before
# a paid run; the stage logs the price it books with].
PRICES_CHECKED = "2026-11-28 (provider pricing pages, as quoted by the PKG-191 research report)"

# Qwen3-Embedding instruction tasks (one sentence each; ``{q}`` is the query)
PAPER_TASK = ("Given a question about scientific papers, retrieve passages from scientific papers "
              "that answer it")
GENERIC_TASK = "Given a web search query, retrieve relevant passages that answer the query"  # Qwen's default
NEMO_TASK = ("Given a research topic, retrieve academic papers that are conceptually related, including "
             "method, benchmark, dataset, failure mode, theory, or application overlap.")  # alexandria
TARGET_TASKS = {
    "paper": "Given a research question, retrieve the scientific papers that address it",
    "passage": PAPER_TASK,
    "section": PAPER_TASK,
    "table": "Given a question about experimental results, retrieve the tables of scientific papers that report them",
    "figure": "Given a question about scientific papers, retrieve the figures that show the answer",
    "equation": "Given a question about a formula, retrieve the equations of scientific papers that define it",
}
QUERY_TEMPLATE_NAMES = ("none", "paper", "paper_sp", "generic", "nemo", "per_target")


def _instruct(task: str, sep: str = "") -> str:
    """The model card's form ``Instruct: {task}\\nQuery:{q}``; ``sep=" "`` only for the sweep variant."""
    return "Instruct: " + task + "\nQuery:" + sep + "{q}"


QWEN3_QUERY_TEMPLATES = {
    "none": "{q}",
    "paper": _instruct(PAPER_TASK),
    "paper_sp": _instruct(PAPER_TASK, " "),  # sweep variant S-Q: a space after "Query:" (alexandria's form)
    "generic": _instruct(GENERIC_TASK),
    "nemo": _instruct(NEMO_TASK),
    "per_target": "Instruct: {task}\nQuery:{q}",
}
PLAIN_QUERY_TEMPLATES = {"none": "{q}"}


@dataclass(frozen=True)
class ModelSpec:
    name: str                       # the base model id (registry key)
    provider: str                   # "local" | "openrouter"
    api_model: str                  # ``model`` in the request body
    native_dim: int | None
    dims: int | None = None         # stored width; None = native without a ``dimensions`` parameter
    query_template: str = "none"    # default template name
    query_templates: dict = field(default_factory=lambda: dict(PLAIN_QUERY_TEMPLATES))
    doc_template: str = "{d}"
    max_tokens: int = 8191
    price_per_token: float = UNKNOWN_PRICE
    serve_profile: str | None = None
    hosted_fallback: str | None = None
    send_dimensions: bool = True    # the endpoint honours ``dimensions``
    note: str = ""
    known: bool = True              # False: not in the registry (today's fallback)
    direct_provider: str | None = None   # "openai" | "gemini": the provider's own API (batch, direct interactive)
    direct_model: str | None = None      # the model name at that provider
    batch_price_per_token: float | None = None
    price_checked: str = ""
    doc_task_type: str | None = None     # gemini: RETRIEVAL_DOCUMENT (hashed with the arm)
    query_task_type: str | None = None   # gemini: RETRIEVAL_QUERY (hashed with the arm)

    @property
    def model_id(self) -> str:
        """``<name>`` or ``<name>@<dims>`` (dims given and different from the native width)."""
        return f"{self.name}@{self.dims}" if self.dims and self.dims != self.native_dim_for_id else self.name

    @property
    def native_dim_for_id(self) -> int | None:
        # local arms are stored at native width under the bare name; hosted ids keep today's form
        # (``@dims`` whenever dims are set), so the default model's id is unchanged
        return self.native_dim if self.provider == "local" else None

    @property
    def local(self) -> bool:
        return self.provider == "local"

    @property
    def cache_id(self) -> str:
        """The embedding cache's model id: ``model_id``, plus ``#<doc task type>`` when the arm has one (vectors
        made without the task type are never reused for it)."""
        return self.model_id + (f"#{self.doc_task_type}" if self.doc_task_type else "")

    @property
    def openrouter_ok(self) -> bool:
        """OpenRouter can make this arm's vectors (it has no task-type field)."""
        return self.provider == "openrouter" and not self.doc_task_type and not self.query_task_type

    @property
    def out_dim(self) -> int | None:
        return self.dims or self.native_dim

    @property
    def max_chars(self) -> int:
        """Character cut for hosted inputs: ``max_tokens × 3``, never above today's 16 000."""
        return min(self.max_tokens * 3, DEFAULT_MAX_CHARS)

    def query_text(self, q: str, template: str | None = None, target: str | None = None) -> str:
        name = template or self.query_template
        if name not in self.query_templates:
            raise ValueError(f"model {self.name} has no query template {name!r}; "
                             f"known: {sorted(self.query_templates)}")
        t = self.query_templates[name]
        if "{task}" in t:
            t = t.replace("{task}", TARGET_TASKS.get(target or "passage", PAPER_TASK))
        return t.replace("{q}", q)

    def doc_text(self, d: str) -> str:
        return self.doc_template.replace("{d}", d)


def _qwen3(size: str, native: int, profile: str, fallback: str | None, note: str) -> ModelSpec:
    return ModelSpec(name=f"qwen3-embedding-{size}", provider="local", api_model=f"Qwen/Qwen3-Embedding-{size.upper()}",
                     native_dim=native, query_template="paper", query_templates=dict(QWEN3_QUERY_TEMPLATES),
                     max_tokens=8192, price_per_token=0.0, serve_profile=profile,
                     hosted_fallback=fallback, send_dimensions=False,
                     note=f"Apache-2.0; last-token pooling; MRL; 32k context, served at 8 192; {note}")


def _qwen3_hosted(size: str, native: int, price: float, ctx: int) -> ModelSpec:
    return ModelSpec(name=f"qwen/qwen3-embedding-{size}", provider="openrouter",
                     api_model=f"qwen/qwen3-embedding-{size}", native_dim=native, query_template="paper",
                     query_templates=dict(QWEN3_QUERY_TEMPLATES), max_tokens=ctx, price_per_token=price,
                     send_dimensions=False,
                     note="query-time hosted fallback of the local arm (same weights; parity checked by PKG-184)")


MODELS: dict[str, ModelSpec] = {
    # today's default: hosted 3-small at native 1536, raw texts, 16 000-character cut
    "openai/text-embedding-3-small": ModelSpec(
        name="openai/text-embedding-3-small", provider="openrouter", api_model="openai/text-embedding-3-small",
        native_dim=1536, max_tokens=8191, price_per_token=0.02e-6,
        direct_provider="openai", direct_model="text-embedding-3-small", batch_price_per_token=0.01e-6,
        price_checked=PRICES_CHECKED,
        note="today's default (2026-11-24 choice); comparison arm E-H1 at @1024"),
    "openai/text-embedding-3-large": ModelSpec(
        name="openai/text-embedding-3-large", provider="openrouter", api_model="openai/text-embedding-3-large",
        native_dim=3072, max_tokens=8191, price_per_token=0.13e-6, note="comparison arm E-H3 at @1024",
        direct_provider="openai", direct_model="text-embedding-3-large", batch_price_per_token=0.065e-6,
        price_checked=PRICES_CHECKED),
    "google/gemini-embedding-001": ModelSpec(
        name="google/gemini-embedding-001", provider="openrouter", api_model="google/gemini-embedding-001",
        native_dim=3072, max_tokens=2048, price_per_token=0.15e-6, send_dimensions=False,
        direct_provider="gemini", direct_model="gemini-embedding-001", batch_price_per_token=0.075e-6,
        price_checked=PRICES_CHECKED, doc_task_type="RETRIEVAL_DOCUMENT", query_task_type="RETRIEVAL_QUERY",
        note="comparison arm E-H2 at @1536; 2 048-token input; 3072/1536/768; truncated here and re-normalised; "
             "task types RETRIEVAL_DOCUMENT / RETRIEVAL_QUERY (PKG-191): direct provider only"),
    "qwen3-embedding-0.6b": _qwen3("0.6b", 1024, "embed-qwen3-0.6b", None, "E-L3, laptop development embedder; "
                                   "not hosted on OpenRouter (2026-11-27): no hosted fallback"),
    "qwen3-embedding-4b": _qwen3("4b", 2560, "embed-qwen3-4b", "qwen/qwen3-embedding-4b", "E-L2"),
    "qwen3-embedding-8b": _qwen3("8b", 4096, "embed-qwen3-8b", "qwen/qwen3-embedding-8b", "E-L1"),
    # OpenRouter embeddings list 2026-11-27: $0.02 / $0.01 per M tokens, 32 768 / 40 960 context
    "qwen/qwen3-embedding-4b": _qwen3_hosted("4b", 2560, 0.02e-6, 8192),
    "qwen/qwen3-embedding-8b": _qwen3_hosted("8b", 4096, 0.01e-6, 8192),
}

LOCAL_ARMS = ("qwen3-embedding-0.6b", "qwen3-embedding-4b", "qwen3-embedding-8b")  # native widths (addendum B)
HOSTED_ARMS = ("openai/text-embedding-3-small@1024", "openai/text-embedding-3-large@1024",
               "google/gemini-embedding-001@1536")
ARMS = LOCAL_ARMS + HOSTED_ARMS


def split_id(model_id: str) -> tuple[str, int | None]:
    """``"a/b@1024"`` → ``("a/b", 1024)``; ``"a/b"`` → ``("a/b", None)``."""
    base, sep, dims = (model_id or "").partition("@")
    if not sep:
        return base, None
    try:
        d = int(dims)
    except ValueError:
        raise ValueError(f"bad model id {model_id!r}: the part after '@' must be a width")
    if d <= 0:
        raise ValueError(f"bad model id {model_id!r}: width must be positive")
    return base, d


def spec(model_id: str, dimensions: int | None = None) -> ModelSpec:
    """The spec for ``model_id`` (``@dims`` or ``dimensions`` sets the stored width). Unknown bases
    get today's hosted behaviour."""
    base, d = split_id(model_id)
    if dimensions is not None and dimensions <= 0:
        raise ValueError(f"bad width {dimensions} for {model_id!r}: must be positive")
    d = dimensions or d
    s = MODELS.get(base)
    if s is None:
        s = ModelSpec(name=base, provider="openrouter", api_model=base, native_dim=None,
                      price_per_token=UNKNOWN_PRICE, known=False, note="not in the registry: today's behaviour")
    if d is not None:
        if s.native_dim and d > s.native_dim:
            raise ValueError(f"{base}: width {d} is above the native {s.native_dim}")
        s = replace(s, dims=d)
    return s
