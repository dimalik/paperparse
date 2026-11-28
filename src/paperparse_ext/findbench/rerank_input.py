"""Reranker-input experiment (design §4.1): the same reranker fed three input forms.

``plain`` sends what ``search()`` builds (``title › section path`` line, then body); ``labelled``
rewrites the header as ``Title:`` / ``Section:`` lines; ``alex`` wraps the query in alexandria's
chat template and appends its binary-relevance instruction to the labelled document.
"""

from __future__ import annotations

from typing import Sequence

__all__ = ["InputFormReranker", "FORMS", "QUERY_PREFIX", "DOCUMENT_SUFFIX", "DOC_LIMIT", "split_doc",
           "labelled_doc"]

FORMS = ("plain", "labelled", "alex")
SEP = " › "
DOC_LIMIT = 2000  # corpus.rerank.DOC_CHARS: OpenRouterReranker cuts each document there

# Copied verbatim from alexandria/src/alexandria/tools/paper_retrieval/rerank.py (not imported).
_QUERY_PREFIX = """<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
query: {query}
document:"""

_DOCUMENT_SUFFIX = """

You are a search relevance expert who evaluates how well documents match search queries. For each query-document pair, carefully analyze the semantic relationship between them, then provide your binary relevance judgment (0 for not relevant, 1 for relevant).
Relevance:<|im_end|>
<|im_start|>assistant"""

QUERY_PREFIX = _QUERY_PREFIX
DOCUMENT_SUFFIX = _DOCUMENT_SUFFIX


def split_doc(doc: str) -> tuple[str, str, str]:
    """``(title, section, body)``; a document without a newline is body only."""
    if "\n" not in doc:
        return "", "", doc
    head, body = doc.split("\n", 1)
    parts = head.split(SEP)
    return parts[0], SEP.join(parts[1:]), body


def labelled_doc(doc: str) -> str:
    title, section, body = split_doc(doc)
    if "\n" not in doc:
        return body
    return f"Title: {title}\n" + (f"Section: {section}\n" if section else "") + body


class InputFormReranker:
    """Wraps a reranker (``model_id``, ``rerank(query, docs) -> [score]``) and rewrites its inputs."""

    def __init__(self, inner, form: str = "plain"):
        if form not in FORMS:
            raise ValueError(f"unknown input form {form!r}; expected one of {FORMS}")
        self.inner = inner
        self.form = form

    @property
    def model_id(self) -> str:
        return self.inner.model_id

    def transform(self, query: str, docs: Sequence[str], doc_chars: int | None = None) -> tuple[str, list[str]]:
        if self.form == "plain":
            return query, list(docs)
        lab = [labelled_doc(d) for d in docs]
        if self.form == "labelled":
            return query, lab
        q = _QUERY_PREFIX.format(query=" ".join(query.split()))
        cut = (doc_chars or DOC_LIMIT) - len(_DOCUMENT_SUFFIX)  # PKG-179: the call's cut, suffix included
        return q, [d[:cut] + _DOCUMENT_SUFFIX for d in lab]

    def rerank(self, query: str, docs: Sequence[str], **kw) -> list[float]:
        q, d = self.transform(query, docs, kw.get("doc_chars"))
        return list(self.inner.rerank(q, d, **kw))  # PKG-179: doc_chars= is forwarded to the inner reranker
