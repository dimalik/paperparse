"""Prompt for the citations stage's resolve step (DESIGN §10.2, §24; PKG-25).

One text-only call (no image, no thinking) per batch of in-text citation markers that
the citation-syntax rules could not resolve: each marker is shown with its surrounding
sentence, and the model picks the id of the cited reference from a candidate list, or
null. The answer contains ids only, never text.

Generic wording; the example is invented, nothing is taken from a benchmark paper (§28.8).
"""

from __future__ import annotations

__all__ = ["VERSION", "SYSTEM", "CONTEXT_CHARS", "RAW_CHARS", "build_messages", "schema",
           "max_tokens"]

VERSION = "citations/v1"
CONTEXT_CHARS = 200  # characters of surrounding block text shown per marker
RAW_CHARS = 120  # characters of a reference's raw text shown per candidate

SYSTEM = """\
You link in-text citation markers of a scientific document to its bibliography.
You get a list of markers, each as: marker id, the marker text in quotes, and the text
around it. You also get candidate bibliography entries, each as: entry id and the start
of the entry.

Rules:
1. For each marker, choose the id of the entry that the marker cites, judged by author
   names and year.
2. If no candidate clearly matches, or the marker is not a citation at all (for example a
   name of a dataset, a benchmark or an event followed by a year), answer null.
3. Use only the given ids. Answer every marker once. Do not return any text.

Output: a JSON object. Invented example:
{"links":[{"mention":"m1","ref":"ref-007"},{"mention":"m2","ref":null}]}"""


def _one_line(s: str) -> str:
    return " ".join(s.split())


def build_messages(mentions: list[tuple[str, str, str]],
                   candidates: list[tuple[str, str]]) -> list[dict]:
    """`mentions` = (mention id, marker text, surrounding text);
    `candidates` = (reference id, reference raw text)."""
    rows = [f'{mid} "{_one_line(marker)}" context: {_one_line(ctx)[:CONTEXT_CHARS]}'
            for mid, marker, ctx in mentions]
    cands = [f"{rid} {_one_line(raw)[:RAW_CHARS]}" for rid, raw in candidates]
    body = ("Markers:\n" + "\n".join(rows) + "\n\nCandidate entries:\n" + "\n".join(cands))
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": body}]


def schema(mention_ids: list[str], ref_ids: list[str]) -> dict:
    """`{"links": [{"mention": enum(mention_ids), "ref": enum(ref_ids) | null}]}`."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["links"],
        "properties": {
            "links": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["mention", "ref"],
                    "properties": {
                        "mention": {"type": "string",
                                    "enum": list(dict.fromkeys(mention_ids))},
                        "ref": {"anyOf": [
                            {"type": "string", "enum": list(dict.fromkeys(ref_ids))},
                            {"type": "null"}]},
                    },
                },
            },
        },
    }


def max_tokens(n_mentions: int) -> int:
    return 100 + 14 * n_mentions
