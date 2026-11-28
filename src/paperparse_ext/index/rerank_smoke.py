"""Fixed-pair smoke of a rerank serve profile (design §5.3, PKG-179).

``serve/rerank-smoke.json`` holds 6 (query, relevant document, irrelevant document) triples made of
public arXiv abstracts. ``smoke`` sends each triple's two documents through ``EndpointReranker`` to the
profile's running endpoints: the relevant document must score above the irrelevant one in 6 of 6. When
the file holds ``reference`` scores for the model (made by ``make_reference``: the model card's
transformers code on the weights at the profile's revision, CPU, float32, one pair per forward pass —
an implementation independent of vLLM), every served score must also be within ``max_abs_diff`` of its
reference, and — for probabilities, where a wrong prompt hides near 0 and 1 — its logit
``log(p / (1 - p))`` within ``max_logit_diff`` of the stored reference logit (yes − no, made with the scores;
``make_reference`` refuses a reference that rounds to 0 or 1); a served 0 or 1 (or a value outside [0, 1]) against an interior
reference fails. Fail closed (addendum, C-rules PKG-179): a model whose reference ``make_reference`` can
produce (``reference_supported``: the Qwen3-Rerankers) and that has none in the file fails with
``no_reference`` (exit 2: run ``--make-reference --weights DIR`` first); only a model without a reference
implementation (Nemotron) is checked by order alone, and the result says so (``check: "order-only"``).
A failure is exit 5 in ``paperparse-index rerank-smoke``: do not run the bench step of that arm.

The file is ``serve/rerank-smoke.json`` of this checkout, or ``$PAPERPARSE_RERANK_SMOKE`` (tests).
No wall-clock value is written into it.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

from .layout import repo_root, write_text_atomic

__all__ = ["SMOKE_ENV", "smoke_path", "load_smoke", "rerank_profile", "smoke", "make_reference", "SmokeError",
           "reference_supported",
           "QWEN3_PREFIX", "QWEN3_SUFFIX", "QWEN3_DEFAULT_INSTRUCTION"]

SMOKE_ENV = "PAPERPARSE_RERANK_SMOKE"
SCHEMA = "paperparse-rerank-smoke/1"

# The model card of Qwen/Qwen3-Reranker-* ("Using Transformers"), verbatim.
QWEN3_PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
                "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
QWEN3_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
QWEN3_DEFAULT_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
QWEN3_MAX_LENGTH = 8192


class SmokeError(RuntimeError):
    def __init__(self, message: str, code: str = "smoke"):
        super().__init__(message)
        self.code = code


def smoke_path() -> Path:
    env = os.environ.get(SMOKE_ENV)
    return Path(env) if env else repo_root() / "serve" / "rerank-smoke.json"


def load_smoke(path: Path | None = None) -> dict:
    p = path or smoke_path()
    d = json.loads(Path(p).read_text(encoding="utf-8"))
    if d.get("schema") != SCHEMA or not isinstance(d.get("triples"), list) or not d["triples"]:
        raise SmokeError(f"{p} is not a {SCHEMA} file", "bad_smoke_file")
    return d


def rerank_profile(name: str) -> dict:
    """The serve profile ``name`` of ``serve/profiles.json``; it must have role ``rerank``."""
    prof = json.loads((repo_root() / "serve" / "profiles.json").read_text(encoding="utf-8"))["profiles"]
    p = prof.get(name)
    if p is None:
        raise SmokeError(f"unknown serve profile {name!r}", "usage")
    if p.get("role") != "rerank":
        raise SmokeError(f"serve profile {name!r} has role {p.get('role')!r}, not rerank", "usage")
    return p


def reference_supported(model_id: str) -> bool:
    """``make_reference`` can produce reference scores for this model (the Qwen3-Reranker model card)."""
    from ..corpus.rerank import RERANK_MODELS
    spec = RERANK_MODELS.get(model_id)
    return spec is not None and spec.hf_id.startswith("Qwen/Qwen3-Reranker")


def smoke(reranker, data: dict, model_id: str) -> dict:
    """Run every triple through ``reranker``; ``ok`` when all pass the order and reference checks.
    ``SmokeError("no_reference")`` before any request when the model's reference can be made but is absent."""
    ref = (data.get("reference") or {}).get(model_id)
    if ref is None and reference_supported(model_id):
        raise SmokeError(f"no reference scores for {model_id} in the smoke file; make them first: paperparse-index "
                         f"rerank-smoke --profile <profile> --make-reference --weights <dir at the profile's revision>",
                         "no_reference")
    tol = float(data.get("max_abs_diff", 0.05))
    ltol = float(data.get("max_logit_diff", 0.25))
    rows, n_ok, worst, lworst = [], 0, 0.0, 0.0
    n_tr = len(data["triples"])
    t0 = time.perf_counter()
    for i, t in enumerate(data["triples"]):
        s = reranker.rerank(t["query"], [t["relevant"]["text"], t["irrelevant"]["text"]])
        order_ok = s[0] > s[1]
        row = {"id": t["id"], "relevant": round(s[0], 6), "irrelevant": round(s[1], 6), "order_ok": order_ok}
        if ref is not None:
            want = ref["scores"][i]
            diff = max(abs(s[0] - want[0]), abs(s[1] - want[1]))
            worst = max(worst, diff)
            row["reference"] = want
            row["abs_diff"] = round(diff, 6)
            # the reference logits (yes - no) as stored; older files: the logits of the stored probabilities
            ref_logits = (ref.get("logits") or [None] * n_tr)[i]
            if ref_logits is None and all(0.0 < x < 1.0 for x in want):
                ref_logits = [_logit(want[0]), _logit(want[1])]
            if ref_logits is not None and not all(0.0 < x < 1.0 for x in s[:2]):
                lworst = math.inf  # a saturated (or out-of-range) served value has no logit to compare
                row["logit_diff"] = None
                row["boundary"] = True
            elif ref_logits is not None:
                ld = max(abs(_logit(s[0]) - ref_logits[0]), abs(_logit(s[1]) - ref_logits[1]))
                lworst = max(lworst, ld)
                row["logit_diff"] = round(ld, 4)
        rows.append(row)
        n_ok += bool(order_ok)
    seconds = time.perf_counter() - t0
    ref_ok = ref is None or (worst <= tol and lworst <= ltol)
    n = len(data["triples"])
    return {"model_id": model_id, "ok": n_ok == n and ref_ok, "order_ok": n_ok, "of": n,
            "check": "reference" if ref is not None else "order-only (no reference implementation for this model)",
            "reference": None if ref is None else {"made_with": ref.get("made_with"), "revision": ref.get("revision"),
                                                   "max_abs_diff": round(worst, 6), "tolerance": tol,
                                                   "max_logit_diff": None if lworst == math.inf else round(lworst, 4),
                                                   "boundary_values": lworst == math.inf, "logit_tolerance": ltol,
                                                   "ok": ref_ok},
            "seconds": round(seconds, 3), "triples": rows}


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def make_reference(model_id: str, weights: Path, *, path: Path | None = None, device: str = "cpu") -> dict:
    """Reference scores for ``model_id`` (a Qwen3-Reranker) from the model card's transformers code
    (P(yes) of the last token, softmax over [no, yes]; float32; one pair per forward pass, so no
    padding), written into the smoke file under ``reference[model_id]``."""
    from ..corpus.rerank import RERANK_MODELS
    from .refvec import weights_revision
    spec = RERANK_MODELS.get(model_id)
    if spec is None or not spec.hf_id.startswith("Qwen/Qwen3-Reranker"):
        raise SmokeError(f"make_reference knows the Qwen3-Reranker model card only, not {model_id!r}", "usage")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = path or smoke_path()
    data = load_smoke(p)
    tok = AutoTokenizer.from_pretrained(str(weights), padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(str(weights), torch_dtype=torch.float32).to(device).eval()
    no_id, yes_id = tok.convert_tokens_to_ids("no"), tok.convert_tokens_to_ids("yes")
    pre = tok.encode(QWEN3_PREFIX, add_special_tokens=False)
    suf = tok.encode(QWEN3_SUFFIX, add_special_tokens=False)

    @torch.no_grad()
    def score(q: str, d: str) -> tuple[float, float]:
        text = f"<Instruct>: {QWEN3_DEFAULT_INSTRUCTION}\n<Query>: {q}\n<Document>: {d}"
        ids = tok(text, padding=False, truncation="longest_first", return_attention_mask=False,
                  max_length=QWEN3_MAX_LENGTH - len(pre) - len(suf))["input_ids"]
        x = torch.tensor([pre + ids + suf], device=device)
        logits = model(input_ids=x).logits[:, -1, :]
        two = torch.stack([logits[:, no_id], logits[:, yes_id]], dim=1)
        p = float(torch.nn.functional.log_softmax(two, dim=1)[:, 1].exp()[0])
        return p, float(logits[0, yes_id] - logits[0, no_id])  # P(yes) and the yes - no logit

    pairs = [[score(t["query"], t["relevant"]["text"]), score(t["query"], t["irrelevant"]["text"])]
             for t in data["triples"]]
    scores = [[round(p, 6) for p, _ in row] for row in pairs]
    logits = [[round(lg, 4) for _, lg in row] for row in pairs]
    flat = [x for row in scores for x in row]
    if any(x in (0.0, 1.0) for x in flat):  # a saturated reference cannot check a served probability
        raise SmokeError(f"a reference score of {model_id} rounds to 0 or 1 ({flat}); choose other smoke triples",
                         "saturated_reference")
    import transformers
    entry = {"revision": weights_revision(Path(weights)), "made_with":
             f"model card transformers code (transformers {transformers.__version__}, torch {torch.__version__}, "
             f"{device}, float32, one pair per pass, token ids no={no_id} yes={yes_id}); logits = yes - no",
             "scores": scores, "logits": logits}
    data.setdefault("reference", {})[model_id] = entry
    write_text_atomic(Path(p), json.dumps(data, ensure_ascii=False, indent=1) + "\n")
    return {"file": str(p), "model_id": model_id, **entry}
