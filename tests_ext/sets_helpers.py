"""A small index for the query-set tests (PKG-20261127-180) and a fake local chat model for them.

``build_index(base)``: ``N`` synthetic papers through inventory → bundle → meta (an offline snapshot
with per-paper categories) → identity → refs → chunk (rich records on). Paper ``i`` cites paper
``i+1`` in one long sentence (``SINGLE``), cites ``i+1`` and ``i+2`` together (multi), cites
``i+2`` in a short sentence and lists four non-corpus entries; it has a numeric results table, a
figure, an equation, a long section and a distinctive paragraph ``para(i)`` (for QASPER / QASA).
Papers ``TWIN_A`` / ``TWIN_B`` share a title key (LitSearch ambiguity). Categories: see ``CATS``.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from index_helpers import chandra, init, run

N = 12
TWIN_A, TWIN_B = 11, 12
CATS = {i: ("cs.CL" if i % 3 == 1 else "cs.LG" if i % 3 == 2 else "astro-ph.GA") for i in range(1, N + 1)}
TOPICS = ["sparse adapters", "contrastive pretraining", "beam search calibration", "graph neural routing",
          "speech tokenisation", "galaxy morphology", "reward modelling", "tabular imputation",
          "protein folding priors", "retrieval augmentation"]
SMALL_SIZES = {"sizes": {"qs-k": 5, "qs-c": 10, "qs-r": 4},
               "core": {"G-a": 3, "G-b": 2, "G-c": 2, "G-d": 2},
               "gen_types": {"T2": 4, "T1": 2, "T3": 2, "T4": 2, "T5": 2, "T6": 2, "T7": 2}}


def aid(i: int) -> str:
    return f"2405.{i:05d}"


def sha(i: int) -> str:
    return hashlib.sha256(f"bench-paper-{i}".encode()).hexdigest()


def pid(i: int) -> str:
    return sha(i)[:16]


def title(i: int) -> str:
    if i in (TWIN_A, TWIN_B):
        return "Shared title of twin widget papers" if i == TWIN_A else "SHARED TITLE OF TWIN WIDGET PAPERS"
    return f"Widget study {i}: {TOPICS[(i - 1) % len(TOPICS)]} for efficient systems"


def nxt(i: int, k: int = 1) -> int:
    return (i + k - 1) % N + 1


def single(i: int) -> str:
    """The one-paper citation sentence: two co-authors of the cited entry and a non-corpus author."""
    return (f"Lovelace and Babbage [1] showed that {TOPICS[i % len(TOPICS)]} reduce the memory needed by large "
            f"widget models across many diverse benchmark tasks, unlike Hopper [3].")


def single_clean(i: int) -> str:
    return (f"showed that {TOPICS[i % len(TOPICS)]} reduce the memory needed by large widget models across many "
            f"diverse benchmark tasks, unlike.")


_VOCAB = ("amber basalt cedar delta ember fjord garnet harbor indigo jasper kelp lagoon mesa nectar onyx prairie "
          "quartz reef sierra tundra umber valley willow xenon yarrow zephyr anvil beacon canyon dune estuary "
          "flint glacier heath islet jungle knoll ledge marsh nook oasis pebble quarry ridge shoal thicket upland "
          "vista wadi yew zinc").split()


def distinct(i: int, n: int) -> str:
    """``n`` words that differ between papers (seeded by ``i``)."""
    import random
    r = random.Random(f"distinct-{i}")
    return " ".join(r.choice(_VOCAB) for _ in range(n))


def table_caption(i: int) -> str:
    return f"Table 1: Translation results on the {distinct(i, 6)} widget benchmark for each system."


def fig_caption(i: int) -> str:
    return f"Figure 1: The plot that shows widget accuracy against model size for {distinct(i + 100, 6)} settings."


def para(i: int) -> str:
    """A distinctive paragraph of paper ``i`` (the QASPER / QASA evidence)."""
    t = TOPICS[(i - 1) % len(TOPICS)]
    return (f"Our analysis of {t} in paper number {i} measures how widget latency grows when the batch size "
            f"doubles; the observed slope stays near one for small batches and bends upwards after sixty "
            f"four examples, which we attribute to cache contention in the widget scheduler of system {i}; the "
            f"{distinct(i + 200, 30)} pattern repeats.")




def _sent(n: int, word: str) -> str:
    return " ".join(f"Sentence {k} explains {word} behaviour in some careful detail here." for k in range(n))


def doc(i: int) -> dict:
    blocks: list[dict] = []
    sections: list[dict] = []

    def add(bid, role, md, *, page=0, **extra):
        b = {"id": bid, "page": page, "bbox": [10.0, 10.0 + len(blocks), 200.0, 30.0 + len(blocks)], "label": role,
             "role": role, "order": len(blocks), "text": md, "md": md, "html": "", "flags": []}
        b.update(extra)
        blocks.append(b)
        if role in ("title", "heading"):
            sections.append({"id": f"s{len(sections):03d}", "block_id": bid, "title": md,
                             "level": extra.get("level", 1), "number": None, "page": page})
        return b

    t = TOPICS[(i - 1) % len(TOPICS)]
    add("p000-b001", "title", title(i))
    add("p000-b003", "abstract", f"We study {t} for widgets, case {i}. The results are encouraging overall.")
    add("p000-b004", "heading", "1 Introduction", level=2)
    add("p000-b005", "paragraph", single(i) + " Several approaches were compared before [1, 2]. "
        "This was shown in [2]. Related efforts include [1, 3, 4, 5].")
    add("p000-b006", "paragraph", para(i))
    add("p001-b000", "heading", "2 Method", level=2, page=1)
    add("p001-b001", "paragraph", _sent(40, f"method{i}"), page=1)
    add("p001-b002", "paragraph", _sent(40, f"design{i}"), page=1)
    add("p001-b003", "paragraph", "The energy of a widget is defined as follows.", page=1)
    add("p001-b004", "equation", "", page=1, latex="E = m c^2")
    add("p001-b005", "paragraph", "Here m is the widget mass and c is a constant speed.", page=1)
    add("p002-b000", "heading", "3 Experiments", level=2, page=2)
    add("p002-b001", "paragraph", "Table 1 shows that our system improves BLEU over the baseline.", page=2)
    add("p002-b002", "table_caption", table_caption(i), page=2)
    md = ("| System | BLEU | chrF | Delta |\n|---|---|---|---|\n| baseline | 27.4 | 55.1 | 0.9 |\n"
          f"| ours | 29.8 | 57.3 | 1.1 |\n| ours plus augmentation | 3{i % 10}.6 | 58.0 | 2.0 |")
    add("p002-b003", "table_body", md, page=2, caption_id="p002-b002")
    add("p002-b004", "figure", "", page=2, caption_id="p002-b005", image="figures/p002-b004.png", alt="")
    add("p002-b005", "figure_caption", fig_caption(i), page=2)
    add("p002-b006", "paragraph", _sent(30, f"experiment{i}"), page=2)
    add("p003-b000", "heading", "References", level=2, page=3)
    refs = [f"[1] A. Lovelace, B. Babbage, and G. Boole. {title(nxt(i, 1))}. arXiv:{aid(nxt(i, 1))}, 2024.",
            f"[2] B. Babbage. {title(nxt(i, 2))}. arXiv:{aid(nxt(i, 2))}, 2024.",
            "[3] C. Hopper, “Compilers for everyone and their many friends,” *J. Code*, vol. 1, 1952.",
            "[4] D. Knuth. The art of programming widgets. In *Comm. ACM*, 1974.",
            "[5] E. Noether. Invariant variation problems for widgets. *Nachr.*, 1918.",
            "[6] F. Turing. Computable widget numbers. *Proc. LMS*, 1936."]
    for k, r in enumerate(refs, 1):
        add(f"p003-b{k:03d}", "reference_entry", r, page=3)

    tables = [{"id": "p002-b003", "page": 2, "bbox": [10.0, 10.0, 200.0, 30.0], "caption_id": "p002-b002", "md": md, "html": ""}]
    figures = [{"id": "p002-b004", "page": 2, "bbox": [10.0, 40.0, 200.0, 90.0], "caption_id": "p002-b005",
                "image": "figures/p002-b004.png", "alt": "", "subcaptions": []}]
    equations = [{"id": "p001-b004", "page": 1, "bbox": [10.0, 95.0, 200.0, 110.0], "latex": "E = m c^2"}]
    return {"schema": "paperparse-chandra/1",
            "source": {"path": "/x.pdf", "sha256": sha(i), "page_count": 4, "pages_parsed": [0, 1, 2, 3]},
            "pipeline": {"name": "paperparse-chandra", "version": "1.0.0", "recognition": {"model_id": "chandra@test"}},
            "pages": [{}, {}, {}, {}], "blocks": blocks, "sections": sections, "tables": tables, "figures": figures,
            "equations": equations, "footnotes": [],
            "references": [{"id": f"r{k:03d}", "text": r, "page": 3, "block_id": f"p003-b{k:03d}"}
                           for k, r in enumerate(refs, 1)],
            "furniture": []}


def snapshot(index: Path, path: Path) -> Path:
    from paperparse_ext.index.layout import Layout
    from paperparse_ext.index.stage_inventory import kept_rows
    from paperparse_ext.index.textmatch import parsed_title_abstract
    lines = []
    for r in kept_rows(Layout(index)):
        with open(r["json"], encoding="utf-8") as f:
            t, a = parsed_title_abstract(json.load(f))
        i = int(r["arxiv_id"].split(".")[1])
        lines.append(json.dumps({"id": r["arxiv_id"], "title": t, "abstract": a, "authors": "Ada Lovelace",
                                 "authors_parsed": [["Lovelace", "Ada", ""]], "categories": CATS[i],
                                 "doi": None, "journal-ref": None, "comments": None,
                                 "versions": [{"version": r["version"] or "v1",
                                               "created": "Mon, 1 Jan 2024 00:00:00 GMT"}],
                                 "update_date": "2024-01-01"}))
    path.write_text("".join(x + "\n" for x in lines), encoding="utf-8")
    return path


def build_index(base: Path, *, knobs: dict | None = SMALL_SIZES) -> Path:
    base = Path(base)
    root = base / "parsed"
    for i in range(1, N + 1):
        chandra(root, aid(i), sha_=sha(i), doc=doc(i))
    idx = base / "idx"
    init(idx, root, rich=True)
    cfg = json.loads((idx / "index.json").read_text())
    if knobs is not None:
        cfg["benchsets"] = knobs
    (idx / "index.json").write_text(json.dumps(cfg))
    for s in ("inventory", "bundle"):
        rc, out, err = run("run", s, "--index", idx)
        assert rc == 0, (s, out, err)
    rc, out, err = run("run", "meta", "--index", idx, "--snapshot", snapshot(idx, base / "snap.jsonl"))
    assert rc == 0, (out, err)
    for s in ("identity", "refs", "chunk"):
        rc, out, err = run("run", s, "--index", idx)
        assert rc == 0, (s, out, err[-2000:])
    return idx


def answer(user: str, attempt: int) -> dict:
    """The fake model: a valid answer for every prompt of the query-set builders."""
    if "Does this record answer the request" in user:
        return {"answers": True}
    if "answered fully and specifically from the title and abstract" in user:
        return {"answers": False}
    if "Compress it into 2 to 5 keywords" in user:
        return {"query": "widget memory tuning"}
    if "The sentence cited one paper" in user:
        return {"query": "which work shows that compact adapters cut the memory of big models on many tasks?"}
    if "Which row and which column does the researcher ask for?" in user:
        q = re.search(r"^A researcher asks: (.*)$", user, re.M).group(1)
        rows = re.findall(r"^(\d+)\. (.*)$", user.split("Rows:\n", 1)[1].split("\nColumns:", 1)[0], re.M)
        cols = re.findall(r"^(\d+)\. (.*)$", user.split("Columns:\n", 1)[1].split("\n\n", 1)[0], re.M)
        r = max((x for x in rows if x[1] in q), key=lambda x: len(x[1]), default=rows[0])
        c = max((x for x in cols if x[1] in q), key=lambda x: len(x[1]), default=cols[0])
        return {"row": int(r[0]), "col": int(c[0])}
    if "Is this paper a good answer to the request" in user:
        return {"answers": True}
    if "results for <task> on <dataset or language>, <metric>" in user:
        row = re.search(r"^Row: (.*)$", user, re.M).group(1)
        col = re.search(r"^Column: (.*)$", user, re.M).group(1)
        return {"query": f"results for widget translation of the {row} system on the WMT widget benchmark, {col}"}
    if "results for <task, model or method>" in user:
        return {"query": "results for widget translation systems on the standard benchmark data"}
    if "remembers this figure" in user:
        return {"query": "the plot comparing how accurate widgets are as the model grows"}
    if "where do they describe" in user:
        return {"query": "where do they describe the careful procedure behind their widget runs"}
    if "papers about" in user:
        return {"query": "papers about making widget processing cheaper in practice"}
    if "the equation that defines" in user:
        return {"query": "the equation that defines energy from the mass of a widget"}
    if "Write one question that a researcher would ask" in user:
        return {"query": "how do practitioners pick settings when widgets misbehave during long runs?"}
    raise AssertionError(f"unexpected prompt: {user[:200]}")


def fake(**kw):
    from llm_helpers import FakeChat
    return FakeChat(answer=answer, **kw)


_SHARED: dict = {}
FIXTURES = Path(__file__).resolve().parent / "findbench_fixtures"


def shared_index(tmp_path_factory) -> Path:
    """One fixture index per test session (read-only users); ``copy_index`` for a stage run."""
    if "idx" not in _SHARED:
        _SHARED["idx"] = build_index(tmp_path_factory.mktemp("bench-index"))
    return _SHARED["idx"]


def copy_index(src: Path, dst: Path) -> Path:
    import shutil
    shutil.copytree(src, dst, symlinks=True)
    return dst


def corpus(idx: Path):
    from paperparse_ext.findbench.sets_common import Corpus
    return Corpus(idx)


def pool(fake_chat, tmp: Path, seed: int = 20261127):
    """A ``LazyPool`` on the default enrich settings against ``llm_helpers.URL`` (use inside ``fake_llm``)."""
    from llm_helpers import URL

    from paperparse_ext.findbench.sets_llm import LazyPool
    from paperparse_ext.index.stage_enrich import llm_settings
    s = dict(llm_settings({}), threads=2)
    return LazyPool(s, {"endpoint": [URL]}, tmp, lambda m: None, seed)
