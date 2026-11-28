"""PKG-20261127-184: fixture indexes with a release (sample and full), a fake rsync, fake local query embedders."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from index_helpers import build, clean_tree, run

MODEL = "qwen3-embedding-0.6b"
STAGES = ("inventory", "bundle", "meta", "identity", "chunk", "lex", "embed", "ann", "cards")
_SHARED: dict = {}


def make_index(base: Path, *, sample: bool = True, release: bool = True) -> Path:
    base = Path(base)
    root = clean_tree(base, 4)
    idx = base / "idx"
    build(idx, root, *(["--sample", "4"] if sample else []), stages=STAGES)
    if release:
        rc, out, err = run("run", "release", "--index", idx, "--allow-incomplete-sweeps")
        assert rc == 0, (out, err[-3000:])
    return idx


def shared(tmp_path_factory, kind: str = "sample") -> Path:
    """One released index per kind and session (read-only users; ``copy`` before writing)."""
    if kind not in _SHARED:
        _SHARED[kind] = make_index(tmp_path_factory.mktemp(f"release-{kind}"), sample=kind == "sample")
    return _SHARED[kind]


def copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst, symlinks=True)
    return dst


def release(idx: Path) -> dict:
    return json.loads((Path(idx) / "release.json").read_text(encoding="utf-8"))


def write_regress_pack(idx: Path, queries: list[str], *, rotate: bool = False) -> None:
    """``bench/regress/queries.jsonl`` and cached query vectors of the fake endpoint (as ``bench`` would freeze)."""
    from embed_helpers import vec

    from paperparse_ext.corpus import models
    from paperparse_ext.findbench.run import QvecCache
    pack = Path(idx) / "bench" / "regress"
    pack.mkdir(parents=True, exist_ok=True)
    rows = [{"qid": f"q{i:03d}", "query": q, "_sets": ["core"]} for i, q in enumerate(queries)]
    (pack / "queries.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    cache = QvecCache(pack / "qvecs")
    dim = models.spec(MODEL).out_dim
    cache.add(MODEL, {cache.key_for(MODEL, q): vec(models.spec(MODEL).query_text(q, None), dim) for q in queries})


def fake_embedder(*, rotate: bool = False):
    """A real ``Embedder`` on the fake local endpoint (the vectors the fixture was embedded with)."""
    from embed_helpers import FakeEndpoint

    from paperparse_ext.corpus.embed import EmbedConfig, Embedder, EndpointClient
    return Embedder(EmbedConfig(MODEL, None), EndpointClient("http://fake-embed/v1", None, FakeEndpoint(rotate=rotate)),
                    None, source="local http://fake-embed/v1")


class FakeRsync:
    """Stands in for ``index.pull.run_rsync``: copies the NUL-separated ``--files-from`` list (``--from0``) from
    ``host:DIR`` (a local DIR) to the target, following links like ``--copy-links``; ``--ignore-existing`` keeps files
    that are there. ``stop_after``: copy that many files, then fail (exit 23)."""

    def __init__(self, stop_after: int | None = None):
        self.calls: list[list[str]] = []
        self.lists: list[list[str]] = []
        self.stop_after = stop_after

    def __call__(self, argv: list[str]) -> int:
        self.calls.append(list(argv))
        assert "--from0" in argv and "--protect-args" in argv
        lst = next(a.split("=", 1)[1] for a in argv if a.startswith("--files-from="))
        src, dst = argv[-2], argv[-1]
        assert ":" in src and argv[argv.index(src) - 1] == "--"
        src_dir = Path(src.split(":", 1)[1])
        names = [x for x in Path(lst).read_bytes().decode("utf-8").split("\0") if x]
        self.lists.append(names)
        keep = "--ignore-existing" in argv
        n = 0
        for name in names:
            s, d = src_dir / name, Path(dst) / name
            if s.is_dir():
                for f in sorted(s.rglob("*")):
                    if f.is_file():
                        t = Path(dst) / f.relative_to(src_dir)
                        t.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(f, t)
                continue
            if not s.exists():
                return 23
            if self.stop_after is not None and n >= self.stop_after:
                return 23
            if keep and d.exists():
                continue
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(s, d)
            n += 1
        return 0


def corpus_cli(*args) -> tuple[int, dict]:
    import io
    from contextlib import redirect_stderr, redirect_stdout

    from paperparse_ext.corpus import cli
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = cli.main([str(a) for a in args])
    return rc, json.loads(out.getvalue())

