"""`python -m paperparse_ext.store {chunks,ddl,load}`. Never prints a DSN."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from paperparse.model import Document
from paperparse_ext.store.chunker import chunk_document
from paperparse_ext.store.ddl import core_ddl, embedding_ddl

__all__ = ["main"]


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m paperparse_ext.store")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chunks", help="write one JSON line per chunk (no database)")
    c.add_argument("document_json", type=Path)
    c.add_argument("-o", "--out", type=Path, required=True)
    d = sub.add_parser("ddl", help="print the schema statements")
    d.add_argument("--model-slug")
    d.add_argument("--dim", type=int)
    ld = sub.add_parser("load", help="upsert one paper into Postgres")
    ld.add_argument("document_json", type=Path)
    ld.add_argument("--dsn-env", required=True, help="name of the env var holding the DSN")
    return ap


def _load_doc(path: Path) -> tuple[Document, str]:
    text = path.read_text(encoding="utf-8")
    return Document.model_validate_json(text), text


def main(argv: list[str] | None = None) -> int:
    ap = _parser()
    a = ap.parse_args(argv)
    if a.cmd == "chunks":
        doc, _ = _load_doc(a.document_json)
        cs = chunk_document(doc)
        with a.out.open("w", encoding="utf-8") as f:
            for ch in cs.chunks:
                f.write(ch.model_dump_json() + "\n")
        print(json.dumps(cs.stats, sort_keys=True))
        return 0
    if a.cmd == "ddl":
        if (a.model_slug is None) != (a.dim is None):
            ap.error("--model-slug and --dim must be given together")
        stmts = core_ddl()
        if a.model_slug is not None:
            try:
                stmts += embedding_ddl(a.model_slug, a.dim)
            except ValueError as e:
                print(f"error: {e}", file=sys.stderr)
                return 2
        for s in stmts:
            sys.stdout.write(s + ";\n")
        return 0
    # load
    from paperparse_ext.store.pg import apply_ddl, connect_from_env, upsert_paper
    try:
        conn = connect_from_env(a.dsn_env)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    try:
        doc, text = _load_doc(a.document_json)
        apply_ddl(conn)
        counts = upsert_paper(conn, chunk_document(doc), text)
    finally:
        conn.close()
    print(json.dumps(counts, sort_keys=True))
    return 0
