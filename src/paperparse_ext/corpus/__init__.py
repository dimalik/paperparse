"""Corpus index: chunk parser JSON into retrieval records, store them, search with BM25.

Standard library only (no ``paperparse``, no PyMuPDF, no NumPy). Storage sits behind the
``Store`` protocol (``store.py``); ``db.py`` is the SQLite backend and holds all SQL.
"""
