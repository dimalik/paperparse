"""Staged build of the large-corpus index (``paperparse-index``; design DESIGN-20261127-indexing-85k §2).

The build directory is an ordinary corpus directory plus build state (``index.json``, ``state/``,
``reports/``, ``logs/``). Every stage is one module ``stage_<name>.py`` with a ``STAGE`` object;
the command line discovers them, so later stages never edit ``cli.py``. Standard library only
(numpy is checked by ``preflight`` for later stages). No path of any particular machine appears
here: every location comes from the command line.
"""
