"""Literature layer (``lit``): a catalog of works across providers, identity resolution, an event
log and the ``lit`` CLI. Design: ``docs/DESIGN-20261126-literature-agent.md``.

Standard library only. Storage sits behind the ``Catalog`` protocol (``catalog.py``), the only
module of this package that contains SQL.
"""
