"""Extensions that live outside the frozen core.

This package is a sibling of ``paperparse``: it may import the core, but the core never
imports it. New retrieval, deployment and escalation code goes here so that the core
sources stay unchanged.
"""

__version__ = "0.1.0"
