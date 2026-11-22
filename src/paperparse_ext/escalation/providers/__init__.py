"""Registry of escalation providers: a provider is an entry, not a code path."""

from __future__ import annotations

from collections.abc import Callable

from .base import Provider, SubmitNotAccepted
from .mock import MockProvider

__all__ = ["Provider", "SubmitNotAccepted", "MockProvider", "register", "get_provider", "registered"]

_REGISTRY: dict[str, Callable[..., Provider]] = {}


def register(name: str, factory: Callable[..., Provider]) -> None:
    _REGISTRY[name] = factory


def registered() -> list[str]:
    return sorted(_REGISTRY)


def get_provider(name: str, **kwargs) -> Provider:
    try:
        factory = _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown provider {name!r}; registered: "
                       f"{', '.join(registered())}") from None
    return factory(**kwargs)


register("mock", MockProvider)
