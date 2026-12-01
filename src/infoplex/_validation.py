"""Validation helpers shared by the public functions."""

from __future__ import annotations

from collections.abc import Collection, Hashable, Iterable
from typing import Any

import numpy as np

__all__ = [
    "check_option",
    "check_unknown_keys",
    "derive_seed",
    "format_options",
    "make_rng",
]

RandomState = int | np.random.Generator | None


def format_options(options: Iterable[Any]) -> str:
    """Return ``'a', 'b' or 'c'`` for a list of options."""
    items = [repr(o) for o in options]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " or " + items[-1]


def check_option(name: str, value: Any, options: Collection[Any]) -> None:
    """Raise ``ValueError`` if ``value`` is not one of ``options``."""
    if isinstance(value, Hashable) and value in options:
        return
    raise ValueError(f"{name}={value!r} is not valid.\n  Options: {format_options(options)}")


def check_unknown_keys(name: str, keys: Iterable[Hashable], valid: Collection[Hashable]) -> None:
    """Raise ``ValueError`` if ``keys`` contains names not in ``valid``."""
    unknown = [k for k in keys if k not in valid]
    if unknown:
        raise ValueError(
            f"{name} has unknown keys: {format_options(unknown)}.\n"
            f"  Valid keys: {format_options(valid)}"
        )


def make_rng(random_state: RandomState) -> np.random.Generator:
    """Return a numpy ``Generator`` from a seed, a generator or ``None``."""
    if isinstance(random_state, np.random.Generator):
        return random_state
    if random_state is None or isinstance(random_state, int | np.integer):
        return np.random.default_rng(random_state)
    kind = type(random_state).__name__
    raise TypeError(f"random_state must be an int, a numpy Generator or None; got {kind}.")


def derive_seed(rng: np.random.Generator) -> int:
    """Draw an integer seed for networkx from ``rng``."""
    return int(rng.integers(0, 2**31 - 1))
