"""Distance → similarity conversion (``to_similarity=``, U7, SPEC §7.4)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from enredado._validation import format_options

__all__ = ["CONVERSIONS", "check_similarity_values", "describe_conversion", "to_similarity"]

CONVERSIONS = ("linear", "inverse", "gaussian")
ToSimilarity = Literal["linear", "inverse", "gaussian"] | Callable[..., Any]


def check_similarity_values(S: NDArray[np.float64], what: str = "similarity matrix") -> None:
    """Raise ``ValueError`` if finite values fall outside [0, 1]."""
    finite = S[np.isfinite(S)]
    if np.isinf(S).any():
        raise ValueError(f"{what} has infinite values.")
    if finite.size and (finite.min() < 0 or finite.max() > 1):
        bad = finite.max() if finite.max() > 1 else finite.min()
        raise ValueError(
            f"{what} has values outside [0, 1] (max={finite.max():.4g}, min={finite.min():.4g}; "
            f"e.g. {bad:.4g}).\n  Did you mean en.cluster(distance=...)?"
        )


def _median_sigma(D: NDArray[np.float64]) -> float:
    off = ~np.eye(D.shape[0], dtype=bool)
    values = D[off]
    values = values[np.isfinite(values) & (values > 0)]
    return float(np.median(values)) if values.size else 1.0


def to_similarity(
    D: NDArray[np.float64],
    method: ToSimilarity = "linear",
    sigma: float | Literal["median"] = "median",
) -> NDArray[np.float64]:
    """Convert a distance matrix (>= 0, NaN allowed) to a similarity in [0, 1].

    ``'linear'``: 1 - D / max(D) (max = 0 → 1); ``'inverse'``: 1 / (1 + D);
    ``'gaussian'``: exp(-D² / 2σ²) with ``sigma='median'`` the median of the
    positive off-diagonal distances; a callable is applied to the matrix and its
    result validated in [0, 1].
    """
    finite = D[np.isfinite(D)]
    if np.isinf(D).any() or (finite.size and finite.min() < 0):
        raise ValueError("distance matrix must be finite and non-negative (NaN means 'no edge').")
    if callable(method):
        S = np.asarray(method(D.copy()), dtype=np.float64)
        if S.shape != D.shape:
            raise ValueError(
                f"to_similarity callable returned shape {S.shape}, expected {D.shape}."
            )
        check_similarity_values(S, "the to_similarity callable result")
        return S
    if method == "linear":
        top = float(finite.max()) if finite.size else 0.0
        if top == 0:
            return np.where(np.isnan(D), np.nan, 1.0)
        return 1.0 - D / top
    if method == "inverse":
        return 1.0 / (1.0 + D)
    if method == "gaussian":
        if sigma == "median":
            s = _median_sigma(D)
        elif isinstance(sigma, int | float) and sigma > 0:
            s = float(sigma)
        else:
            raise ValueError(f"sigma must be 'median' or a positive number; got {sigma!r}.")
        return np.exp(-(D**2) / (2.0 * s**2))
    raise ValueError(
        f"to_similarity={method!r} is not valid.\n"
        f"  Options: {format_options(CONVERSIONS)} or a callable"
    )


def describe_conversion(method: ToSimilarity) -> str:
    """Return the formula of a conversion, for the result ``repr``."""
    formulas = {
        "linear": "1 - D/max(D)",
        "inverse": "1/(1 + D)",
        "gaussian": "exp(-D²/2σ²)",
    }
    if callable(method):
        return "callable(D)"
    return formulas.get(method, str(method))
