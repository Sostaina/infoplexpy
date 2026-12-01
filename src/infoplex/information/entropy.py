"""Entropy estimators (SPEC §7.9). Results are in bits by default (U16)."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["discrete_entropy", "histogram_edges", "histogram_entropy"]

Correction = Literal["miller_madow"] | None


def _check_base(base: float) -> None:
    if not base > 0 or base == 1:
        raise ValueError(f"base must be positive and different from 1; got {base!r}.")


def discrete_entropy(
    counts: ArrayLike, *, base: float = 2, correction: Correction = "miller_madow"
) -> float:
    """Entropy of a discrete distribution given by its counts.

    Parameters
    ----------
    counts : array_like
        Non-negative counts (or frequencies) of each category.
    base : float, default 2
        Logarithm base; 2 gives bits.
    correction : {"miller_madow", None}, default "miller_madow"
        Miller–Madow bias correction ``(m - 1) / (2N)`` in nats, converted to
        ``base``. ``m`` is the number of non-empty categories and ``N`` the total.

    Returns
    -------
    float
        The entropy; 0.0 for an empty distribution.
    """
    _check_base(base)
    if correction not in ("miller_madow", None):
        raise ValueError(
            f"correction={correction!r} is not valid.\n  Options: 'miller_madow' or None"
        )
    c = np.asarray(counts, dtype=np.float64).ravel()
    if c.size and (np.any(c < 0) or not np.all(np.isfinite(c))):
        raise ValueError("counts must be finite and non-negative.")
    c = c[c > 0]
    total = c.sum()
    if total == 0:
        return 0.0
    p = c / total
    h = float(-(p * np.log(p)).sum())
    if correction == "miller_madow":
        h += (c.size - 1) / (2.0 * total)
    return max(h, 0.0) / math.log(base)


def _clean(values: ArrayLike) -> NDArray[np.float64]:
    x = np.asarray(values, dtype=np.float64).ravel()
    return x[~np.isnan(x)]


def histogram_edges(values: ArrayLike, bins: int | Literal["fd"] = "fd") -> NDArray[np.float64]:
    """Bin edges used by :func:`histogram_entropy`.

    Freedman–Diaconis width ``2·IQR·n^(-1/3)``; when the IQR is 0 the number of
    bins falls back to ``ceil(sqrt(n))``. There is always at least one bin.
    """
    x = _clean(values)
    if x.size == 0:
        return np.array([0.0, 1.0])
    lo, hi = float(x.min()), float(x.max())
    if hi == lo:
        return np.array([lo - 0.5, hi + 0.5])
    if isinstance(bins, int | np.integer):
        if bins < 1:
            raise ValueError(f"bins must be at least 1; got {bins}.")
        n_bins = int(bins)
    elif bins == "fd":
        q75, q25 = np.percentile(x, [75, 25])
        iqr = float(q75 - q25)
        if iqr > 0:
            width = 2.0 * iqr * x.size ** (-1.0 / 3.0)
            n_bins = max(1, math.ceil((hi - lo) / width))
        else:
            n_bins = max(1, math.ceil(math.sqrt(x.size)))
    else:
        raise ValueError(f"bins={bins!r} is not valid.\n  Options: 'fd' or a positive int")
    return np.linspace(lo, hi, n_bins + 1)


def histogram_entropy(
    values: ArrayLike,
    *,
    bins: int | Literal["fd"] = "fd",
    base: float = 2,
    correction: Correction = "miller_madow",
) -> float:
    """Entropy of continuous values estimated with a histogram.

    NaN values are dropped; an empty input gives 0.0.

    Parameters
    ----------
    values : array_like
        Real values.
    bins : int or "fd", default "fd"
        Number of bins or the Freedman–Diaconis rule (fallback ``sqrt(n)``).
    base : float, default 2
        Logarithm base; 2 gives bits.
    correction : {"miller_madow", None}, default "miller_madow"
        Bias correction passed to :func:`discrete_entropy`.

    Returns
    -------
    float
        The entropy of the binned values.
    """
    x = _clean(values)
    if x.size == 0:
        _check_base(base)
        return 0.0
    counts, _ = np.histogram(x, bins=histogram_edges(x, bins))
    return discrete_entropy(counts, base=base, correction=correction)
