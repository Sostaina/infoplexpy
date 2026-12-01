"""Mutual information between discrete variables (SPEC §7.9, R6)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["adjusted_mutual_information", "mutual_information"]


def _codes(x: ArrayLike) -> NDArray[np.intp]:
    arr = np.asarray(x).ravel()
    _, inverse = np.unique(arr, return_inverse=True)
    return inverse.astype(np.intp).ravel()


def _contingency(x: ArrayLike, y: ArrayLike) -> NDArray[np.float64]:
    a = _codes(x)
    b = _codes(y)
    if a.size != b.size:
        raise ValueError(f"x and y must have the same length; got {a.size} and {b.size}.")
    table = np.zeros((a.max(initial=-1) + 1, b.max(initial=-1) + 1), dtype=np.float64)
    np.add.at(table, (a, b), 1.0)
    return table


def _mi_nats(table: NDArray[np.float64]) -> float:
    n = table.sum()
    if n == 0:
        return 0.0
    pxy = table / n
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    nz = pxy > 0
    mi = float((pxy[nz] * np.log(pxy[nz] / (px @ py)[nz])).sum())
    return max(mi, 0.0)


def _entropy_nats(counts: NDArray[np.float64]) -> float:
    c = counts[counts > 0]
    if c.size == 0:
        return 0.0
    p = c / c.sum()
    return float(-(p * np.log(p)).sum())


def mutual_information(x: ArrayLike, y: ArrayLike, *, base: float = 2) -> float:
    """Plug-in mutual information between two discrete variables.

    Parameters
    ----------
    x, y : array_like
        Discrete values (integer codes or any comparable labels) of equal length.
    base : float, default 2
        Logarithm base; 2 gives bits (U16).

    Returns
    -------
    float
        ``I(X; Y) >= 0``.
    """
    if not base > 0 or base == 1:
        raise ValueError(f"base must be positive and different from 1; got {base!r}.")
    return _mi_nats(_contingency(x, y)) / math.log(base)


def _expected_mi_nats(table: NDArray[np.float64]) -> float:
    """Compute the expected mutual information under the hypergeometric model (Vinh et al. 2010)."""
    a = table.sum(axis=1).astype(np.int64)
    b = table.sum(axis=0).astype(np.int64)
    n = int(a.sum())
    log_fact = np.array([math.lgamma(k + 1) for k in range(n + 1)])
    emi = 0.0
    for ai in a:
        for bj in b:
            lo = max(1, ai + bj - n)
            hi = min(ai, bj)
            if hi < lo:
                continue
            nij = np.arange(lo, hi + 1)
            term = (nij / n) * np.log(n * nij / (ai * bj))
            log_prob = (
                log_fact[ai]
                + log_fact[bj]
                + log_fact[n - ai]
                + log_fact[n - bj]
                - log_fact[n]
                - log_fact[nij]
                - log_fact[ai - nij]
                - log_fact[bj - nij]
                - log_fact[n - ai - bj + nij]
            )
            emi += float((term * np.exp(log_prob)).sum())
    return emi


def adjusted_mutual_information(x: ArrayLike, y: ArrayLike) -> float:
    """Compute the adjusted mutual information (AMI), arithmetic normalization.

    ``AMI = (I - E[I]) / (mean(H(X), H(Y)) - E[I])``, corrected for chance
    under the hypergeometric model (Vinh et al. 2010). It is dimensionless and
    matches ``sklearn.metrics.adjusted_mutual_info_score``.

    Parameters
    ----------
    x, y : array_like
        Discrete labels of equal length.

    Returns
    -------
    float
        1.0 for identical partitions, about 0 for independent ones.
    """
    table = _contingency(x, y)
    n_rows, n_cols = table.shape
    if (n_rows == n_cols == 1) or (n_rows == n_cols == 0):
        return 1.0
    mi = _mi_nats(table)
    emi = _expected_mi_nats(table)
    hx = _entropy_nats(table.sum(axis=1))
    hy = _entropy_nats(table.sum(axis=0))
    denominator = (hx + hy) / 2.0 - emi
    eps = float(np.finfo(np.float64).eps)
    denominator = min(denominator, -eps) if denominator < 0 else max(denominator, eps)
    return (mi - emi) / denominator
