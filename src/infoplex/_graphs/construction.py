"""Similarity or distance matrix → networkx graph (``ipx.graph``, SPEC §7.4)."""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Sequence
from typing import Any, Literal

import networkx as nx
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from infoplex._similarity.conversion import check_similarity_values
from infoplex._similarity.conversion import to_similarity as convert_distance

__all__ = ["as_matrix", "graph", "is_symmetric", "similarity_graph"]


def as_matrix(
    matrix: ArrayLike | pd.DataFrame,
    nodes: Sequence[Hashable] | None,
    what: str,
) -> tuple[NDArray[np.float64], list[Hashable]]:
    """Validate a square matrix and return it with its node labels."""
    if isinstance(matrix, pd.DataFrame):
        if not matrix.index.equals(matrix.columns):
            raise ValueError(
                f"{what} DataFrame must have the same labels in its index and columns."
            )
        labels: list[Hashable] = list(matrix.index)
        values = matrix.to_numpy(dtype=np.float64, na_value=np.nan)
    else:
        values = np.asarray(matrix, dtype=np.float64)
        labels = list(range(values.shape[0])) if values.ndim == 2 else []
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError(f"{what} must be a square matrix; got shape {values.shape}.")
    n = values.shape[0]
    if n == 0:
        raise ValueError(f"{what} is empty (0×0).")
    if nodes is not None:
        labels = list(nodes)
        if len(labels) != n:
            raise ValueError(f"{what} is {n}×{n} but {len(labels)} nodes were given.")
    if len(set(labels)) != len(labels):
        raise ValueError("node labels must be unique.")
    return values, labels


def is_symmetric(S: NDArray[np.float64]) -> bool:
    """``np.allclose(S, S.T, equal_nan=True)``."""
    return bool(np.allclose(S, S.T, equal_nan=True))


def _edges(
    S: NDArray[np.float64], labels: list[Hashable], mask: NDArray[np.bool_]
) -> Iterator[tuple[Hashable, Hashable, dict[str, float]]]:
    rows, cols = np.nonzero(mask)
    for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
        w = float(S[i, j])
        yield labels[i], labels[j], {"weight": w, "distance": 1.0 - w}


def _knn_mask(S: NDArray[np.float64], k: int) -> NDArray[np.bool_]:
    n = S.shape[0]
    scores = np.where(np.isnan(S), -np.inf, S)
    np.fill_diagonal(scores, -np.inf)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    mask = np.zeros((n, n), dtype=bool)
    rows = np.repeat(np.arange(n), k)
    mask[rows, order.ravel()] = True
    mask &= np.isfinite(scores)
    return mask


def similarity_graph(
    S: NDArray[np.float64],
    labels: list[Hashable],
    *,
    threshold: float | None = None,
    knn: int | None = None,
    mutual: bool = False,
    symmetrize: bool = False,
    self_loops: bool = False,
) -> nx.Graph:
    """Build the graph from a validated similarity matrix (no argument checks)."""
    n = S.shape[0]
    finite = ~np.isnan(S)
    if knn is not None:
        mask = _knn_mask(S, knn)
        directed = not mutual
        if mutual:
            mask &= mask.T
            S = np.fmax(S, S.T)
    else:
        assert threshold is not None
        mask = finite & (np.where(finite, S, -1.0) >= threshold)
        if not self_loops:
            np.fill_diagonal(mask, False)
        directed = not is_symmetric(S)
    if directed and symmetrize:
        S = np.fmax(S, S.T)
        mask = mask | mask.T
        directed = False
    G: nx.Graph = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(labels)
    if not directed:
        mask = np.triu(mask)
    G.add_edges_from(_edges(S, labels, mask))
    assert G.number_of_nodes() == n
    return G


def _check_mode(threshold: Any, knn: Any, n: int) -> None:
    if (threshold is None) == (knn is None):
        raise TypeError(
            "ipx.graph() needs exactly one of threshold= or knn=.\n"
            "  threshold=t  edge when S[i,j] >= t (0 <= t <= 1)\n"
            "  knn=k        edge i → j for the k most similar j (mutual=True: both ways)"
        )
    if threshold is not None:
        if isinstance(threshold, str):
            raise TypeError(
                "threshold='auto' needs a community detector, so it only exists in ipx.cluster().\n"
                "  Use ipx.cluster(similarity=S) or give a number: ipx.graph(..., threshold=0.6)"
            )
        if not 0 <= threshold <= 1:
            raise ValueError(f"threshold must be in [0, 1]; got {threshold!r}.")
    if knn is not None and (
        isinstance(knn, bool) or not isinstance(knn, int | np.integer) or not 1 <= knn < n
    ):
        raise ValueError(f"knn must be an integer with 1 <= knn < n={n}; got {knn!r}.")


def graph(
    *,
    similarity: ArrayLike | pd.DataFrame | None = None,
    distance: ArrayLike | pd.DataFrame | None = None,
    nodes: Sequence[Hashable] | None = None,
    threshold: float | None = None,
    knn: int | None = None,
    mutual: bool = False,
    symmetrize: bool = False,
    to_similarity: Literal["linear", "inverse", "gaussian"] | Any = "linear",
    sigma: float | Literal["median"] = "median",
    self_loops: bool = False,
) -> nx.Graph:
    """Build a networkx graph from a similarity or a distance matrix.

    Parameters
    ----------
    similarity, distance : array_like or DataFrame
        Exactly one of them. A labelled DataFrame provides the node names.
    nodes : sequence, optional
        Node labels; default the DataFrame index or ``range(n)``.
    threshold : float, optional
        Edge when ``S[i, j] >= threshold``. ``Graph`` if S is symmetric,
        ``DiGraph`` otherwise. ``threshold=0`` gives the complete graph.
    knn : int, optional
        Edge ``i → j`` for the ``knn`` most similar ``j`` (``DiGraph``); with
        ``mutual=True`` only reciprocal neighbours (``Graph``).
    mutual : bool, default False
        Mutual kNN.
    symmetrize : bool, default False
        Turn a directed result into a ``Graph`` with weight ``max(S[i,j], S[j,i])``.
    to_similarity : {"linear", "inverse", "gaussian"} or callable, default "linear"
        Conversion of ``distance`` (U7).
    sigma : float or "median", default "median"
        Width of the gaussian conversion.
    self_loops : bool, default False
        Keep the diagonal as self-loops (threshold mode).

    Returns
    -------
    networkx.Graph or networkx.DiGraph
        Every node is present, isolated or not (D4). Edges carry ``weight``
        (similarity) and ``distance = 1 - weight``. NaN gives no edge.
    """
    if (similarity is None) == (distance is None):
        raise TypeError("ipx.graph() needs exactly one of similarity= or distance=.")
    if distance is not None:
        D, labels = as_matrix(distance, nodes, "distance")
        S = convert_distance(D, to_similarity, sigma)
    else:
        assert similarity is not None
        S, labels = as_matrix(similarity, nodes, "similarity")
        check_similarity_values(S)
    _check_mode(threshold, knn, S.shape[0])
    return similarity_graph(
        S,
        labels,
        threshold=threshold,
        knn=knn,
        mutual=mutual,
        symmetrize=symmetrize,
        self_loops=self_loops,
    )
