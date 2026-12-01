"""Automatic threshold selection by modularity excess over a null model (R1, SPEC §7.10).

Raw modularity is not comparable between graphs of different density: sparse
random graphs already have a high Q (Guimerà et al. 2004). Each candidate
threshold is scored by ΔQ = Q − Q_null, where Q_null is the mean modularity of
degree-preserving randomizations of the thresholded graph.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from infoplex._graphs.construction import similarity_graph
from infoplex.exceptions import ThresholdSelectionError

logger = logging.getLogger("infoplex")

__all__ = [
    "SCAN_COLUMNS",
    "ThresholdChoice",
    "candidate_thresholds",
    "randomize",
    "select_threshold",
]

SCAN_COLUMNS = [
    "threshold",
    "n_edges",
    "n_components",
    "n_isolated",
    "n_communities",
    "modularity",
    "null_mean",
    "null_std",
    "delta_q",
]

# Prepares a graph for the detector (multigraph collapse, directed policy).
Prepare = Callable[[nx.Graph], nx.Graph]
# Runs the detector with a fixed seed and returns (communities, modularity).
Score = Callable[[nx.Graph], tuple[list[set[Hashable]], float]]


@dataclass(frozen=True)
class ThresholdChoice:
    """The selected threshold, its graph and partition, and the full scan."""

    threshold: float
    graph: nx.Graph
    communities: list[set[Hashable]]
    modularity: float
    scan: pd.DataFrame


def candidate_thresholds(S: NDArray[np.float64], candidates: int | Sequence[float]) -> list[float]:
    """Quantiles of the off-diagonal similarities (deduplicated), or the user's list."""
    if not isinstance(candidates, int | np.integer):
        given = sorted({float(t) for t in candidates})
        if not given or any(not 0 <= t <= 1 for t in given):
            raise ValueError("candidates must be thresholds in [0, 1].")
        return given
    if isinstance(candidates, bool) or candidates < 1:
        raise ValueError(f"candidates must be a positive integer or a list; got {candidates!r}.")
    off = ~np.eye(S.shape[0], dtype=bool)
    values = S[off]
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ThresholdSelectionError("the similarity matrix has no finite off-diagonal value.")
    # Quantiles of the upper half: below the median the graph has density > 0.5 and
    # the degree-preserving null is undefined ([DECISIÓN] SPEC §7.10).
    qs = 0.5 + 0.5 * np.linspace(0.0, 1.0, int(candidates) + 2)[1:-1]
    return sorted({float(v) for v in np.quantile(values, qs)})


SWAPS_PER_EDGE = 10
MAX_NULL_DENSITY = 0.5
TRIES_PER_SWAP = 10


def randomize(G: nx.Graph, rng: np.random.Generator, weight: str = "weight") -> nx.Graph:
    """Degree-preserving randomization with ≈ 10·|E| edge swaps.

    Undirected: (a–b, c–d) → (a–d, c–b) or (a–c, b–d), as networkx
    ``double_edge_swap``; directed: (a→b, c→d) → (a→d, c→b), which keeps in- and
    out-degrees, as ``directed_edge_swap``. Swaps that would create a self-loop
    or a duplicate edge are rejected. Each edge keeps its weight while its
    endpoints move. It is a vectorized reimplementation: networkx spends seconds
    on rejected swaps in dense graphs ([DECISIÓN] SPEC §7.10).

    Raises
    ------
    networkx.NetworkXAlgorithmError
        If the swaps cannot be completed within ``10 × nswap`` attempts (graph
        complete, too dense or too small): the null model is undefined.
    """
    directed = G.is_directed()
    nodes = list(G.nodes)
    n = len(nodes)
    index = {node: i for i, node in enumerate(nodes)}
    triples = [(index[u], index[v], d.get(weight, 1)) for u, v, d in G.edges(data=True)]
    m = len(triples)
    if m < 2:
        raise nx.NetworkXAlgorithmError("fewer than 2 edges: no swap is possible.")
    src = np.array([t[0] for t in triples], dtype=np.int64)
    dst = np.array([t[1] for t in triples], dtype=np.int64)
    weights = [t[2] for t in triples]

    def keys(a: NDArray[np.int64], b: NDArray[np.int64]) -> NDArray[np.int64]:
        if directed:
            return a * n + b
        return np.minimum(a, b) * n + np.maximum(a, b)

    nswap = SWAPS_PER_EDGE * m
    max_tries = TRIES_PER_SWAP * nswap
    swaps = tries = 0
    # Proposals are drawn in batches; a batch accepts the valid swaps that touch
    # disjoint edges and create distinct new edges, so each accepted swap is valid
    # given the state before the batch.
    while swaps < nswap:
        if tries >= max_tries:
            raise nx.NetworkXAlgorithmError(
                f"only {swaps} of {nswap} edge swaps succeeded in {tries} attempts."
            )
        batch = int(min(max_tries - tries, max(64, m // 2)))
        tries += batch
        i = rng.integers(0, m, batch)
        j = rng.integers(0, m, batch)
        a, b, c, d = src[i], dst[i], src[j], dst[j]
        if not directed:
            flip = rng.integers(0, 2, batch).astype(bool)
            c, d = np.where(flip, d, c), np.where(flip, c, d)
        k1, k2 = keys(a, d), keys(c, b)
        present = np.sort(keys(src, dst))
        ok = (i != j) & (a != d) & (c != b) & (k1 != k2)
        ok &= ~_contains(present, k1) & ~_contains(present, k2)
        cand = np.nonzero(ok)[0]
        if cand.size == 0:
            continue
        rank = np.arange(cand.size)
        first_edge = np.full(m, cand.size, dtype=np.int64)
        np.minimum.at(first_edge, i[cand], rank)
        np.minimum.at(first_edge, j[cand], rank)
        new_keys = np.concatenate([k1[cand], k2[cand]])
        uniq, inverse = np.unique(new_keys, return_inverse=True)
        first_key = np.full(uniq.size, cand.size, dtype=np.int64)
        np.minimum.at(first_key, inverse, np.concatenate([rank, rank]))
        accept = (
            (first_edge[i[cand]] == rank)
            & (first_edge[j[cand]] == rank)
            & (first_key[inverse[: cand.size]] == rank)
            & (first_key[inverse[cand.size :]] == rank)
        )
        chosen = cand[accept][: nswap - swaps]
        ci, cj = i[chosen], j[chosen]
        dst[ci], src[cj], dst[cj] = d[chosen], c[chosen], b[chosen]
        swaps += chosen.size
    R: nx.Graph = nx.DiGraph() if directed else nx.Graph()
    R.add_nodes_from(nodes)
    R.add_edges_from(
        (nodes[u], nodes[v], {weight: w})
        for u, v, w in zip(src.tolist(), dst.tolist(), weights, strict=True)
    )
    return R


def _contains(sorted_keys: NDArray[np.int64], values: NDArray[np.int64]) -> NDArray[np.bool_]:
    pos = np.searchsorted(sorted_keys, values)
    pos = np.minimum(pos, sorted_keys.size - 1)
    out: NDArray[np.bool_] = sorted_keys[pos] == values
    return out


def density(G: nx.Graph) -> float:
    """Edges over possible edges (ordered pairs if directed), self-loops excluded."""
    n = G.number_of_nodes()
    if n < 2:
        return 0.0
    m = G.number_of_edges() - nx.number_of_selfloops(G)
    return float(m / (n * (n - 1) / (1 if G.is_directed() else 2)))


def _components(G: nx.Graph) -> int:
    if G.is_directed():
        return int(nx.number_weakly_connected_components(G))
    return int(nx.number_connected_components(G))


def select_threshold(
    S: NDArray[np.float64],
    labels: list[Hashable],
    *,
    prepare: Prepare,
    score: Score,
    candidates: int | Sequence[float] = 20,
    null_samples: int = 10,
    rng: np.random.Generator,
) -> ThresholdChoice:
    """Scan the candidate thresholds and keep the maximum ΔQ (ties → lowest threshold)."""
    if (
        isinstance(null_samples, bool)
        or not isinstance(null_samples, int | np.integer)
        or null_samples < 0
    ):
        raise ValueError(f"null_samples must be a non-negative integer; got {null_samples!r}.")
    rows = []
    kept: dict[float, tuple[nx.Graph, list[set[Hashable]], float]] = {}
    degenerate: list[float] = []
    for t in candidate_thresholds(S, candidates):
        G = prepare(similarity_graph(S, labels, threshold=t))
        row: dict[str, float] = dict.fromkeys(SCAN_COLUMNS, np.nan)
        row.update(
            threshold=t,
            n_edges=G.number_of_edges(),
            n_components=_components(G),
            n_isolated=nx.number_of_isolates(G),
        )
        if G.number_of_edges() == 0:
            rows.append(row)
            continue
        if null_samples and density(G) > MAX_NULL_DENSITY:
            degenerate.append(t)
            rows.append(row)
            continue
        communities, q = score(G)
        row.update(n_communities=len(communities), modularity=q)
        if null_samples == 0:
            row["delta_q"] = q
        else:
            try:
                null = [score(randomize(G, rng))[1] for _ in range(null_samples)]
            except (nx.NetworkXError, nx.NetworkXAlgorithmError):
                degenerate.append(t)
            else:
                row.update(
                    null_mean=float(np.mean(null)),
                    null_std=float(np.std(null)),
                    delta_q=q - float(np.mean(null)),
                )
        rows.append(row)
        if np.isfinite(row["delta_q"]):
            kept[t] = (G, communities, q)
    if degenerate:
        shown = ", ".join(f"{t:.3g}" for t in degenerate[:5])
        # Logged, not warned: with the default grid the sparsest candidate is often
        # too small for swaps, and a warning on every call is noise ([DECISIÓN] SPEC §7.10).
        logger.info(
            "%d candidate thresholds (%s) were discarded: their graph is too dense or too "
            "small for degree-preserving edge swaps (null model undefined).",
            len(degenerate),
            shown,
        )
    scan = pd.DataFrame(rows, columns=SCAN_COLUMNS)
    for col in ("n_edges", "n_components", "n_isolated"):
        scan[col] = scan[col].astype(np.int64)
    valid = scan[scan["delta_q"].notna()]
    if valid.empty:
        raise ThresholdSelectionError(
            "no candidate threshold produced a valid graph (no edges, or no null model).\n"
            "  Options:\n"
            "    - give a threshold: ipx.cluster(..., threshold=0.5)\n"
            "    - use neighbours: ipx.cluster(..., knn=5)\n"
            "    - use raw modularity: ipx.cluster(..., null_samples=0)"
        )
    best = valid["delta_q"].max()
    chosen = float(
        valid.loc[np.isclose(valid["delta_q"], best, rtol=0, atol=1e-12), "threshold"].min()
    )
    G, communities, q = kept[chosen]
    return ThresholdChoice(chosen, G, communities, q, scan)
