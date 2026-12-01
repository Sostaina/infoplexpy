"""Graph-type utilities: the only place that collapses or symmetrizes graphs (SPEC §9)."""

from __future__ import annotations

import math

import networkx as nx

__all__ = [
    "check_weights",
    "collapse_multigraph",
    "describe_graph_type",
    "symmetrize_sum",
]


def describe_graph_type(G: nx.Graph) -> str:
    """Return ``'nx.Graph'``, ``'nx.DiGraph'``, ``'nx.MultiGraph'`` or ``'nx.MultiDiGraph'``."""
    if G.is_multigraph():
        return "nx.MultiDiGraph" if G.is_directed() else "nx.MultiGraph"
    return "nx.DiGraph" if G.is_directed() else "nx.Graph"


def check_weights(G: nx.Graph, weight: str = "weight") -> None:
    """Raise ``ValueError`` if any edge weight is negative or not a finite number."""
    for u, v, data in G.edges(data=True):
        w = data.get(weight, 1)
        try:
            ok = math.isfinite(w) and w >= 0
        except TypeError:
            ok = False
        if not ok:
            raise ValueError(
                f"edge ({u!r}, {v!r}) has {weight}={w!r}; weights must be finite and "
                "non-negative numbers.\n"
                f"  Options: fix the weights, or pass weight=<another attribute>"
            )


def collapse_multigraph(G: nx.MultiGraph, weight: str = "weight") -> nx.Graph:
    """Collapse parallel edges into one whose ``weight`` is the sum (missing weight = 1).

    Node attributes are kept; edge attributes other than ``weight`` are dropped,
    because they cannot be merged in general.
    """
    H: nx.Graph = nx.DiGraph() if G.is_directed() else nx.Graph()
    H.graph.update(G.graph)
    H.add_nodes_from(G.nodes(data=True))
    for u, v, data in G.edges(data=True):
        w = data.get(weight, 1)
        if H.has_edge(u, v):
            H[u][v][weight] += w
        else:
            H.add_edge(u, v, **{weight: w})
    return H


def symmetrize_sum(G: nx.DiGraph, weight: str = "weight") -> nx.Graph:
    """Merge i→j and j→i into one undirected edge with ``weight`` = w(i,j) + w(j,i).

    The sum is used because, for communities, the two directions are flows that
    add up (SPEC §7.4). Node attributes are kept.
    """
    H = nx.Graph()
    H.graph.update(G.graph)
    H.add_nodes_from(G.nodes(data=True))
    for u, v, data in G.edges(data=True):
        w = data.get(weight, 1)
        if H.has_edge(u, v):
            H[u][v][weight] += w
        else:
            H.add_edge(u, v, **{weight: w})
    return H
