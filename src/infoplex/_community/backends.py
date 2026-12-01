"""Community detectors on any networkx graph (SPEC §7.11, R2, U4)."""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Literal

import networkx as nx

from infoplex._graphs.utils import (
    check_weights,
    collapse_multigraph,
    describe_graph_type,
    symmetrize_sum,
)
from infoplex._validation import format_options
from infoplex.exceptions import UnsupportedGraphError

__all__ = [
    "Backend",
    "DirectedPolicy",
    "detect",
    "get_backend",
    "modularity",
    "prepare_graph",
    "register_backend",
]

Communities = list[set[Hashable]]
DetectFn = Callable[[nx.Graph, str, float, int | None], Communities]
DirectedPolicy = Literal["native", "symmetrize", "error"]


@dataclass(frozen=True)
class Backend:
    """A registered community detector."""

    name: str
    fn: DetectFn
    supports_directed: bool
    stochastic: bool


_REGISTRY: dict[str, Backend] = {}


def register_backend(
    name: str, fn: DetectFn, *, supports_directed: bool, stochastic: bool = True
) -> None:
    """Register a detector ``fn(G, weight, resolution, seed) -> list[set]`` (internal in v0.1)."""
    _REGISTRY[name] = Backend(name, fn, supports_directed, stochastic)


def _leiden(G: nx.Graph, weight: str, resolution: float, seed: int | None) -> Communities:
    # networkx 3.7 defaults to CPM; modularity keeps `resolution` comparable (SPEC §7.11).
    return list(
        nx.community.leiden_communities(
            G, weight=weight, resolution=resolution, metric="modularity", seed=seed
        )
    )


def _louvain(G: nx.Graph, weight: str, resolution: float, seed: int | None) -> Communities:
    return list(
        nx.community.louvain_communities(G, weight=weight, resolution=resolution, seed=seed)
    )


def _greedy(G: nx.Graph, weight: str, resolution: float, seed: int | None) -> Communities:
    return list(nx.community.greedy_modularity_communities(G, weight=weight, resolution=resolution))


def _label_propagation(
    G: nx.Graph, weight: str, resolution: float, seed: int | None
) -> Communities:
    return list(nx.community.asyn_lpa_communities(G, weight=weight, seed=seed))


register_backend("leiden", _leiden, supports_directed=True)
register_backend("louvain", _louvain, supports_directed=True)
register_backend("greedy_modularity", _greedy, supports_directed=True, stochastic=False)
# asyn_lpa propagates only along successors on a DiGraph: not a sound directed method.
register_backend("label_propagation", _label_propagation, supports_directed=False)


def get_backend(method: str) -> Backend:
    """Return the registered backend or raise ``ValueError`` listing the options."""
    try:
        return _REGISTRY[method]
    except (KeyError, TypeError):
        raise ValueError(
            f"method={method!r} is not valid.\n  Options: {format_options(list(_REGISTRY))}"
        ) from None


def _directed_methods() -> str:
    names = [b.name for b in _REGISTRY.values() if b.supports_directed]
    return format_options(names)


def prepare_graph(
    G: nx.Graph,
    method: str,
    *,
    directed: DirectedPolicy = "native",
    weight: str = "weight",
) -> tuple[nx.Graph, list[str]]:
    """Return a copy of ``G`` ready for ``method`` and notes on what was transformed.

    Multigraphs are collapsed (sum of weights); directed graphs follow the
    ``directed`` policy and are never symmetrized silently (U4).
    """
    if not isinstance(G, nx.Graph):
        raise TypeError(f"expected a networkx graph; got {type(G).__name__}.")
    if G.number_of_nodes() == 0:
        raise ValueError("the graph has no nodes.")
    if directed not in ("native", "symmetrize", "error"):
        raise ValueError(
            f"directed={directed!r} is not valid.\n  Options: 'native', 'symmetrize' or 'error'"
        )
    backend = get_backend(method)
    check_weights(G, weight)
    notes: list[str] = []
    H: nx.Graph
    if G.is_multigraph():
        H = collapse_multigraph(G, weight)
        notes.append(
            f"{describe_graph_type(G)} → collapsed to {describe_graph_type(H)} (sum of weights)"
        )
    else:
        H = G.copy()
    if H.is_directed():
        if directed == "error":
            raise UnsupportedGraphError(
                "the graph is directed and directed='error' was given.\n"
                "  Options:\n"
                f"    - directed='native'      (method={_directed_methods()})\n"
                "    - directed='symmetrize'  (merges i→j and j→i into one edge, weight = sum)"
            )
        if directed == "symmetrize":
            H = symmetrize_sum(H, weight)
            notes.append("symmetrized: i→j and j→i merged (weight = sum)")
        elif not backend.supports_directed:
            raise UnsupportedGraphError(
                f"method={method!r} does not support directed graphs.\n"
                "  Options:\n"
                f"    - method={_directed_methods()}  (native directed modularity)\n"
                "    - directed='symmetrize'  (merges i→j and j→i into one edge, weight = sum)"
            )
    return H, notes


def detect(
    G: nx.Graph,
    method: str,
    *,
    resolution: float = 1.0,
    weight: str = "weight",
    seed: int | None = None,
) -> Communities:
    """Run ``method`` on a prepared graph; every node ends in exactly one community."""
    if G.number_of_edges() == 0:
        return [{n} for n in G.nodes]
    communities = get_backend(method).fn(G, weight, resolution, seed)
    covered = set().union(*communities) if communities else set()
    communities = [set(c) for c in communities if c]
    communities.extend({n} for n in G.nodes if n not in covered)
    return communities


def modularity(
    G: nx.Graph, communities: Communities, *, weight: str = "weight", resolution: float = 1.0
) -> float:
    """Modularity (directed Leicht–Newman on a DiGraph); 0.0 for a graph without edges."""
    if G.number_of_edges() == 0 or G.size(weight=weight) == 0:
        return 0.0
    return float(nx.community.modularity(G, communities, weight=weight, resolution=resolution))
