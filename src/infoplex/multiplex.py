"""A container of graph layers over the same nodes (U13, SPEC §7.7).

The multiplex knows nothing about how a layer was built: it only handles
networkx graphs and never imports the similarity code (SPEC §5.2).
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Iterator, Mapping, MutableMapping
from typing import Literal

import networkx as nx

from infoplex._graphs.utils import check_weights, collapse_multigraph
from infoplex._validation import check_option, format_options

__all__ = ["Multiplex"]

Aggregate = Literal["sum", "mean", "max", "count"]
Normalize = Literal["mean", "sum"] | None


class Multiplex(MutableMapping[str, nx.Graph]):
    """Named graph layers over a common set of nodes, used like a dict.

    Parameters
    ----------
    layers : mapping of str to networkx graph, optional
        Initial layers. Every layer is copied on insertion.
    nodes : iterable, optional
        Fixed node set. Without it, the nodes are the union of the layers in
        insertion order (D10).

    Examples
    --------
    >>> import networkx as nx
    >>> import infoplex as ipx
    >>> mx = ipx.Multiplex({"a": nx.path_graph(3)})
    >>> mx["b"] = nx.DiGraph([(0, 2)])
    >>> mx.aggregate("sum").number_of_edges()
    5
    """

    def __init__(
        self,
        layers: Mapping[str, nx.Graph] | None = None,
        *,
        nodes: Iterable[Hashable] | None = None,
    ) -> None:
        self._layers: dict[str, nx.Graph] = {}
        self._fixed = nodes is not None
        self._nodes: list[Hashable] = list(dict.fromkeys(nodes)) if nodes is not None else []
        for name, graph in (layers or {}).items():
            self.add_layer(name, graph)

    @property
    def nodes(self) -> tuple[Hashable, ...]:
        """The nodes of the multiplex, in order."""
        return tuple(self._nodes)

    @property
    def is_directed(self) -> bool:
        """True if any layer is directed."""
        return any(g.is_directed() for g in self._layers.values())

    def add_layer(
        self,
        name: str,
        graph: nx.Graph,
        *,
        overwrite: bool = False,
        missing_nodes: Literal["add", "error"] = "add",
        extra_nodes: Literal["error", "drop"] = "error",
    ) -> None:
        """Add a copy of ``graph`` as layer ``name``.

        Parameters
        ----------
        name : str
            Layer name.
        graph : networkx graph
            Any of the four graph types (D11).
        overwrite : bool, default False
            Replace an existing layer instead of raising ``KeyError``.
        missing_nodes : {"add", "error"}, default "add"
            With fixed ``nodes``: add the nodes the layer lacks as isolated, or raise.
        extra_nodes : {"error", "drop"}, default "error"
            With fixed ``nodes``: raise on nodes outside the set, or drop them.
        """
        if not isinstance(name, str):
            raise TypeError(f"layer names must be strings; got {type(name).__name__}.")
        if not isinstance(graph, nx.Graph):
            raise TypeError(f"a layer must be a networkx graph; got {type(graph).__name__}.")
        check_option("missing_nodes", missing_nodes, ("add", "error"))
        check_option("extra_nodes", extra_nodes, ("error", "drop"))
        if name in self._layers and not overwrite:
            raise KeyError(
                f"layer {name!r} already exists. Use mx[{name!r}] = G or overwrite=True."
            )
        layer = graph.copy()
        if self._fixed:
            known = set(self._nodes)
            extra = [n for n in layer.nodes if n not in known]
            if extra and extra_nodes == "error":
                raise ValueError(
                    f"layer {name!r} has {len(extra)} nodes outside the multiplex "
                    f"(e.g. {extra[:3]!r}).\n  Options: extra_nodes='drop', or create the "
                    "Multiplex without nodes= to use the union of the layers"
                )
            layer.remove_nodes_from(extra)
            absent = [n for n in self._nodes if n not in layer]
            if absent and missing_nodes == "error":
                raise ValueError(
                    f"layer {name!r} lacks {len(absent)} nodes of the multiplex "
                    f"(e.g. {absent[:3]!r}).\n  Option: missing_nodes='add' adds them isolated"
                )
            layer.add_nodes_from(absent)
        self._layers[name] = layer
        if not self._fixed:
            self._nodes = list(dict.fromkeys(n for g in self._layers.values() for n in g.nodes))

    def __getitem__(self, name: str) -> nx.Graph:
        try:
            return self._layers[name]
        except KeyError:
            raise KeyError(
                f"no layer {name!r}. Layers: {format_options(list(self._layers))}"
            ) from None

    def __setitem__(self, name: str, graph: nx.Graph) -> None:
        self.add_layer(name, graph, overwrite=True)

    def __delitem__(self, name: str) -> None:
        self[name]
        del self._layers[name]
        if not self._fixed:
            self._nodes = list(dict.fromkeys(n for g in self._layers.values() for n in g.nodes))

    def __iter__(self) -> Iterator[str]:
        return iter(self._layers)

    def __len__(self) -> int:
        return len(self._layers)

    def __repr__(self) -> str:
        lines = [f"Multiplex({len(self._nodes)} nodes, {len(self._layers)} layers)"]
        width = max((len(n) for n in self._layers), default=0)
        for name, g in self._layers.items():
            kind = type(g).__name__
            lines.append(f"  {name.ljust(width)}   {kind:<12} {g.number_of_edges():>5} edges")
        return "\n".join(lines)

    def _layer_edges(
        self, name: str, weight: str, normalize: Normalize, both_directions: bool
    ) -> dict[tuple[Hashable, Hashable], float]:
        layer = self._layers[name]
        check_weights(layer, weight)
        simple = collapse_multigraph(layer, weight) if layer.is_multigraph() else layer
        edges = {(u, v): float(d.get(weight, 1)) for u, v, d in simple.edges(data=True)}
        if both_directions:
            # An undirected layer in a directed aggregate contributes both directions;
            # they are expanded before normalizing so every layer weighs the same (R5).
            edges.update({(v, u): w for (u, v), w in list(edges.items()) if u != v})
        if normalize is not None and edges:
            total = sum(edges.values())
            scale = total / len(edges) if normalize == "mean" else total
            if scale > 0:
                edges = {e: w / scale for e, w in edges.items()}
        return edges

    def aggregate(
        self,
        method: Aggregate = "sum",
        *,
        layer_weights: Mapping[str, float] | None = None,
        normalize: Normalize = "mean",
        weight: str = "weight",
    ) -> nx.Graph:
        """Combine the layers into one graph.

        Parameters
        ----------
        method : {"sum", "mean", "max", "count"}, default "sum"
            ``mean`` divides the sum by the number of layers; ``count`` is the
            number of layers with the edge (it ignores ``normalize`` and
            ``layer_weights``).
        layer_weights : mapping, optional
            Multiplier of each layer (default 1), applied after ``normalize``.
        normalize : {"mean", "sum"} or None, default "mean"
            Per-layer normalization before aggregating (R5): ``'mean'`` gives
            every layer mean edge weight 1, ``'sum'`` total weight 1.
        weight : str, default "weight"
            Edge attribute read from the layers and written in the result.

        Returns
        -------
        networkx.Graph or networkx.DiGraph
            ``DiGraph`` if any layer is directed (undirected layers contribute
            both directions); multigraph layers are collapsed first.
        """
        check_option("method", method, ("sum", "mean", "max", "count"))
        check_option("normalize", normalize, ("mean", "sum", None))
        if not self._layers:
            raise ValueError("the multiplex has no layers.")
        weights = dict(layer_weights or {})
        for key, value in weights.items():
            ok = isinstance(value, int | float) and not isinstance(value, bool)
            if not (ok and math.isfinite(value) and value >= 0):
                raise ValueError(
                    f"layer_weights[{key!r}] must be a finite number >= 0; got {value!r}."
                )
        unknown = [k for k in weights if k not in self._layers]
        if unknown:
            raise KeyError(
                f"layer_weights has unknown layers {format_options(unknown)}. "
                f"Layers: {format_options(list(self._layers))}"
            )
        directed = self.is_directed
        out: nx.Graph = nx.DiGraph() if directed else nx.Graph()
        out.add_nodes_from(self._nodes)
        totals: dict[tuple[Hashable, Hashable], float] = {}
        for name, layer in self._layers.items():
            use_norm = None if method == "count" else normalize
            factor = 1.0 if method == "count" else float(weights.get(name, 1.0))
            expand = directed and not layer.is_directed()
            for e, w in self._layer_edges(name, weight, use_norm, expand).items():
                value = 1.0 if method == "count" else w * factor
                edge = e
                if not directed and e not in totals and (e[1], e[0]) in totals:
                    edge = (e[1], e[0])
                if method == "max":
                    totals[edge] = max(totals.get(edge, 0.0), value)
                else:
                    totals[edge] = totals.get(edge, 0.0) + value
        n_layers = len(self._layers)
        for (u, v), w in totals.items():
            out.add_edge(u, v, **{weight: w / n_layers if method == "mean" else w})
        return out

    def to_multigraph(self) -> nx.MultiGraph:
        """All layers in one multigraph; each edge keeps its data plus ``layer``."""
        out: nx.MultiGraph = nx.MultiDiGraph() if self.is_directed else nx.MultiGraph()
        out.add_nodes_from(self._nodes)
        for name, layer in self._layers.items():
            for u, v, d in layer.edges(data=True):
                out.add_edge(u, v, **{**d, "layer": name})
                if out.is_directed() and not layer.is_directed() and u != v:
                    out.add_edge(v, u, **{**d, "layer": name})
        return out
