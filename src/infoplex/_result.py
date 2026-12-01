"""The result of ``ipx.cluster`` (U1, SPEC §7.2) and its explanation (SPEC §7.8)."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from infoplex._graphs.attributes import node_table
from infoplex._similarity.kernels import encode
from infoplex._similarity.types import FeatureType, infer_feature_types
from infoplex.information import adjusted_mutual_information, mutual_information
from infoplex.information.entropy import histogram_edges

__all__ = ["Clustering", "explain"]

LIFT_THRESHOLD = 1.5
MIN_SUPPORT = 2
EXPLAIN_COLUMNS = ["mutual_info_bits", "normalized", "adjusted", "top_value_by_cluster"]


@dataclass(frozen=True, repr=False, eq=False)
class Clustering:
    """Result of :func:`infoplex.cluster`.

    Attributes
    ----------
    labels : pandas.Series
        Community of each node (index = nodes, ``name='community'``, int64).
        Labels are canonical: 0 is the largest community (U18).
    communities : list of set
        ``communities[k]`` holds the nodes with label ``k``.
    modularity : float
        Modularity of the partition on ``graph`` (directed when ``graph`` is).
    graph : networkx.Graph or networkx.DiGraph
        Copy of the graph that was clustered, with ``community`` on the nodes.
    threshold : float or None
        Similarity threshold used to build the graph, if any.
    scan : pandas.DataFrame or None
        The threshold scan, only with ``threshold='auto'`` (R1).
    weights : pandas.DataFrame or None
        Feature weights (``weight``, ``entropy_bits``, ``type``), only when the
        similarity was computed from attributes.
    similarity : pandas.DataFrame or None
        The similarity matrix used, if any.
    params : mapping
        Effective parameters of the call.
    """

    labels: pd.Series
    communities: list[set[Hashable]]
    modularity: float
    graph: nx.Graph
    threshold: float | None = None
    scan: pd.DataFrame | None = None
    weights: pd.DataFrame | None = None
    similarity: pd.DataFrame | None = None
    params: Mapping[str, Any] = field(default_factory=dict)
    summary: Sequence[tuple[str, str]] = field(default=(), compare=False)

    @property
    def n_clusters(self) -> int:
        """Number of communities (singletons included)."""
        return len(self.communities)

    def annotate(self, G: nx.Graph, attr: str = "community") -> None:
        """Write the labels on the nodes of ``G`` (the only method that mutates).

        Raises ``KeyError`` if ``G`` has nodes that are not in the result.
        """
        missing = [n for n in G.nodes if n not in self.labels.index]
        if missing:
            raise KeyError(
                f"{len(missing)} nodes of G are not in the result (e.g. {missing[:3]!r})."
            )
        labels = self.labels.to_dict()
        for node in G.nodes:
            G.nodes[node][attr] = int(labels[node])

    def explain(
        self, data: pd.DataFrame | nx.Graph, *, attributes: Sequence[str] | None = None
    ) -> pd.DataFrame:
        """Mutual information between each variable and the clusters, in bits.

        Describes association, not validity: metadata are not ground truth
        (Peel et al. 2017). See SPEC §7.8 for the columns.
        """
        return explain(self.labels, data, attributes=attributes)

    def __repr__(self) -> str:
        head = (
            f"Clustering(n_nodes={len(self.labels)}, n_clusters={self.n_clusters}, "
            f"modularity={self.modularity:.2f})"
        )
        width = max([len("similarity"), *(len(k) for k, _ in self.summary)])
        lines = [f"  {key.ljust(width)} : {value}" for key, value in self.summary]
        return "\n".join([head, *lines])


def _format_edge(x: float) -> str:
    return f"{x:.4g}"


def _discretize(
    column: pd.Series, feature_type: FeatureType
) -> list[tuple[str, NDArray[np.intp], list[str]]]:
    """Return ``(name, codes, value_names)`` per variable; codes are -1 where missing.

    A multilabel feature yields one binary indicator per label.
    """
    enc = encode(column, feature_type)
    if feature_type is FeatureType.NUMERIC:
        x = enc.data.astype(np.float64)
        present = ~np.isnan(x)
        edges = histogram_edges(x[present]) if present.any() else np.array([0.0, 1.0])
        codes = np.full(x.size, -1, dtype=np.intp)
        bins = np.clip(np.searchsorted(edges, x[present], side="right") - 1, 0, len(edges) - 2)
        codes[present] = bins
        names = [
            f"[{_format_edge(edges[k])}, {_format_edge(edges[k + 1])})"
            for k in range(len(edges) - 1)
        ]
        return [(str(column.name), codes, names)]
    if feature_type is FeatureType.CATEGORICAL:
        return [(str(column.name), enc.data.astype(np.intp), [str(v) for v in enc.labels])]
    out = []
    for k, label in enumerate(enc.labels):
        codes = enc.data[:, k].astype(np.intp)
        codes[enc.missing] = -1
        out.append((str(label), codes, ["no", str(label)]))
    return out


def _top_values(
    codes: NDArray[np.intp], names: list[str], clusters: NDArray[np.int64], only: int | None = None
) -> dict[int, tuple[float, str]]:
    """Best value per cluster by lift p(v|c)/p(v), with support >= 2 and lift > 1.5."""
    present = codes >= 0
    codes, clusters = codes[present], clusters[present]
    n = codes.size
    best: dict[int, tuple[float, str]] = {}
    if n == 0:
        return best
    values = [only] if only is not None else range(len(names))
    for v in values:
        p_v = np.mean(codes == v)
        if p_v == 0:
            continue
        for c in np.unique(clusters):
            in_c = clusters == c
            support = int(np.sum(codes[in_c] == v))
            if support < MIN_SUPPORT:
                continue
            lift = (support / in_c.sum()) / p_v
            if lift > LIFT_THRESHOLD and lift > best.get(int(c), (0.0, ""))[0]:
                best[int(c)] = (float(lift), names[v])
    return best


def _association(
    codes: NDArray[np.intp], clusters: NDArray[np.int64]
) -> tuple[float, float, float]:
    """``(I(F; C) in bits, I / H(C), AMI)`` over the rows where F is present."""
    present = codes >= 0
    if not present.any():
        return (np.nan, np.nan, np.nan)
    x, c = codes[present], clusters[present]
    mi = mutual_information(x, c)
    _, counts = np.unique(c, return_counts=True)
    p = counts / counts.sum()
    h_c = float(-(p * np.log2(p)).sum())
    return (mi, mi / h_c if h_c > 0 else 0.0, adjusted_mutual_information(x, c))


def _format_top(best: Mapping[int, tuple[float, str]]) -> str:
    if not best:
        return "—"
    return " · ".join(f"{c}: {name}" for c, (_, name) in sorted(best.items()))


def explain(
    labels: pd.Series,
    data: pd.DataFrame | nx.Graph,
    *,
    attributes: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Explain a partition with the variables of ``data`` (SPEC §7.8, R6)."""
    table = node_table(data) if isinstance(data, nx.Graph) else data
    if not isinstance(table, pd.DataFrame):
        raise TypeError(f"expected a DataFrame or a networkx graph; got {type(data).__name__}.")
    missing = [n for n in labels.index if n not in table.index]
    if missing:
        raise KeyError(
            f"{len(missing)} clustered nodes are not in data (e.g. {missing[:3]!r}).\n"
            "  Pass the table (or graph) that was clustered."
        )
    if attributes is not None:
        attributes = [attributes] if isinstance(attributes, str) else list(attributes)
        unknown = [a for a in attributes if a not in table.columns]
        if unknown:
            raise KeyError(f"attributes not found: {unknown!r}.")
        table = table[attributes]
    table = table.loc[labels.index]
    clusters = labels.to_numpy(dtype=np.int64)
    types = infer_feature_types(table)
    rows: dict[str, tuple[float, float, float, str]] = {}
    for col in table.columns:
        candidates = _discretize(table[col], types[col])
        stats = [_association(codes, clusters) for _, codes, _ in candidates]
        if types[col] is FeatureType.MULTILABEL:
            # Each label is a binary indicator; report the most informative one.
            scored = [s for s in stats if not np.isnan(s[0])]
            best_stats = max(scored, key=lambda s: s[0]) if scored else (np.nan,) * 3
            best: dict[int, tuple[float, str]] = {}
            for _, codes, names in candidates:
                for k, item in _top_values(codes, names, clusters, only=1).items():
                    if item[0] > best.get(k, (0.0, ""))[0]:
                        best[k] = item
            top = _format_top(best)
        else:
            best_stats = stats[0]
            _, codes, names = candidates[0]
            top = _format_top(_top_values(codes, names, clusters))
        rows[str(col)] = (*best_stats, top)
    out = pd.DataFrame.from_dict(rows, orient="index", columns=EXPLAIN_COLUMNS)
    for col in EXPLAIN_COLUMNS[:3]:
        out[col] = out[col].astype(np.float64)
    return out.sort_values("adjusted", ascending=False, kind="stable", na_position="last")
