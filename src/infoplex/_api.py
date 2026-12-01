"""Public entry points that dispatch on the input type (SPEC §7.1)."""

from __future__ import annotations

import inspect
import math
import warnings
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import networkx as nx
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, DTypeLike, NDArray

from infoplex._community.backends import (
    DirectedPolicy,
    detect,
    get_backend,
    modularity,
    prepare_graph,
)
from infoplex._community.partition import canonical_partition
from infoplex._graphs.attributes import node_table
from infoplex._graphs.construction import as_matrix, similarity_graph
from infoplex._graphs.threshold import select_threshold
from infoplex._graphs.utils import collapse_multigraph, describe_graph_type
from infoplex._result import Clustering
from infoplex._similarity.api import DEFAULT_WEIGHTING, similarity_table
from infoplex._similarity.conversion import (
    check_similarity_values,
    describe_conversion,
)
from infoplex._similarity.conversion import (
    to_similarity as convert_distance,
)
from infoplex._similarity.gower import Missing
from infoplex._similarity.kernels import MultilabelMetric
from infoplex._validation import RandomState, check_option, derive_seed, make_rng
from infoplex.multiplex import Multiplex

__all__ = ["cluster", "similarity"]


def similarity(
    data: pd.DataFrame | nx.Graph,
    /,
    *,
    attributes: Sequence[str] | None = None,
    metric: Literal["gower"] = "gower",
    weighting: str | Callable[..., float] = DEFAULT_WEIGHTING,
    weights: Mapping[str, float] | None = None,
    feature_types: Mapping[str, str] | None = None,
    feature_ranges: Mapping[str, float] | None = None,
    missing: Missing = "pairwise",
    multilabel_metric: MultilabelMetric = "jaccard",
    dtype: DTypeLike = np.float64,
) -> pd.DataFrame:
    """Pairwise similarity of the rows of a table or the nodes of a graph.

    Parameters
    ----------
    data : DataFrame or networkx graph
        A table (rows = nodes) or a graph whose node attributes are compared.
    attributes : sequence of str, optional
        Columns (or node attributes) to use; all by default.
    metric : {"gower"}, default "gower"
        Similarity metric.
    weighting : str or callable, default "inverse_similarity_entropy"
        ``'uniform'``, ``'feature_entropy'``, ``'similarity_entropy'``
        (experimental), ``'inverse_similarity_entropy'`` or a
        ``WeightingStrategy`` callable. Provisional default (R8).
    weights : mapping, optional
        Explicit weights per column; they take priority over ``weighting``.
        Columns without a key get weight 1.
    feature_types : mapping, optional
        Overrides of the inferred types (``'numeric'``, ``'categorical'``,
        ``'multilabel'``).
    feature_ranges : mapping, optional
        Range ``R`` of numeric features; values farther apart get similarity 0.
    missing : {"pairwise", "raise", "drop_columns"}, default "pairwise"
        Gower pairwise deletion, raise when a pair has nothing in common, or
        drop the columns with missing values.
    multilabel_metric : {"jaccard", "cosine"}, default "jaccard"
        Similarity between label sets (R3).
    dtype : float32 or float64, default float64
        Precision of the result.

    Returns
    -------
    pandas.DataFrame
        n × n, ``index`` = ``columns`` = nodes, values in [0, 1] or NaN, with
        metadata (``weights``, ``feature_types``) in ``S.attrs["infoplex"]``.
    """
    table = node_table(data) if isinstance(data, nx.Graph) else data
    return similarity_table(
        table,
        attributes=attributes,
        metric=metric,
        weighting=weighting,
        weights=weights,
        feature_types=feature_types,
        feature_ranges=feature_ranges,
        missing=missing,
        multilabel_metric=multilabel_metric,
        dtype=dtype,
    )


# --- ipx.cluster ------------------------------------------------------------------------------

_SIMILARITY_INPUTS = frozenset({"table", "reweight", "combine", "replace"})
_BUILD_INPUTS = frozenset({"table", "combine", "replace", "similarity", "distance"})
_GRAPH_INPUTS = frozenset({"graph", "reweight", "combine", "replace", "multiplex"})
_ATTRIBUTE_INPUTS = frozenset({"reweight", "combine", "replace"})

# Parameter → (input kinds where it applies, how to say it). U10: one table, no scattered ifs.
_APPLIES: dict[str, tuple[frozenset[str], str]] = {
    **dict.fromkeys(
        ["nodes"],
        (frozenset({"similarity", "distance"}), "matrix input (similarity= or distance=)"),
    ),
    **dict.fromkeys(["to_similarity", "sigma"], (frozenset({"distance"}), "distance= input")),
    **dict.fromkeys(
        [
            "metric",
            "weighting",
            "weights",
            "feature_types",
            "feature_ranges",
            "missing",
            "multilabel_metric",
        ],
        (_SIMILARITY_INPUTS, "tabular input (DataFrame, or graph with attributes=)"),
    ),
    **dict.fromkeys(
        ["threshold", "knn", "mutual", "candidates", "null_samples"],
        (
            _BUILD_INPUTS,
            "inputs that build a graph (DataFrame, similarity=, distance=, "
            "or attributes= with how='combine' or 'replace')",
        ),
    ),
    **dict.fromkeys(
        ["aggregate", "layer_weights", "normalize"],
        (frozenset({"multiplex", "combine"}), "Multiplex input or how='combine'"),
    ),
    "weight": (_GRAPH_INPUTS, "graph input (networkx graph or Multiplex)"),
}

_HOW_MESSAGE = (
    "attributes= requires how= to say how structure and attributes combine:\n"
    "  how='reweight'  keep G's edges, weight × attribute similarity   (\"connected AND similar\")\n"  # noqa: E501 - text of USAGE Paso 5
    "  how='combine'   add a similarity layer and aggregate             (\"connected OR similar\")\n"  # noqa: E501 - text of USAGE Paso 5
    "  how='replace'   ignore G's edges, cluster by attributes only"
)

_ARRAY_MESSAGE = (
    "ipx.cluster() got a numpy array as positional input, which is ambiguous.\n"
    "  If it is a similarity matrix:  ipx.cluster(similarity=S)\n"
    "  If it is a distance matrix:    ipx.cluster(distance=S)\n"
    "  If it is a feature table:      ipx.cluster(pd.DataFrame(S, columns=[...]))"
)


def _is_default(value: Any, default: Any) -> bool:
    if value is default:
        return True
    if isinstance(value, np.ndarray | pd.DataFrame | pd.Series | pd.Index):
        return False
    try:
        return bool(value == default)
    except (TypeError, ValueError):
        return False


@dataclass
class _Run:
    """Mutable state of one ``cluster`` call."""

    kind: str
    params: dict[str, Any]
    summary: list[tuple[str, str]] = field(default_factory=list)
    nodes: list[Hashable] = field(default_factory=list)
    node_index: pd.Index | None = None
    weights: pd.DataFrame | None = None
    similarity: pd.DataFrame | None = None
    threshold: float | None = None
    scan: pd.DataFrame | None = None


def _input_kind(data: Any, similarity: Any, distance: Any, attributes: Any, how: Any) -> str:
    given = [x is not None for x in (data, similarity, distance)]
    if isinstance(data, np.ndarray):
        raise TypeError(_ARRAY_MESSAGE)
    if sum(given) != 1:
        raise TypeError(
            "ipx.cluster() needs exactly one input: a table or graph as first argument, "
            "similarity= or distance=."
        )
    if similarity is not None:
        return "similarity"
    if distance is not None:
        return "distance"
    if isinstance(data, Multiplex):
        return "multiplex"
    if isinstance(data, nx.Graph):
        if attributes is None:
            if how is not None:
                raise TypeError("how= needs attributes=: the node attributes to compare.")
            return "graph"
        if how is None:
            raise TypeError(_HOW_MESSAGE)
        check_option("how", how, ("reweight", "combine", "replace"))
        return str(how)
    if isinstance(data, pd.DataFrame):
        return "table"
    raise TypeError(
        f"ipx.cluster() does not accept {type(data).__name__}.\n"
        "  Options: a pandas DataFrame, a networkx graph, an ipx.Multiplex, "
        "similarity= or distance="
    )


def _check_applicable(kind: str, values: Mapping[str, Any], defaults: Mapping[str, Any]) -> None:
    for name, (kinds, where) in _APPLIES.items():
        if kind in kinds or _is_default(values[name], defaults[name]):
            continue
        raise TypeError(f"{name}= only applies to {where}.")
    if kind not in _ATTRIBUTE_INPUTS and values["attributes"] is not None:
        raise TypeError("attributes= only applies to graph input (a networkx graph).")
    if kind not in _ATTRIBUTE_INPUTS and values["how"] is not None:
        raise TypeError("how= only applies to graph input with attributes=.")
    if values["mutual"] and values["knn"] is None:
        raise TypeError("mutual= only applies with knn= (mutual k-nearest neighbours).")


def _seeds(random_state: RandomState) -> tuple[int | None, np.random.Generator]:
    if random_state is None:
        return None, np.random.default_rng()
    rng = make_rng(random_state)
    return derive_seed(rng), rng


def _community_line(method: str, directed: bool, random_state: RandomState) -> str:
    line = method + (" (directed modularity)" if directed else "")
    if random_state is None:
        return f"{line}, random_state=None (not reproducible)"
    if isinstance(random_state, np.random.Generator):
        return f"{line}, random_state=Generator"
    return f"{line}, random_state={random_state}"


def _graph_line(run: _Run, G: nx.Graph, knn: int | None, mutual: bool) -> str:
    if knn is not None:
        mode = f"knn={knn}" + (", mutual" if mutual else "")
    elif run.scan is not None:
        mode = f"threshold={run.threshold:.2f} (auto)"
    else:
        mode = f"threshold={run.threshold:.2f}"
    return f"{mode}, {G.number_of_edges()} edges, directed={G.is_directed()}"


def _validate_common(method: str, resolution: float, directed: str) -> None:
    get_backend(method)
    check_option("directed", directed, ("native", "symmetrize", "error"))
    if isinstance(resolution, bool) or not isinstance(resolution, int | float):
        raise TypeError(f"resolution must be a number; got {type(resolution).__name__}.")
    if not (math.isfinite(resolution) and resolution > 0):
        raise ValueError(f"resolution must be a positive number; got {resolution!r}.")


def _build_and_detect(
    run: _Run,
    S: NDArray[np.float64],
    *,
    threshold: float | Literal["auto"],
    knn: int | None,
    mutual: bool,
    candidates: int | Sequence[float],
    null_samples: int,
    method: str,
    resolution: float,
    directed: DirectedPolicy,
    seed: int | None,
    rng: np.random.Generator,
) -> tuple[nx.Graph, list[set[Hashable]], float]:
    """Similarity matrix → graph (threshold or kNN) → communities."""
    n = S.shape[0]
    if knn is not None and not (isinstance(threshold, str) and threshold == "auto"):
        raise TypeError(
            "threshold= and knn= are exclusive: give a threshold or a number of neighbours."
        )
    if knn is not None:
        if isinstance(knn, bool) or not isinstance(knn, int | np.integer) or not 1 <= knn < n:
            raise ValueError(f"knn must be an integer with 1 <= knn < n={n}; got {knn!r}.")
    elif isinstance(threshold, str):
        check_option("threshold", threshold, ("auto",))
    elif (
        isinstance(threshold, bool)
        or not isinstance(threshold, int | float)
        or not 0 <= threshold <= 1
    ):
        raise ValueError(f"threshold must be 'auto' or a number in [0, 1]; got {threshold!r}.")

    def prepare(G: nx.Graph) -> nx.Graph:
        return prepare_graph(G, method, directed=directed)[0]

    def score(H: nx.Graph) -> tuple[list[set[Hashable]], float]:
        communities = detect(H, method, resolution=resolution, seed=seed)
        return communities, modularity(H, communities, resolution=resolution)

    if knn is None and threshold == "auto":
        choice = select_threshold(
            S,
            run.nodes,
            prepare=prepare,
            score=score,
            candidates=candidates,
            null_samples=null_samples,
            rng=rng,
        )
        run.threshold, run.scan = choice.threshold, choice.scan
        H, communities, q = choice.graph, choice.communities, choice.modularity
    else:
        if knn is None:
            run.threshold = float(threshold)
        H = prepare(similarity_graph(S, run.nodes, threshold=run.threshold, knn=knn, mutual=mutual))
        communities, q = score(H)
    run.summary.append(("graph", _graph_line(run, H, knn, mutual)))
    return H, communities, q


def _reweight(G: nx.Graph, S: pd.DataFrame, weight: str) -> nx.Graph:
    """Keep G's edges with w'(i, j) = w(i, j) · S(i, j); drop NaN or zero (SPEC §7.5)."""
    H = collapse_multigraph(G, weight) if G.is_multigraph() else G.copy()
    values = S.to_numpy()
    position = {node: i for i, node in enumerate(S.index)}
    drop = []
    for u, v, data in H.edges(data=True):
        s = values[position[u], position[v]]
        if not np.isfinite(s) or s == 0:
            drop.append((u, v))
        else:
            data[weight] = data.get(weight, 1) * float(s)
    H.remove_edges_from(drop)
    return H


def cluster(
    data: pd.DataFrame | nx.Graph | Multiplex | None = None,
    /,
    *,
    similarity: ArrayLike | pd.DataFrame | None = None,
    distance: ArrayLike | pd.DataFrame | None = None,
    nodes: Sequence[Hashable] | None = None,
    to_similarity: Literal["linear", "inverse", "gaussian"] | Callable[..., Any] = "linear",
    sigma: float | Literal["median"] = "median",
    attributes: Sequence[str] | None = None,
    how: Literal["reweight", "combine", "replace"] | None = None,
    metric: Literal["gower"] = "gower",
    weighting: str | Callable[..., float] = DEFAULT_WEIGHTING,
    weights: Mapping[str, float] | None = None,
    feature_types: Mapping[str, str] | None = None,
    feature_ranges: Mapping[str, float] | None = None,
    missing: Missing = "pairwise",
    multilabel_metric: MultilabelMetric = "jaccard",
    threshold: float | Literal["auto"] = "auto",
    knn: int | None = None,
    mutual: bool = False,
    candidates: int | Sequence[float] = 20,
    null_samples: int = 10,
    aggregate: Literal["sum", "mean", "max", "count"] = "sum",
    layer_weights: Mapping[str, float] | None = None,
    normalize: Literal["mean", "sum"] | None = "mean",
    method: Literal["leiden", "louvain", "greedy_modularity", "label_propagation"] = "leiden",
    resolution: float = 1.0,
    directed: DirectedPolicy = "native",
    weight: str = "weight",
    random_state: RandomState = None,
) -> Clustering:
    """Find communities in a table, a graph, a matrix or a multiplex.

    One function for every input (U3). Parameters that do not apply to the input
    raise ``TypeError`` (U10). See SPEC §7.1 for the full contract.

    Parameters
    ----------
    data : DataFrame, networkx graph or Multiplex, optional
        A feature table (similarity → graph → communities), a graph (communities
        on its edges), or a :class:`Multiplex` (aggregate → communities).
    similarity, distance : array_like or DataFrame, optional
        A declared matrix (U6). Distances are converted with ``to_similarity``.
    nodes : sequence, optional
        Node labels for a matrix; default the DataFrame index or ``range(n)``.
    to_similarity : {"linear", "inverse", "gaussian"} or callable, default "linear"
        Distance → similarity conversion (U7).
    sigma : float or "median", default "median"
        Width of the gaussian conversion.
    attributes : sequence of str, optional
        Node attributes of a graph input; requires ``how`` (U12).
    how : {"reweight", "combine", "replace"}, optional
        How structure and attributes combine (SPEC §7.5).
    metric, weighting, weights, feature_types, feature_ranges, missing, multilabel_metric
        Similarity options, as in :func:`infoplex.similarity`.
    threshold : float or "auto", default "auto"
        Similarity threshold; ``'auto'`` maximizes modularity over a
        degree-preserving null model (R1). Ignored when ``knn`` is given.
    knn : int, optional
        Build a k-nearest-neighbour graph instead.
    mutual : bool, default False
        Mutual kNN.
    candidates : int or sequence of float, default 20
        Number of quantile thresholds to scan, or the thresholds themselves.
    null_samples : int, default 10
        Randomized graphs per threshold; 0 uses raw modularity (not recommended).
    aggregate : {"sum", "mean", "max", "count"}, default "sum"
        How multiplex layers are combined (U14).
    layer_weights : mapping, optional
        Weight of each layer.
    normalize : {"mean", "sum"} or None, default "mean"
        Per-layer weight normalization before aggregating (R5).
    method : {"leiden", "louvain", "greedy_modularity", "label_propagation"}, default "leiden"
        Community detector (R2).
    resolution : float, default 1.0
        Modularity resolution.
    directed : {"native", "symmetrize", "error"}, default "native"
        Policy for directed graphs (U4).
    weight : str, default "weight"
        Edge attribute holding the weights of a graph input.
    random_state : int, Generator or None, default None
        Seed; ``None`` is not reproducible (U17).

    Returns
    -------
    Clustering
        Labels, communities, modularity, the clustered graph and diagnostics.
    """
    values = {k: v for k, v in locals().items() if k in _DEFAULTS}
    kind = _input_kind(data, similarity, distance, attributes, how)
    _check_applicable(kind, values, _DEFAULTS)
    _validate_common(method, resolution, directed)
    seed, rng = _seeds(random_state)
    params = {k: v for k, v in values.items() if k not in ("similarity", "distance", "data")}
    run = _Run(kind=kind, params=params)
    sim_options: dict[str, Any] = {
        "metric": metric,
        "weighting": weighting,
        "weights": weights,
        "feature_types": feature_types,
        "feature_ranges": feature_ranges,
        "missing": missing,
        "multilabel_metric": multilabel_metric,
    }
    build: dict[str, Any] = {
        "threshold": threshold,
        "knn": knn,
        "mutual": mutual,
        "candidates": candidates,
        "null_samples": null_samples,
        "method": method,
        "resolution": resolution,
        "directed": directed,
        "seed": seed,
        "rng": rng,
    }

    if kind in ("table", "replace"):
        if kind == "replace":
            assert isinstance(data, nx.Graph)
            table = node_table(data)
            run.summary.append(
                (
                    "input",
                    f"{describe_graph_type(data)} attributes {list(attributes or [])} "
                    "(how='replace': edges ignored)",
                )
            )
        else:
            assert isinstance(data, pd.DataFrame)
            table = data
            if data.shape[0] == data.shape[1] and data.index.equals(data.columns):
                warnings.warn(
                    "the DataFrame is square with the same labels in index and columns; it is "
                    "treated as a feature table.\n"
                    "  If it is a similarity matrix, use ipx.cluster(similarity=df).",
                    UserWarning,
                    stacklevel=2,
                )
            run.summary.append(("input", f"DataFrame ({data.shape[0]}×{data.shape[1]})"))
        S_df = similarity_table(table, attributes=attributes, **sim_options)
        run.similarity, run.weights = S_df, S_df.attrs["infoplex"]["weights"]
        run.nodes, run.node_index = list(S_df.index), S_df.index
        label = "weights" if weights is not None else f"weighting={_name(weighting)}"
        run.summary.append(("similarity", f"{metric}, {label}"))
        H, communities, q = _build_and_detect(run, S_df.to_numpy(np.float64), **build)
    elif kind in ("similarity", "distance"):
        matrix = similarity if kind == "similarity" else distance
        values_, labels = as_matrix(matrix, nodes, kind)  # type: ignore[arg-type]
        n = values_.shape[0]
        if kind == "distance":
            S = convert_distance(values_, to_similarity, sigma)
            run.summary.append(
                (
                    "input",
                    f"distance matrix ({n}×{n}) → similarity = {describe_conversion(to_similarity)}"
                    f"  [to_similarity={_name(to_similarity)!r}]",
                )
            )
        else:
            S = values_
            check_similarity_values(S)
            run.summary.append(("input", f"similarity matrix ({n}×{n})"))
        run.nodes = labels
        if isinstance(matrix, pd.DataFrame) and nodes is None:
            run.node_index = matrix.index
        run.similarity = pd.DataFrame(S, index=_index(run), columns=_index(run))
        H, communities, q = _build_and_detect(run, S, **build)
    elif kind == "multiplex":
        assert isinstance(data, Multiplex)
        G = data.aggregate(
            aggregate, layer_weights=layer_weights, normalize=normalize, weight=weight
        )
        run.nodes = list(data.nodes)
        run.summary.append(
            (
                "input",
                f"Multiplex({len(data)} layers) → aggregate={aggregate!r} → "
                f"{describe_graph_type(G)}",
            )
        )
        H, communities, q = _detect_on_graph(run, G, weight, method, resolution, directed, seed)
    elif kind == "combine":
        assert isinstance(data, nx.Graph)
        H, communities, q = _combine(
            run, data, attributes, sim_options, build, aggregate, layer_weights, normalize, weight
        )
    else:  # graph, reweight
        assert isinstance(data, nx.Graph)
        G = data
        run.nodes = list(G.nodes)
        if kind == "reweight":
            S_df = similarity_table(node_table(G), attributes=attributes, **sim_options)
            run.similarity, run.weights = S_df, S_df.attrs["infoplex"]["weights"]
            G = _reweight(G, S_df, weight)
            run.summary.append(
                (
                    "input",
                    f"{describe_graph_type(data)} reweighted by attributes "
                    f"{list(attributes or [])} (how='reweight')"
                    + (
                        f" ; {describe_graph_type(data)} → collapsed to "
                        f"{describe_graph_type(G)} (sum of weights)"
                        if data.is_multigraph()
                        else ""
                    ),
                )
            )
        else:
            run.summary.append(
                ("input", f"{describe_graph_type(G)} (structure only, weight={weight!r})")
            )
        H, communities, q = _detect_on_graph(run, G, weight, method, resolution, directed, seed)

    if kind in ("reweight", "combine"):
        # The weights changed, so a `distance` copied from the input would be stale.
        for _, _, d in H.edges(data=True):
            d.pop("distance", None)
    ordered, community_labels = canonical_partition(communities, _index(run))
    nx.set_node_attributes(H, community_labels.to_dict(), "community")
    run.summary.append(("community", _community_line(method, H.is_directed(), random_state)))
    return Clustering(
        labels=community_labels,
        communities=ordered,
        modularity=q,
        graph=H,
        threshold=run.threshold,
        scan=run.scan,
        weights=run.weights,
        similarity=run.similarity,
        params=params,
        summary=tuple(run.summary),
    )


def _name(value: Any) -> str:
    if callable(value):
        return getattr(value, "__name__", "callable")
    return str(value)


def _index(run: _Run) -> pd.Index:
    if run.node_index is not None:
        return run.node_index
    return pd.Index(run.nodes, tupleize_cols=False)


def _detect_on_graph(
    run: _Run,
    G: nx.Graph,
    weight: str,
    method: str,
    resolution: float,
    directed: DirectedPolicy,
    seed: int | None,
) -> tuple[nx.Graph, list[set[Hashable]], float]:
    H, notes = prepare_graph(G, method, directed=directed, weight=weight)
    # SPEC §7.2: the repr says when the graph was collapsed or symmetrized.
    for i, (key, value) in enumerate(run.summary):
        if key != "input" or not notes:
            continue
        pending = list(notes)
        collapse = [n for n in pending if "collapsed" in n]
        if "structure only" in value and collapse:
            value = collapse[0]
            pending.remove(collapse[0])
        if pending:
            value = " ; ".join([value, *pending])
        run.summary[i] = (key, value)
    communities = detect(H, method, resolution=resolution, weight=weight, seed=seed)
    return H, communities, modularity(H, communities, weight=weight, resolution=resolution)


def _combine(
    run: _Run,
    G: nx.Graph,
    attributes: Sequence[str] | None,
    sim_options: dict[str, Any],
    build: dict[str, Any],
    aggregate: Literal["sum", "mean", "max", "count"],
    layer_weights: Mapping[str, float] | None,
    normalize: Literal["mean", "sum"] | None,
    weight: str,
) -> tuple[nx.Graph, list[set[Hashable]], float]:
    """Multiplex {structure, attributes} aggregated, then communities (SPEC §7.5)."""
    S_df = similarity_table(node_table(G), attributes=attributes, **sim_options)
    run.similarity, run.weights = S_df, S_df.attrs["infoplex"]["weights"]
    run.nodes = list(S_df.index)
    # The attribute layer is built (and 'auto' chosen) on the attributes alone.
    layer_run = _Run(kind="table", params={}, nodes=run.nodes)
    layer, _, _ = _build_and_detect(layer_run, S_df.to_numpy(np.float64), **build)
    run.threshold, run.scan = layer_run.threshold, layer_run.scan
    attribute_layer = nx.DiGraph(layer) if layer.is_directed() else nx.Graph(layer)
    for _, _, d in attribute_layer.edges(data=True):
        d.pop("distance", None)
        if weight != "weight":
            d[weight] = d.pop("weight")
    mx = Multiplex({"structure": G, "attributes": attribute_layer}, nodes=run.nodes)
    combined = mx.aggregate(
        aggregate, layer_weights=layer_weights, normalize=normalize, weight=weight
    )
    run.summary.append(
        (
            "input",
            f"{describe_graph_type(G)} + attributes {list(attributes or [])} (how='combine', "
            f"aggregate={aggregate!r})",
        )
    )
    run.summary.extend(layer_run.summary)
    return _detect_on_graph(
        run,
        combined,
        weight,
        build["method"],
        build["resolution"],
        build["directed"],
        build["seed"],
    )


_DEFAULTS: dict[str, Any] = {
    name: p.default
    for name, p in inspect.signature(cluster).parameters.items()
    if p.default is not inspect.Parameter.empty
}
_DEFAULTS["data"] = None
