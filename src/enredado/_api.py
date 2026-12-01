"""Public entry points that dispatch on the input type (SPEC §7.1)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Literal

import networkx as nx
import numpy as np
import pandas as pd
from numpy.typing import DTypeLike

from enredado._graphs.attributes import node_table
from enredado._similarity.api import DEFAULT_WEIGHTING, similarity_table
from enredado._similarity.gower import Missing
from enredado._similarity.kernels import MultilabelMetric

__all__ = ["similarity"]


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
        metadata (``weights``, ``feature_types``) in ``S.attrs["enredado"]``.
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
