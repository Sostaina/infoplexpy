"""Table → labelled similarity matrix (U9, SPEC §7.3)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import DTypeLike

from enredado._similarity.gower import Missing, check_missing, gower
from enredado._similarity.kernels import MultilabelMetric
from enredado._similarity.types import infer_feature_types
from enredado._validation import check_option, format_options

__all__ = ["DEFAULT_WEIGHTING", "select_attributes", "similarity_table"]

# [ABIERTA Q2] provisional default until the weighting benchmark (R8).
DEFAULT_WEIGHTING = "inverse_similarity_entropy"


def select_attributes(df: pd.DataFrame, attributes: Sequence[str] | None) -> pd.DataFrame:
    """Return the requested columns, with an actionable error for unknown names."""
    if attributes is None:
        return df
    if isinstance(attributes, str):
        attributes = [attributes]
    unknown = [a for a in attributes if a not in df.columns]
    if unknown:
        raise KeyError(
            f"attributes not found: {format_options(unknown)}.\n"
            f"  Available: {format_options(list(df.columns))}"
        )
    return df[list(attributes)]


def similarity_table(
    df: pd.DataFrame,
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
    entropy_estimator: Literal["histogram", "binary"] = "histogram",
) -> pd.DataFrame:
    """Similarity of the rows of a DataFrame, as a labelled n × n DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"expected a pandas DataFrame; got {type(df).__name__}.")
    check_option("metric", metric, ("gower",))
    check_option("multilabel_metric", multilabel_metric, ("jaccard", "cosine"))
    check_missing(missing)
    if np.dtype(dtype) not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError(f"dtype must be float32 or float64; got {np.dtype(dtype)}.")
    data = select_attributes(df, attributes)
    if data.shape[0] == 0:
        raise ValueError("the table has no rows.")
    if data.shape[1] == 0:
        raise ValueError("the table has no columns to compare.")
    if not data.index.is_unique:
        dup = data.index[data.index.duplicated()].unique().tolist()[:3]
        raise ValueError(f"the index has duplicated labels (e.g. {dup}); nodes must be unique.")
    if not data.columns.is_unique:
        raise ValueError("the table has duplicated column names.")
    types = infer_feature_types(data, feature_types)
    S, weight_table = gower(
        data,
        types,
        weighting=weighting,
        weights=weights,
        feature_ranges=feature_ranges,
        missing=missing,
        multilabel_metric=multilabel_metric,
        dtype=dtype,
        entropy_estimator=entropy_estimator,
    )
    out = pd.DataFrame(S, index=data.index.copy(), columns=data.index.copy())
    meta: dict[str, Any] = {
        "metric": metric,
        "weighting": weighting if weights is None else "explicit",
        "weights": weight_table,
        "feature_types": {k: v.value for k, v in types.items()},
        "multilabel_metric": multilabel_metric,
    }
    out.attrs["enredado"] = meta
    return out
