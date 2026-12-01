"""Gower similarity with entropy-based feature weights (``metric='gower'``).

Memory is O(n²): the numerator Σ wδs and the denominator Σ wδ are accumulated
feature by feature, in two passes when the weights need the per-feature
similarities (SPEC §11, D8).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import DTypeLike, NDArray

from infoplex._similarity.kernels import (
    Encoded,
    MultilabelMetric,
    categorical_kernel,
    encode,
    multilabel_kernel,
    numeric_kernel,
)
from infoplex._similarity.types import FeatureType
from infoplex._similarity.weighting import (
    EntropyEstimator,
    check_weighting,
    feature_entropy,
    needs_kernel,
    similarity_entropy,
)
from infoplex._validation import check_unknown_keys, format_options
from infoplex.exceptions import MissingDataError, MissingDataWarning

__all__ = ["Missing", "gower"]

Missing = Literal["pairwise", "raise", "drop_columns"]


def _kernel(
    enc: Encoded, value_range: float | None, multilabel_metric: MultilabelMetric
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    if enc.feature_type is FeatureType.NUMERIC:
        return numeric_kernel(enc.data.astype(np.float64), value_range)
    if enc.feature_type is FeatureType.CATEGORICAL:
        return categorical_kernel(enc.data.astype(np.intp))
    return multilabel_kernel(enc.data.astype(np.float64), enc.missing, multilabel_metric)


def _check_ranges(
    feature_ranges: Mapping[str, float] | None, types: Mapping[str, FeatureType]
) -> dict[str, float]:
    ranges = dict(feature_ranges or {})
    check_unknown_keys("feature_ranges", ranges, list(types))
    for col, value in ranges.items():
        if types[col] is not FeatureType.NUMERIC:
            raise ValueError(
                f"feature_ranges[{col!r}] was given, but {col!r} is {types[col].value}; "
                "ranges only apply to numeric features."
            )
        if not (isinstance(value, int | float) and math.isfinite(value) and value > 0):
            raise ValueError(f"feature_ranges[{col!r}] must be a positive number; got {value!r}.")
    return {k: float(v) for k, v in ranges.items()}


def _check_weights(weights: Mapping[str, float], columns: list[str]) -> None:
    check_unknown_keys("weights", weights, columns)
    for col, value in weights.items():
        if not (isinstance(value, int | float) and math.isfinite(value) and value >= 0):
            raise ValueError(f"weights[{col!r}] must be a non-negative number; got {value!r}.")


def gower(
    df: pd.DataFrame,
    types: Mapping[str, FeatureType],
    *,
    weighting: str | Callable[..., float] = "inverse_similarity_entropy",
    weights: Mapping[str, float] | None = None,
    feature_ranges: Mapping[str, float] | None = None,
    missing: Missing = "pairwise",
    multilabel_metric: MultilabelMetric = "jaccard",
    dtype: DTypeLike = np.float64,
    entropy_estimator: EntropyEstimator = "histogram",
) -> tuple[NDArray[Any], pd.DataFrame]:
    """Weighted Gower similarity of the rows of ``df``.

    Returns the n × n similarity matrix and the weights table (index = features,
    columns ``weight`` (sum 1), ``entropy_bits`` and ``type``).
    """
    check_weighting(weighting)
    columns = [str(c) for c in df.columns]
    if weights is not None:
        _check_weights(weights, columns)
    ranges = _check_ranges(feature_ranges, types)
    encoded = [encode(df[col], types[col]) for col in df.columns]

    if missing == "drop_columns":
        kept = [e for e in encoded if not e.missing.any()]
        if not kept:
            raise MissingDataError(
                "missing='drop_columns' dropped every column: all of them have missing values.\n"
                "  Options: missing='pairwise' (Gower pairwise deletion) or impute the data first"
            )
        encoded = kept

    w = np.zeros(len(encoded))
    entropy = np.full(len(encoded), np.nan)
    for k, enc in enumerate(encoded):
        value_range = ranges.get(enc.name)
        if weights is not None:
            w[k] = float(weights.get(enc.name, 1.0))
        elif weighting == "uniform":
            w[k] = 1.0
        elif weighting == "feature_entropy":
            entropy[k] = feature_entropy(enc)
            w[k] = entropy[k]
        elif needs_kernel(weighting):
            s, comparable = _kernel(enc, value_range, multilabel_metric)
            if callable(weighting):
                value = float(weighting(df[enc.name], s, comparable))
                if not (math.isfinite(value) and value >= 0):
                    raise ValueError(
                        f"the weighting callable returned {value!r} for {enc.name!r}; "
                        "weights must be finite and non-negative."
                    )
                w[k] = value
            else:
                entropy[k] = similarity_entropy(s, comparable, entropy_estimator)
                if weighting == "similarity_entropy":
                    w[k] = entropy[k]
                else:
                    w[k] = 1.0 / entropy[k] if entropy[k] > 0 else 0.0
            del s, comparable

    if not np.any(w > 0):
        raise ValueError(
            "every feature weight is 0, so the similarity is undefined.\n"
            "  Options: weighting='uniform', explicit weights={...}, "
            "or drop constant features (they get weight 0 with entropy weightings)"
        )

    n = len(df)
    num = np.zeros((n, n), dtype=dtype)
    den = np.zeros((n, n), dtype=dtype)
    for k, enc in enumerate(encoded):
        if w[k] == 0:
            continue
        s, comparable = _kernel(enc, ranges.get(enc.name), multilabel_metric)
        num += (w[k] * s).astype(dtype, copy=False)
        den += (w[k] * comparable).astype(dtype, copy=False)
        del s, comparable

    with np.errstate(divide="ignore", invalid="ignore"):
        S = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan).astype(dtype, copy=False)
    np.clip(S, 0.0, 1.0, out=S)

    n_nan = int(np.isnan(S).sum())
    if n_nan:
        message = (
            f"{n_nan} pairs have no feature observed in both rows, so their similarity is NaN "
            "(they get no edge).\n"
            "  Options: impute the data first, or drop rows with many missing values"
        )
        if missing == "raise":
            raise MissingDataError(message)
        warnings.warn(message, MissingDataWarning, stacklevel=4)

    total = w.sum()
    table = pd.DataFrame(
        {
            "weight": w / total,
            "entropy_bits": entropy,
            "type": [e.feature_type.value for e in encoded],
        },
        index=pd.Index([e.name for e in encoded]),
    )
    table = table.sort_values("weight", ascending=False, kind="stable")
    return S, table


def check_missing(missing: object) -> None:
    """Validate the ``missing`` option."""
    options = ("pairwise", "raise", "drop_columns")
    if missing not in options:
        raise ValueError(f"missing={missing!r} is not valid.\n  Options: {format_options(options)}")
