"""Feature types and their inference from a DataFrame (SPEC §7.3)."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd

from enredado._validation import check_unknown_keys, format_options
from enredado.exceptions import FeatureTypeError

__all__ = [
    "FeatureType",
    "infer_feature_type",
    "infer_feature_types",
    "is_missing",
    "is_multilabel",
]

_ITERABLES = (list, tuple, set, frozenset, np.ndarray)


class FeatureType(StrEnum):
    """Type of a feature (column) for the similarity kernels."""

    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    MULTILABEL = "multilabel"


def is_multilabel(value: Any) -> bool:
    """Return True for a non-string iterable value (a set of labels)."""
    return isinstance(value, _ITERABLES)


def is_missing(value: Any) -> bool:
    """Return True only for NaN/None-like scalars; ``[]`` is not missing (D3)."""
    if is_multilabel(value):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def infer_feature_type(column: pd.Series) -> FeatureType:
    """Infer the type of one column.

    Numeric (not bool) → numeric; bool, string and category → categorical;
    object columns whose non-missing values are list/tuple/set → multilabel.
    A mix of iterables and scalars raises :class:`FeatureTypeError`.
    """
    dtype = column.dtype
    if pd.api.types.is_bool_dtype(dtype) or isinstance(dtype, pd.CategoricalDtype):
        return FeatureType.CATEGORICAL
    if pd.api.types.is_numeric_dtype(dtype):
        return FeatureType.NUMERIC
    values = [v for v in column.tolist() if not is_missing(v)]
    n_iterable = sum(is_multilabel(v) for v in values)
    if n_iterable == 0:
        return FeatureType.CATEGORICAL
    if n_iterable == len(values):
        return FeatureType.MULTILABEL
    raise FeatureTypeError(
        f"column {column.name!r} mixes label lists ({n_iterable} values) and scalars "
        f"({len(values) - n_iterable} values).\n"
        "  Options:\n"
        "    - make every non-missing value a list (use [] for 'no labels')\n"
        f"    - declare the type: feature_types={{{column.name!r}: 'categorical'}}"
    )


def infer_feature_types(
    df: pd.DataFrame, overrides: Mapping[str, str] | None = None
) -> dict[str, FeatureType]:
    """Infer the type of every column, applying user ``overrides`` (``feature_types``)."""
    overrides = dict(overrides or {})
    check_unknown_keys("feature_types", overrides, list(df.columns))
    valid = [t.value for t in FeatureType]
    types: dict[str, FeatureType] = {}
    for col in df.columns:
        if col in overrides:
            value = overrides[col]
            if value not in valid:
                raise FeatureTypeError(
                    f"feature_types[{col!r}]={value!r} is not valid.\n"
                    f"  Options: {format_options(valid)}"
                )
            types[col] = FeatureType(value)
        else:
            types[col] = infer_feature_type(df[col])
    return types
