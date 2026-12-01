"""Per-feature similarity kernels (SPEC §7.3).

Every kernel returns ``(s, comparable)``: ``s[i, j]`` in [0, 1] and the boolean
mask ``comparable[i, j]`` (δᵢⱼₖ), False when either value is missing. ``s`` is 0
where ``comparable`` is False, so it never carries NaN.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from enredado._similarity.types import FeatureType, is_missing, is_multilabel
from enredado.exceptions import FeatureTypeError

__all__ = [
    "Encoded",
    "categorical_kernel",
    "encode",
    "multilabel_kernel",
    "numeric_kernel",
]

MultilabelMetric = Literal["jaccard", "cosine"]
FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


class Encoded:
    """A column encoded for its kernel.

    ``data`` holds floats (numeric), integer codes with -1 for missing
    (categorical) or a binary label matrix (multilabel); ``missing`` is the
    boolean mask of missing rows; ``labels`` names the categories or labels.
    """

    __slots__ = ("data", "feature_type", "labels", "missing", "name")

    def __init__(
        self,
        name: str,
        feature_type: FeatureType,
        data: NDArray[np.float64] | NDArray[np.intp],
        missing: BoolArray,
        labels: list[object],
    ) -> None:
        self.name = name
        self.feature_type = feature_type
        self.data = data
        self.missing = missing
        self.labels = labels


def _as_hashable(value: object) -> object:
    if is_multilabel(value):
        return frozenset(value)  # type: ignore[call-overload]
    return value


def encode(column: pd.Series, feature_type: FeatureType) -> Encoded:
    """Encode one column for the kernel of ``feature_type``."""
    name = str(column.name)
    if feature_type is FeatureType.NUMERIC:
        try:
            x = pd.to_numeric(column, errors="raise").to_numpy(dtype=np.float64, na_value=np.nan)
        except (ValueError, TypeError) as err:
            raise FeatureTypeError(
                f"column {name!r} was declared numeric but has non-numeric values.\n"
                f"  Options: convert it first, or use feature_types={{{name!r}: 'categorical'}}"
            ) from err
        if np.isinf(x).any():
            raise ValueError(
                f"column {name!r} has infinite values; the numeric range would be infinite.\n"
                "  Options: replace them with NaN (treated as missing) or with finite values"
            )
        return Encoded(name, feature_type, x, np.isnan(x), [])
    values = column.tolist()
    missing = np.array([is_missing(v) for v in values], dtype=bool)
    if feature_type is FeatureType.CATEGORICAL:
        hashable = [None if m else _as_hashable(v) for v, m in zip(values, missing, strict=True)]
        codes, uniques = pd.factorize(pd.Series(hashable, dtype=object), use_na_sentinel=True)
        return Encoded(name, feature_type, codes.astype(np.intp), missing, list(uniques))
    # multilabel
    bad = [v for v, m in zip(values, missing, strict=True) if not m and not is_multilabel(v)]
    if bad:
        raise FeatureTypeError(
            f"column {name!r} was declared multilabel but has scalar values (e.g. {bad[0]!r}).\n"
            "  Options: make every non-missing value a list, or declare it 'categorical'"
        )
    label_names = sorted(
        {lab for v, m in zip(values, missing, strict=True) if not m for lab in v}, key=str
    )
    index = {lab: k for k, lab in enumerate(label_names)}
    matrix = np.zeros((len(values), len(label_names)), dtype=np.float64)
    for i, (v, m) in enumerate(zip(values, missing, strict=True)):
        if not m:
            for lab in v:
                matrix[i, index[lab]] = 1.0
    return Encoded(name, feature_type, matrix, missing, list(label_names))


def _comparable(missing: BoolArray) -> BoolArray:
    present = ~missing
    out: BoolArray = present[:, None] & present[None, :]
    return out


def numeric_kernel(x: FloatArray, value_range: float | None = None) -> tuple[FloatArray, BoolArray]:
    """``1 - |xᵢ - xⱼ| / R`` clipped to [0, 1]; ``R = 0`` gives 1."""
    missing = np.isnan(x)
    comparable = _comparable(missing)
    if value_range is None:
        present = x[~missing]
        value_range = float(present.max() - present.min()) if present.size else 0.0
    if value_range == 0:
        s = np.ones((x.size, x.size))
    else:
        filled = np.where(missing, 0.0, x)
        s = 1.0 - np.abs(filled[:, None] - filled[None, :]) / value_range
        np.clip(s, 0.0, 1.0, out=s)
    s[~comparable] = 0.0
    return s, comparable


def categorical_kernel(codes: NDArray[np.intp]) -> tuple[FloatArray, BoolArray]:
    """1 if both values are equal, 0 otherwise."""
    comparable = _comparable(codes < 0)
    s = (codes[:, None] == codes[None, :]).astype(np.float64)
    s[~comparable] = 0.0
    return s, comparable


def multilabel_kernel(
    matrix: FloatArray, missing: BoolArray, metric: MultilabelMetric = "jaccard"
) -> tuple[FloatArray, BoolArray]:
    """Jaccard (default, R3) or cosine (Ochiai) between label sets.

    Empty vs. empty is 1 and empty vs. non-empty is 0 (D3).
    """
    comparable = _comparable(missing)
    inter = matrix @ matrix.T
    size = matrix.sum(axis=1)
    both_empty = (size[:, None] == 0) & (size[None, :] == 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        if metric == "jaccard":
            denom = size[:, None] + size[None, :] - inter
        else:
            denom = np.sqrt(size[:, None] * size[None, :])
        s = np.where(denom > 0, inter / denom, 0.0)
    s[both_empty] = 1.0
    s[~comparable] = 0.0
    return s, comparable
