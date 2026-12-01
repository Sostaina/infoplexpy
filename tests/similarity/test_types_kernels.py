from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from enredado._similarity.kernels import (
    categorical_kernel,
    encode,
    multilabel_kernel,
    numeric_kernel,
)
from enredado._similarity.types import (
    FeatureType,
    infer_feature_type,
    infer_feature_types,
    is_missing,
)
from enredado.exceptions import FeatureTypeError


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([1.0, 2.0, np.nan], FeatureType.NUMERIC),
        ([1, 2, 3], FeatureType.NUMERIC),
        ([True, False, True], FeatureType.CATEGORICAL),
        (["a", "b", None], FeatureType.CATEGORICAL),
        ([["a"], ("b", "c"), {"d"}, frozenset(), None], FeatureType.MULTILABEL),
        ([None, np.nan], FeatureType.NUMERIC),
    ],
)
def test_inference(values: list[object], expected: FeatureType) -> None:
    assert infer_feature_type(pd.Series(values, name="x")) is expected


def test_all_missing_object_column_is_categorical() -> None:
    assert infer_feature_type(pd.Series([None, None], dtype=object)) is FeatureType.CATEGORICAL


def test_category_dtype_is_categorical() -> None:
    s = pd.Series(pd.Categorical(["a", "b"]), name="x")
    assert infer_feature_type(s) is FeatureType.CATEGORICAL


def test_mixed_iterables_and_scalars_raise() -> None:
    with pytest.raises(FeatureTypeError, match="mixes label lists"):
        infer_feature_type(pd.Series([["a"], "b"], name="x"))


def test_overrides() -> None:
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    types = infer_feature_types(df, {"a": "categorical"})
    assert types == {"a": FeatureType.CATEGORICAL, "b": FeatureType.CATEGORICAL}
    with pytest.raises(ValueError, match="unknown keys"):
        infer_feature_types(df, {"z": "numeric"})
    with pytest.raises(FeatureTypeError, match="not valid"):
        infer_feature_types(df, {"a": "ordinal"})


def test_is_missing() -> None:  # D3
    assert is_missing(None)
    assert is_missing(np.nan)
    assert is_missing(pd.NA)
    assert not is_missing([])
    assert not is_missing("")
    assert not is_missing(0)


def test_numeric_kernel_with_range_and_missing() -> None:
    s, comp = numeric_kernel(np.array([0.0, 5.0, np.nan, 10.0]))
    assert s[0, 1] == pytest.approx(0.5)
    assert s[0, 3] == 0.0
    assert not comp[0, 2]
    assert s[0, 2] == 0.0
    s, _ = numeric_kernel(np.array([0.0, 5.0, 10.0]), value_range=4.0)  # D5: clipped
    assert s.min() == 0.0
    s, _ = numeric_kernel(np.array([3.0, 3.0]))
    assert np.all(s == 1.0)


def test_categorical_kernel() -> None:
    enc = encode(pd.Series(["a", "b", None, "a"], name="c"), FeatureType.CATEGORICAL)
    s, comp = categorical_kernel(enc.data.astype(np.intp))
    assert s[0, 3] == 1.0
    assert s[0, 1] == 0.0
    assert not comp[2, 2]  # D2: missing never matches missing


def test_multilabel_kernels() -> None:  # D3
    col = pd.Series([{"a", "b"}, ["b", "c"], [], (), None], name="m")
    enc = encode(col, FeatureType.MULTILABEL)
    jac, comp = multilabel_kernel(enc.data, enc.missing, "jaccard")
    cos, _ = multilabel_kernel(enc.data, enc.missing, "cosine")
    assert jac[0, 1] == pytest.approx(1 / 3)
    assert cos[0, 1] == pytest.approx(0.5)
    assert jac[2, 3] == 1.0
    assert cos[2, 3] == 1.0
    assert jac[0, 2] == 0.0
    assert not comp[0, 4]
    assert np.all(np.diag(jac)[:4] == 1.0)


def test_declared_types_are_validated() -> None:
    with pytest.raises(FeatureTypeError, match="declared numeric"):
        encode(pd.Series(["a", "b"], name="x"), FeatureType.NUMERIC)
    with pytest.raises(FeatureTypeError, match="declared multilabel"):
        encode(pd.Series(["a", ["b"]], name="x"), FeatureType.MULTILABEL)
    enc = encode(pd.Series([["a"], ["a"], ["b"]], name="x"), FeatureType.CATEGORICAL)
    s, _ = categorical_kernel(enc.data.astype(np.intp))
    assert s[0, 1] == 1.0
    assert s[0, 2] == 0.0
