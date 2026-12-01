"""Parity with the frozen prototype ``sandbox/multiplex_network.py`` (SPEC §12.4).

Without missing values and with ``multilabel_metric='cosine'``, Gower with
``uniform`` and ``feature_entropy`` weights matches the prototype. Entropies are
compared in nats. ``similarity_entropy`` differs on purpose (D7).
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

import infoplex as ipx

SANDBOX = Path(__file__).resolve().parents[2] / "sandbox" / "multiplex_network.py"


@pytest.fixture(scope="module")
def prototype() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_prototype", SANDBOX)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["_prototype"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def table() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 40
    return pd.DataFrame(
        {
            "num": rng.normal(10, 3, n),
            "num2": rng.uniform(0, 100, n),
            "cat": rng.choice(["a", "b", "c"], n).astype(object),
            # One label per row: the prototype crashes on longer lists (D3).
            "multi": [[str(rng.choice(["x", "y", "z", "w"]))] for _ in range(n)],
        }
    )


@pytest.mark.parametrize("weighting", ["uniform", "feature_entropy"])
def test_gower_matches_prototype(
    prototype: ModuleType, table: pd.DataFrame, weighting: str
) -> None:
    expected = prototype.GowerSimilarity.calculate(table.copy(), weighting_strategy=weighting)
    got = ipx.similarity(table, weighting=weighting, multilabel_metric="cosine")
    assert np.allclose(got.to_numpy(), expected)


def test_feature_entropies_match_in_nats(prototype: ModuleType, table: pd.DataFrame) -> None:
    expected = prototype.GowerSimilarity.compute_column_entropies(table)
    got = ipx.similarity(table, weighting="feature_entropy").attrs["infoplex"]["weights"]
    for col, nats in expected.items():
        assert got.loc[col, "entropy_bits"] * math.log(2) == pytest.approx(nats)


def test_similarity_entropy_differs_by_design(prototype: ModuleType, table: pd.DataFrame) -> None:
    # D7: the prototype includes the diagonal and each pair twice.
    expected = prototype.GowerSimilarity.calculate(
        table.copy(), weighting_strategy="similarity_entropy"
    )
    got = ipx.similarity(table, weighting="similarity_entropy", multilabel_metric="cosine")
    assert not np.allclose(got.to_numpy(), expected)


def test_prototype_mutates_input_but_infoplex_does_not(prototype: ModuleType) -> None:  # D1
    df = pd.DataFrame({"x": [1.0, np.nan, 3.0], "c": ["a", None, "b"]})
    original = df.copy()
    # It fills the numeric column in place and then fails on DataFrame.applymap,
    # removed in pandas 3 (D13).
    with pytest.raises(AttributeError, match="applymap"):
        prototype.GowerSimilarity.handle_missing_values(df, "impute")
    assert not df.equals(original)
    df2 = original.copy()
    with pytest.warns(ipx.exceptions.MissingDataWarning):
        ipx.similarity(df2, weighting="uniform")
    pd.testing.assert_frame_equal(df2, original)


def test_prototype_nan_bugs_are_fixed(prototype: ModuleType) -> None:  # D2
    # A numeric NaN propagated to the whole row; now the feature is skipped for that pair.
    df = pd.DataFrame({"x": [1.0, np.nan, 3.0], "c": ["a", "a", "b"]})
    proto = prototype.GowerSimilarity.calculate(df.copy(), weighting_strategy="uniform")
    assert np.isnan(proto[1]).all()
    S = ipx.similarity(df, weighting="uniform")
    assert S.iloc[0, 1] == 1.0
    # A categorical NaN entered the comparison (the diagonal was not 1); now it is skipped.
    df = pd.DataFrame({"x": [0.0, 2.0], "c": ["a", None]})
    proto = prototype.GowerSimilarity.calculate(df.copy(), weighting_strategy="uniform")
    assert proto[1, 1] == pytest.approx(0.5)
    assert ipx.similarity(df, weighting="uniform").iloc[1, 1] == 1.0


def test_prototype_crashes_on_label_lists(prototype: ModuleType) -> None:  # D3
    df = pd.DataFrame({"m": [["a", "b"], ["a"]]})
    with pytest.raises(ValueError, match="ambiguous"):
        prototype.GowerSimilarity.calculate(df.copy(), weighting_strategy="uniform")
    assert ipx.similarity(df, weighting="uniform").iloc[0, 1] == pytest.approx(0.5)


def test_prototype_empty_label_set_bug_is_fixed(prototype: ModuleType) -> None:  # D3
    df = pd.DataFrame({"m": [[], ["a"]]})
    with pytest.raises(ValueError, match="ambiguous"):
        prototype.GowerSimilarity.calculate(df.copy(), weighting_strategy="uniform")
    S = ipx.similarity(df, weighting="uniform")
    assert S.iloc[0, 0] == 1.0
    assert S.iloc[0, 1] == 0.0


def test_prototype_range_bug_is_fixed(prototype: ModuleType) -> None:  # D5
    df = pd.DataFrame({"a": [0.0, 10.0], "b": [0.0, 1.0]})
    proto = prototype.GowerSimilarity.calculate(
        df.copy(), feature_ranges={"b": 2.0, "a": 5.0}, weighting_strategy="uniform"
    )
    assert proto.min() < 0  # dict order misaligned and no clipping
    S = ipx.similarity(df, weighting="uniform", feature_ranges={"b": 2.0, "a": 5.0})
    assert S.to_numpy().min() >= 0


def test_prototype_normalized_division_by_zero(prototype: ModuleType) -> None:  # D6
    df = pd.DataFrame({"k": [1.0, 1.0, 1.0]})
    with np.errstate(all="ignore"):
        proto = prototype.GowerSimilarity.calculate(
            df.copy(), weighting_strategy="inverse_similarity_entropy_normalized"
        )
    assert not np.isfinite(proto).all()
    with pytest.raises(ValueError, match="does not change"):
        ipx.similarity(df, weighting="inverse_similarity_entropy_normalized")
