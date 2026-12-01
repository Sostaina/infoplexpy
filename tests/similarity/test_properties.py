"""Properties of SPEC §7.3, checked with hypothesis (SPEC §12.3)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import infoplex as ipx

LABELS = ["a", "b", "c", "d"]


@st.composite
def mixed_tables(draw: st.DrawFn) -> pd.DataFrame:
    n = draw(st.integers(min_value=2, max_value=30))
    num = draw(
        st.lists(
            st.one_of(st.none(), st.floats(-100, 100, allow_nan=False)), min_size=n, max_size=n
        )
    )
    cat = draw(
        st.lists(st.one_of(st.none(), st.sampled_from(["x", "y", "z"])), min_size=n, max_size=n)
    )
    multi = draw(
        st.lists(
            st.one_of(st.none(), st.lists(st.sampled_from(LABELS), unique=True, max_size=3)),
            min_size=n,
            max_size=n,
        )
    )
    return pd.DataFrame(
        {
            "num": [np.nan if v is None else v for v in num],
            "cat": pd.Series(cat, dtype=object),
            "multi": pd.Series([np.nan if v is None else v for v in multi], dtype=object),
        },
        index=[f"r{i}" for i in range(n)],
    )


def _similarity(df: pd.DataFrame, **kwargs: object) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return ipx.similarity(df, **kwargs)  # type: ignore[arg-type]
        except ValueError as err:  # every weight 0: a legitimate outcome for degenerate data
            assert "every feature weight is 0" in str(err)
            return pd.DataFrame()


SETTINGS = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@SETTINGS
@given(mixed_tables())
def test_symmetric_bounded_and_unit_diagonal(df: pd.DataFrame) -> None:
    S = _similarity(df)
    if S.empty:
        return
    values = S.to_numpy()
    assert np.allclose(values, values.T, equal_nan=True)
    finite = values[np.isfinite(values)]
    assert np.all((finite >= 0) & (finite <= 1))
    complete = df.notna().all(axis=1).to_numpy()
    assert np.allclose(np.diag(values)[complete], 1.0)


@SETTINGS
@given(mixed_tables())
def test_input_never_mutated(df: pd.DataFrame) -> None:
    copy = df.copy(deep=True)
    _similarity(df)
    pd.testing.assert_frame_equal(df, copy)


@SETTINGS
@given(mixed_tables(), st.floats(0.1, 50), st.floats(-100, 100))
def test_invariances(df: pd.DataFrame, scale: float, shift: float) -> None:
    base = _similarity(df)
    if base.empty:
        return
    # column order
    reordered = _similarity(df[["multi", "num", "cat"]])
    assert np.allclose(base, reordered, equal_nan=True)
    # positive affine transform of a numeric feature: exact for the kernel; with entropy
    # weights, float rounding can move a histogram bin edge, so it is checked with uniform
    affine = df.assign(num=df["num"] * scale + shift)
    uniform = _similarity(df, weighting="uniform")
    assert np.allclose(uniform, _similarity(affine, weighting="uniform"), equal_nan=True, atol=1e-9)
    # scale of explicit weights
    w1 = _similarity(df, weights={"num": 1.0, "cat": 2.0, "multi": 3.0})
    w2 = _similarity(df, weights={"num": 10.0, "cat": 20.0, "multi": 30.0})
    assert np.allclose(w1, w2, equal_nan=True)


@SETTINGS
@given(mixed_tables(), st.randoms(use_true_random=False))
def test_row_permutation_equivariance(df: pd.DataFrame, random: object) -> None:
    base = _similarity(df)
    if base.empty:
        return
    order = list(df.index)
    random.shuffle(order)  # type: ignore[attr-defined]
    permuted = _similarity(df.loc[order])
    assert np.allclose(base.loc[order, order], permuted, equal_nan=True)
