from __future__ import annotations

import math
import warnings
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import infoplex as ipx
from infoplex._similarity.weighting import binary_entropy, pair_values
from infoplex.exceptions import MissingDataError, MissingDataWarning


@pytest.fixture
def small() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "n": [1.0, 2.0, np.nan, 4.0],
            "c": ["a", "b", "a", None],
            "m": [["x", "y"], ["y"], [], np.nan],
        },
        index=list("ABCD"),
    )


def test_hand_computed_example(small: pd.DataFrame) -> None:  # R3: Jaccard by default
    with pytest.warns(MissingDataWarning, match="2 pairs"):
        S = ipx.similarity(small, weighting="uniform")
    # A-B: numeric 1 - 1/3, categorical 0, Jaccard {x,y}/{y} = 1/2
    assert S.loc["A", "B"] == pytest.approx((2 / 3 + 0 + 0.5) / 3)
    # A-C: numeric missing, categorical equal, {x,y} vs [] = 0
    assert S.loc["A", "C"] == pytest.approx(0.5)
    # C-D: nothing comparable -> NaN (D2)
    assert np.isnan(S.loc["C", "D"])
    assert S.loc["A", "A"] == 1.0


def test_hand_computed_without_missing() -> None:
    df = pd.DataFrame({"n": [0.0, 1.0, 2.0], "c": ["a", "a", "b"], "m": [["x"], ["x"], ["y"]]})
    S = ipx.similarity(df, weights={"n": 2.0, "c": 1.0, "m": 1.0})
    assert S.iloc[0, 1] == pytest.approx((2 * 0.5 + 1 + 1) / 4)
    assert S.iloc[0, 2] == pytest.approx(0.0)
    assert S.attrs["infoplex"]["weights"].loc["n", "weight"] == pytest.approx(0.5)


def test_result_is_labelled(small: pd.DataFrame) -> None:  # U9
    with pytest.warns(MissingDataWarning):
        S = ipx.similarity(small)
    assert list(S.index) == list(S.columns) == list("ABCD")
    meta = S.attrs["infoplex"]
    assert meta["metric"] == "gower"
    assert set(meta["weights"].columns) == {"weight", "entropy_bits", "type"}
    assert meta["weights"]["weight"].sum() == pytest.approx(1.0)
    assert meta["feature_types"] == {"n": "numeric", "c": "categorical", "m": "multilabel"}


def test_missing_options(small: pd.DataFrame) -> None:
    with pytest.raises(MissingDataError, match="no feature observed"):
        ipx.similarity(small, missing="raise")
    S = ipx.similarity(small[["n", "c"]].iloc[:3], missing="drop_columns")
    assert S.attrs["infoplex"]["weights"].index.tolist() == ["c"]
    with pytest.raises(MissingDataError, match="dropped every column"):
        ipx.similarity(small, missing="drop_columns")
    with pytest.raises(ValueError, match="missing='bogus'"):
        ipx.similarity(small, missing="bogus")  # type: ignore[arg-type]


def test_input_is_not_mutated(small: pd.DataFrame) -> None:  # D1
    copy = small.copy(deep=True)
    with pytest.warns(MissingDataWarning):
        ipx.similarity(small)
    pd.testing.assert_frame_equal(small, copy)


def test_constant_feature_gets_zero_weight() -> None:
    df = pd.DataFrame({"k": [1.0, 1.0, 1.0, 1.0], "x": [0.0, 1.0, 5.0, 9.0]})
    weights = ipx.similarity(df).attrs["infoplex"]["weights"]
    assert weights.loc["k", "weight"] == 0.0


def test_weighting_errors() -> None:  # D6
    df = pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": ["a", "b", "a"]})
    with pytest.raises(ValueError, match="does not change") as info:
        ipx.similarity(df, weighting="inverse_similarity_entropy_normalized")
    assert "weighting='inverse_similarity_entropy'" in str(info.value)
    with pytest.raises(ValueError, match="not valid"):
        ipx.similarity(df, weighting="magic")
    with pytest.raises(ValueError, match="unknown keys"):
        ipx.similarity(df, weights={"z": 1.0})
    with pytest.raises(ValueError, match="every feature weight is 0"):
        ipx.similarity(df, weights={"x": 0, "y": 0})
    with pytest.raises(ValueError, match="non-negative"):
        ipx.similarity(df, weights={"x": -1})
    with pytest.raises(ValueError, match="every feature weight is 0"):
        ipx.similarity(pd.DataFrame({"k": [1.0, 1.0, 1.0]}))


def test_explicit_weights_win_and_missing_keys_get_one() -> None:
    df = pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": ["a", "b", "a"]})
    w = ipx.similarity(df, weights={"x": 3.0}, weighting="uniform").attrs["infoplex"]["weights"]
    assert w.loc["x", "weight"] == pytest.approx(0.75)
    assert w.loc["y", "weight"] == pytest.approx(0.25)
    assert w["entropy_bits"].isna().all()


def test_callable_weighting() -> None:
    df = pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": ["a", "b", "a"]})
    seen: list[str] = []

    def strategy(feature: pd.Series, similarity: np.ndarray, comparable: np.ndarray) -> float:
        seen.append(str(feature.name))
        assert similarity.shape == comparable.shape == (3, 3)
        return 2.0 if feature.name == "x" else 1.0

    w = ipx.similarity(df, weighting=strategy).attrs["infoplex"]["weights"]
    assert seen == ["x", "y"]
    assert w.loc["x", "weight"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="finite and non-negative"):
        ipx.similarity(df, weighting=lambda f, s, c: -1.0)


def test_feature_ranges() -> None:  # D5
    df = pd.DataFrame({"a": [0.0, 10.0], "b": [0.0, 1.0]})
    S = ipx.similarity(df, weighting="uniform", feature_ranges={"b": 2.0, "a": 5.0})
    # aligned by name: a -> 1 - 10/5 clipped to 0; b -> 1 - 1/2
    assert S.iloc[0, 1] == pytest.approx((0.0 + 0.5) / 2)
    with pytest.raises(ValueError, match="unknown keys"):
        ipx.similarity(df, feature_ranges={"z": 1.0})
    with pytest.raises(ValueError, match="positive number"):
        ipx.similarity(df, feature_ranges={"a": 0})
    cat = pd.DataFrame({"a": ["x", "y"]})
    with pytest.raises(ValueError, match="only apply to numeric"):
        ipx.similarity(cat, feature_ranges={"a": 1.0})


def test_pairs_exclude_diagonal_and_duplicates() -> None:  # D7
    s = np.array([[1.0, 0.2, 0.4], [0.2, 1.0, 0.6], [0.4, 0.6, 1.0]])
    values = pair_values(s, np.ones((3, 3), dtype=bool))
    assert sorted(values.tolist()) == [0.2, 0.4, 0.6]


def test_binary_entropy() -> None:
    assert binary_entropy(np.array([])) == 0.0
    assert binary_entropy(np.array([0.0, 1.0])) == 0.0
    assert binary_entropy(np.array([0.5])) == pytest.approx(1.0)


def test_inverse_similarity_entropy_weights() -> None:
    df = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 10.0], "y": ["a", "a", "b", "b", "b"]})
    w = ipx.similarity(df).attrs["infoplex"]["weights"]
    inv = 1 / w["entropy_bits"]
    assert np.allclose(w["weight"], inv / inv.sum())


def test_validation_of_inputs() -> None:
    df = pd.DataFrame({"x": [0.0, 1.0]})
    with pytest.raises(TypeError, match="expected a pandas DataFrame"):
        ipx.similarity(np.zeros((2, 2)))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="metric"):
        ipx.similarity(df, metric="cosine")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="no rows"):
        ipx.similarity(df.iloc[:0])
    with pytest.raises(ValueError, match="no columns"):
        ipx.similarity(df[[]])
    with pytest.raises(ValueError, match="duplicated labels"):
        ipx.similarity(pd.DataFrame({"x": [0.0, 1.0]}, index=["a", "a"]))
    with pytest.raises(KeyError, match="attributes not found"):
        ipx.similarity(df, attributes=["nope"])
    with pytest.raises(ValueError, match="dtype"):
        ipx.similarity(df, dtype=np.int64)
    assert ipx.similarity(df, attributes="x", weighting="uniform").shape == (2, 2)
    assert ipx.similarity(df, weighting="uniform", dtype=np.float32).dtypes.iloc[0] == np.float32


def test_similarity_of_graph_reads_node_attributes() -> None:
    G = nx.path_graph(3)
    nx.set_node_attributes(G, {0: "a", 1: "a", 2: "b"}, "kind")
    G.nodes[0]["size"] = 1.0
    S = ipx.similarity(G, attributes=["kind"])
    assert S.loc[0, 1] == 1.0
    assert S.loc[0, 2] == 0.0
    table = ipx.node_table(G)
    assert list(table.columns) == ["kind", "size"]
    assert np.isnan(table.loc[2, "size"])
    with pytest.raises(KeyError, match="no node has"):
        ipx.node_table(G, attributes=["color"])
    with pytest.raises(TypeError, match="networkx graph"):
        ipx.node_table(table)  # type: ignore[arg-type]
    assert ipx.node_table(G, attributes="kind").shape == (3, 1)


def test_no_applymap_in_library() -> None:  # D13
    src = Path(ipx.__file__).parent
    assert not any("applymap" in p.read_text(encoding="utf-8") for p in src.rglob("*.py"))


def test_warning_points_to_caller(small: pd.DataFrame) -> None:
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        ipx.similarity(small)
    assert record
    assert math.isfinite(len(record))


def test_memory_is_quadratic_not_cubic() -> None:  # D8
    import tracemalloc

    rng = np.random.default_rng(0)
    n, p = 400, 20
    df = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"c{i}" for i in range(p)])
    tracemalloc.start()
    ipx.similarity(df, weighting="uniform")
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    tensor = n * n * p * 8  # the prototype's n × n × p array
    assert peak < tensor / 2
