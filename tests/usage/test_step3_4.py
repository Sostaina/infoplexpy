"""Mirror of USAGE.md Pasos 3 y 4 (SPEC §12.5)."""

from __future__ import annotations

import matplotlib
import networkx as nx
import numpy as np
import pandas as pd
import pytest

import enredado as en

matplotlib.use("Agg")


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return en.datasets.load_libraries()


@pytest.fixture(scope="module")
def S(df: pd.DataFrame) -> np.ndarray:
    return en.similarity(df).to_numpy()


def test_step3_matrices(df: pd.DataFrame, S: np.ndarray) -> None:  # U6, U7
    assert S.shape == (48, 48)
    res = en.cluster(similarity=S)
    assert list(res.labels.index) == list(range(48))
    res = en.cluster(similarity=S, nodes=df.index)
    assert res.labels.index.tolist() == df.index.tolist()
    S_df = pd.DataFrame(S, index=df.index, columns=df.index)
    res = en.cluster(similarity=S_df)
    assert res.labels.index.equals(df.index)
    dist = 14.2 * (1 - S)
    res = en.cluster(distance=dist, nodes=df.index)
    lines = repr(res).splitlines()
    assert lines[1] == (
        "  input      : distance matrix (48×48) → similarity = 1 - D/max(D)  "
        "[to_similarity='linear']"
    )
    assert lines[-1] == "  community  : leiden, random_state=None (not reproducible)"


def test_step3_conversions(S: np.ndarray) -> None:  # U7
    dist = 14.2 * (1 - S)
    fast = {"candidates": 5, "null_samples": 2}
    for kwargs in (
        {},
        {"to_similarity": "inverse"},
        {"to_similarity": "gaussian"},
        {"to_similarity": "gaussian", "sigma": 0.5},
        {"to_similarity": lambda d: np.exp(-d)},
    ):
        assert isinstance(en.cluster(distance=dist, **kwargs, **fast), en.Clustering)


def test_step3_asymmetric(df: pd.DataFrame, S: np.ndarray) -> None:
    S_asym = np.triu(S) + 0.5 * np.tril(S, -1)
    res = en.cluster(similarity=S_asym, nodes=df.index)
    assert "directed=True" in repr(res)
    assert "leiden (directed modularity)" in repr(res)


def test_step3_errors(df: pd.DataFrame, S: np.ndarray) -> None:  # U6
    with pytest.raises(TypeError) as info:
        en.cluster(S)  # type: ignore[arg-type]
    assert str(info.value).startswith("en.cluster() got a numpy array as positional input")
    dist = 14.2 * (1 - S)
    with pytest.raises(ValueError, match=r"outside \[0, 1\] \(max=14\.2\)"):
        en.cluster(similarity=dist)
    with pytest.raises(ValueError, match=r"similarity is 48×48 but 40 nodes were given\."):
        en.cluster(similarity=S, nodes=df.index[:40])


def test_step4_intermediate_steps(df: pd.DataFrame) -> None:  # U8, U9, U11
    S = en.similarity(df, metric="gower", weighting="inverse_similarity_entropy")
    assert list(S.iloc[:3, :3].index) == ["B01", "B02", "B03"]
    assert isinstance(S.attrs["enredado"]["weights"], pd.DataFrame)
    G = en.graph(similarity=S, threshold=0.7)
    assert type(G) is nx.Graph
    assert G.number_of_nodes() == 48
    G = en.graph(similarity=S, knn=5)
    assert type(G) is nx.DiGraph
    G = en.graph(similarity=S, knn=5, mutual=True)
    assert type(G) is nx.Graph
    dist = 14.2 * (1 - S.to_numpy())
    G = en.graph(distance=dist, threshold=0.5, to_similarity="gaussian")
    assert G.number_of_nodes() == 48
    G = nx.k_core(G, 2)
    res = en.cluster(G, method="louvain", resolution=1.2, random_state=0)
    assert isinstance(res, en.Clustering)
    res = en.cluster(
        df,
        metric="gower",
        weighting="inverse_similarity_entropy",
        knn=5,
        method="leiden",
        random_state=0,
    )
    assert res.graph.is_directed()
    with pytest.raises(TypeError) as info:
        en.cluster(G, weighting="uniform")
    assert str(info.value) == (
        "weighting= only applies to tabular input (DataFrame, or graph with attributes=)."
    )


def test_step4_auto_threshold(df: pd.DataFrame) -> None:  # R1
    res = en.cluster(df, random_state=0)
    assert isinstance(res.threshold, float)
    assert list(res.scan.columns) == [
        "threshold",
        "n_edges",
        "n_components",
        "n_isolated",
        "n_communities",
        "modularity",
        "null_mean",
        "null_std",
        "delta_q",
    ]
    res.scan.plot(x="threshold", y=["modularity", "null_mean", "delta_q"])
