"""Clustering: labels, repr, annotate and explain (U1, U15, U17, U18, R6)."""

from __future__ import annotations

import math

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_mutual_info_score, mutual_info_score

import infoplex as ipx
from tests.conftest import FAST, sbm_table


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    df, _ = sbm_table([12, 12, 12], seed=1)
    return df


@pytest.fixture(scope="module")
def res(table: pd.DataFrame) -> ipx.Clustering:
    return ipx.cluster(table, weighting="uniform", **FAST, random_state=0)


def test_labels(res: ipx.Clustering, table: pd.DataFrame) -> None:  # U1, U18
    assert res.labels.name == "community"
    assert res.labels.dtype == np.int64
    assert res.labels.index.equals(table.index)
    sizes = res.labels.value_counts().sort_index().to_list()
    assert sizes == sorted(sizes, reverse=True)
    assert res.n_clusters == len(res.communities)
    for k, community in enumerate(res.communities):
        assert set(res.labels[res.labels == k].index) == community


def test_graph_carries_community(res: ipx.Clustering) -> None:  # U2
    for node, data in res.graph.nodes(data=True):
        assert data["community"] == res.labels[node]
    _, _, edge = next(iter(res.graph.edges(data=True)))
    assert edge["distance"] == pytest.approx(1 - edge["weight"])


def test_weights_table(res: ipx.Clustering) -> None:  # U15
    assert res.weights is not None
    assert list(res.weights.columns) == ["weight", "entropy_bits", "type"]
    assert res.weights["weight"].sum() == pytest.approx(1.0)


def test_repr(res: ipx.Clustering, table: pd.DataFrame) -> None:  # U17
    lines = repr(res).splitlines()
    assert lines[0].startswith("Clustering(n_nodes=36, n_clusters=")
    assert lines[1] == f"  input      : DataFrame ({len(table)}×3)"
    assert lines[2] == "  similarity : gower, weighting=uniform"
    assert lines[3].startswith("  graph      : threshold=")
    assert "(auto)" in lines[3]
    assert lines[4] == "  community  : leiden, random_state=0"
    unseeded = ipx.cluster(table, weighting="uniform", **FAST)
    assert repr(unseeded).splitlines()[-1].endswith("random_state=None (not reproducible)")


def test_annotate() -> None:  # U5
    G = nx.karate_club_graph()
    res = ipx.cluster(G, random_state=0)
    assert "community" not in G.nodes[0]
    res.annotate(G)
    assert G.nodes[0]["community"] == res.labels[0]
    res.annotate(G, attr="group")
    assert G.nodes[5]["group"] == res.labels[5]
    H = G.copy()
    H.add_node("stranger")
    with pytest.raises(KeyError, match="not in the result"):
        res.annotate(H)


def test_explain_columns_and_order(res: ipx.Clustering, table: pd.DataFrame) -> None:  # R6
    out = res.explain(table)
    assert list(out.columns) == [
        "mutual_info_bits",
        "normalized",
        "adjusted",
        "top_value_by_cluster",
    ]
    assert set(out.index) == {"x", "kind", "tags"}
    assert out["adjusted"].is_monotonic_decreasing
    assert ((out["normalized"] >= 0) & (out["normalized"] <= 1 + 1e-9)).all()


def test_explain_matches_sklearn(res: ipx.Clustering, table: pd.DataFrame) -> None:
    out = res.explain(table, attributes=["kind"])
    codes = pd.factorize(table["kind"])[0]
    labels = res.labels.to_numpy()
    assert out.loc["kind", "mutual_info_bits"] == pytest.approx(
        mutual_info_score(codes, labels) / math.log(2)
    )
    assert out.loc["kind", "adjusted"] == pytest.approx(adjusted_mutual_info_score(codes, labels))


def test_explain_top_values_and_noise() -> None:
    df, _ = sbm_table([15, 15], seed=2)
    rng = np.random.default_rng(0)
    df["noise"] = rng.choice([f"m{i}" for i in range(12)], len(df))
    res = ipx.cluster(df, weighting="uniform", **FAST, random_state=0)
    out = res.explain(df)
    assert out.loc["noise", "adjusted"] < out.loc["kind", "adjusted"]
    assert out.loc["kind", "top_value_by_cluster"].startswith("0: ")
    assert "[" in out.loc["x", "top_value_by_cluster"]  # numeric bins
    tags_top = out.loc["tags", "top_value_by_cluster"]
    assert tags_top == "—" or ": " in tags_top


def test_explain_with_graph_data_and_errors() -> None:
    G = nx.karate_club_graph()
    res = ipx.cluster(G, random_state=0)
    out = res.explain(G)
    assert "club" in out.index
    assert out.loc["club", "adjusted"] > 0.3
    with pytest.raises(KeyError, match="not in data"):
        res.explain(pd.DataFrame({"a": [1, 2]}))
    with pytest.raises(KeyError, match="attributes not found"):
        res.explain(G, attributes=["color"])
    with pytest.raises(TypeError, match="DataFrame or a networkx graph"):
        res.explain([1, 2, 3])  # type: ignore[arg-type]


def test_explain_all_missing_column(res: ipx.Clustering, table: pd.DataFrame) -> None:
    data = table.assign(empty=np.nan)
    out = res.explain(data)
    assert np.isnan(out.loc["empty", "mutual_info_bits"])
    assert out.index[-1] == "empty"
