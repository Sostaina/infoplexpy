"""ipx.graph (SPEC §7.4, D4) and graph utilities (SPEC §9)."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import infoplex as ipx
from infoplex._graphs.utils import (
    check_weights,
    collapse_multigraph,
    describe_graph_type,
    symmetrize_sum,
)


@pytest.fixture
def S() -> np.ndarray:
    rng = np.random.default_rng(0)
    a = rng.uniform(size=(12, 12))
    s = (a + a.T) / 2
    np.fill_diagonal(s, 1.0)
    return s


def test_threshold_keeps_isolated_nodes(S: np.ndarray) -> None:  # D4
    G = ipx.graph(similarity=S, threshold=0.99)
    assert G.number_of_nodes() == 12
    assert isinstance(G, nx.Graph)
    assert not G.is_directed()


def test_edges_do_not_grow_with_threshold(S: np.ndarray) -> None:
    sizes = [ipx.graph(similarity=S, threshold=t).number_of_edges() for t in (0, 0.3, 0.6, 0.9)]
    assert sizes == sorted(sizes, reverse=True)
    assert sizes[0] == 12 * 11 // 2  # threshold=0: complete graph


def test_edge_attributes(S: np.ndarray) -> None:  # U2
    G = ipx.graph(similarity=S, threshold=0.5)
    u, v, data = next(iter(G.edges(data=True)))
    assert set(data) == {"weight", "distance"}
    assert data["distance"] == pytest.approx(1 - data["weight"])
    assert data["weight"] == pytest.approx(S[u, v])


def test_knn(S: np.ndarray) -> None:
    G = ipx.graph(similarity=S, knn=3)
    assert isinstance(G, nx.DiGraph)
    assert all(d == 3 for _, d in G.out_degree())
    M = ipx.graph(similarity=S, knn=3, mutual=True)
    assert not M.is_directed()
    assert all(G.has_edge(u, v) and G.has_edge(v, u) for u, v in M.edges)


def test_knn_ties_are_stable() -> None:
    S = np.ones((4, 4))
    G = ipx.graph(similarity=S, knn=2)
    assert set(G.successors(0)) == {1, 2}
    assert set(G.successors(3)) == {0, 1}


def test_nan_gives_no_edge(S: np.ndarray) -> None:
    S = S.copy()
    S[0, 1] = S[1, 0] = np.nan
    assert not ipx.graph(similarity=S, threshold=0).has_edge(0, 1)
    assert not ipx.graph(similarity=S, knn=11).has_edge(0, 1)


def test_asymmetric_gives_digraph_and_symmetrize_uses_max(S: np.ndarray) -> None:
    A = S.copy()
    A[0, 1] = 0.95
    A[1, 0] = 0.2
    G = ipx.graph(similarity=A, threshold=0.9)
    assert G.is_directed()
    assert G.has_edge(0, 1)
    assert not G.has_edge(1, 0)
    H = ipx.graph(similarity=A, threshold=0.9, symmetrize=True)
    assert not H.is_directed()
    assert H[0][1]["weight"] == pytest.approx(0.95)


def test_self_loops(S: np.ndarray) -> None:
    assert nx.number_of_selfloops(ipx.graph(similarity=S, threshold=0.5)) == 0
    assert nx.number_of_selfloops(ipx.graph(similarity=S, threshold=0.5, self_loops=True)) == 12


def test_labels_from_dataframe_and_nodes(S: np.ndarray) -> None:
    names = [f"n{i}" for i in range(12)]
    G = ipx.graph(similarity=pd.DataFrame(S, index=names, columns=names), threshold=0.5)
    assert list(G.nodes) == names
    G = ipx.graph(similarity=S, nodes=names, threshold=0.5)
    assert list(G.nodes) == names


def test_distance_input(S: np.ndarray) -> None:
    D = 10 * (1 - S)
    G = ipx.graph(distance=D, threshold=0.5)
    H = ipx.graph(similarity=1 - D / D.max(), threshold=0.5)
    assert set(G.edges) == set(H.edges)
    assert ipx.graph(distance=D, threshold=0.5, to_similarity="gaussian").number_of_nodes() == 12


def test_errors(S: np.ndarray) -> None:
    with pytest.raises(TypeError, match="exactly one of threshold= or knn="):
        ipx.graph(similarity=S)
    with pytest.raises(TypeError, match="exactly one of threshold= or knn="):
        ipx.graph(similarity=S, threshold=0.5, knn=2)
    with pytest.raises(TypeError, match=r"only exists in ipx.cluster"):
        ipx.graph(similarity=S, threshold="auto")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="exactly one of similarity= or distance="):
        ipx.graph(threshold=0.5)
    with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
        ipx.graph(similarity=S * 3, threshold=0.5)
    with pytest.raises(ValueError, match="threshold must be in"):
        ipx.graph(similarity=S, threshold=1.5)
    with pytest.raises(ValueError, match=r"knn must be"):
        ipx.graph(similarity=S, knn=12)
    with pytest.raises(ValueError, match=r"knn must be"):
        ipx.graph(similarity=S, knn=True)
    with pytest.raises(ValueError, match="square"):
        ipx.graph(similarity=S[:3], threshold=0.5)
    with pytest.raises(ValueError, match=r"12×12 but 3 nodes"):
        ipx.graph(similarity=S, nodes=["a", "b", "c"], threshold=0.5)
    with pytest.raises(ValueError, match="unique"):
        ipx.graph(similarity=S, nodes=["a"] * 12, threshold=0.5)
    with pytest.raises(ValueError, match="empty"):
        ipx.graph(similarity=np.zeros((0, 0)), threshold=0.5)
    bad = pd.DataFrame(S, index=range(12), columns=range(1, 13))
    with pytest.raises(ValueError, match="same labels"):
        ipx.graph(similarity=bad, threshold=0.5)
    with pytest.raises(ValueError, match="non-negative"):
        ipx.graph(distance=-S, threshold=0.5)


def test_collapse_and_symmetrize() -> None:
    M = nx.MultiDiGraph()
    M.add_node("a", color="red")
    M.add_edge("a", "b", weight=2, kind="x")
    M.add_edge("a", "b", kind="y")
    M.add_edge("b", "a", weight=4)
    H = collapse_multigraph(M)
    assert isinstance(H, nx.DiGraph)
    assert H["a"]["b"] == {"weight": 3}
    assert H.nodes["a"] == {"color": "red"}
    U = symmetrize_sum(H)
    assert U["a"]["b"]["weight"] == 7
    assert describe_graph_type(M) == "nx.MultiDiGraph"
    assert describe_graph_type(nx.MultiGraph()) == "nx.MultiGraph"
    assert describe_graph_type(nx.DiGraph()) == "nx.DiGraph"


def test_check_weights() -> None:
    G = nx.Graph()
    G.add_edge(0, 1, weight=-1)
    with pytest.raises(ValueError, match="non-negative"):
        check_weights(G)
    G[0][1]["weight"] = "heavy"
    with pytest.raises(ValueError, match="non-negative"):
        check_weights(G)
