"""Mirror of USAGE.md Pasos 0, 1 y 2 (SPEC §12.5). Types and shapes, not values."""

from __future__ import annotations

import networkx as nx
import pandas as pd
import pytest

import infoplex as ipx
from infoplex.exceptions import UnsupportedGraphError


def test_step0_datasets() -> None:  # U20
    df = ipx.datasets.load_libraries()
    assert isinstance(df.head(3), pd.DataFrame)
    assert df.shape == (48, 4)
    loans = ipx.datasets.load_library_loans()
    M = ipx.datasets.load_library_agreements()
    assert isinstance(loans, nx.DiGraph)
    assert isinstance(M, nx.MultiGraph)
    df, truth = ipx.datasets.load_libraries(return_truth=True)
    assert len(truth) == 48
    df_big, truth_big = ipx.datasets.make_libraries(
        n_samples=500, n_clusters=5, missing_rate=0.1, random_state=1
    )
    assert df_big.shape == (500, 4)
    assert truth_big.nunique() == 5


@pytest.fixture(scope="module")
def step1() -> tuple[pd.DataFrame, ipx.Clustering]:
    df = ipx.datasets.load_libraries()
    return df, ipx.cluster(df, random_state=0)


def test_step1_table(
    step1: tuple[pd.DataFrame, ipx.Clustering], tmp_path: object
) -> None:  # U1, U2
    df, res = step1
    lines = repr(res).splitlines()
    assert lines[0].startswith("Clustering(n_nodes=48, n_clusters=")
    assert lines[1] == "  input      : DataFrame (48×4)"
    assert lines[2] == "  similarity : gower, weighting=inverse_similarity_entropy"
    assert lines[3].startswith("  graph      : threshold=") and "(auto)" in lines[3]
    assert lines[4] == "  community  : leiden, random_state=0"
    assert res.labels.name == "community"
    assert res.labels.index.equals(df.index)
    assert str(res.labels.dtype) == "int64"
    assert "cluster" in df.assign(cluster=res.labels).columns
    assert isinstance(res.communities, list)
    assert all(isinstance(c, set) for c in res.communities)
    assert isinstance(res.modularity, float)
    assert isinstance(res.n_clusters, int)
    assert type(res.graph) is nx.Graph
    assert res.graph.nodes["B01"] == {"community": int(res.labels["B01"])}
    u, v = next(iter(res.graph.edges))
    assert set(res.graph.edges[u, v]) == {"weight", "distance"}
    path = f"{tmp_path}/bibliotecas.gexf"
    nx.write_gexf(res.graph, path)
    nx.betweenness_centrality(res.graph, weight="distance")


def test_step2_basic_graph() -> None:  # U3, U5
    G = nx.karate_club_graph()
    res = ipx.cluster(G, random_state=0)
    lines = repr(res).splitlines()
    assert lines[1] == "  input      : nx.Graph (structure only, weight='weight')"
    assert lines[2] == "  community  : leiden, random_state=0"
    assert res.graph.nodes[0]["club"] == "Mr. Hi"
    assert "community" in res.graph.nodes[0]
    assert G.nodes[0] == {"club": "Mr. Hi"}
    res.annotate(G)
    assert set(G.nodes[0]) == {"club", "community"}


def test_step2_directed() -> None:  # U4
    loans = ipx.datasets.load_library_loans()
    assert loans.edges["B01", "B02"] == {"weight": 15}
    res = ipx.cluster(loans, random_state=0)
    lines = repr(res).splitlines()
    assert lines[1] == "  input      : nx.DiGraph (structure only, weight='weight')"
    assert lines[2] == "  community  : leiden (directed modularity), random_state=0"
    with pytest.raises(UnsupportedGraphError) as info:
        ipx.cluster(loans, method="label_propagation")
    assert str(info.value).splitlines() == [
        "method='label_propagation' does not support directed graphs.",
        "  Options:",
        "    - method='leiden', 'louvain' or 'greedy_modularity'  (native directed modularity)",
        "    - directed='symmetrize'  (merges i→j and j→i into one edge, weight = sum)",
    ]
    res = ipx.cluster(loans, method="label_propagation", directed="symmetrize")
    assert not res.graph.is_directed()


def test_step2_multigraph() -> None:
    M = ipx.datasets.load_library_agreements()
    assert M.get_edge_data("B01", "B02") == {
        0: {"kind": "convenio", "weight": 2},
        1: {"kind": "proyecto", "weight": 1},
    }
    res = ipx.cluster(M)
    assert res.graph.edges["B01", "B02"] == {"weight": 3}
    assert "  input      : nx.MultiGraph → collapsed to nx.Graph (sum of weights)" in repr(res)
