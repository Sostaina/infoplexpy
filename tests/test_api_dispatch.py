"""en.cluster: dispatch, ambiguity and non-applicable parameters (U3, U6, U10, U12)."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import enredado as en
from enredado.exceptions import UnsupportedGraphError
from tests.conftest import FAST, sbm_table


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    df, _ = sbm_table([10, 10, 10], seed=0)
    return df


@pytest.fixture(scope="module")
def S(table: pd.DataFrame) -> pd.DataFrame:
    return en.similarity(table, weighting="uniform")


def test_positional_array_is_ambiguous(S: pd.DataFrame) -> None:  # U6
    with pytest.raises(TypeError) as info:
        en.cluster(S.to_numpy())  # type: ignore[arg-type]
    lines = str(info.value).splitlines()
    assert lines[0] == "en.cluster() got a numpy array as positional input, which is ambiguous."
    assert lines[1].strip() == "If it is a similarity matrix:  en.cluster(similarity=S)"


def test_exactly_one_input(S: pd.DataFrame, table: pd.DataFrame) -> None:
    with pytest.raises(TypeError, match="exactly one input"):
        en.cluster()
    with pytest.raises(TypeError, match="exactly one input"):
        en.cluster(table, similarity=S)
    with pytest.raises(TypeError, match="does not accept list"):
        en.cluster([1, 2, 3])  # type: ignore[arg-type]


def test_parameter_that_does_not_apply(S: pd.DataFrame, table: pd.DataFrame) -> None:  # U10
    G = nx.karate_club_graph()
    with pytest.raises(TypeError) as info:
        en.cluster(G, weighting="uniform")
    assert str(info.value) == (
        "weighting= only applies to tabular input (DataFrame, or graph with attributes=)."
    )
    with pytest.raises(TypeError, match="nodes= only applies to matrix input"):
        en.cluster(table, nodes=list(table.index))
    with pytest.raises(TypeError, match="to_similarity= only applies to distance= input"):
        en.cluster(similarity=S, to_similarity="inverse")
    with pytest.raises(TypeError, match="knn= only applies"):
        en.cluster(G, knn=3)
    with pytest.raises(TypeError, match="layer_weights= only applies"):
        en.cluster(table, layer_weights={"a": 1})
    with pytest.raises(TypeError, match="weight= only applies to graph input"):
        en.cluster(table, weight="w")
    with pytest.raises(TypeError, match="attributes= only applies to graph input"):
        en.cluster(table, attributes=["x"])
    # explicit defaults are fine
    en.cluster(G, weighting="inverse_similarity_entropy", random_state=0)


def test_attributes_require_how() -> None:  # U12
    G = nx.path_graph(3)
    with pytest.raises(TypeError) as info:
        en.cluster(G, attributes=["a"])
    assert str(info.value).splitlines()[0] == (
        "attributes= requires how= to say how structure and attributes combine:"
    )
    with pytest.raises(TypeError, match="how= needs attributes="):
        en.cluster(G, how="reweight")
    with pytest.raises(ValueError, match="how='mix'"):
        en.cluster(G, attributes=["a"], how="mix")  # type: ignore[arg-type]


def test_threshold_and_knn(table: pd.DataFrame) -> None:
    with pytest.raises(TypeError, match="exclusive"):
        en.cluster(table, threshold=0.5, knn=3)
    res = en.cluster(table, knn=3, weighting="uniform", random_state=0)  # 'auto' ignored
    assert res.threshold is None
    assert res.scan is None
    assert res.graph.is_directed()
    with pytest.raises(ValueError, match="knn must be"):
        en.cluster(table, knn=0)
    with pytest.raises(ValueError, match="threshold must be"):
        en.cluster(table, threshold=2.0)
    with pytest.raises(ValueError, match="threshold='best'"):
        en.cluster(table, threshold="best")  # type: ignore[arg-type]


def test_common_validation(table: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="method='infomap'"):
        en.cluster(table, method="infomap")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="resolution"):
        en.cluster(table, resolution=0)
    with pytest.raises(TypeError, match="resolution"):
        en.cluster(table, resolution="high")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="directed='both'"):
        en.cluster(table, directed="both")  # type: ignore[arg-type]


def test_square_dataframe_warns(S: pd.DataFrame) -> None:
    with pytest.warns(UserWarning, match="similarity="):
        en.cluster(S.iloc[:8, :8], weighting="uniform", threshold=0.5, random_state=0)


def test_matrix_errors(S: pd.DataFrame) -> None:  # U6
    dist = 14.2 * (1 - S.to_numpy())
    with pytest.raises(ValueError) as info:
        en.cluster(similarity=dist)
    assert str(info.value).splitlines() == [
        "similarity matrix has values outside [0, 1] (max=14.2).",
        "  Did you mean en.cluster(distance=...)?",
    ]
    with pytest.raises(ValueError) as info:
        en.cluster(similarity=S.to_numpy(), nodes=list(S.index[:20]))
    assert str(info.value) == "similarity is 30×30 but 20 nodes were given."


def test_matrix_inputs(S: pd.DataFrame) -> None:  # U6, U7
    res = en.cluster(similarity=S, **FAST, random_state=0)
    assert list(res.labels.index) == list(S.index)
    assert res.similarity is not None
    res = en.cluster(similarity=S.to_numpy(), **FAST, random_state=0)
    assert list(res.labels.index) == list(range(30))
    dist = 3 * (1 - S.to_numpy())
    res = en.cluster(distance=dist, nodes=list(S.index), **FAST, random_state=0)
    assert "1 - D/max(D)  [to_similarity='linear']" in repr(res)
    res = en.cluster(distance=dist, to_similarity="gaussian", sigma=0.5, **FAST, random_state=0)
    assert "exp(-D²/2σ²)" in repr(res)
    _, _, data = next(iter(res.graph.edges(data=True)))
    assert set(data) == {"weight", "distance"}  # U2


def test_asymmetric_matrix_gives_directed_modularity(S: pd.DataFrame) -> None:
    values = S.to_numpy()
    asym = np.triu(values) + 0.5 * np.tril(values, -1)
    res = en.cluster(similarity=asym, **FAST, random_state=0)
    assert res.graph.is_directed()
    assert "leiden (directed modularity)" in repr(res)
    with pytest.raises(UnsupportedGraphError):
        en.cluster(similarity=asym, method="label_propagation", **FAST)
    res = en.cluster(similarity=asym, directed="symmetrize", **FAST, random_state=0)
    assert not res.graph.is_directed()


def test_graph_input_is_not_mutated_and_has_no_distance() -> None:  # U2, U5
    G = nx.karate_club_graph()
    before = nx.to_dict_of_dicts(G)
    nodes_before = dict(G.nodes(data=True))
    res = en.cluster(G, random_state=0)
    assert nx.to_dict_of_dicts(G) == before
    assert dict(G.nodes(data=True)) == nodes_before
    assert all("distance" not in d for *_, d in res.graph.edges(data=True))
    assert res.graph.nodes[0]["club"] == "Mr. Hi"
    assert "community" in res.graph.nodes[0]
    assert res.weights is None
    assert res.similarity is None
    assert res.threshold is None


def test_table_input_is_not_mutated(table: pd.DataFrame) -> None:  # U5
    copy = table.copy(deep=True)
    res = en.cluster(table, weighting="uniform", **FAST, random_state=0)
    pd.testing.assert_frame_equal(table, copy)
    assert res.labels.index.equals(table.index)
    assert set(res.graph.nodes[table.index[0]]) == {"community"}  # U2: no table columns


def _attributed_graph() -> tuple[nx.Graph, list[str]]:
    df, _ = sbm_table([12, 12], seed=4)
    G = nx.Graph()
    G.add_nodes_from(df.index)
    rng = np.random.default_rng(0)
    nodes = list(df.index)
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if rng.random() < (0.4 if (i < 12) == (j < 12) else 0.05):
                G.add_edge(nodes[i], nodes[j], weight=2.0)
    nx.set_node_attributes(G, df.to_dict("index"))
    return G, ["x", "kind", "tags"]


def test_how_reweight() -> None:
    G, cols = _attributed_graph()
    res = en.cluster(G, attributes=cols, how="reweight", weighting="uniform", random_state=0)
    assert set(res.graph.edges) <= set(G.edges)
    S = res.similarity
    assert S is not None
    u, v, data = next(iter(res.graph.edges(data=True)))
    assert data["weight"] == pytest.approx(2.0 * S.loc[u, v])
    assert "distance" not in data
    assert res.weights is not None


def test_how_replace_equals_cluster_of_node_table() -> None:
    G, cols = _attributed_graph()
    a = en.cluster(G, attributes=cols, how="replace", weighting="uniform", **FAST, random_state=0)
    b = en.cluster(en.node_table(G)[cols], weighting="uniform", **FAST, random_state=0)
    assert a.labels.equals(b.labels)
    assert a.threshold == b.threshold


def test_how_combine_equals_cluster_of_multiplex() -> None:
    G, cols = _attributed_graph()
    res = en.cluster(
        G, attributes=cols, how="combine", weighting="uniform", threshold=0.6, random_state=0
    )
    layer = en.graph(
        similarity=en.similarity(G, attributes=cols, weighting="uniform"), threshold=0.6
    )
    for *_, d in layer.edges(data=True):
        d.pop("distance")
    mx = en.Multiplex({"structure": G, "attributes": layer})
    expected = en.cluster(mx, random_state=0)
    assert res.labels.equals(expected.labels)
    assert res.modularity == pytest.approx(expected.modularity)
    assert "how='combine'" in repr(res)
