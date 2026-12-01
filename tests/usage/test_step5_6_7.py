"""Mirror of USAGE.md Pasos 5, 6 y 7 (SPEC §12.5)."""

from __future__ import annotations

import networkx as nx
import pandas as pd
import pytest
from sklearn.base import clone

import infoplex as ipx
from infoplex.sklearn import EntropyGowerClustering


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, nx.DiGraph, nx.MultiGraph]:
    return (
        ipx.datasets.load_libraries(),
        ipx.datasets.load_library_loans(),
        ipx.datasets.load_library_agreements(),
    )


def test_step5a_attributed_graph(data: tuple[pd.DataFrame, nx.DiGraph, nx.MultiGraph]) -> None:
    df, _, M = data
    G = nx.Graph(M)
    nx.set_node_attributes(G, df.to_dict("index"))
    assert set(G.nodes["B01"]) == {"municipio", "usuarios_mes", "tipo", "servicios"}
    S = ipx.similarity(G, attributes=["municipio", "usuarios_mes", "servicios"])
    assert S.shape == (48, 48)
    table = ipx.node_table(G)
    assert table.shape == (48, 4)
    cols = ["municipio", "usuarios_mes", "servicios"]
    for how in ("reweight", "combine", "replace"):  # U12
        res = ipx.cluster(G, attributes=cols, how=how, random_state=0)
        assert set(res.labels.index) == set(G.nodes)
    with pytest.raises(TypeError) as info:
        ipx.cluster(G, attributes=cols)
    assert str(info.value).splitlines() == [
        "attributes= requires how= to say how structure and attributes combine:",
        "  how='reweight'  keep G's edges, weight × attribute similarity   "
        '("connected AND similar")',
        "  how='combine'   add a similarity layer and aggregate             "
        '("connected OR similar")',
        "  how='replace'   ignore G's edges, cluster by attributes only",
    ]


def test_step5b_multiplex(data: tuple[pd.DataFrame, nx.DiGraph, nx.MultiGraph]) -> None:  # U13, U14
    df, loans, M = data
    mx = ipx.Multiplex(nodes=df.index)
    mx["prestamos"] = loans
    mx["perfil"] = ipx.graph(similarity=ipx.similarity(df[["municipio", "tipo"]]), threshold=0.7)
    mx["servicios"] = ipx.graph(similarity=ipx.similarity(df[["servicios"]]), knn=5)
    mx.add_layer("convenios", M, missing_nodes="error")
    assert isinstance(ipx.Multiplex({"prestamos": loans, "convenios": M}), ipx.Multiplex)
    lines = repr(mx).splitlines()
    assert lines[0] == "Multiplex(48 nodes, 4 layers)"
    assert [line.split()[:2] for line in lines[1:]] == [
        ["prestamos", "DiGraph"],
        ["perfil", "Graph"],
        ["servicios", "DiGraph"],
        ["convenios", "MultiGraph"],
    ]
    assert type(mx["perfil"]) is nx.Graph
    assert list(mx) == ["prestamos", "perfil", "servicios", "convenios"]
    assert "perfil" in mx
    del mx["servicios"]
    G_all = mx.aggregate("sum", layer_weights={"prestamos": 2, "perfil": 1})
    assert type(G_all) is nx.DiGraph
    assert isinstance(mx.aggregate("sum", normalize=None), nx.DiGraph)
    res = ipx.cluster(mx, random_state=0)
    res = ipx.cluster(mx, aggregate="mean", layer_weights={"prestamos": 2})
    assert repr(res).splitlines()[1] == (
        "  input      : Multiplex(3 layers) → aggregate='mean' → nx.DiGraph"
    )


def test_step6_explain(data: tuple[pd.DataFrame, nx.DiGraph, nx.MultiGraph]) -> None:  # U15, U16
    df, _, _ = data
    res = ipx.cluster(df, random_state=0)
    assert list(res.weights.columns) == ["weight", "entropy_bits", "type"]
    assert set(res.weights.index) == set(df.columns)
    out = res.explain(df)
    assert list(out.columns) == [
        "mutual_info_bits",
        "normalized",
        "adjusted",
        "top_value_by_cluster",
    ]
    assert out["adjusted"].is_monotonic_decreasing


def test_step7_reproducibility(
    data: tuple[pd.DataFrame, nx.DiGraph, nx.MultiGraph],
) -> None:  # U17, U18
    df, _, _ = data
    a = ipx.cluster(df, random_state=0)
    assert a.labels.equals(ipx.cluster(df, random_state=0).labels)
    assert repr(ipx.cluster(df)).splitlines()[-1] == (
        "  community  : leiden, random_state=None (not reproducible)"
    )
    counts = a.labels.value_counts()
    assert counts.is_monotonic_decreasing
    assert counts.index[0] == 0


def test_step7_sklearn(data: tuple[pd.DataFrame, nx.DiGraph, nx.MultiGraph]) -> None:  # U19
    df, _, _ = data
    model = EntropyGowerClustering(knn=5, random_state=0)
    labels = model.fit_predict(df)
    assert len(labels) == 48
    assert isinstance(model.result_, ipx.Clustering)
    assert clone(model).get_params() == model.get_params()
