"""ipx.Multiplex (U13, U14, R5, D10, D11; SPEC §7.7)."""

from __future__ import annotations

import networkx as nx
import pytest

import infoplex as ipx


def test_dict_interface() -> None:  # U13
    mx = ipx.Multiplex()
    mx["a"] = nx.path_graph(3)
    mx["b"] = nx.DiGraph([(0, 5)])
    assert list(mx) == ["a", "b"]
    assert len(mx) == 2
    assert "a" in mx
    assert mx.nodes == (0, 1, 2, 5)
    del mx["b"]
    assert mx.nodes == (0, 1, 2)
    with pytest.raises(KeyError, match=r"no layer 'zz'\. Layers: 'a'"):
        mx["zz"]
    with pytest.raises(KeyError, match="no layer"):
        del mx["zz"]


def test_layers_are_copied() -> None:
    G = nx.path_graph(3)
    mx = ipx.Multiplex({"a": G})
    G.add_edge(0, 2)
    assert not mx["a"].has_edge(0, 2)


def test_add_layer_options() -> None:  # D10, D11
    mx = ipx.Multiplex(nodes=["a", "b", "c"])
    mx.add_layer("x", nx.Graph([("a", "b")]))
    assert set(mx["x"].nodes) == {"a", "b", "c"}  # missing node added isolated
    with pytest.raises(KeyError, match="already exists"):
        mx.add_layer("x", nx.Graph())
    mx.add_layer("x", nx.Graph([("b", "c")]), overwrite=True)
    with pytest.raises(ValueError, match="lacks"):
        mx.add_layer("y", nx.Graph([("a", "b")]), missing_nodes="error")
    with pytest.raises(ValueError, match="outside the multiplex"):
        mx.add_layer("z", nx.Graph([("a", "zz")]))
    mx.add_layer("z", nx.Graph([("a", "zz"), ("a", "b")]), extra_nodes="drop")
    assert "zz" not in mx["z"]
    assert mx.nodes == ("a", "b", "c")
    with pytest.raises(TypeError, match="strings"):
        mx.add_layer(3, nx.Graph())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="networkx graph"):
        mx.add_layer("w", [1, 2])  # type: ignore[arg-type]
    assert ipx.Multiplex().nodes == ()


def test_repr() -> None:
    mx = ipx.Multiplex({"prestamos": nx.DiGraph([(0, 1)]), "perfil": nx.path_graph(3)})
    lines = repr(mx).splitlines()
    assert lines[0] == "Multiplex(3 nodes, 2 layers)"
    assert lines[1].split() == ["prestamos", "DiGraph", "1", "edges"]


def test_aggregate_methods() -> None:
    a = nx.Graph()
    a.add_edge(0, 1, weight=2.0)
    a.add_edge(1, 2, weight=2.0)
    b = nx.Graph()
    b.add_edge(0, 1, weight=4.0)
    mx = ipx.Multiplex({"a": a, "b": b})
    raw = mx.aggregate("sum", normalize=None)
    assert raw[0][1]["weight"] == 6.0
    assert raw[1][2]["weight"] == 2.0
    assert mx.aggregate("mean", normalize=None)[0][1]["weight"] == 3.0
    assert mx.aggregate("max", normalize=None)[0][1]["weight"] == 4.0
    assert mx.aggregate("count")[0][1]["weight"] == 2.0
    assert mx.aggregate("count")[1][2]["weight"] == 1.0
    norm = mx.aggregate("sum")  # 'mean': every layer has mean weight 1
    assert norm[0][1]["weight"] == pytest.approx(2.0)
    assert mx.aggregate("sum", normalize="sum")[0][1]["weight"] == pytest.approx(1.5)
    weighted = mx.aggregate("sum", layer_weights={"b": 3.0})
    assert weighted[0][1]["weight"] == pytest.approx(4.0)
    with pytest.raises(KeyError, match="unknown layers"):
        mx.aggregate(layer_weights={"c": 1})
    with pytest.raises(ValueError, match="method='median'"):
        mx.aggregate("median")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="no layers"):
        ipx.Multiplex().aggregate()


def test_normalize_balances_scales() -> None:  # R5
    G = nx.karate_club_graph()
    small = nx.Graph()
    big = nx.Graph()
    small.add_nodes_from(G)
    big.add_nodes_from(G)
    for u, v in G.edges:
        small.add_edge(u, v, weight=1.0)
    path = nx.path_graph(34)
    for u, v in path.edges:
        big.add_edge(u, v, weight=1000.0)
    mx = ipx.Multiplex({"small": small, "big": big})
    balanced = mx.aggregate("sum")
    raw = mx.aggregate("sum", normalize=None)
    e_small = next(e for e in G.edges if not path.has_edge(*e))
    e_big = next(e for e in path.edges if not G.has_edge(*e))
    assert balanced.edges[e_small]["weight"] == pytest.approx(balanced.edges[e_big]["weight"])
    assert raw.edges[e_big]["weight"] > 100 * raw.edges[e_small]["weight"]


def test_mixed_directed_and_multigraph_layers() -> None:
    d = nx.DiGraph([(0, 1)])
    m = nx.MultiGraph()
    m.add_edge(1, 2, weight=1)
    m.add_edge(1, 2, weight=2)
    mx = ipx.Multiplex({"d": d, "m": m})
    assert mx.is_directed
    agg = mx.aggregate("sum", normalize=None)
    assert isinstance(agg, nx.DiGraph)
    assert agg[1][2]["weight"] == 3
    assert agg[2][1]["weight"] == 3
    assert not agg.has_edge(1, 0)
    multi = mx.to_multigraph()
    assert isinstance(multi, nx.MultiDiGraph)
    assert {d["layer"] for *_, d in multi.edges(data=True)} == {"d", "m"}
    assert isinstance(ipx.Multiplex({"a": nx.path_graph(2)}).to_multigraph(), nx.MultiGraph)


def test_negative_weights_raise() -> None:
    G = nx.Graph()
    G.add_edge(0, 1, weight=-1)
    with pytest.raises(ValueError, match="non-negative"):
        ipx.Multiplex({"g": G}).aggregate()


def test_cluster_multiplex() -> None:  # U14
    blocks = nx.stochastic_block_model([10, 10], [[0.8, 0.05], [0.05, 0.8]], seed=1)
    noise = nx.gnp_random_graph(20, 0.1, seed=2, directed=True)
    mx = ipx.Multiplex({"blocks": blocks, "noise": noise})
    res = ipx.cluster(mx, random_state=0)
    assert res.graph.is_directed()
    assert "Multiplex(2 layers) → aggregate='sum' → nx.DiGraph" in repr(res)
    assert "leiden (directed modularity)" in repr(res)
    res2 = ipx.cluster(mx, aggregate="mean", layer_weights={"blocks": 2}, random_state=0)
    assert res2.params["aggregate"] == "mean"
    with pytest.raises(TypeError, match="weighting= only applies"):
        ipx.cluster(mx, weighting="uniform")
