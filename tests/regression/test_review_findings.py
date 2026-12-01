"""Regressions for the findings of the independent review (AGENTS.md workflow step 6)."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import infoplex as ipx
from tests.conftest import FAST, sbm_table


def test_undirected_layer_is_not_doubled_in_directed_aggregate() -> None:  # R5
    mx = ipx.Multiplex({"u": nx.Graph([(0, 1), (1, 2)]), "d": nx.DiGraph([(0, 1), (1, 2)])})
    agg = mx.aggregate("sum", normalize="sum")
    # each layer sums 1: the undirected one spreads it over its 4 directed edges
    assert agg[0][1]["weight"] == pytest.approx(0.25 + 0.5)
    assert agg[1][0]["weight"] == pytest.approx(0.25)
    assert sum(d["weight"] for *_, d in agg.edges(data=True)) == pytest.approx(2.0)


@pytest.mark.parametrize("bad", [-1.0, float("nan"), "2", True])
def test_layer_weights_are_validated(bad: object) -> None:
    mx = ipx.Multiplex({"a": nx.path_graph(3), "b": nx.path_graph(3)})
    with pytest.raises(ValueError, match=r"layer_weights\['a'\]"):
        mx.aggregate(layer_weights={"a": bad})  # type: ignore[dict-item]


def test_how_and_mutual_do_not_apply_silently() -> None:  # U10
    df, _ = sbm_table([8, 8], seed=0)
    with pytest.raises(TypeError, match="how= only applies"):
        ipx.cluster(df, how="combine")
    with pytest.raises(TypeError, match="how= only applies"):
        ipx.cluster(ipx.Multiplex({"a": nx.path_graph(3)}), how="reweight")
    with pytest.raises(TypeError, match="mutual= only applies with knn="):
        ipx.cluster(df, mutual=True)


def test_infinite_numeric_values_raise() -> None:
    df = pd.DataFrame({"x": [1.0, 2.0, np.inf, 4.0], "c": list("aabb")})
    with pytest.raises(ValueError, match="infinite values"):
        ipx.similarity(df, weighting="uniform")


def test_repr_mentions_collapse_and_symmetrization() -> None:  # SPEC §7.2
    loans = ipx.datasets.load_library_loans()
    res = ipx.cluster(ipx.Multiplex({"loans": loans}), directed="symmetrize", random_state=0)
    assert not res.graph.is_directed()
    assert "symmetrized" in repr(res).splitlines()[1]
    res = ipx.cluster(loans, directed="symmetrize", random_state=0)
    line = repr(res).splitlines()[1]
    assert line.startswith("  input      : nx.DiGraph (structure only")
    assert "symmetrized" in line
    M = ipx.datasets.load_library_agreements()
    nx.set_node_attributes(M, {n: {"k": i % 2} for i, n in enumerate(M.nodes)})
    res = ipx.cluster(M, attributes=["k"], how="reweight", weighting="uniform", random_state=0)
    assert "collapsed" in repr(res).splitlines()[1]


def test_user_distance_attribute_is_kept() -> None:  # U2
    G = nx.karate_club_graph()
    nx.set_edge_attributes(G, 3.0, "distance")
    res = ipx.cluster(G, random_state=0)
    assert all(d["distance"] == 3.0 for *_, d in res.graph.edges(data=True))


def test_type_checks_of_numeric_options() -> None:
    df, _ = sbm_table([8, 8], seed=1)
    res = ipx.cluster(
        df, weighting="uniform", candidates=4, null_samples=np.int64(2), random_state=0
    )
    assert res.scan is not None
    with pytest.raises(ValueError, match="threshold must be"):
        ipx.cluster(df, threshold=True, **FAST)  # type: ignore[arg-type]
