"""Community backends, directed policy (U4) and canonical labels (U18)."""

from __future__ import annotations

from unittest import mock

import networkx as nx
import pytest

from infoplex._community import backends
from infoplex._community.backends import detect, modularity, prepare_graph
from infoplex._community.partition import canonical_partition
from infoplex.exceptions import UnsupportedGraphError

METHODS = ["leiden", "louvain", "greedy_modularity", "label_propagation"]
POLICIES = ["native", "symmetrize", "error"]
DIRECTED_OK = {"leiden", "louvain", "greedy_modularity"}


def _planted(graph_type: type[nx.Graph]) -> nx.Graph:
    base = nx.planted_partition_graph(3, 8, 0.9, 0.02, seed=1, directed=graph_type().is_directed())
    G = graph_type()
    G.add_nodes_from(base.nodes(data=True))
    for u, v in base.edges:
        G.add_edge(u, v, weight=1.0)
        if G.is_multigraph():
            G.add_edge(u, v, weight=0.5)
    return G


@pytest.mark.parametrize("graph_type", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("policy", POLICIES)
def test_graph_type_matrix(graph_type: type[nx.Graph], method: str, policy: str) -> None:
    """SPEC §9 / §12.2: behaviour of every graph type, method and policy."""
    G = _planted(graph_type)
    before = nx.to_dict_of_dicts(G)
    directed = G.is_directed()
    expect_error = directed and (
        policy == "error" or (policy == "native" and method not in DIRECTED_OK)
    )
    if expect_error:
        with pytest.raises(UnsupportedGraphError):
            prepare_graph(G, method, directed=policy)  # type: ignore[arg-type]
        return
    H, notes = prepare_graph(G, method, directed=policy)  # type: ignore[arg-type]
    assert not H.is_multigraph()
    assert H.is_directed() == (directed and policy == "native")
    if G.is_multigraph():
        assert any("collapsed" in n for n in notes)
        u, v = next(iter(H.edges))
        both = G.is_directed() and not H.is_directed() and G.has_edge(v, u)
        assert H[u][v]["weight"] == pytest.approx(3.0 if both else 1.5)
    communities = detect(H, method, seed=0)
    assert set().union(*communities) == set(G.nodes)
    assert sum(len(c) for c in communities) == G.number_of_nodes()
    assert nx.to_dict_of_dicts(G) == before  # input untouched


def test_unsupported_directed_message() -> None:  # U4
    with pytest.raises(UnsupportedGraphError) as info:
        prepare_graph(nx.DiGraph([(0, 1)]), "label_propagation")
    text = str(info.value)
    assert text.startswith("method='label_propagation' does not support directed graphs.")
    assert "method='leiden', 'louvain' or 'greedy_modularity'  (native directed modularity)" in text
    assert "directed='symmetrize'  (merges i→j and j→i into one edge, weight = sum)" in text


def test_prepare_validation() -> None:
    with pytest.raises(ValueError, match="no nodes"):
        prepare_graph(nx.Graph(), "leiden")
    with pytest.raises(ValueError, match="method='nope'"):
        prepare_graph(nx.path_graph(2), "nope")
    with pytest.raises(ValueError, match="directed='both'"):
        prepare_graph(nx.path_graph(2), "leiden", directed="both")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="networkx graph"):
        prepare_graph([1, 2], "leiden")  # type: ignore[arg-type]
    G = nx.Graph()
    G.add_edge(0, 1, weight=-2)
    with pytest.raises(ValueError, match="non-negative"):
        prepare_graph(G, "leiden")


def test_graph_without_edges() -> None:
    G = nx.empty_graph(4)
    communities = detect(G, "leiden")
    assert communities == [{0}, {1}, {2}, {3}]
    assert modularity(G, communities) == 0.0


def test_leiden_always_uses_modularity() -> None:  # R2
    G = nx.karate_club_graph()
    with mock.patch.object(
        nx.community, "leiden_communities", wraps=nx.community.leiden_communities
    ) as spy:
        detect(G, "leiden", seed=0)
    assert spy.call_args.kwargs["metric"] == "modularity"


def test_leiden_communities_are_connected() -> None:  # R2
    G = nx.stochastic_block_model(
        [20, 20, 20], [[0.5, 0.02, 0.02], [0.02, 0.5, 0.02], [0.02, 0.02, 0.5]], seed=3
    )
    for community in detect(G, "leiden", seed=0):
        assert nx.is_connected(G.subgraph(community))


def test_directed_modularity_on_digraph() -> None:
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3)])
    communities = detect(G, "leiden", seed=1)
    assert sorted(map(sorted, communities)) == [[0, 1, 2], [3, 4, 5]]
    assert modularity(G, communities) > 0.3


def test_backend_registry() -> None:
    assert backends.get_backend("greedy_modularity").stochastic is False
    assert backends.get_backend("label_propagation").supports_directed is False


def test_canonical_labels() -> None:  # U18
    communities = [{"c"}, {"a", "d"}, {"b", "e", "f"}, {"g"}]
    nodes = ["a", "b", "c", "d", "e", "f", "g"]
    ordered, labels = canonical_partition(communities, nodes)
    assert ordered == [{"b", "e", "f"}, {"a", "d"}, {"c"}, {"g"}]
    assert labels.name == "community"
    assert labels.dtype == "int64"
    assert labels.to_dict() == {"a": 1, "b": 0, "c": 2, "d": 1, "e": 0, "f": 0, "g": 3}


def test_canonical_labels_with_heterogeneous_and_tuple_nodes() -> None:
    nodes = [(0, 1), "x", 3]
    _, labels = canonical_partition([{3}, {(0, 1), "x"}], nodes)
    assert labels.loc[[(0, 1)]].iloc[0] == 0
    assert labels.loc[3] == 1
