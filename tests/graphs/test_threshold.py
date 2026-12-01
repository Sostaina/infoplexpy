"""Automatic threshold with a degree-preserving null model (R1, SPEC §7.10)."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import infoplex as ipx
from infoplex._graphs.threshold import (
    SCAN_COLUMNS,
    candidate_thresholds,
    density,
    randomize,
)
from infoplex.exceptions import ThresholdSelectionError
from tests.conftest import sbm_table


def test_randomize_preserves_degrees_and_weights() -> None:  # R1
    rng = np.random.default_rng(0)
    G = nx.gnm_random_graph(60, 240, seed=1)
    for i, (u, v) in enumerate(G.edges):
        G[u][v]["weight"] = float(i)
    R = randomize(G, rng)
    assert dict(R.degree()) == dict(G.degree())
    assert sorted(d["weight"] for *_, d in R.edges(data=True)) == sorted(
        d["weight"] for *_, d in G.edges(data=True)
    )
    assert set(R.edges) != set(G.edges)
    assert nx.number_of_selfloops(R) == 0


def test_randomize_directed_preserves_in_and_out_degrees() -> None:  # R1
    rng = np.random.default_rng(0)
    D = nx.gnm_random_graph(60, 300, seed=2, directed=True)
    R = randomize(D, rng)
    assert dict(R.in_degree()) == dict(D.in_degree())
    assert dict(R.out_degree()) == dict(D.out_degree())
    assert R.is_directed()


def test_randomize_fails_on_complete_graph() -> None:
    with pytest.raises(nx.NetworkXAlgorithmError):
        randomize(nx.complete_graph(6), np.random.default_rng(0))
    with pytest.raises(nx.NetworkXAlgorithmError):
        randomize(nx.Graph([(0, 1)]), np.random.default_rng(0))


def test_candidates() -> None:
    S = np.random.default_rng(0).uniform(size=(30, 30))
    S = (S + S.T) / 2
    values = candidate_thresholds(S, 10)
    assert len(values) == 10
    assert values == sorted(values)
    assert values[0] >= np.median(S[~np.eye(30, dtype=bool)]) - 1e-12
    assert candidate_thresholds(S, [0.7, 0.2, 0.7]) == [0.2, 0.7]
    with pytest.raises(ValueError, match="candidates"):
        candidate_thresholds(S, [1.5])
    with pytest.raises(ValueError, match="candidates"):
        candidate_thresholds(S, 0)
    with pytest.raises(ThresholdSelectionError):
        candidate_thresholds(np.full((3, 3), np.nan), 5)


def test_density() -> None:
    assert density(nx.complete_graph(5)) == 1.0
    assert density(nx.DiGraph([(0, 1)])) == 0.5
    assert density(nx.empty_graph(1)) == 0.0


@pytest.fixture(scope="module")
def table_result() -> ipx.Clustering:
    df, _ = sbm_table([15, 15, 15], seed=3)
    return ipx.cluster(df, weighting="uniform", candidates=8, null_samples=3, random_state=0)


def test_scan_columns_and_delta_q(table_result: ipx.Clustering) -> None:  # R1, D9
    scan = table_result.scan
    assert scan is not None
    assert list(scan.columns) == SCAN_COLUMNS
    valid = scan.dropna(subset=["delta_q"])
    assert np.allclose(valid["delta_q"], valid["modularity"] - valid["null_mean"])
    best = valid.loc[valid["delta_q"].idxmax(), "threshold"]
    assert table_result.threshold == pytest.approx(best)
    assert table_result.params["null_samples"] == 3


def test_null_samples_zero_uses_raw_modularity() -> None:
    df, _ = sbm_table([10, 10], seed=1)
    res = ipx.cluster(df, weighting="uniform", candidates=6, null_samples=0, random_state=0)
    assert res.scan is not None
    assert res.scan["null_mean"].isna().all()
    assert np.allclose(res.scan["delta_q"], res.scan["modularity"], equal_nan=True)
    assert res.threshold == pytest.approx(
        res.scan.loc[res.scan["modularity"].idxmax(), "threshold"]
    )


def test_reproducible_with_random_state() -> None:  # U17
    df, _ = sbm_table([10, 10, 10], seed=2)
    a = ipx.cluster(df, weighting="uniform", candidates=5, null_samples=2, random_state=4)
    b = ipx.cluster(df, weighting="uniform", candidates=5, null_samples=2, random_state=4)
    assert a.labels.equals(b.labels)
    pd.testing.assert_frame_equal(a.scan, b.scan)


def test_dense_candidates_are_discarded_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    S = np.ones((6, 6))
    with caplog.at_level("INFO", logger="infoplex"), pytest.raises(ThresholdSelectionError):
        ipx.cluster(similarity=S, candidates=[0.5, 0.9])
    assert "2 candidate thresholds" in caplog.text
    assert "discarded" in caplog.text


def test_ties_pick_the_lowest_threshold() -> None:  # D9
    S = np.eye(8)
    S[:4, :4] = S[4:, 4:] = 0.9
    np.fill_diagonal(S, 1.0)
    res = ipx.cluster(similarity=S, candidates=[0.6, 0.8], null_samples=0, random_state=0)
    assert res.threshold == 0.6


def test_null_model_corrects_density_bias() -> None:  # R1
    """On a sparse random graph, raw Q is high but ΔQ is close to 0."""
    G = nx.gnp_random_graph(120, 0.03, seed=5)
    S = nx.to_numpy_array(G) * 0.9
    np.fill_diagonal(S, 1.0)
    res = ipx.cluster(similarity=S, candidates=[0.5], null_samples=5, random_state=0)
    row = res.scan.iloc[0]
    assert row["modularity"] > 0.4
    assert abs(row["delta_q"]) < 0.1
