"""Recovery of planted partitions: ARI >= 0.9 on table, graph and directed input (SPEC §12.4).

The table cases use ``weighting='feature_entropy'``: the provisional default
``inverse_similarity_entropy`` does not reach the target ([ABIERTA Q2], see
benchmarks/weighting/REPORT.md); those cases stay as strict xfail until Q2 closes.
"""

from __future__ import annotations

import pytest
from sklearn.metrics import adjusted_rand_score

import infoplex as ipx
from tests.conftest import block_truth, sbm, sbm_table

Q2 = pytest.mark.xfail(
    strict=True,
    reason="[ABIERTA Q2] the default inverse_similarity_entropy (kept by the PO, R10) "
    "over-weights categorical features (RESEARCH N1); see benchmarks/weighting/REPORT.md",
)


def test_table_recovers_planted_blocks() -> None:
    df, truth = sbm_table([20, 20, 20], seed=0)
    res = ipx.cluster(df, weighting="feature_entropy", random_state=0)
    assert adjusted_rand_score(truth, res.labels) >= 0.9


def test_directed_knn_recovers_planted_blocks() -> None:
    df, truth = sbm_table([20, 20, 20], seed=2)
    res = ipx.cluster(df, weighting="feature_entropy", knn=8, random_state=0)
    assert res.graph.is_directed()
    assert adjusted_rand_score(truth, res.labels) >= 0.9


def test_graph_recovers_planted_blocks() -> None:
    G = sbm([25, 25, 25], 0.4, 0.02, seed=1)
    res = ipx.cluster(G, random_state=0)
    assert adjusted_rand_score(block_truth(G), res.labels) >= 0.9


def test_directed_graph_recovers_planted_blocks() -> None:
    G = sbm([25, 25, 25], 0.4, 0.02, directed=True, seed=3)
    res = ipx.cluster(G, random_state=0)
    assert adjusted_rand_score(block_truth(G), res.labels) >= 0.9


@Q2
def test_table_with_default_weighting() -> None:
    df, truth = sbm_table([20, 20, 20], seed=0)
    res = ipx.cluster(df, random_state=0)
    assert adjusted_rand_score(truth, res.labels) >= 0.9


@pytest.mark.slow
@Q2
def test_make_libraries_recovered_with_default_weighting() -> None:  # SPEC §7.14
    df, truth = ipx.datasets.make_libraries(n_samples=300, random_state=1)
    res = ipx.cluster(df, random_state=0)
    assert adjusted_rand_score(truth, res.labels) >= 0.9


@pytest.mark.slow
def test_make_libraries_recovered() -> None:  # SPEC §7.14
    df, truth = ipx.datasets.make_libraries(n_samples=300, random_state=1)
    res = ipx.cluster(df, weighting="similarity_entropy", random_state=0)
    assert adjusted_rand_score(truth, res.labels) >= 0.9
