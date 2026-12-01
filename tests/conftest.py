"""Shared fixtures on ipx.datasets and planted-partition graphs (SPEC §12)."""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import infoplex as ipx

# Cheap threshold scan for tests that do not study the scan itself.
FAST: dict[str, Any] = {"candidates": 6, "null_samples": 2}


@pytest.fixture
def libraries() -> pd.DataFrame:
    df = ipx.datasets.load_libraries()
    assert isinstance(df, pd.DataFrame)
    return df


@pytest.fixture
def loans() -> nx.DiGraph:
    return ipx.datasets.load_library_loans()


@pytest.fixture
def agreements() -> nx.MultiGraph:
    return ipx.datasets.load_library_agreements()


def sbm(
    sizes: list[int], p_in: float, p_out: float, *, directed: bool = False, seed: int = 0
) -> nx.Graph:
    k = len(sizes)
    probs = [[p_in if i == j else p_out for j in range(k)] for i in range(k)]
    return nx.stochastic_block_model(sizes, probs, seed=seed, directed=directed)


def block_truth(G: nx.Graph) -> np.ndarray:
    return np.array([G.nodes[n]["block"] for n in G.nodes])


def sbm_table(sizes: list[int], *, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """A mixed table whose rows follow planted blocks (numeric, categorical, multilabel)."""
    rng = np.random.default_rng(seed)
    truth = np.repeat(np.arange(len(sizes)), sizes)
    labels = ["a", "b", "c", "d", "e", "f"]
    df = pd.DataFrame(
        {
            "x": rng.normal(truth * 5.0, 0.6),
            "kind": [
                f"k{t}" if rng.random() < 0.9 else f"k{rng.integers(len(sizes))}" for t in truth
            ],
            "tags": [
                [
                    lab
                    for j, lab in enumerate(labels)
                    if rng.random() < (0.9 if j // 2 == t else 0.05)
                ]
                for t in truth
            ],
        },
        index=[f"r{i}" for i in range(truth.size)],
    )
    return df, truth
