"""ipx.datasets (U20, SPEC §7.14)."""

from __future__ import annotations

from importlib.resources import files

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import infoplex as ipx


def test_libraries_schema() -> None:  # U20
    df = ipx.datasets.load_libraries()
    assert df.shape == (48, 4)
    assert list(df.columns) == ["municipio", "usuarios_mes", "tipo", "servicios"]
    assert df.index.name == "id"
    assert df.index[0] == "B01"
    assert df.index[-1] == "B48"
    assert df["usuarios_mes"].dtype == np.float64
    assert df["usuarios_mes"].isna().any()
    types = ipx.similarity(df).attrs["infoplex"]["feature_types"]
    assert types == {
        "municipio": "categorical",
        "usuarios_mes": "numeric",
        "tipo": "categorical",
        "servicios": "multilabel",
    }


def test_empty_list_is_not_missing() -> None:
    df = ipx.datasets.load_libraries()
    services = df["servicios"]
    assert any(isinstance(v, list) and not v for v in services)
    assert services.isna().any()
    assert all(isinstance(v, list) or pd.isna(v) for v in services)


def test_truth() -> None:
    df, truth = ipx.datasets.load_libraries(return_truth=True)
    assert truth.name == "true_cluster"
    assert truth.index.equals(df.index)
    assert truth.nunique() == 4
    assert truth.dtype == np.int64


def test_graphs() -> None:
    loans = ipx.datasets.load_library_loans()
    agreements = ipx.datasets.load_library_agreements()
    assert isinstance(loans, nx.DiGraph)
    assert isinstance(agreements, nx.MultiGraph)
    assert loans.number_of_nodes() == agreements.number_of_nodes() == 48
    weights = [d["weight"] for _, _, d in loans.edges(data=True)]
    assert all(isinstance(w, int) and 1 <= w <= 50 for w in weights)
    assert any(not loans.has_edge(v, u) or loans[u][v] != loans[v][u] for u, v in loans.edges)
    assert loans.edges["B01", "B02"]["weight"] == 15
    parallel = agreements.get_edge_data("B01", "B02")
    assert len(parallel) == 2
    assert {d["kind"] for d in parallel.values()} == {"convenio", "proyecto"}
    kinds = {d["kind"] for _, _, d in agreements.edges(data=True)}
    assert kinds == {"convenio", "proyecto"}


def test_csv_files_are_package_resources() -> None:
    data = files("infoplex.datasets").joinpath("data")
    for name in ("libraries.csv", "library_loans.csv", "library_agreements.csv"):
        assert data.joinpath(name).is_file()


def test_make_libraries_is_reproducible() -> None:
    a, ta = ipx.datasets.make_libraries(n_samples=60, n_clusters=5, random_state=3)
    b, tb = ipx.datasets.make_libraries(n_samples=60, n_clusters=5, random_state=3)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_series_equal(ta, tb)
    assert ta.nunique() == 5


def test_make_libraries_options() -> None:
    df, truth = ipx.datasets.make_libraries(
        n_samples=120, n_clusters=7, missing_rate=0.1, n_noise_features=4, random_state=1
    )
    assert df.index[0] == "B001"
    assert [c for c in df.columns if c.startswith("ruido_")] == [
        "ruido_1",
        "ruido_2",
        "ruido_3",
        "ruido_4",
    ]
    assert df["tipo"].isna().sum() == 12
    assert df["servicios"].isna().sum() == 12
    assert len(truth) == 120
    clean, _ = ipx.datasets.make_libraries(
        n_samples=10, n_clusters=2, missing_rate=0, random_state=0
    )
    assert not clean.isna().any().any()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_samples": 0},
        {"n_samples": 3, "n_clusters": 4},
        {"missing_rate": 0.7},
        {"n_noise_features": -1},
    ],
)
def test_make_libraries_validation(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        ipx.datasets.make_libraries(**kwargs)  # type: ignore[arg-type]
