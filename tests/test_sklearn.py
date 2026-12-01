"""infoplex.sklearn.EntropyGowerClustering (U19, SPEC §7.12)."""

from __future__ import annotations

import pytest
from sklearn.base import clone

import infoplex as ipx
from infoplex.exceptions import NotFittedError
from infoplex.sklearn import EntropyGowerClustering
from tests.conftest import sbm_table


def test_params_round_trip() -> None:
    model = EntropyGowerClustering(knn=5, random_state=0)
    params = model.get_params()
    assert params["knn"] == 5
    assert params["method"] == "leiden"
    assert "data" not in params
    assert "similarity" not in params
    model.set_params(method="louvain")
    assert model.method == "louvain"  # type: ignore[attr-defined]
    assert clone(model).get_params() == model.get_params()
    with pytest.raises(ValueError, match="invalid parameters"):
        model.set_params(colour="red")
    with pytest.raises(TypeError, match="unknown parameters"):
        EntropyGowerClustering(colour="red")


def test_not_fitted() -> None:
    model = EntropyGowerClustering()
    with pytest.raises(NotFittedError, match="not fitted"):
        _ = model.labels_
    with pytest.raises(AttributeError, match="no attribute 'other'"):
        _ = model.other  # type: ignore[attr-defined]


def test_fit_matches_cluster() -> None:
    df, _ = sbm_table([10, 10], seed=0)
    model = EntropyGowerClustering(knn=4, weighting="uniform", random_state=1)
    labels = model.fit_predict(df)
    expected = ipx.cluster(df, knn=4, weighting="uniform", random_state=1)
    assert (labels == expected.labels.to_numpy()).all()
    assert model.fit(df) is model
    assert repr(model) == "EntropyGowerClustering(weighting='uniform', knn=4, random_state=1)"


def test_sklearn_is_not_imported_by_the_module() -> None:
    import infoplex.sklearn as module

    assert "sklearn" not in module.__dict__
