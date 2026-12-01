from __future__ import annotations

import numpy as np
import pytest

from infoplex._similarity.conversion import (
    check_similarity_values,
    describe_conversion,
    to_similarity,
)

D = np.array([[0.0, 2.0, 4.0], [2.0, 0.0, np.nan], [4.0, np.nan, 0.0]])


def test_linear() -> None:  # U7
    S = to_similarity(D, "linear")
    assert S[0, 1] == pytest.approx(0.5)
    assert S[0, 2] == pytest.approx(0.0)
    assert np.isnan(S[1, 2])
    assert np.all(to_similarity(np.zeros((2, 2)), "linear") == 1.0)


def test_inverse() -> None:
    assert to_similarity(D, "inverse")[0, 1] == pytest.approx(1 / 3)


def test_gaussian() -> None:
    S = to_similarity(D, "gaussian")  # sigma = median(2, 2, 4, 4) = 3
    assert S[0, 1] == pytest.approx(np.exp(-4 / 18))
    assert to_similarity(D, "gaussian", sigma=1.0)[0, 1] == pytest.approx(np.exp(-2))
    assert np.all(to_similarity(np.zeros((2, 2)), "gaussian") == 1.0)
    with pytest.raises(ValueError, match="sigma"):
        to_similarity(D, "gaussian", sigma=-1)


def test_callable() -> None:
    S = to_similarity(D, lambda d: np.exp(-d))
    assert S[0, 1] == pytest.approx(np.exp(-2))
    with pytest.raises(ValueError, match="outside"):
        to_similarity(D, lambda d: d)
    with pytest.raises(ValueError, match="shape"):
        to_similarity(D, lambda d: d[:2])


def test_invalid() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        to_similarity(-D, "linear")
    with pytest.raises(ValueError, match="not valid"):
        to_similarity(D, "cosine")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="infinite"):
        check_similarity_values(np.array([[np.inf]]))


def test_describe() -> None:
    assert describe_conversion("linear") == "1 - D/max(D)"
    assert describe_conversion(lambda d: d) == "callable(D)"
