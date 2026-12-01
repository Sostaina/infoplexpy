from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.metrics import adjusted_mutual_info_score, mutual_info_score

from infoplex.information import (
    adjusted_mutual_information,
    discrete_entropy,
    mutual_information,
)


def test_mi_of_variable_with_itself_is_its_entropy() -> None:
    x = np.array([0, 0, 1, 1, 2, 2, 2, 3])
    _, counts = np.unique(x, return_counts=True)
    assert mutual_information(x, x) == pytest.approx(discrete_entropy(counts, correction=None))


def test_independent_variables_have_near_zero_mi() -> None:
    rng = np.random.default_rng(0)
    x = rng.integers(0, 3, 20_000)
    y = rng.integers(0, 4, 20_000)
    assert mutual_information(x, y) < 0.01


@pytest.mark.parametrize("seed", range(5))
def test_parity_with_sklearn(seed: int) -> None:
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 4, 60)
    y = (x + rng.integers(0, 3, 60)) % 5
    assert mutual_information(x, y) == pytest.approx(mutual_info_score(x, y) / math.log(2))
    assert adjusted_mutual_information(x, y) == pytest.approx(adjusted_mutual_info_score(x, y))


def test_ami_special_cases() -> None:
    assert adjusted_mutual_information([0, 0, 0], [1, 1, 1]) == 1.0
    assert adjusted_mutual_information([], []) == 1.0
    assert adjusted_mutual_information([0, 1, 2], [0, 1, 2]) == pytest.approx(1.0)
    labels_a = ["a", "a", "b", "b"]
    labels_b = [1, 1, 2, 2]
    assert adjusted_mutual_information(labels_a, labels_b) == pytest.approx(1.0)
    assert adjusted_mutual_information([0, 0, 1, 1], [0, 1, 0, 1]) == pytest.approx(
        adjusted_mutual_info_score([0, 0, 1, 1], [0, 1, 0, 1])
    )


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="same length"):
        mutual_information([0, 1], [0])
    with pytest.raises(ValueError, match="base"):
        mutual_information([0, 1], [0, 1], base=0)
