from __future__ import annotations

import math

import numpy as np
import pytest

from enredado.information import discrete_entropy, histogram_entropy
from enredado.information.entropy import histogram_edges


@pytest.mark.parametrize("k", [2, 4, 8])
def test_uniform_entropy_is_log2_k_plus_miller_madow(k: int) -> None:
    counts = np.full(k, 10)
    n = counts.sum()
    assert discrete_entropy(counts, correction=None) == pytest.approx(math.log2(k))
    expected = math.log2(k) + (k - 1) / (2 * n) / math.log(2)
    assert discrete_entropy(counts) == pytest.approx(expected)


def test_single_value_and_empty_are_zero() -> None:
    assert discrete_entropy([5]) == 0.0
    assert discrete_entropy([]) == 0.0
    assert discrete_entropy([0, 0]) == 0.0
    assert histogram_entropy([]) == 0.0
    assert histogram_entropy([np.nan, np.nan]) == 0.0
    assert histogram_entropy([3.0, 3.0, 3.0]) == 0.0


def test_base_conversion() -> None:
    counts = [1, 2, 3, 4]
    bits = discrete_entropy(counts, correction=None)
    nats = discrete_entropy(counts, base=math.e, correction=None)
    assert nats == pytest.approx(bits * math.log(2))


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        discrete_entropy([-1, 2])
    with pytest.raises(ValueError, match="base"):
        discrete_entropy([1, 2], base=1)
    with pytest.raises(ValueError, match="correction"):
        discrete_entropy([1, 2], correction="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bins"):
        histogram_entropy([1.0, 2.0], bins=0)
    with pytest.raises(ValueError, match="bins"):
        histogram_entropy([1.0, 2.0], bins="auto")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="base"):
        histogram_entropy([], base=-1)


def test_histogram_ignores_nan() -> None:
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    assert histogram_entropy(np.append(x, np.nan)) == histogram_entropy(x)


def test_fd_fallback_when_iqr_is_zero() -> None:
    x = np.array([0.0] * 20 + [1.0, 5.0])
    edges = histogram_edges(x)
    assert len(edges) - 1 == math.ceil(math.sqrt(x.size))


def test_explicit_bins_and_fd_rule() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=1000)
    assert len(histogram_edges(x, bins=7)) == 8
    q75, q25 = np.percentile(x, [75, 25])
    width = 2 * (q75 - q25) * x.size ** (-1 / 3)
    assert len(histogram_edges(x)) - 1 == math.ceil((x.max() - x.min()) / width)
    # Uniform on [0, 1) has differential entropy 0; the binned estimate grows with log2(bins).
    assert histogram_entropy(rng.uniform(size=1000), bins=8, correction=None) == pytest.approx(
        3.0, abs=0.02
    )
