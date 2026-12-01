"""Feature weighting strategies for Gower similarity (SPEC §7.3, R8, D6, D7)."""

from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from enredado._similarity.kernels import Encoded
from enredado._similarity.types import FeatureType
from enredado._validation import format_options
from enredado.information import discrete_entropy, histogram_entropy

__all__ = [
    "WEIGHTINGS",
    "WeightingStrategy",
    "binary_entropy",
    "check_weighting",
    "feature_entropy",
    "needs_kernel",
    "pair_values",
    "similarity_entropy",
]

WEIGHTINGS = ("uniform", "feature_entropy", "similarity_entropy", "inverse_similarity_entropy")
EntropyEstimator = Literal["histogram", "binary"]


@runtime_checkable
class WeightingStrategy(Protocol):
    """A custom weighting: returns the weight (>= 0) of one feature.

    It receives the original column, the per-feature similarity matrix
    ``similarity`` (n × n, in [0, 1]) and the boolean mask ``comparable`` of
    pairs where both values are present.
    """

    def __call__(
        self,
        feature: pd.Series,
        similarity: NDArray[np.float64],
        comparable: NDArray[np.bool_],
    ) -> float: ...


def check_weighting(weighting: object) -> None:
    """Validate a weighting name or callable."""
    if callable(weighting):
        return
    if isinstance(weighting, str) and weighting.endswith("_normalized"):
        raise ValueError(
            f"weighting={weighting!r} was removed: normalizing the weights does not change "
            "Gower similarity, because S = Σ wₖsₖ / Σ wₖ (D6).\n"
            f"  Use weighting={weighting.removesuffix('_normalized')!r}; "
            "res.weights reports the weights normalized to sum 1."
        )
    if not isinstance(weighting, str) or weighting not in WEIGHTINGS:
        raise ValueError(
            f"weighting={weighting!r} is not valid.\n"
            f"  Options: {format_options(WEIGHTINGS)} or a callable (WeightingStrategy)"
        )


def needs_kernel(weighting: object) -> bool:
    """Return True when the strategy needs the per-feature similarity matrix."""
    return callable(weighting) or weighting in ("similarity_entropy", "inverse_similarity_entropy")


def feature_entropy(encoded: Encoded) -> float:
    """Entropy of the feature itself, in bits."""
    if encoded.feature_type is FeatureType.NUMERIC:
        return histogram_entropy(encoded.data)
    if encoded.feature_type is FeatureType.CATEGORICAL:
        codes = encoded.data[encoded.data >= 0]
        return discrete_entropy(np.bincount(codes.astype(np.intp)))
    rows = encoded.data[~encoded.missing]
    return discrete_entropy(rows.sum(axis=0))


def pair_values(s: NDArray[np.float64], comparable: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Similarities of the comparable pairs i < j (no diagonal, each pair once; D7)."""
    iu = np.triu_indices(s.shape[0], k=1)
    out: NDArray[np.float64] = s[iu][comparable[iu]]
    return out


def binary_entropy(values: NDArray[np.float64]) -> float:
    """Mean binary entropy ``-[s log s + (1-s) log(1-s)]`` in bits (Dash & Liu).

    It is defined the same way for every feature type (RESEARCH N1).
    """
    if values.size == 0:
        return 0.0
    s = np.clip(values, 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(np.where(s > 0, s * np.log2(s), 0.0) + np.where(s < 1, (1 - s) * np.log2(1 - s), 0.0))
    return float(h.mean())


def similarity_entropy(
    s: NDArray[np.float64],
    comparable: NDArray[np.bool_],
    estimator: EntropyEstimator = "histogram",
) -> float:
    """Entropy of the per-feature similarities over the pairs i < j, in bits."""
    values = pair_values(s, comparable)
    if estimator == "binary":
        return binary_entropy(values)
    return histogram_entropy(values)
