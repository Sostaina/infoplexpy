"""scikit-learn compatible estimator (U19, SPEC §7.12).

scikit-learn is not imported: the class follows its conventions (``get_params``,
``set_params``, ``fit``, ``fit_predict``) so that ``sklearn.base.clone`` and
pipelines work without a hard dependency.
"""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from infoplex._api import cluster
from infoplex._result import Clustering
from infoplex.exceptions import NotFittedError

__all__ = ["EntropyGowerClustering"]

_EXCLUDED = {"data", "similarity", "distance", "nodes"}
_PARAMS: dict[str, Any] = {
    name: p.default
    for name, p in inspect.signature(cluster).parameters.items()
    if name not in _EXCLUDED and p.default is not inspect.Parameter.empty
}


class EntropyGowerClustering:
    """Entropy-weighted Gower clustering as a scikit-learn style estimator.

    Accepts the same flat parameters as :func:`infoplex.cluster` (except the
    input and the matrix options). They are stored without validation and
    checked by ``fit``, as scikit-learn expects.

    Attributes
    ----------
    result_ : Clustering
        The full result of the last ``fit``.
    labels_ : numpy.ndarray
        Community of each row of ``X``.

    Examples
    --------
    >>> import infoplex as ipx
    >>> from infoplex.sklearn import EntropyGowerClustering
    >>> df = ipx.datasets.load_libraries()
    >>> model = EntropyGowerClustering(knn=5, random_state=0)
    >>> labels = model.fit_predict(df)
    """

    def __init__(self, **params: Any) -> None:
        unknown = sorted(set(params) - set(_PARAMS))
        if unknown:
            raise TypeError(f"unknown parameters {unknown}; valid: {sorted(_PARAMS)}")
        for name, default in _PARAMS.items():
            setattr(self, name, params.get(name, default))

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return the parameters of the estimator."""
        return {name: getattr(self, name) for name in _PARAMS}

    def set_params(self, **params: Any) -> EntropyGowerClustering:
        """Set parameters and return ``self``."""
        unknown = sorted(set(params) - set(_PARAMS))
        if unknown:
            raise ValueError(f"invalid parameters {unknown} for EntropyGowerClustering.")
        for name, value in params.items():
            setattr(self, name, value)
        return self

    def fit(self, X: pd.DataFrame, y: Any = None) -> EntropyGowerClustering:
        """Cluster the rows of ``X`` and store ``result_`` and ``labels_``."""
        result = cluster(X, **self.get_params())
        self.__dict__["result_"] = result
        self.__dict__["labels_"] = result.labels.to_numpy()
        return self

    def fit_predict(self, X: pd.DataFrame, y: Any = None) -> NDArray[np.int64]:
        """Fit and return ``labels_``."""
        labels: NDArray[np.int64] = self.fit(X).labels_
        return labels

    def __getattr__(self, name: str) -> Any:
        if name in ("result_", "labels_"):
            raise NotFittedError(
                f"this EntropyGowerClustering is not fitted yet; call fit(X) before using {name}."
            )
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __repr__(self) -> str:
        changed = {k: v for k, v in self.get_params().items() if not _same(v, _PARAMS[k])}
        args = ", ".join(f"{k}={v!r}" for k, v in changed.items())
        return f"EntropyGowerClustering({args})"

    result_: Clustering
    labels_: NDArray[np.int64]


def _same(a: Any, b: Any) -> bool:
    try:
        return bool(a == b)
    except (TypeError, ValueError):
        return False
