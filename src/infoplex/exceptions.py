"""Exception and warning hierarchy of InfoplexPy (SPEC §10).

Every error raised at the public boundary says what happened, which value
arrived and how to fix it.
"""

from __future__ import annotations

__all__ = [
    "EnredError",
    "FeatureTypeError",
    "MissingDataError",
    "MissingDataWarning",
    "NotFittedError",
    "ThresholdSelectionError",
    "UnsupportedGraphError",
    "ValidationError",
]


class EnredError(Exception):
    """Base class of every error raised by infoplex."""


class ValidationError(EnredError, ValueError):
    """An input value is invalid."""


class FeatureTypeError(ValidationError):
    """A column cannot be assigned a single feature type."""


class MissingDataError(ValidationError):
    """Missing values prevent the computation (``missing='raise'``)."""


class UnsupportedGraphError(EnredError, TypeError):
    """The graph type is not supported by the requested method."""


class ThresholdSelectionError(EnredError, RuntimeError):
    """No candidate threshold produced a valid graph."""


class NotFittedError(EnredError, AttributeError):
    """An estimator attribute was accessed before ``fit``."""


class MissingDataWarning(UserWarning):
    """Missing values produced NaN similarities."""
