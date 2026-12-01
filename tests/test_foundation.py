"""F0: error hierarchy (SPEC §10) and shared validation helpers."""

from __future__ import annotations

import numpy as np
import pytest

import enredado
from enredado import _validation as v
from enredado import exceptions as ex


def test_version() -> None:
    assert enredado.__version__


@pytest.mark.parametrize(
    ("error", "bases"),
    [
        (ex.ValidationError, (ex.EnredError, ValueError)),
        (ex.FeatureTypeError, (ex.ValidationError,)),
        (ex.MissingDataError, (ex.ValidationError,)),
        (ex.UnsupportedGraphError, (ex.EnredError, TypeError)),
        (ex.ThresholdSelectionError, (ex.EnredError, RuntimeError)),
        (ex.NotFittedError, (ex.EnredError, AttributeError)),
        (ex.MissingDataWarning, (UserWarning,)),
    ],
)
def test_hierarchy(error: type[BaseException], bases: tuple[type[BaseException], ...]) -> None:
    for base in bases:
        assert issubclass(error, base)


def test_format_options() -> None:
    assert v.format_options([]) == ""
    assert v.format_options(["a"]) == "'a'"
    assert v.format_options(["a", "b", "c"]) == "'a', 'b' or 'c'"


def test_check_option() -> None:
    v.check_option("method", "leiden", ["leiden", "louvain"])
    with pytest.raises(ValueError, match=r"method='x' is not valid") as info:
        v.check_option("method", "x", ["leiden", "louvain"])
    assert "'leiden' or 'louvain'" in str(info.value)
    with pytest.raises(ValueError):
        v.check_option("method", ["unhashable"], ["leiden"])


def test_check_unknown_keys() -> None:
    v.check_unknown_keys("weights", ["a"], ["a", "b"])
    with pytest.raises(ValueError, match="unknown keys: 'z'"):
        v.check_unknown_keys("weights", ["a", "z"], ["a", "b"])


def test_make_rng_and_derive_seed() -> None:
    rng = np.random.default_rng(0)
    assert v.make_rng(rng) is rng
    a = v.derive_seed(v.make_rng(3))
    b = v.derive_seed(v.make_rng(np.int64(3)))
    assert a == b
    assert isinstance(v.make_rng(None), np.random.Generator)
    with pytest.raises(TypeError, match="random_state must be"):
        v.make_rng("seed")  # type: ignore[arg-type]
