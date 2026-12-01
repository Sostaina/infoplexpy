"""F0: error hierarchy (SPEC §10) and shared validation helpers."""

from __future__ import annotations

import numpy as np
import pytest

import infoplex
from infoplex import _validation as v
from infoplex import exceptions as ex


def test_version() -> None:
    assert infoplex.__version__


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


def _pyproject() -> dict[str, object]:
    import tomllib
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    return tomllib.loads(path.read_text(encoding="utf-8"))


def test_license_and_no_gpl_dependencies() -> None:  # R4
    project = _pyproject()["project"]
    assert isinstance(project, dict)
    assert project["license"] == "BSD-3-Clause"
    gpl = ("infomap", "leidenalg", "igraph", "python-igraph", "cdlib", "infomeasure")
    deps = " ".join(project["dependencies"]).lower()
    assert not any(name in deps for name in gpl)


def test_networkx_and_python_floor() -> None:  # R7
    import networkx as nx

    project = _pyproject()["project"]
    assert isinstance(project, dict)
    assert project["requires-python"] == ">=3.12"
    assert "networkx>=3.7" in project["dependencies"]
    major, minor = (int(x) for x in nx.__version__.split(".")[:2])
    assert (major, minor) >= (3, 7)


def test_same_provisional_weighting_default_everywhere() -> None:  # R8
    import inspect

    from infoplex.sklearn import EntropyGowerClustering

    expected = "inverse_similarity_entropy"
    assert inspect.signature(infoplex.similarity).parameters["weighting"].default == expected
    assert inspect.signature(infoplex.cluster).parameters["weighting"].default == expected
    assert EntropyGowerClustering().get_params()["weighting"] == expected
