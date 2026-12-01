"""infoplex.viz.plot_multiplex_3d (SPEC §7.13). Skipped without matplotlib."""

from __future__ import annotations

import sys

import networkx as nx
import pytest

import infoplex as ipx

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from infoplex.viz import plot_multiplex_3d  # noqa: E402


@pytest.fixture
def mx() -> ipx.Multiplex:
    return ipx.Multiplex(
        {"a": nx.path_graph(5), "b": nx.DiGraph([(0, 2), (2, 4)]), "c": nx.cycle_graph(5)}
    )


def test_draws_one_plane_per_layer(mx: ipx.Multiplex) -> None:
    import matplotlib.pyplot as plt

    ax = plot_multiplex_3d(mx, seed=0)
    assert ax.name == "3d"
    labels = [t.get_text() for t in ax.texts]
    assert labels == ["a", "b (directed)", "c"]
    plt.close("all")


def test_uses_given_axes_and_layout_without_seed(mx: ipx.Multiplex) -> None:
    import matplotlib.pyplot as plt

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    assert plot_multiplex_3d(mx, ax=ax, layout=nx.circular_layout) is ax
    plt.close("all")


def test_errors(mx: ipx.Multiplex) -> None:
    with pytest.raises(TypeError, match="Multiplex"):
        plot_multiplex_3d(nx.path_graph(3))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="no layers"):
        plot_multiplex_3d(ipx.Multiplex())


def test_missing_matplotlib_message(monkeypatch: pytest.MonkeyPatch, mx: ipx.Multiplex) -> None:
    from infoplex.viz import multiplex3d

    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    with pytest.raises(ImportError, match=r'uv add "infoplexpy\[viz\]"'):
        multiplex3d.plot_multiplex_3d(mx)
