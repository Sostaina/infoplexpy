"""3D drawing of a multiplex, one plane per layer (SPEC §7.13, extra ``[viz]``).

Ported from the prototype's ``LayeredNetworkGraph`` (``sandbox/draw_multiplex.py``):
it no longer draws inside ``__init__``, it is a plain function, and directed
layers are marked.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Hashable
from typing import Any

import networkx as nx
import numpy as np

from infoplex.multiplex import Multiplex

__all__ = ["plot_multiplex_3d"]

Layout = Callable[..., dict[Hashable, Any]]


def _matplotlib() -> tuple[Any, Any]:
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Line3DCollection
    except ImportError as err:
        raise ImportError(
            'plot_multiplex_3d needs matplotlib. Install the extra: uv add "infoplexpy[viz]"'
        ) from err
    return plt, Line3DCollection


def _layout(G: nx.Graph, layout: Layout, seed: int | None) -> dict[Hashable, Any]:
    if "seed" in inspect.signature(layout).parameters:
        return layout(G, seed=seed)
    return layout(G)


def plot_multiplex_3d(
    mx: Multiplex,
    *,
    layout: Layout = nx.spring_layout,
    ax: Any = None,
    seed: int | None = None,
) -> Any:
    """Draw every layer of ``mx`` on its own plane, stacked along the z axis.

    Nodes share their (x, y) position in every layer; dashed lines join the
    same node in consecutive layers. Directed layers are drawn with dotted
    edges and ``(directed)`` in their label.

    Parameters
    ----------
    mx : Multiplex
        The layers to draw.
    layout : callable, default networkx.spring_layout
        Layout computed once on the union of the layers.
    ax : matplotlib 3D axes, optional
        Axes to draw on; a new figure is created otherwise.
    seed : int, optional
        Seed for the layout, when it accepts one.

    Returns
    -------
    mpl_toolkits.mplot3d.axes3d.Axes3D
        The axes.
    """
    plt, Line3DCollection = _matplotlib()
    if not isinstance(mx, Multiplex):
        raise TypeError(f"expected an ipx.Multiplex; got {type(mx).__name__}.")
    if len(mx) == 0:
        raise ValueError("the multiplex has no layers to draw.")
    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
    union = nx.Graph()
    union.add_nodes_from(mx.nodes)
    for layer in mx.values():
        union.add_edges_from(layer.edges())
    pos = _layout(union, layout, seed)
    xy = np.array([pos[n] for n in mx.nodes], dtype=float)
    (xmin, ymin), (xmax, ymax) = xy.min(axis=0), xy.max(axis=0)
    pad_x, pad_y = 0.1 * (xmax - xmin or 1), 0.1 * (ymax - ymin or 1)
    grid_x, grid_y = np.meshgrid(
        np.linspace(xmin - pad_x, xmax + pad_x, 10), np.linspace(ymin - pad_y, ymax + pad_y, 10)
    )
    names = list(mx)
    for z, name in enumerate(names):
        layer = mx[name]
        ax.plot_surface(grid_x, grid_y, np.full_like(grid_x, z), alpha=0.15, zorder=1)
        segments = [((*pos[u], z), (*pos[v], z)) for u, v in layer.edges() if u != v]
        style = ":" if layer.is_directed() else "-"
        ax.add_collection3d(Line3DCollection(segments, colors="k", alpha=0.3, linestyles=style))
        nodes = [n for n in mx.nodes if n in layer]
        points = np.array([pos[n] for n in nodes], dtype=float).reshape(-1, 2)
        ax.scatter(points[:, 0], points[:, 1], np.full(len(nodes), z), s=40, zorder=3)
        label = f"{name} (directed)" if layer.is_directed() else name
        ax.text(xmin - pad_x, ymin - pad_y, z, label)
    between = [
        ((*pos[n], z), (*pos[n], z + 1))
        for z in range(len(names) - 1)
        for n in mx.nodes
        if n in mx[names[z]] and n in mx[names[z + 1]]
    ]
    ax.add_collection3d(Line3DCollection(between, colors="k", alpha=0.15, linestyles="--"))
    ax.set_zlim(-0.5, len(names) - 0.5)
    ax.set_axis_off()
    return ax
