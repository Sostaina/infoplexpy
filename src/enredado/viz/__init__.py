"""Plots (optional extra ``[viz]``: ``uv add "enredado[viz]"``).

``import enredado`` never loads this module or matplotlib (SPEC §5.2).
"""

from __future__ import annotations

from enredado.viz.multiplex3d import plot_multiplex_3d

__all__ = ["plot_multiplex_3d"]
