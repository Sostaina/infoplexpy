"""Plots (optional extra ``[viz]``: ``uv add "infoplexpy[viz]"``).

``import infoplex`` never loads this module or matplotlib (SPEC §5.2).
"""

from __future__ import annotations

from infoplex.viz.multiplex3d import plot_multiplex_3d

__all__ = ["plot_multiplex_3d"]
