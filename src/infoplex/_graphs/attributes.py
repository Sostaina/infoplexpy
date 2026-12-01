"""Node attributes as a table (``ipx.node_table``, SPEC §7.6)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from infoplex._validation import format_options

__all__ = ["node_table"]


def node_table(G: nx.Graph, attributes: Sequence[str] | None = None) -> pd.DataFrame:
    """Node attributes of ``G`` as a DataFrame.

    Parameters
    ----------
    G : networkx graph
        Any of the four networkx graph types. It is never modified.
    attributes : sequence of str, optional
        Attributes to keep. By default, the union of every node's attribute keys
        in order of first appearance.

    Returns
    -------
    pandas.DataFrame
        Index = ``list(G.nodes)``; NaN where a node lacks an attribute.
    """
    if not isinstance(G, nx.Graph):
        raise TypeError(f"expected a networkx graph; got {type(G).__name__}.")
    nodes = list(G.nodes)
    keys: dict[str, None] = {}
    for _, data in G.nodes(data=True):
        keys.update(dict.fromkeys(data))
    if attributes is None:
        columns = list(keys)
    else:
        columns = [attributes] if isinstance(attributes, str) else list(attributes)
        unknown = [a for a in columns if a not in keys]
        if unknown:
            raise KeyError(
                f"no node has the attributes {format_options(unknown)}.\n"
                f"  Available: {format_options(list(keys))}"
            )
    columns_data: dict[str, list[Any]] = {
        col: [G.nodes[n].get(col, np.nan) for n in nodes] for col in columns
    }
    table = pd.DataFrame(columns_data, index=pd.Index(nodes, dtype=object), columns=columns)
    return table.infer_objects()
