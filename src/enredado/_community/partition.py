"""Canonical community labels (U18, SPEC §7.2)."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence

import numpy as np
import pandas as pd

__all__ = ["canonical_partition"]


def canonical_partition(
    communities: Iterable[set[Hashable]], nodes: Sequence[Hashable] | pd.Index
) -> tuple[list[set[Hashable]], pd.Series]:
    """Order communities by size (descending), ties by the position of their first node.

    Positions are used instead of the nodes themselves so that heterogeneous
    node types never need to be compared.

    Returns
    -------
    communities : list of set
        ``communities[k]`` holds the nodes with label ``k``.
    labels : pandas.Series
        Index = ``nodes``, ``name='community'``, dtype int64; label 0 is the
        largest community.
    """
    position = {node: i for i, node in enumerate(nodes)}
    groups = [set(c) for c in communities if c]
    groups.sort(key=lambda c: (-len(c), min(position[n] for n in c)))
    labels = np.empty(len(nodes), dtype=np.int64)
    for k, community in enumerate(groups):
        for node in community:
            labels[position[node]] = k
    index = nodes if isinstance(nodes, pd.Index) else pd.Index(list(nodes), tupleize_cols=False)
    series = pd.Series(labels, index=index.copy(), name="community")
    return groups, series
