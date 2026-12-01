"""Synthetic example data: fictitious libraries with planted groups (U20, SPEC §7.14).

``load_*`` return fixed data bundled with the package; ``make_libraries`` is the
generator behind them.
"""

from __future__ import annotations

from importlib.resources import files

import networkx as nx
import numpy as np
import pandas as pd

from enredado.datasets._generate import make_libraries

__all__ = ["load_libraries", "load_library_agreements", "load_library_loans", "make_libraries"]


def _read(name: str) -> pd.DataFrame:
    with files("enredado.datasets").joinpath("data", name).open("r", encoding="utf-8") as f:
        return pd.read_csv(f, keep_default_na=False, na_values=[""])


def _parse_services(value: object) -> object:
    if isinstance(value, float) and np.isnan(value):
        return np.nan
    text = str(value)
    if text == "[]":
        return []
    return text.split(";")


def _libraries() -> pd.DataFrame:
    df = _read("libraries.csv").set_index("id")
    df["servicios"] = df["servicios"].astype(object).map(_parse_services)
    df["usuarios_mes"] = df["usuarios_mes"].astype(float)
    return df


def load_libraries(*, return_truth: bool = False) -> pd.DataFrame | tuple[pd.DataFrame, pd.Series]:
    """Load the table of 48 fictitious libraries.

    Columns: ``municipio`` (categorical, noise), ``usuarios_mes`` (numeric,
    ~5 % NaN), ``tipo`` (categorical) and ``servicios`` (multilabel; ``[]``
    means "no services", NaN means missing). Index ``id`` = ``B01`` … ``B48``.

    Parameters
    ----------
    return_truth : bool, default False
        Also return the planted groups as a Series named ``true_cluster``.

    Returns
    -------
    df : pandas.DataFrame
        The table.
    truth : pandas.Series
        Only with ``return_truth=True``.
    """
    df = _libraries()
    truth = df.pop("true_cluster").astype(np.int64)
    if return_truth:
        return df, truth
    return df


def _graph_nodes() -> list[str]:
    return [str(i) for i in _read("libraries.csv")["id"]]


def load_library_loans() -> nx.DiGraph:
    """Load the directed loans between the 48 libraries (``weight`` = number of loans)."""
    G = nx.DiGraph()
    G.add_nodes_from(_graph_nodes())
    edges = _read("library_loans.csv")
    for u, v, w in zip(edges["source"], edges["target"], edges["weight"].tolist(), strict=True):
        G.add_edge(str(u), str(v), weight=int(w))
    return G


def load_library_agreements() -> nx.MultiGraph:
    """Load the agreements and projects between the 48 libraries (parallel edges, ``kind``)."""
    G = nx.MultiGraph()
    G.add_nodes_from(_graph_nodes())
    edges = _read("library_agreements.csv")
    rows = zip(
        edges["source"], edges["target"], edges["kind"], edges["weight"].tolist(), strict=True
    )
    for u, v, kind, w in rows:
        G.add_edge(str(u), str(v), kind=str(kind), weight=int(w))
    return G
