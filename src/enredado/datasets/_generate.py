"""Synthetic library data with planted groups (U20, SPEC §7.14).

Everything here is fictitious: the municipalities are real place names, but the
libraries and their values do not exist.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd

__all__ = [
    "MUNICIPALITIES",
    "SERVICES",
    "TYPES",
    "make_libraries",
    "make_library_agreements",
    "make_library_loans",
]

MUNICIPALITIES = (
    "Medellín",
    "Bello",
    "Envigado",
    "Itagüí",
    "Rionegro",
    "Sabaneta",
    "La Estrella",
    "Caldas",
    "Copacabana",
    "Girardota",
)
TYPES = ("publica", "comunitaria", "escolar", "universitaria")
SERVICES = ("internet", "prestamo", "talleres", "sala_infantil", "archivo", "wifi")


def _ids(n: int) -> pd.Index:
    width = max(2, len(str(n)))
    return pd.Index([f"B{i:0{width}d}" for i in range(1, n + 1)], name="id")


@dataclass(frozen=True)
class _Profile:
    center: float
    tipo: str
    services: dict[str, float]


def _profiles(n_clusters: int, rng: np.random.Generator) -> list[_Profile]:
    """Per-group parameters: mean users, dominant type and service probabilities."""
    centers = 150.0 + 450.0 * np.arange(n_clusters)
    profiles = []
    for k in range(n_clusters):
        if k < len(SERVICES) // 2 + 1:
            signature = {SERVICES[(2 * k) % len(SERVICES)], SERVICES[(2 * k + 1) % len(SERVICES)]}
        else:
            signature = {str(s) for s in rng.choice(SERVICES, size=2, replace=False)}
        probs = {s: (0.9 if s in signature else 0.08) for s in SERVICES}
        profiles.append(_Profile(float(centers[k]), TYPES[k % len(TYPES)], probs))
    return profiles


def make_libraries(
    n_samples: int = 48,
    *,
    n_clusters: int = 4,
    missing_rate: float = 0.05,
    n_noise_features: int = 0,
    random_state: int | np.random.Generator | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Generate a mixed table of fictitious libraries with planted groups.

    Parameters
    ----------
    n_samples : int, default 48
        Number of libraries (rows), indexed ``B01``, ``B02``, …
    n_clusters : int, default 4
        Number of planted groups.
    missing_rate : float, default 0.05
        Fraction of NaN in every column. In ``servicios`` the same fraction is
        NaN and another fraction is ``[]`` (no services, which is not missing).
    n_noise_features : int, default 0
        Extra columns ``ruido_1 … ruido_k`` of mixed types, independent of the
        groups.
    random_state : int, Generator or None
        Seed for reproducibility.

    Returns
    -------
    df : pandas.DataFrame
        Columns ``municipio`` (noise), ``usuarios_mes``, ``tipo`` and
        ``servicios`` (informative), plus the noise columns.
    truth : pandas.Series
        The planted group of each row (``name='true_cluster'``).
    """
    if n_samples < 1 or n_clusters < 1 or n_clusters > n_samples:
        raise ValueError(
            f"need 1 <= n_clusters <= n_samples; got n_clusters={n_clusters}, "
            f"n_samples={n_samples}."
        )
    if not 0 <= missing_rate < 0.5:
        raise ValueError(f"missing_rate must be in [0, 0.5); got {missing_rate}.")
    if n_noise_features < 0:
        raise ValueError(f"n_noise_features must be >= 0; got {n_noise_features}.")
    rng = np.random.default_rng(random_state)
    profiles = _profiles(n_clusters, rng)
    truth_values = rng.permutation(np.arange(n_samples) % n_clusters)
    index = _ids(n_samples)

    municipio: list[object] = [str(m) for m in rng.choice(MUNICIPALITIES, size=n_samples)]
    usuarios: list[object] = [
        float(round(max(0.0, rng.normal(profiles[k].center, 60.0)))) for k in truth_values
    ]
    tipo: list[object] = [
        profiles[k].tipo if rng.random() < 0.85 else str(rng.choice(TYPES)) for k in truth_values
    ]
    servicios: list[object] = [
        [s for s in SERVICES if rng.random() < profiles[k].services[s]] for k in truth_values
    ]
    columns: dict[str, list[object]] = {
        "municipio": municipio,
        "usuarios_mes": usuarios,
        "tipo": tipo,
        "servicios": servicios,
    }
    for j in range(1, n_noise_features + 1):
        kind = (j - 1) % 3
        if kind == 0:
            columns[f"ruido_{j}"] = [round(float(v), 1) for v in rng.normal(100.0, 30.0, n_samples)]
        elif kind == 1:
            columns[f"ruido_{j}"] = [str(v) for v in rng.choice(["x", "y", "z"], size=n_samples)]
        else:
            columns[f"ruido_{j}"] = [
                [s for s in SERVICES[:3] if rng.random() < 0.4] for _ in range(n_samples)
            ]

    n_missing = round(missing_rate * n_samples)
    if n_missing:
        for name, values in columns.items():
            rows = rng.choice(n_samples, size=n_missing, replace=False)
            if name == "servicios":
                others = np.setdiff1d(np.arange(n_samples), rows)
                for r in rng.choice(others, size=n_missing):
                    values[int(r)] = []
            for r in rows:
                values[int(r)] = np.nan

    df = pd.DataFrame(
        {
            name: pd.Series(
                values,
                index=index,
                dtype=float if all(isinstance(v, float) for v in values) else object,
            )
            for name, values in columns.items()
        }
    )
    truth = pd.Series(truth_values.astype(np.int64), index=index.copy(), name="true_cluster")
    return df, truth


def _edge_weights(rng: np.random.Generator, same: bool) -> int:
    return int(rng.integers(10, 51) if same else rng.integers(1, 11))


def make_library_loans(
    truth: pd.Series, *, random_state: int | np.random.Generator | None = None
) -> nx.DiGraph:
    """Directed loans between libraries: denser within each planted group (SBM).

    ``weight`` is the number of loans (1–50) and i→j differs from j→i.
    """
    rng = np.random.default_rng(random_state)
    G = nx.DiGraph()
    G.add_nodes_from(truth.index)
    nodes = list(truth.index)
    groups = truth.to_numpy()
    for a, u in enumerate(nodes):
        for b, v in enumerate(nodes):
            if a == b:
                continue
            same = groups[a] == groups[b]
            if rng.random() < (0.3 if same else 0.015):
                G.add_edge(u, v, weight=_edge_weights(rng, bool(same)))
    if len(nodes) >= 2 and not G.has_edge(nodes[0], nodes[1]):
        # USAGE Paso 2 reads loans.edges["B01", "B02"].
        G.add_edge(nodes[0], nodes[1], weight=15)
    return G


def make_library_agreements(
    truth: pd.Series, *, random_state: int | np.random.Generator | None = None
) -> nx.MultiGraph:
    """Agreements and projects between libraries, with parallel edges (SBM).

    Every edge has ``kind`` in {"convenio", "proyecto"} and ``weight`` >= 1.
    """
    rng = np.random.default_rng(random_state)
    G = nx.MultiGraph()
    G.add_nodes_from(truth.index)
    nodes = list(truth.index)
    groups = truth.to_numpy()
    for a in range(len(nodes)):
        for b in range(a + 1, len(nodes)):
            same = groups[a] == groups[b]
            for kind in ("convenio", "proyecto"):
                if rng.random() < (0.18 if same else 0.008):
                    G.add_edge(nodes[a], nodes[b], kind=kind, weight=int(rng.integers(1, 4)))
    if len(nodes) >= 2 and G.number_of_edges(nodes[0], nodes[1]) < 2:
        # USAGE Paso 2 reads two parallel edges between B01 and B02.
        G.remove_edges_from([(nodes[0], nodes[1])] * G.number_of_edges(nodes[0], nodes[1]))
        G.add_edge(nodes[0], nodes[1], kind="convenio", weight=2)
        G.add_edge(nodes[0], nodes[1], kind="proyecto", weight=1)
    return G
