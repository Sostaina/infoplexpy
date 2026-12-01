"""Regenerate the CSV files of infoplex.datasets (SPEC §7.14).

Regenerating is manual and deliberate: the CSV files are versioned so that the
data do not depend on the numpy random stream of each version.

    uv run python scripts/generate_datasets.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from infoplex.datasets._generate import (
    make_libraries,
    make_library_agreements,
    make_library_loans,
)

SEED = 20261130
OUT = Path(__file__).resolve().parents[1] / "src" / "infoplex" / "datasets" / "data"


def _services(value: object) -> object:
    if isinstance(value, list):
        return ";".join(value) if value else "[]"
    return np.nan


def main() -> None:
    rng = np.random.default_rng(SEED)
    df, truth = make_libraries(48, n_clusters=4, missing_rate=0.05, random_state=rng)
    table = df.assign(servicios=df["servicios"].map(_services), true_cluster=truth)
    table["usuarios_mes"] = table["usuarios_mes"].astype("Int64")
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "libraries.csv", encoding="utf-8", lineterminator="\n")

    loans = make_library_loans(truth, random_state=rng)
    pd.DataFrame(
        [(u, v, d["weight"]) for u, v, d in loans.edges(data=True)],
        columns=["source", "target", "weight"],
    ).to_csv(OUT / "library_loans.csv", index=False, lineterminator="\n")

    agreements = make_library_agreements(truth, random_state=rng)
    pd.DataFrame(
        [(u, v, d["kind"], d["weight"]) for u, v, d in agreements.edges(data=True)],
        columns=["source", "target", "kind", "weight"],
    ).to_csv(OUT / "library_agreements.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
