"""Weighting benchmark (SPEC §12.6): decides Q2, Q10, Q11 and RESEARCH N1.

    uv run python benchmarks/weighting/run.py

Synthetic data with planted clusters and, for every feature type (numeric,
categorical, multilabel), one informative and one noise feature. Every strategy
goes through the same pipeline: similarity → ipx.cluster(similarity=S, ...).

Prints markdown tables for benchmarks/weighting/REPORT.md. No data file is
written (AGENTS.md rule 9 allows data only in src/infoplex/datasets/data/).
"""

from __future__ import annotations

import itertools
import sys
import time
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

import infoplex as ipx
from infoplex._similarity.api import similarity_table

K = 4
LABELS = [f"l{i}" for i in range(8)]
NOISE = {"num_noise": "numeric", "cat_noise": "categorical", "multi_noise": "multilabel"}
INFO = {"num_info": "numeric", "cat_info": "categorical", "multi_info": "multilabel"}


def make_data(
    n: int, missing: float, cat_noise_levels: int, seed: int
) -> tuple[pd.DataFrame, np.ndarray]:
    """One informative and one noise feature per type, with planted clusters."""
    rng = np.random.default_rng(seed)
    truth = rng.permutation(np.arange(n) % K)
    signatures = [set(rng.choice(LABELS, size=3, replace=False).tolist()) for _ in range(K)]
    df = pd.DataFrame(
        {
            "num_info": rng.normal(truth * 2.5, 1.0),
            "num_noise": rng.normal(0.0, 1.0, n) * 10 + 50,
            "cat_info": [f"c{t}" if rng.random() < 0.7 else f"c{rng.integers(K)}" for t in truth],
            "cat_noise": [f"m{rng.integers(cat_noise_levels)}" for _ in range(n)],
            "multi_info": [
                [lab for lab in LABELS if rng.random() < (0.75 if lab in signatures[t] else 0.1)]
                for t in truth
            ],
            "multi_noise": [[lab for lab in LABELS if rng.random() < 0.3] for _ in range(n)],
        }
    )
    if missing:
        for col in df.columns:
            rows = rng.choice(n, size=round(missing * n), replace=False)
            df[col] = df[col].astype(object)
            for r in rows:
                df.loc[r, col] = np.nan
        df["num_info"] = df["num_info"].astype(float)
        df["num_noise"] = df["num_noise"].astype(float)
    return df, truth


STRATEGIES: dict[str, dict[str, Any]] = {
    "uniform": {"weighting": "uniform"},
    "feature_entropy": {"weighting": "feature_entropy"},
    "similarity_entropy": {"weighting": "similarity_entropy"},
    "inverse_similarity_entropy (histograma, default)": {"weighting": "inverse_similarity_entropy"},
    "inverse_similarity_entropy (binaria Dash & Liu)": {
        "weighting": "inverse_similarity_entropy",
        "entropy_estimator": "binary",
    },
}

PIPELINES: dict[str, dict[str, Any]] = {
    "knn=10": {"knn": 10},
    "auto (candidates=8, null_samples=3)": {"candidates": 8, "null_samples": 3},
}


def run_one(
    df: pd.DataFrame, truth: np.ndarray, options: dict[str, Any], pipeline: dict[str, Any]
) -> dict[str, float]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        S = similarity_table(df, **options)
        res = ipx.cluster(similarity=S, random_state=0, **pipeline)
    w = S.attrs["infoplex"]["weights"]["weight"]
    row = {"ari": adjusted_rand_score(truth, res.labels.to_numpy())}
    row.update({f"w_{c}": float(w[c]) for c in df.columns})
    return row


def main() -> None:
    quick = "--quick" in sys.argv
    sizes = [100] if quick else [100, 300]
    seeds = range(2) if quick else range(5)
    rows = []
    start = time.perf_counter()
    for n, missing, levels, seed in itertools.product(sizes, [0.0, 0.1], [3, 10], seeds):
        df, truth = make_data(n, missing, levels, seed)
        for pname, pipeline in PIPELINES.items():
            if pname.startswith("auto") and n > 100:
                continue  # the automatic threshold is too slow for n=300 (Q12)
            for sname, options in STRATEGIES.items():
                row = run_one(df, truth, options, pipeline)
                row.update(n=n, missing=missing, levels=levels, seed=seed, pipeline=pname)
                row["strategy"] = sname
                rows.append(row)
        print(
            f"n={n} missing={missing} levels={levels} seed={seed} "
            f"({time.perf_counter() - start:.0f}s)",
            file=sys.stderr,
            flush=True,
        )
    results = pd.DataFrame(rows)
    report(results)


def _table(frame: pd.DataFrame, fmt: Callable[[float], str] = "{:.2f}".format) -> str:
    header = "| " + " | ".join([str(frame.index.name or ""), *map(str, frame.columns)]) + " |"
    sep = "|" + "---|" * (len(frame.columns) + 1)
    lines = [header, sep]
    for idx, values in frame.iterrows():
        cells = [fmt(v) if isinstance(v, float) else str(v) for v in values]
        lines.append("| " + " | ".join([str(idx), *cells]) + " |")
    return "\n".join(lines)


def report(results: pd.DataFrame) -> None:
    print("## ARI mediano (y cuartil inferior) por estrategia y pipeline\n")
    for pname, group in results.groupby("pipeline"):
        summary = group.groupby("strategy")["ari"].agg(
            mediana="median", q25=lambda s: s.quantile(0.25), media="mean"
        )
        summary.index.name = f"estrategia — {pname}"
        print(_table(summary.sort_values("mediana", ascending=False)), "\n")

    knn = results[results["pipeline"] == "knn=10"]
    print("## ARI mediano por condición (knn=10)\n")
    by = knn.pivot_table(
        index="strategy", columns=["missing", "levels"], values="ari", aggfunc="median"
    )
    by.columns = [f"NaN={m:.0%}, ruido cat. {lv} niveles" for m, lv in by.columns]
    by.index.name = "estrategia"
    print(_table(by), "\n")

    print("## Sesgo por tipo: peso medio de cada variable de ruido\n")
    noise = knn.groupby("strategy")[[f"w_{c}" for c in NOISE]].mean()
    noise.columns = [NOISE[c[2:]] for c in noise.columns]
    noise["max/min"] = noise.max(axis=1) / noise[list(NOISE.values())].min(axis=1)
    noise.index.name = "estrategia"
    print(_table(noise), "\n")

    print("## Peso de las informativas sobre el de ruido\n")
    info = knn[[f"w_{c}" for c in INFO]].sum(axis=1)
    noisy = knn[[f"w_{c}" for c in NOISE]].sum(axis=1)
    ratio = (info / noisy).groupby(knn["strategy"]).median().to_frame("informativas / ruido")
    ratio.index.name = "estrategia"
    print(_table(ratio))


if __name__ == "__main__":
    main()
