"""Figures of docs/articulo.md, computed from fresh runs (~8 min).

    uv run python benchmarks/article/make_figures.py

Writes PNG files to docs/figures/. Uses the weighting benchmark generator
(benchmarks/weighting/run.py), the example datasets and a small timing run.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import infoplex as ipx

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "figures"
sys.path.insert(0, str(ROOT / "benchmarks" / "weighting"))
import run as weighting  # noqa: E402

# Reference palette, light mode (validated all-pairs for the first three slots).
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#a3a29c", "#e6e5e0"
SURFACE = "#ffffff"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "font.family": "DejaVu Sans",
    }
)

DEFAULT = "inverse_similarity_entropy (histograma, default)"
SHORT = {
    "uniform": "uniform",
    "feature_entropy": "feature_entropy",
    "similarity_entropy": "similarity_entropy",
    DEFAULT: "inverse_similarity_entropy\n(default)",
    "inverse_similarity_entropy (binaria Dash & Liu)": "inversa, estimador\nbinario (Dash & Liu)",
}


def save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name, flush=True)


def weighting_results() -> pd.DataFrame:
    rows = []
    for n, missing, levels, seed in (
        (n, m, lv, s) for n in (100, 300) for m in (0.0, 0.1) for lv in (3, 10) for s in range(5)
    ):
        df, truth = weighting.make_data(n, missing, levels, seed)
        for pname, pipeline in weighting.PIPELINES.items():
            if pname.startswith("auto") and n > 100:
                continue
            for sname, options in weighting.STRATEGIES.items():
                row = weighting.run_one(df, truth, options, pipeline)
                row.update(pipeline=pname, strategy=sname)
                rows.append(row)
        print(f"weighting n={n} missing={missing} levels={levels} seed={seed}", flush=True)
    return pd.DataFrame(rows)


def figure_ari(results: pd.DataFrame) -> None:
    pipelines = [
        ("knn=10", "Grafo kNN (k = 10), 40 conjuntos"),
        ("auto (candidates=8, null_samples=3)", "Umbral automático, 20 conjuntos"),
    ]
    order = (
        results[results["pipeline"] == "knn=10"]
        .groupby("strategy")["ari"]
        .median()
        .sort_values()
        .index
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (pname, title) in zip(axes, pipelines, strict=True):
        sub = results[results["pipeline"] == pname]
        for y, strategy in enumerate(order):
            values = sub.loc[sub["strategy"] == strategy, "ari"].to_numpy()
            color = ORANGE if strategy == DEFAULT else BLUE
            jitter = rng.uniform(-0.18, 0.18, values.size)
            ax.scatter(values, y + jitter, s=9, color=color, alpha=0.28, linewidths=0, zorder=2)
            q25, med, q75 = np.quantile(values, [0.25, 0.5, 0.75])
            ax.plot(
                [q25, q75], [y, y], color=color, linewidth=2.2, solid_capstyle="round", zorder=3
            )
            ax.scatter([med], [y], s=46, color=color, edgecolors=SURFACE, linewidths=1.5, zorder=4)
            ax.annotate(
                f"{med:.2f}",
                (med, y),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=INK_2,
            )
        ax.set_title(title, loc="left")
        ax.set_xlim(-0.08, 1.05)
        ax.set_xlabel("ARI frente a los clusters plantados")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)), [SHORT[s] for s in order])
    fig.text(
        0.0,
        -0.06,
        "Punto grande: mediana · barra: cuartiles 25–75 % · puntos claros: cada conjunto. "
        "En naranja, el default.",
        fontsize=8,
        color=INK_2,
    )
    save(fig, "fig1_ari_ponderacion.png")


def figure_bias(results: pd.DataFrame) -> None:
    knn = results[results["pipeline"] == "knn=10"]
    types = [
        ("w_num_noise", "numérica", BLUE),
        ("w_cat_noise", "categórica", ORANGE),
        ("w_multi_noise", "multi-etiqueta", AQUA),
    ]
    means = knn.groupby("strategy")[[t[0] for t in types]].mean()
    order = [
        "uniform",
        "feature_entropy",
        "similarity_entropy",
        DEFAULT,
        "inverse_similarity_entropy (binaria Dash & Liu)",
    ]
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    height = 0.24
    for k, (col, label, color) in enumerate(types):
        ys = np.arange(len(order)) + (k - 1) * (height + 0.03)
        vals = means.loc[order, col].to_numpy()
        ax.barh(ys, vals, height=height, color=color, label=label, zorder=3)
        for y, v in zip(ys, vals, strict=True):
            ax.annotate(
                f"{v:.2f}",
                (v, y),
                xytext=(3, 0),
                textcoords="offset points",
                va="center",
                fontsize=7.5,
                color=INK_2,
            )
    ax.axvline(1 / 6, color=INK_2, linewidth=1, linestyle=(0, (3, 3)), zorder=2)
    ax.annotate(
        "reparto igual (1/6)",
        (1 / 6, len(order) - 0.45),
        xytext=(4, 0),
        textcoords="offset points",
        fontsize=8,
        color=INK_2,
    )
    ax.set_yticks(range(len(order)), [SHORT[s] for s in order])
    ax.invert_yaxis()
    ax.set_xlabel("Peso medio (normalizado) de la variable de ruido")
    ax.set_title("Sesgo por tipo: cuánto peso recibe cada variable de ruido", loc="left")
    ax.grid(axis="y", visible=False)
    ax.legend(
        title="Tipo de la variable de ruido",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncols=3,
    )
    save(fig, "fig2_sesgo_por_tipo.png")


def figure_scan() -> None:
    df = ipx.datasets.load_libraries()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ipx.cluster(df, weighting="uniform", random_state=0)
    scan = res.scan.dropna(subset=["delta_q"])
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    series = [
        ("modularity", "Q cruda", BLUE),
        ("null_mean", "Q del modelo nulo", ORANGE),
        ("delta_q", "ΔQ = Q − Q nulo (criterio)", AQUA),
    ]
    for col, label, color in series:
        ax.plot(
            scan["threshold"],
            scan[col],
            color=color,
            linewidth=2,
            marker="o",
            markersize=4,
            label=label,
            zorder=3,
        )
    ax.axvline(res.threshold, color=INK_2, linewidth=1, linestyle=(0, (3, 3)), zorder=2)
    ax.annotate(
        f"umbral elegido = {res.threshold:.2f}",
        (res.threshold, ax.get_ylim()[0]),
        xytext=(-4, 6),
        textcoords="offset points",
        ha="right",
        fontsize=8,
        color=INK_2,
    )
    ax.set_xlabel("Umbral de similitud")
    ax.set_ylabel("Modularidad")
    ax.set_title("Umbral automático en load_libraries() (weighting='uniform')", loc="left")
    ax.legend(loc="upper left")
    save(fig, "fig3_umbral_modelo_nulo.png")


def figure_performance() -> None:
    sizes = [50, 100, 200]
    configs = [
        ("Umbral automático, defaults (20 candidatos × 10 nulos)", {}, ORANGE),
        ("Umbral automático, 10 candidatos × 3 nulos", {"candidates": 10, "null_samples": 3}, BLUE),
        ("kNN (k = 10)", {"knn": 10}, AQUA),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    for label, kwargs, color in configs:
        times = []
        for n in sizes:
            df, _ = ipx.datasets.make_libraries(n_samples=n, n_noise_features=16, random_state=1)
            start = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ipx.cluster(df, random_state=0, **kwargs)
            times.append(time.perf_counter() - start)
            print(f"performance {label} n={n}: {times[-1]:.1f}s", flush=True)
        ax.plot(
            sizes, times, color=color, linewidth=2, marker="o", markersize=5, label=label, zorder=3
        )
        ax.annotate(
            f"{times[-1]:.1f} s",
            (sizes[-1], times[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=INK_2,
        )
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g} s"))
    ax.set_xticks(sizes)
    ax.set_xlim(40, 225)
    ax.set_xlabel("Número de filas n (p = 20 columnas)")
    ax.set_ylabel("Tiempo de ipx.cluster (s, escala log)")
    ax.set_title("Costo de ipx.cluster según la construcción del grafo", loc="left")
    ax.legend(loc="upper left")
    save(fig, "fig4_rendimiento.png")


def main() -> None:
    only = set(sys.argv[1:])
    if not only or "scan" in only:
        figure_scan()
    if not only or "performance" in only:
        figure_performance()
    if only and "weighting" not in only:
        return
    results = weighting_results()
    figure_ari(results)
    figure_bias(results)


if __name__ == "__main__":
    main()
