"""Scaling of ipx.cluster with the default threshold scan (SPEC §11).

    uv run python benchmarks/performance/run.py [n ...]

Prints the wall time and peak memory of ``ipx.cluster(df, random_state=0)`` on
``make_libraries(n)`` (4 informative features, 16 noise features: p = 20).
"""

from __future__ import annotations

import sys
import time
import tracemalloc

import infoplex as ipx


def measure(n: int, **kwargs: object) -> tuple[float, float]:
    df, _ = ipx.datasets.make_libraries(n_samples=n, n_noise_features=16, random_state=1)
    tracemalloc.start()
    start = time.perf_counter()
    ipx.cluster(df, random_state=0, **kwargs)  # type: ignore[arg-type]
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return elapsed, peak / 2**20


def main() -> None:
    sizes = [int(a) for a in sys.argv[1:]] or [50, 100, 200]
    print("n, seconds, peak_MiB, configuration")
    for n in sizes:
        for label, kwargs in (
            ("default (candidates=20, null_samples=10)", {}),
            ("candidates=10, null_samples=3", {"candidates": 10, "null_samples": 3}),
            ("knn=10", {"knn": 10}),
        ):
            seconds, mib = measure(n, **kwargs)
            print(f"{n}, {seconds:.1f}, {mib:.0f}, {label}", flush=True)


if __name__ == "__main__":
    main()
