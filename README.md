# InfoplexPy

Machine learning on graphs with information theory, built on networkx and pandas.

> **Status:** version 0.1.0, not yet on PyPI. Install `infoplexpy`, import `infoplex`. [Versión en español](README.es.md), which is the reference version.

It clusters **mixed** data (numbers, categories and label lists, with missing values), networkx graphs (directed and multigraphs too), similarity or distance matrices and multiplex networks, always with the same function. The result is explained in bits.

## Installation

Not yet published on PyPI. From a copy of the repository:

```bash
uv sync
```

## In one line

```python
import infoplex as ipx

df = ipx.datasets.load_libraries()   # synthetic data: fictitious libraries
res = ipx.cluster(df, random_state=0)
res
```
```
Clustering(n_nodes=48, n_clusters=..., modularity=...)
  input      : DataFrame (48×4)
  similarity : gower, weighting=inverse_similarity_entropy
  graph      : threshold=... (auto), ... edges, directed=False
  community  : leiden, random_state=0
```

```python
res.labels           # pd.Series aligned with df.index
res.graph            # nx.Graph with 'community' on the nodes and 'weight'/'distance' on the edges
res.weights          # weight and entropy (bits) of each feature
res.explain(df)      # mutual information and AMI between each feature and the clusters
```

## The same function for every input

```python
ipx.cluster(df)                                           # table
ipx.cluster(G)                                            # Graph / DiGraph / MultiGraph / MultiDiGraph
ipx.cluster(similarity=S, nodes=...)                      # similarity matrix
ipx.cluster(distance=D, to_similarity="gaussian")         # distance matrix
ipx.cluster(G, attributes=cols, how="reweight")           # graph with node attributes
ipx.cluster(mx, aggregate="sum")                          # ipx.Multiplex
```

The intermediate steps are standard objects:

```python
S = ipx.similarity(df)                    # labelled n × n DataFrame
G = ipx.graph(similarity=S, knn=5)        # nx.DiGraph
res = ipx.cluster(G, method="louvain")
```

And it works with scikit-learn without depending on it:

```python
from infoplex.sklearn import EntropyGowerClustering
labels = EntropyGowerClustering(knn=5, random_state=0).fit_predict(df)
```

## Caveats of this version

- **The `weighting` default is provisional** ([OPEN Q2]). In the weighting benchmark, `inverse_similarity_entropy` biases the weights towards categorical features. See [`benchmarks/weighting/REPORT.md`](benchmarks/weighting/REPORT.md) and, until this is decided, consider `weighting="uniform"` or `"feature_entropy"`.
- **The automatic threshold is slow for large n** ([OPEN Q12]): n = 200 takes a few minutes. With many rows, `knn=` is much faster. See [`benchmarks/performance/REPORT.md`](benchmarks/performance/REPORT.md).

## Documentation

- [`docs/USAGE.en.md`](docs/USAGE.en.md): step-by-step tour of the API ([Spanish](docs/USAGE.md)).
- [`docs/algorithm.en.md`](docs/algorithm.en.md): the algorithm and its background ([Spanish](docs/algorithm.md)).
- Design documents (in Spanish): [`docs/SPEC.md`](docs/SPEC.md), [`docs/ROADMAP.md`](docs/ROADMAP.md) and [`docs/RESEARCH.md`](docs/RESEARCH.md).

## License

BSD-3-Clause. Copyright (c) 2026, The InfoplexPy developers.
