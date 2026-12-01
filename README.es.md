# InfoplexPy

*Machine learning* sobre grafos con teoría de la información, construido sobre networkx y pandas.

> **Estado:** versión 0.1.0, todavía no publicada en PyPI. Se instala como `infoplexpy` y se importa como `infoplex`. [English version](README.md).

Agrupa datos **mixtos** (números, categorías y listas de etiquetas, con faltantes), grafos de networkx (también dirigidos y multigrafos), matrices de similitud o de distancia y redes multiplex, siempre con la misma función. El resultado se explica en bits.

## Instalación

Todavía no está publicado en PyPI. Desde una copia del repositorio:

```bash
uv sync
```

## En una línea

```python
import infoplex as ipx

df = ipx.datasets.load_libraries()   # datos sintéticos: bibliotecas ficticias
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
res.labels           # pd.Series alineada con df.index
res.graph            # nx.Graph con 'community' en los nodos y 'weight'/'distance' en las aristas
res.weights          # peso y entropía (bits) de cada variable
res.explain(df)      # información mutua y AMI entre cada variable y los clusters
```

## La misma función para cada entrada

```python
ipx.cluster(df)                                           # tabla
ipx.cluster(G)                                            # Graph / DiGraph / MultiGraph / MultiDiGraph
ipx.cluster(similarity=S, nodes=...)                      # matriz de similitud
ipx.cluster(distance=D, to_similarity="gaussian")         # matriz de distancias
ipx.cluster(G, attributes=cols, how="reweight")           # grafo con atributos
ipx.cluster(mx, aggregate="sum")                          # ipx.Multiplex
```

Los pasos intermedios son objetos estándar:

```python
S = ipx.similarity(df)                    # DataFrame n × n etiquetado
G = ipx.graph(similarity=S, knn=5)        # nx.DiGraph
res = ipx.cluster(G, method="louvain")
```

Y es compatible con scikit-learn sin depender de él:

```python
from infoplex.sklearn import EntropyGowerClustering
labels = EntropyGowerClustering(knn=5, random_state=0).fit_predict(df)
```

## Advertencias de esta versión

- **El default de `weighting` es provisional** ([ABIERTA Q2]). En el benchmark de ponderación, `inverse_similarity_entropy` sesga los pesos hacia las variables categóricas. Ver [`benchmarks/weighting/REPORT.md`](benchmarks/weighting/REPORT.md) y, mientras se decide, considerar `weighting="uniform"` o `"feature_entropy"`.
- **El umbral automático es lento con n grande** ([ABIERTA Q12]): con n = 200 tarda unos minutos. Con muchos datos, `knn=` es mucho más rápido. Ver [`benchmarks/performance/REPORT.md`](benchmarks/performance/REPORT.md).

## Documentación

- [`docs/USAGE.md`](docs/USAGE.md): recorrido paso a paso por la API ([en inglés](docs/USAGE.en.md)).
- [`docs/algorithm.md`](docs/algorithm.md): el algoritmo y sus antecedentes ([en inglés](docs/algorithm.en.md)).
- Diseño (en español): [`docs/SPEC.md`](docs/SPEC.md), [`docs/ROADMAP.md`](docs/ROADMAP.md) y [`docs/RESEARCH.md`](docs/RESEARCH.md).

## Licencia

BSD-3-Clause. Copyright (c) 2026, The InfoplexPy developers.
