# Usage simulation — `InfoplexPy`

> English translation of [USAGE.md](USAGE.md). The Spanish version is the reference; if they differ, USAGE.md wins.

> This is how the library will be used **once it exists**. It was written *before* the code, starting from the end (what the user gets) and making API decisions at each step.
> The outputs (numbers, counts) are **illustrative**. Each scenario has a mirror test in `tests/usage/` that checks types and shapes, not values.
> The decisions made at each step are recorded in [`SPEC.md` §3](SPEC.md#3-decisiones-de-api-simulación). The defaults that came after the research (Leiden, threshold with a null model, Jaccard, layer normalization, AMI) come from [`RESEARCH.md`](RESEARCH.md) and are in SPEC §3.1.

---

## Step 0 — Example data

All examples can be run as-is, because the library ships **synthetic** example data: fictional libraries with planted groups. This way you can try it without having to find data.

```python
import numpy as np
import pandas as pd
import networkx as nx
import infoplex as ipx

df = ipx.datasets.load_libraries()          # mixed table: numeric, categorical, multilabel, with NaN
df.head(3)
```
```
      municipio   usuarios_mes  tipo        servicios
id
B01   Medellín            1200  publica     [internet, prestamo, talleres]
B02   Bello                340  comunitaria [prestamo]
B03   Envigado             NaN  publica     [internet, prestamo]
```
```python
df.shape                                   # (48, 4)

loans = ipx.datasets.load_library_loans()           # nx.DiGraph: loans B01 → B02 (weight = number of loans)
M     = ipx.datasets.load_library_agreements()      # nx.MultiGraph: agreements and projects ('kind' attribute)

df, truth = ipx.datasets.load_libraries(return_truth=True)   # truth: the planted groups (the data is synthetic)

# Generator with the same column types, to try other sizes
df_big, truth_big = ipx.datasets.make_libraries(n_samples=500, n_clusters=5,
                                                missing_rate=0.1, random_state=1)
```

> **Decided:** `ipx.datasets` with **synthetic** data. `load_*` always returns the same data (included in the package) and `make_*` is the generator. The same three datasets (table, directed graph, multigraph) cover every step of this document.

---

## Step 1 — "I have a table and I want clusters"

One line. There is no need to declare column types, missing values are handled automatically (pairwise Gower) and the threshold is chosen automatically.

```python
res = ipx.cluster(df, random_state=0)
res
```
```
Clustering(n_nodes=48, n_clusters=4, modularity=0.41)
  input      : DataFrame (48×4)
  similarity : gower, weighting=inverse_similarity_entropy
  graph      : threshold=0.62 (auto), 212 edges, directed=False
  community  : leiden, random_state=0
```

What you get:

```python
res.labels                     # pd.Series aligned with df.index, name='community'
```
```
id
B01    0
B02    2
B03    0
...
Name: community, dtype: int64
```
```python
df.assign(cluster=res.labels)  # attach it to the original table

res.communities                # list[set], same as networkx
# [{'B01', 'B03', 'B07', ...}, {'B05', 'B11', ...}, ...]

res.modularity                 # 0.41
res.n_clusters                 # 4

res.graph                      # a plain nx.Graph
# <networkx.classes.graph.Graph object with 48 nodes and 212 edges>
res.graph.nodes["B01"]
# {'community': 0}
res.graph.edges["B01", "B03"]
# {'weight': 0.83, 'distance': 0.17}
```

Since `res.graph` is pure networkx, everything else works without learning anything new:

```python
nx.write_gexf(res.graph, "bibliotecas.gexf")                 # Gephi, color by 'community'
nx.betweenness_centrality(res.graph, weight="distance")      # distance already available
```

> **Decided:** a `Clustering` object is returned. The graph carries only `community` on the nodes and `weight` (similarity) + `distance = 1 − weight` on the edges. `distance` exists because networkx interprets `weight` as a distance in paths and centralities.

---

## Step 2 — "I already have a networkx graph"

### Basic graph (structure only)

```python
G = nx.karate_club_graph()
res = ipx.cluster(G, random_state=0)
res
```
```
Clustering(n_nodes=34, n_clusters=4, modularity=0.44)
  input      : nx.Graph (structure only, weight='weight')
  community  : leiden, random_state=0
```
```python
res.graph.nodes[0]     # copy of G with the community added
# {'club': 'Mr. Hi', 'community': 0}

G.nodes[0]             # the original graph is NOT touched
# {'club': 'Mr. Hi'}

res.annotate(G)        # write it into G, asking for it explicitly
G.nodes[0]
# {'club': 'Mr. Hi', 'community': 0}
```

### Directed graph (loans between libraries, B01 → B02)

```python
loans = ipx.datasets.load_library_loans()
loans.edges["B01", "B02"]
# {'weight': 15}

res = ipx.cluster(loans, random_state=0)
res
```
```
Clustering(n_nodes=48, n_clusters=5, modularity=0.37)
  input      : nx.DiGraph (structure only, weight='weight')
  community  : leiden (directed modularity), random_state=0
```

If the method does not support directed graphs, **it is not silently symmetrized**:

```python
ipx.cluster(loans, method="label_propagation")
```
```
UnsupportedGraphError: method='label_propagation' does not support directed graphs.
  Options:
    - method='leiden', 'louvain' or 'greedy_modularity'  (native directed modularity)
    - directed='symmetrize'  (merges i→j and j→i into one edge, weight = sum)
```
```python
ipx.cluster(loans, method="label_propagation", directed="symmetrize")   # works
```

### MultiGraph / MultiDiGraph

```python
M = ipx.datasets.load_library_agreements()
M.get_edge_data("B01", "B02")
# {0: {'kind': 'convenio', 'weight': 2}, 1: {'kind': 'proyecto', 'weight': 1}}

res = ipx.cluster(M)
res.graph.edges["B01", "B02"]
# {'weight': 3}                      ← parallel edges collapsed by summing weights
res
# Clustering(...)
#   input : nx.MultiGraph → collapsed to nx.Graph (sum of weights)
```

> **Decided:** a single function, `ipx.cluster`, that dispatches on the input type. With a `DiGraph` and an unsupported method, an error with a suggestion is raised. `res.graph` is a copy; to write into the user's graph there is `res.annotate(G)`.

---

## Step 3 — "I have a matrix"

A square DataFrame can be a table or a similarity, and a numpy matrix can be of *features*, of similarity or of distance. **The matrix is always declared** with a keyword:

```python
S = ipx.similarity(df).to_numpy()               # any (48, 48) matrix in [0, 1] works
res = ipx.cluster(similarity=S)                 # nodes 0..n-1
res = ipx.cluster(similarity=S, nodes=df.index) # named nodes

S_df = pd.DataFrame(S, index=df.index, columns=df.index)
res = ipx.cluster(similarity=S_df)              # names from the index

dist = 14.2 * (1 - S)                          # any distance matrix ≥ 0
res = ipx.cluster(distance=dist, nodes=df.index)   # distance → similarity
res
```
```
Clustering(n_nodes=48, n_clusters=3, modularity=0.39)
  input      : distance matrix (48×48) → similarity = 1 - D/max(D)  [to_similarity='linear']
  graph      : threshold=0.55 (auto), 190 edges, directed=False
  community  : leiden, random_state=None (not reproducible)
```

The distance → similarity conversion can be configured:

```python
ipx.cluster(distance=dist)                                   # 'linear': 1 - D/max(D)  (default)
ipx.cluster(distance=dist, to_similarity="inverse")          # 1 / (1 + D)
ipx.cluster(distance=dist, to_similarity="gaussian")         # exp(-D² / 2σ²), σ = median of D
ipx.cluster(distance=dist, to_similarity="gaussian", sigma=0.5)
ipx.cluster(distance=dist, to_similarity=lambda d: np.exp(-d))   # custom callable, must return [0, 1]
```

An asymmetric matrix produces a directed graph:

```python
S_asym = np.triu(S) + 0.5 * np.tril(S, -1)                # any matrix with S[i,j] ≠ S[j,i]
res = ipx.cluster(similarity=S_asym, nodes=df.index)
# graph : threshold=0.60 (auto), 241 edges, directed=True
# community : leiden (directed modularity)
```

Clear errors instead of strange results:

```python
ipx.cluster(S)
```
```
TypeError: ipx.cluster() got a numpy array as positional input, which is ambiguous.
  If it is a similarity matrix:  ipx.cluster(similarity=S)
  If it is a distance matrix:    ipx.cluster(distance=S)
  If it is a feature table:      ipx.cluster(pd.DataFrame(S, columns=[...]))
```
```python
ipx.cluster(similarity=dist)
```
```
ValueError: similarity matrix has values outside [0, 1] (max=14.2).
  Did you mean ipx.cluster(distance=...)?
```
```python
ipx.cluster(similarity=S, nodes=df.index[:40])
```
```
ValueError: similarity is 48×48 but 40 nodes were given.
```

> **Decided:** the matrix is declared with `similarity=` / `distance=`, and a positional matrix is an error. The conversion is configured with `to_similarity=` (`'linear'` by default, `'inverse'`, `'gaussian'` or a callable).

---

## Step 4 — "I want to see and control the intermediate steps"

`ipx.cluster(df)` does **table → similarity → graph → communities**. Each intermediate step is a standard object (DataFrame, `nx.Graph`), so you can enter or leave at any point.

```python
# 1) Similarity: labeled square DataFrame
S = ipx.similarity(df, metric="gower", weighting="inverse_similarity_entropy")
S.iloc[:3, :3]
```
```
id      B01    B02    B03
id
B01    1.00   0.41   0.83
B02    0.41   1.00   0.37
B03    0.83   0.37   1.00
```
```python
S.attrs["infoplex"]["weights"]      # learned weights (see Step 6)
```
```python
# 2) Graph: a normal nx.Graph / nx.DiGraph
G = ipx.graph(similarity=S, threshold=0.7)            # Graph
G = ipx.graph(similarity=S, knn=5)                    # DiGraph (i → its 5 most similar)
G = ipx.graph(similarity=S, knn=5, mutual=True)       # Graph (mutual kNN)
G = ipx.graph(distance=dist, threshold=0.5, to_similarity="gaussian")
# All 48 nodes are always present, even isolated ones.

# Here you can use networkx freely
G = nx.k_core(G, 2)

# 3) Communities
res = ipx.cluster(G, method="louvain", resolution=1.2, random_state=0)
```

The same parameters work **flat** in the shortcut:

```python
res = ipx.cluster(df,
                 metric="gower", weighting="inverse_similarity_entropy",   # → ipx.similarity
                 knn=5,                                                    # → ipx.graph
                 method="leiden", random_state=0)                          # → communities
```

A parameter that does not apply to the input is an error, not ignored:

```python
ipx.cluster(G, weighting="uniform")
```
```
TypeError: weighting= only applies to tabular input (DataFrame, or graph with attributes=).
```

### Automatic threshold: why it chose 0.62

```python
res = ipx.cluster(df, random_state=0)     # threshold='auto' by default
res.threshold                            # 0.62
res.scan
```
```
   threshold  n_edges  n_components  n_isolated  n_communities  modularity  null_mean  null_std  delta_q
0       0.31      903             1           0              3        0.21       0.09      0.01     0.12
1       0.45      511             1           0              4        0.33       0.13      0.01     0.20
2       0.62      212             2           1              4        0.41       0.18      0.02     0.23   ← elegido
3       0.74       98             7           5              9        0.45       0.30      0.03     0.15
4       0.88       21            31          27             33        0.52       0.49      0.04     0.03
```

Note that the **raw** modularity is highest at 0.88, where the graph is almost all isolated nodes. That is why the criterion is `delta_q`: how much the modularity exceeds that of random graphs with the same degrees (`null_samples=10` by default). With `null_samples=0` the raw Q is used, as in the prototype; this is not recommended.

```python
res.scan.plot(x="threshold", y=["modularity", "null_mean", "delta_q"])
```

> **Decided:** `ipx.similarity(data, metric=...)` returns a labeled DataFrame, with the metadata in `S.attrs["infoplex"]`. Then come `ipx.graph(...)` and `ipx.cluster(...)`. The shortcut's parameters are flat; `metric=` is the similarity and `method=` the community detector.

---

## Step 5 — Graph with attributes and multiplex

### 5a. Graph with node attributes

```python
G = nx.Graph(M)                                          # agreements as a simple graph
nx.set_node_attributes(G, df.to_dict("index"))           # node attributes, the networkx way
G.nodes["B01"]
# {'municipio': 'Medellín', 'usuarios_mes': 1200, 'tipo': 'publica', 'servicios': ['internet', 'prestamo', 'talleres']}

S  = ipx.similarity(G, attributes=["municipio", "usuarios_mes", "servicios"])  # reads G.nodes[n]
df = ipx.node_table(G)                       # DataFrame: index = nodes, columns = attributes
```

Clustering a graph with attributes requires saying **how** structure and attributes are combined:

```python
cols = ["municipio", "usuarios_mes", "servicios"]

ipx.cluster(G, attributes=cols, how="reweight")  # connected AND similar: w'(i,j) = w(i,j) · S(i,j), only edges of G
ipx.cluster(G, attributes=cols, how="combine")   # connected OR similar: aggregated multiplex {structure, attributes}
ipx.cluster(G, attributes=cols, how="replace")   # attributes only: ignores the edges of G
```
```python
ipx.cluster(G, attributes=cols)
```
```
TypeError: attributes= requires how= to say how structure and attributes combine:
  how='reweight'  keep G's edges, weight × attribute similarity   ("connected AND similar")
  how='combine'   add a similarity layer and aggregate             ("connected OR similar")
  how='replace'   ignore G's edges, cluster by attributes only
```

### 5b. Multiplex

It is a container of graphs over the same nodes; it does not know where each layer came from.

```python
mx = ipx.Multiplex(nodes=df.index)

mx["prestamos"] = loans                                                            # external DiGraph
mx["perfil"]    = ipx.graph(similarity=ipx.similarity(df[["municipio", "tipo"]]), threshold=0.7)
mx["servicios"] = ipx.graph(similarity=ipx.similarity(df[["servicios"]]), knn=5)
mx.add_layer("convenios", M, missing_nodes="error")                                # with options

ipx.Multiplex({"prestamos": loans, "convenios": M})     # also from a dict

mx
```
```
Multiplex(48 nodes, 4 layers)
  prestamos   DiGraph       96 edges
  perfil      Graph        164 edges
  servicios   DiGraph      240 edges
  convenios   MultiGraph    37 edges
```
```python
mx["perfil"]                  # the layer's nx.Graph
list(mx)                      # ['prestamos', 'perfil', 'servicios', 'convenios']
"perfil" in mx                # True
del mx["servicios"]

G_all = mx.aggregate("sum", layer_weights={"prestamos": 2, "perfil": 1})
# → nx.DiGraph (there are directed layers; undirected ones go in both directions)
# Before summing, each layer is normalized to mean weight 1 (normalize='mean'), so that
# "prestamos" (weights 1..50) does not crush "perfil" (similarities 0..1).
# layer_weights then decides how much each layer weighs.
mx.aggregate("sum", normalize=None)          # without normalizing: raw weights

res = ipx.cluster(mx, random_state=0)                                     # aggregate='sum'
res = ipx.cluster(mx, aggregate="mean", layer_weights={"prestamos": 2})
res
```
```
Clustering(n_nodes=48, n_clusters=4, modularity=0.36)
  input      : Multiplex(3 layers) → aggregate='sum' → nx.DiGraph
  community  : leiden (directed modularity), random_state=0
```

> **Decided:** `attributes=` requires `how=` (`reweight` | `combine` | `replace`). The multiplex works like a dictionary and also has `add_layer(...)` to pass options. `ipx.cluster(mx)` aggregates the layers on its own, with `aggregate='sum'` by default.

---

## Step 6 — "Why did these clusters come out?"

All entropy and information is reported in **bits**.

### Weights

```python
res = ipx.cluster(df, random_state=0)
res.weights
```
```
              weight  entropy_bits  type
servicios       0.39          1.17  multilabel
usuarios_mes    0.31          1.47  numeric
municipio       0.18          2.55  categorical
tipo            0.12          3.81  categorical
```
With `inverse_similarity_entropy`, the features with **lower** similarity entropy (the ones that separate most sharply) weigh more.

### Which features explain the clusters (mutual information)

```python
res.explain(df)
```
```
              mutual_info_bits  normalized  adjusted  top_value_by_cluster
servicios                 0.75        0.61      0.57  0: talleres · 1: prestamo · 2: internet
tipo                      0.63        0.49      0.46  0: publica · 2: comunitaria
usuarios_mes              0.30        0.23      0.19  0: [900, 1500) · 3: [0, 300)
municipio                 0.31        0.24      0.02  —
```
How to read it: the clusters are strongly determined by `servicios` and `tipo`. `municipio` seems to contribute something in the raw mutual information (0.31 bits), but it has many categories and almost all of it is chance: `adjusted` (AMI, corrected for chance) lowers it to 0.02. That is why the table is sorted by `adjusted`.

- `normalized` = I(feature; cluster) / H(cluster).
- `explain` describes **association**; it does not validate the clusters.

> **Decided:** v0.1 includes `res.weights` and `res.explain(data)`. The units are bits. `explain` includes `adjusted` (AMI) and sorts by it (R6). `profile` and `compare` (NMI, variation of information) move to v0.2.

---

## Step 7 — Reproducibility and integration

```python
ipx.cluster(df, random_state=0).labels.equals(ipx.cluster(df, random_state=0).labels)   # True

ipx.cluster(df)
# Clustering(...)
#   community : leiden, random_state=None (not reproducible)

res.labels.value_counts()       # canonical labels: 0 = largest cluster
# 0    17
# 1    14
# 2    11
# 3     6
```

scikit-learn, without sklearn being a dependency:

```python
from infoplex.sklearn import EntropyGowerClustering

model = EntropyGowerClustering(knn=5, random_state=0)   # same flat parameters as ipx.cluster
labels = model.fit_predict(df)
model.result_                                           # the same Clustering object
```

> **Decided:** `random_state=None` by default, flagged in the `repr`. Labels are canonical. The `infoplex.sklearn` wrapper goes in v0.1 without a hard dependency on sklearn.

---

## API summary

```python
import infoplex as ipx

# Example data (synthetic)
df = ipx.datasets.load_libraries()                # + return_truth=True
loans = ipx.datasets.load_library_loans()         # nx.DiGraph
M = ipx.datasets.load_library_agreements()        # nx.MultiGraph
df, truth = ipx.datasets.make_libraries(n_samples=500, random_state=1)

# Input: table, graph, matrix or multiplex, with the same function
ipx.cluster(df)
ipx.cluster(G)                                   # Graph / DiGraph / MultiGraph / MultiDiGraph
ipx.cluster(similarity=S, nodes=...)
ipx.cluster(distance=dist, to_similarity="gaussian")
ipx.cluster(G, attributes=cols, how="reweight" | "combine" | "replace")
ipx.cluster(mx, aggregate="sum", layer_weights={...})

# Intermediate steps: standard objects
S  = ipx.similarity(df, metric="gower")          # labeled DataFrame
S  = ipx.similarity(G, attributes=cols)
G  = ipx.graph(similarity=S, threshold=0.7)      # or knn=5, mutual=True
df = ipx.node_table(G)

# Multiplex
mx = ipx.Multiplex(nodes=...) ; mx["capa"] = G ; mx.add_layer("capa", G, ...) ; mx.aggregate("sum")

# Result
res.labels  res.communities  res.n_clusters  res.modularity  res.graph
res.threshold  res.scan  res.weights  res.explain(df)  res.annotate(G)

# Ecosystem
from infoplex.sklearn import EntropyGowerClustering
```
