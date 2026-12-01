# Simulación de uso — `InfoplexPy`

> Así se usará la biblioteca **cuando exista**. Se escribió *antes* del código, empezando por el final (lo que obtiene el usuario) y tomando decisiones de API en cada paso.
> Las salidas (números, conteos) son **ilustrativas**. Cada escenario tiene un test espejo en `tests/usage/` que verifica tipos y formas, no los valores.
> Las decisiones de cada paso están registradas en [`SPEC.md` §3](SPEC.md#3-decisiones-de-api-simulación). Los defaults posteriores a la investigación (Leiden, umbral con modelo nulo, Jaccard, normalización de capas, AMI) vienen de [`RESEARCH.md`](RESEARCH.md) y están en SPEC §3.1.

---

## Paso 0 — Datos de ejemplo

Todos los ejemplos se pueden ejecutar tal cual, porque la biblioteca trae datos de ejemplo **sintéticos**: bibliotecas ficticias con grupos plantados. Así se puede probar sin conseguir datos.

```python
import numpy as np
import pandas as pd
import networkx as nx
import infoplex as ipx

df = ipx.datasets.load_libraries()          # tabla mixta: numérica, categórica, multi-etiqueta, con NaN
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

loans = ipx.datasets.load_library_loans()           # nx.DiGraph: préstamos B01 → B02 (weight = nº de préstamos)
M     = ipx.datasets.load_library_agreements()      # nx.MultiGraph: convenios y proyectos (atributo 'kind')

df, truth = ipx.datasets.load_libraries(return_truth=True)   # truth: los grupos plantados (son datos sintéticos)

# Generador con los mismos tipos de columnas, para probar otros tamaños
df_big, truth_big = ipx.datasets.make_libraries(n_samples=500, n_clusters=5,
                                                missing_rate=0.1, random_state=1)
```

> **Decidido:** `ipx.datasets` con datos **sintéticos**. `load_*` devuelve siempre los mismos datos (incluidos en el paquete) y `make_*` es el generador. Los mismos tres conjuntos (tabla, grafo dirigido, multigrafo) cubren todos los pasos de este documento.

---

## Paso 1 — "Tengo una tabla y quiero clusters"

Una línea. No hay que declarar tipos de columnas, los faltantes se manejan solos (Gower por pares) y el umbral se elige automáticamente.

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

Lo que se obtiene:

```python
res.labels                     # pd.Series alineada con df.index, name='community'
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
df.assign(cluster=res.labels)  # pegarlo a la tabla original

res.communities                # list[set], igual que networkx
# [{'B01', 'B03', 'B07', ...}, {'B05', 'B11', ...}, ...]

res.modularity                 # 0.41
res.n_clusters                 # 4

res.graph                      # nx.Graph común y corriente
# <networkx.classes.graph.Graph object with 48 nodes and 212 edges>
res.graph.nodes["B01"]
# {'community': 0}
res.graph.edges["B01", "B03"]
# {'weight': 0.83, 'distance': 0.17}
```

Como `res.graph` es networkx puro, el resto funciona sin aprender nada nuevo:

```python
nx.write_gexf(res.graph, "bibliotecas.gexf")                 # Gephi, colorear por 'community'
nx.betweenness_centrality(res.graph, weight="distance")      # distancia ya lista
```

> **Decidido:** se devuelve un objeto `Clustering`. El grafo lleva sólo `community` en los nodos y `weight` (similitud) + `distance = 1 − weight` en las aristas. `distance` existe porque networkx interpreta `weight` como distancia en caminos y centralidades.

---

## Paso 2 — "Ya tengo un grafo de networkx"

### Grafo básico (sólo estructura)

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
res.graph.nodes[0]     # copia de G con la comunidad agregada
# {'club': 'Mr. Hi', 'community': 0}

G.nodes[0]             # el grafo original NO se toca
# {'club': 'Mr. Hi'}

res.annotate(G)        # escribirlo en G, pidiéndolo explícitamente
G.nodes[0]
# {'club': 'Mr. Hi', 'community': 0}
```

### Grafo dirigido (préstamos entre bibliotecas, B01 → B02)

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

Si el método no soporta dirigidos, **no se simetriza a escondidas**:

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
ipx.cluster(loans, method="label_propagation", directed="symmetrize")   # funciona
```

### MultiGraph / MultiDiGraph

```python
M = ipx.datasets.load_library_agreements()
M.get_edge_data("B01", "B02")
# {0: {'kind': 'convenio', 'weight': 2}, 1: {'kind': 'proyecto', 'weight': 1}}

res = ipx.cluster(M)
res.graph.edges["B01", "B02"]
# {'weight': 3}                      ← aristas paralelas colapsadas sumando pesos
res
# Clustering(...)
#   input : nx.MultiGraph → collapsed to nx.Graph (sum of weights)
```

> **Decidido:** una sola función, `ipx.cluster`, que despacha según el tipo de entrada. Con un `DiGraph` y un método sin soporte se lanza un error con sugerencia. `res.graph` es una copia; para escribir en el grafo del usuario está `res.annotate(G)`.

---

## Paso 3 — "Tengo una matriz"

Un DataFrame cuadrado puede ser una tabla o una similitud, y una matriz de numpy puede ser de *features*, de similitud o de distancia. **La matriz siempre se declara** con palabra clave:

```python
S = ipx.similarity(df).to_numpy()               # cualquier matriz (48, 48) en [0, 1] sirve
res = ipx.cluster(similarity=S)                 # nodos 0..n-1
res = ipx.cluster(similarity=S, nodes=df.index) # nodos con nombre

S_df = pd.DataFrame(S, index=df.index, columns=df.index)
res = ipx.cluster(similarity=S_df)              # nombres desde el índice

dist = 14.2 * (1 - S)                          # cualquier matriz de distancias ≥ 0
res = ipx.cluster(distance=dist, nodes=df.index)   # distancia → similitud
res
```
```
Clustering(n_nodes=48, n_clusters=3, modularity=0.39)
  input      : distance matrix (48×48) → similarity = 1 - D/max(D)  [to_similarity='linear']
  graph      : threshold=0.55 (auto), 190 edges, directed=False
  community  : leiden, random_state=None (not reproducible)
```

La conversión distancia → similitud se puede configurar:

```python
ipx.cluster(distance=dist)                                   # 'linear': 1 - D/max(D)  (default)
ipx.cluster(distance=dist, to_similarity="inverse")          # 1 / (1 + D)
ipx.cluster(distance=dist, to_similarity="gaussian")         # exp(-D² / 2σ²), σ = mediana de D
ipx.cluster(distance=dist, to_similarity="gaussian", sigma=0.5)
ipx.cluster(distance=dist, to_similarity=lambda d: np.exp(-d))   # callable propio, debe devolver [0, 1]
```

Una matriz asimétrica produce un grafo dirigido:

```python
S_asym = np.triu(S) + 0.5 * np.tril(S, -1)                # cualquier matriz con S[i,j] ≠ S[j,i]
res = ipx.cluster(similarity=S_asym, nodes=df.index)
# graph : threshold=0.60 (auto), 241 edges, directed=True
# community : leiden (directed modularity)
```

Errores claros en lugar de resultados raros:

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

> **Decidido:** se declara con `similarity=` / `distance=`, y una matriz posicional es un error. La conversión se configura con `to_similarity=` (`'linear'` por defecto, `'inverse'`, `'gaussian'` o un callable).

---

## Paso 4 — "Quiero ver y controlar los pasos intermedios"

`ipx.cluster(df)` hace **tabla → similitud → grafo → comunidades**. Cada paso intermedio es un objeto estándar (DataFrame, `nx.Graph`), así que se puede entrar o salir en cualquier punto.

```python
# 1) Similitud: DataFrame cuadrado etiquetado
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
S.attrs["infoplex"]["weights"]      # pesos aprendidos (ver Paso 6)
```
```python
# 2) Grafo: nx.Graph / nx.DiGraph normal
G = ipx.graph(similarity=S, threshold=0.7)            # Graph
G = ipx.graph(similarity=S, knn=5)                    # DiGraph (i → sus 5 más similares)
G = ipx.graph(similarity=S, knn=5, mutual=True)       # Graph (kNN mutuo)
G = ipx.graph(distance=dist, threshold=0.5, to_similarity="gaussian")
# Los 48 nodos siempre están, incluso los aislados.

# Aquí se puede usar networkx libremente
G = nx.k_core(G, 2)

# 3) Comunidades
res = ipx.cluster(G, method="louvain", resolution=1.2, random_state=0)
```

Los mismos parámetros funcionan **planos** en el atajo:

```python
res = ipx.cluster(df,
                 metric="gower", weighting="inverse_similarity_entropy",   # → ipx.similarity
                 knn=5,                                                    # → ipx.graph
                 method="leiden", random_state=0)                          # → comunidades
```

Un parámetro que no aplica a la entrada es un error, no se ignora:

```python
ipx.cluster(G, weighting="uniform")
```
```
TypeError: weighting= only applies to tabular input (DataFrame, or graph with attributes=).
```

### Umbral automático: por qué eligió 0.62

```python
res = ipx.cluster(df, random_state=0)     # threshold='auto' por defecto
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

Fíjate que la modularidad **cruda** es máxima en 0.88, donde el grafo es casi sólo aislados. Por eso el criterio es `delta_q`: cuánto supera la modularidad a la de grafos aleatorios con los mismos grados (`null_samples=10` por defecto). Con `null_samples=0` se usa la Q cruda, como el prototipo; no se recomienda.

```python
res.scan.plot(x="threshold", y=["modularity", "null_mean", "delta_q"])
```

> **Decidido:** `ipx.similarity(data, metric=...)` devuelve un DataFrame etiquetado, con los metadatos en `S.attrs["infoplex"]`. Después vienen `ipx.graph(...)` y `ipx.cluster(...)`. Los parámetros del atajo van planos; `metric=` es la similitud y `method=` el detector de comunidades.

---

## Paso 5 — Grafo con atributos y multiplex

### 5a. Grafo con atributos en los nodos

```python
G = nx.Graph(M)                                          # convenios como grafo simple
nx.set_node_attributes(G, df.to_dict("index"))           # atributos en los nodos, a la networkx
G.nodes["B01"]
# {'municipio': 'Medellín', 'usuarios_mes': 1200, 'tipo': 'publica', 'servicios': ['internet', 'prestamo', 'talleres']}

S  = ipx.similarity(G, attributes=["municipio", "usuarios_mes", "servicios"])  # lee G.nodes[n]
df = ipx.node_table(G)                       # DataFrame: índice = nodos, columnas = atributos
```

Agrupar un grafo con atributos exige decir **cómo** se combinan estructura y atributos:

```python
cols = ["municipio", "usuarios_mes", "servicios"]

ipx.cluster(G, attributes=cols, how="reweight")  # conectados Y parecidos: w'(i,j) = w(i,j) · S(i,j), sólo aristas de G
ipx.cluster(G, attributes=cols, how="combine")   # conectados O parecidos: multiplex {estructura, atributos} agregada
ipx.cluster(G, attributes=cols, how="replace")   # sólo atributos: ignora las aristas de G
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

Es un contenedor de grafos sobre los mismos nodos; no sabe de dónde salió cada capa.

```python
mx = ipx.Multiplex(nodes=df.index)

mx["prestamos"] = loans                                                            # DiGraph externo
mx["perfil"]    = ipx.graph(similarity=ipx.similarity(df[["municipio", "tipo"]]), threshold=0.7)
mx["servicios"] = ipx.graph(similarity=ipx.similarity(df[["servicios"]]), knn=5)
mx.add_layer("convenios", M, missing_nodes="error")                                # con opciones

ipx.Multiplex({"prestamos": loans, "convenios": M})     # también desde un dict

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
mx["perfil"]                  # nx.Graph de la capa
list(mx)                      # ['prestamos', 'perfil', 'servicios', 'convenios']
"perfil" in mx                # True
del mx["servicios"]

G_all = mx.aggregate("sum", layer_weights={"prestamos": 2, "perfil": 1})
# → nx.DiGraph (hay capas dirigidas; las no dirigidas pasan a ambas direcciones)
# Antes de sumar, cada capa se normaliza a peso medio 1 (normalize='mean'), para que
# "prestamos" (pesos 1..50) no aplaste a "perfil" (similitudes 0..1).
# layer_weights decide después cuánto pesa cada capa.
mx.aggregate("sum", normalize=None)          # sin normalizar: pesos crudos

res = ipx.cluster(mx, random_state=0)                                     # aggregate='sum'
res = ipx.cluster(mx, aggregate="mean", layer_weights={"prestamos": 2})
res
```
```
Clustering(n_nodes=48, n_clusters=4, modularity=0.36)
  input      : Multiplex(3 layers) → aggregate='sum' → nx.DiGraph
  community  : leiden (directed modularity), random_state=0
```

> **Decidido:** `attributes=` exige `how=` (`reweight` | `combine` | `replace`). La multiplex funciona como diccionario y además tiene `add_layer(...)` para pasar opciones. `ipx.cluster(mx)` agrega las capas solo, con `aggregate='sum'` por defecto.

---

## Paso 6 — "¿Por qué salieron estos clusters?"

Toda entropía e información se reporta en **bits**.

### Pesos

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
Con `inverse_similarity_entropy`, las variables con **menos** entropía de similitud (las que separan con más nitidez) pesan más.

### Qué variables explican los clusters (información mutua)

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
Se lee: los clusters están muy determinados por `servicios` y `tipo`. `municipio` parece aportar algo en la información mutua cruda (0.31 bits), pero tiene muchas categorías y casi todo es azar: `adjusted` (AMI, corregida por azar) lo baja a 0.02. Por eso la tabla se ordena por `adjusted`.

- `normalized` = I(variable; cluster) / H(cluster).
- `explain` describe **asociación**; no valida los clusters.

> **Decidido:** en v0.1 entran `res.weights` y `res.explain(data)`. Las unidades son bits. `explain` incluye `adjusted` (AMI) y ordena por ella (R6). `profile` y `compare` (NMI, variación de información) pasan a v0.2.

---

## Paso 7 — Reproducibilidad e integración

```python
ipx.cluster(df, random_state=0).labels.equals(ipx.cluster(df, random_state=0).labels)   # True

ipx.cluster(df)
# Clustering(...)
#   community : leiden, random_state=None (not reproducible)

res.labels.value_counts()       # etiquetas canónicas: 0 = cluster más grande
# 0    17
# 1    14
# 2    11
# 3     6
```

scikit-learn, sin que sklearn sea una dependencia:

```python
from infoplex.sklearn import EntropyGowerClustering

model = EntropyGowerClustering(knn=5, random_state=0)   # mismos parámetros planos que ipx.cluster
labels = model.fit_predict(df)
model.result_                                           # el mismo objeto Clustering
```

> **Decidido:** `random_state=None` por defecto, avisado en el `repr`. Las etiquetas son canónicas. El wrapper `infoplex.sklearn` va en v0.1 sin dependencia dura de sklearn.

---

## Resumen de la API

```python
import infoplex as ipx

# Datos de ejemplo (sintéticos)
df = ipx.datasets.load_libraries()                # + return_truth=True
loans = ipx.datasets.load_library_loans()         # nx.DiGraph
M = ipx.datasets.load_library_agreements()        # nx.MultiGraph
df, truth = ipx.datasets.make_libraries(n_samples=500, random_state=1)

# Entrada: tabla, grafo, matriz o multiplex, con la misma función
ipx.cluster(df)
ipx.cluster(G)                                   # Graph / DiGraph / MultiGraph / MultiDiGraph
ipx.cluster(similarity=S, nodes=...)
ipx.cluster(distance=dist, to_similarity="gaussian")
ipx.cluster(G, attributes=cols, how="reweight" | "combine" | "replace")
ipx.cluster(mx, aggregate="sum", layer_weights={...})

# Pasos intermedios: objetos estándar
S  = ipx.similarity(df, metric="gower")          # DataFrame etiquetado
S  = ipx.similarity(G, attributes=cols)
G  = ipx.graph(similarity=S, threshold=0.7)      # o knn=5, mutual=True
df = ipx.node_table(G)

# Multiplex
mx = ipx.Multiplex(nodes=...) ; mx["capa"] = G ; mx.add_layer("capa", G, ...) ; mx.aggregate("sum")

# Resultado
res.labels  res.communities  res.n_clusters  res.modularity  res.graph
res.threshold  res.scan  res.weights  res.explain(df)  res.annotate(G)

# Ecosistema
from infoplex.sklearn import EntropyGowerClustering
```
