# El algoritmo — *entropy-weighted Gower clustering*

> Descripción formal del primer algoritmo de `enredado` (nombre de trabajo) y de sus antecedentes (SPEC R9).
> Documentación de usuario: **manda esta versión en español**; [`algorithm.en.md`](algorithm.en.md) es su traducción.
> Las referencias vienen de [`RESEARCH.md`](RESEARCH.md) y conservan su marca: [V] verificada, [C] clásica no re-verificada, [NV] no verificada.

## 1. La tubería

```
tabla mixta ──► similitud de Gower ponderada ──► grafo ──► comunidades ──► explicación en bits
             (pesos por entropía, δ por pares)   (umbral o kNN)  (Leiden)     (información mutua, AMI)
```

Cada etapa produce un objeto estándar (un `DataFrame` o un grafo de networkx), así que se puede entrar o salir en cualquier punto (`en.similarity`, `en.graph`, `en.cluster`).

## 2. Similitud de Gower con datos mixtos

Para las filas *i*, *j* y las variables *k* = 1…p:

$$S_{ij} = \frac{\sum_k w_k\,\delta_{ijk}\,s_{ijk}}{\sum_k w_k\,\delta_{ijk}}$$

- $s_{ijk} \in [0, 1]$ es la similitud en la variable *k*:
  - **numérica:** $1 - |x_{ik} - x_{jk}| / R_k$, recortada a [0, 1], donde $R_k$ es el rango observado (o el dado en `feature_ranges`);
  - **categórica:** 1 si los valores son iguales y 0 si no;
  - **multi-etiqueta:** Jaccard $|A \cap B| / |A \cup B|$ por defecto (Leydesdorff 2008 [V]; Choi et al. 2010 [V]), u Ochiai/coseno como opción. Dos conjuntos vacíos tienen similitud 1.
- $\delta_{ijk} = 0$ cuando falta el valor de *i* o de *j*: la variable se excluye sólo de ese par (Gower 1971 [V]). Si un par no tiene ninguna variable comparable, $S_{ij}$ es NaN y no genera arista.
- $w_k \ge 0$ es el peso de la variable. Gower ya los incluía en la definición original; el problema es cómo elegirlos.

## 3. Pesos por entropía

| Estrategia | $w_k$ | Comentario |
|---|---|---|
| `uniform` | 1 | Gower clásico. |
| `feature_entropy` | $H(X_k)$ | Entropía de la propia variable: histograma para numéricas y frecuencias para categóricas y etiquetas. |
| `similarity_entropy` | $H(\{s_{ijk}\}_{i<j})$ | **Experimental.** Premia las variables cuya similitud está repartida. |
| `inverse_similarity_entropy` | $1 / H(\{s_{ijk}\}_{i<j})$ (0 si H = 0) | Default **provisional** (R8, [ABIERTA Q2]). |

Las entropías se calculan en **bits**, sobre los pares *i < j* comparables (sin la diagonal y cada par una sola vez, D7). Las numéricas usan un histograma con la regla de Freedman–Diaconis y la corrección de Miller–Madow.

### Antecedentes

- **Dash & Liu** (Dash, Liu & Yao 1997 [V]; Dash & Liu 2000 [V]; Dash, Choi, Scheuermann & Liu 2002 [V]) usan la entropía de la distribución de similitudes por pares para **seleccionar** variables: una entropía baja indica estructura de clusters. En su formulación, $S_{ij} = \exp(-\alpha D_{ij})$ y $E = -\sum[S \log S + (1-S)\log(1-S)]$. Esta fórmula sólo se confirmó en fuentes secundarias [NV].
- `inverse_similarity_entropy` lleva esa idea de *seleccionar* a *ponderar* de forma continua, dentro de un Gower mixto (numéricas, categóricas y multi-etiqueta). No encontramos publicada esta combinación concreta (RESEARCH §1). Khan, Mishra & Mohanty (2023) [V] ponderan con la entropía de las diferencias por pares, pero sólo para variables numéricas.
- Hay métodos de pesos para Gower mixto que **igualan las contribuciones por tipo de variable**: Hennig & Liao (2013) [V], D'Orazio (2021, 2024) [V] y la distancia "insesgada" de van de Velden, Iodice D'Enza, Markos & Cavicchia (2024) [V]. Es la referencia a superar. En la práctica también se usa la ponderación clásica por entropía de la variable (Kustiyahningsih et al. 2026 [V]).

### Limitaciones conocidas

- **Escalas de entropía distintas por tipo (RESEARCH N1).** La similitud categórica sólo toma los valores 0 y 1, así que su histograma tiene como mucho 2 bins y su entropía no está en la misma escala que la de una numérica. `1/H` puede volver a sesgar los pesos según el tipo de variable, que es justo lo que critican van de Velden et al. y D'Orazio.
- **Lo que encontró el benchmark de ponderación** ([`benchmarks/weighting/REPORT.md`](../benchmarks/weighting/REPORT.md)), con datos sintéticos de una variable informativa y una de ruido por tipo:
  - `inverse_similarity_entropy` le da a una categórica de ruido el 40 % del peso y tiene el peor ARI (mediana 0.17).
  - La entropía binaria de Dash & Liu vale 0 para similitudes 0/1, así que anula todas las categóricas.
  - Ninguna estrategia de entropía distingue las variables informativas del ruido.
  - Se propuso (R10, pendiente de decisión) usar `uniform` como default.
- **Pares no independientes.** Miller–Madow supone muestras independientes, pero los O(n²) pares de similitud no lo son (Paninski 2003 [V]).
- **Dependencia de los bins.** La entropía de un histograma depende de los bins, así que también afecta a `feature_entropy`.

## 4. De la similitud al grafo

- **Umbral:** hay arista cuando $S_{ij} \ge t$. Si S es simétrica, el grafo es no dirigido; si no, dirigido.
- **kNN:** cada nodo se une con sus *k* vecinos más similares (grafo dirigido). Con `mutual=True`, sólo quedan los vecinos recíprocos. von Luxburg (2007) [V] recomienda kNN por defecto, porque el grafo por umbral se comporta mal con densidades heterogéneas.
- Todos los nodos quedan en el grafo, incluidos los aislados (D4). Cada arista lleva `weight` = S y `distance` = 1 − S.

### Umbral automático (R1)

Maximizar la modularidad cruda Q sobre el umbral favorece grafos fragmentados: los grafos aleatorios dispersos ya tienen una Q alta (Guimerà, Sales-Pardo & Amaral 2004 [V]). Por eso, para cada umbral candidato *t* (cuantiles de la mitad superior de las similitudes):

$$\Delta Q_t = Q_t - \overline{Q}^{\text{nulo}}_t$$

$\overline{Q}^{\text{nulo}}_t$ es la modularidad media del mismo detector sobre versiones aleatorizadas de $G_t$ que conservan la secuencia de grados (intercambio de aristas, ≈ 10·|E| intercambios). Se elige el máximo ΔQ y, si hay empate, el umbral más bajo. Todo el barrido queda en `res.scan`.

El modelo nulo corrige el sesgo por densidad. **No** corrige el límite de resolución (Fortunato & Barthélemy 2007 [V]) ni la degeneración del paisaje de Q (Good, de Montjoye & Clauset 2010 [V]). Por eso `scan` expone también los componentes y los nodos aislados. Una alternativa para v0.2 es la validación cruzada con la *map equation* (Neuman et al. 2022/23 [V]).

## 5. Comunidades

- **Leiden** (Traag, Waltman & van Eck 2019 [V]) con la función objetivo de modularidad. Louvain (Blondel et al. 2008 [V]) puede dar comunidades desconectadas; Leiden no.
- En grafos dirigidos se usa la modularidad dirigida de Leicht & Newman (2008) [V]. Un grafo dirigido nunca se simetriza sin que se pida (U4).
- Las etiquetas son canónicas: la comunidad 0 es la más grande.

## 6. Grafos con atributos y multiplex

- `how='reweight'` multiplica cada arista por la similitud de atributos ("conectados **y** parecidos"). `how='combine'` agrega una capa de similitud ("conectados **o** parecidos"). Son dos de las familias que revisan Bothorel, Cruz, Magnani & Micenková (2015) [V].
- Al agregar capas, cada una se normaliza a peso medio 1 antes de sumar. El método de agregación y la escala cambian el resultado (Taylor, Shai, Stanley & Mucha 2016 [V]). `layer_weights` cumple el papel del α de EVA (Citraro & Rossetti 2020 [V]).

## 7. Explicar los clusters en bits

Para cada variable *F* y la partición *C*, `res.explain` reporta:

- $I(F; C)$ con el estimador *plug-in*, en bits. Las numéricas se discretizan con los bins de Freedman–Diaconis.
- $I(F; C) / H(C)$: la fracción de la incertidumbre del cluster que explica la variable.
- **AMI**, la información mutua corregida por azar (Vinh, Epps & Bailey 2010 [V]). La información mutua cruda favorece a las variables con muchas categorías. La tabla se ordena por AMI.

`explain` describe **asociación**: no valida los clusters, porque los metadatos no son la verdad de fondo (Peel, Larremore & Clauset 2017 [V]).
