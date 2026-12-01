# Clustering de Gower ponderado por entropía: el algoritmo y lo que muestran los datos

> Borrador de artículo. Fecha: 2026-12-01. Todos los números salen de los scripts del repositorio (`benchmarks/weighting/run.py`, `benchmarks/performance/run.py`) y de los tests; las referencias, de [`RESEARCH.md`](RESEARCH.md), con su marca de verificación.

## Resumen

Presentamos `InfoplexPy`, una biblioteca de Python que agrupa datos mixtos (numéricos, categóricos y multi-etiqueta, con faltantes), grafos y redes multiplex con una sola tubería: similitud de Gower → grafo → comunidades (Leiden) → explicación en bits. La idea original era ponderar cada variable por la inversa de la entropía de sus similitudes por pares, extendiendo a Dash & Liu (2000) de la selección a la ponderación.

El resultado principal es negativo para esa idea. En 60 conjuntos sintéticos con una variable informativa y una de ruido por tipo, la ponderación inversa por entropía tiene el peor ARI de las cinco estrategias (mediana 0.17) y le da a una categórica de ruido el 40 % del peso. Ninguna de las ponderaciones por entropía distingue las variables informativas del ruido. La tubería en sí funciona: en grafos con bloques plantados recupera la partición (ARI ≥ 0.9), y el umbral automático con modelo nulo corrige el sesgo de densidad de la modularidad. Su costo, en cambio, crece aproximadamente como n².

## 1. Motivación

Quien quiere agrupar una tabla mixta se topa con cuatro problemas:

1. Gower está en paquetes sueltos que manejan mal los faltantes y no soportan multi-etiqueta; scikit-learn no lo trae.
2. Gower sin pesos desbalancea las contribuciones según el tipo de variable (D'Orazio 2021 [V]; van de Velden et al. 2024 [V]), y los pesos se eligen a ojo.
3. Los datos relacionales no siempre son una tabla: hay grafos dirigidos, multigrafos, matrices y varias capas.
4. Las librerías de comunidades devuelven particiones, pero no dicen qué variables las explican.

`InfoplexPy` ataca los cuatro con una función (`ipx.cluster`) y un resultado explicable. La pregunta de investigación es si la entropía de las similitudes sirve para elegir los pesos.

## 2. Método

### 2.1 Similitud de Gower con faltantes por pares

Para las filas i, j y las variables k:

```latex
S_{ij} = \frac{\sum_k w_k\,\delta_{ijk}\,s_{ijk}}{\sum_k w_k\,\delta_{ijk}}
```

- Numérica: s = 1 − |xᵢ − xⱼ| / Rₖ, recortada a [0, 1].
- Categórica: 1 si son iguales y 0 si no.
- Multi-etiqueta: Jaccard (Leydesdorff 2008 [V]). Dos conjuntos vacíos valen 1.
- δ = 0 si falta alguno de los dos valores (Gower 1971 [V]). Un par sin nada en común queda en NaN y no genera arista.

La implementación acumula numerador y denominador variable por variable, con memoria O(n²) en lugar del tensor n × n × p del prototipo.

### 2.2 Estrategias de ponderación

| Estrategia | Peso wₖ |
|---|---|
| `uniform` | 1 |
| `feature_entropy` | H(Xₖ), la entropía de la variable |
| `similarity_entropy` | H de las similitudes sᵢⱼₖ con i < j |
| `inverse_similarity_entropy` (default) | 1 / H de esas similitudes |
| inversa con estimador binario | 1 / E, con E = −mean[s log s + (1 − s) log(1 − s)] (Dash & Liu) |

Las entropías se miden en bits, con histograma de Freedman–Diaconis y corrección de Miller–Madow. La versión inversa sigue la lógica de Dash & Liu (2000 [V]; fórmula [NV]): baja entropía de similitudes indica estructura de clusters.

### 2.3 Del grafo a las comunidades

1. **Grafo:** umbral sobre S, o los k vecinos más similares (kNN).
2. **Umbral automático:** para cada umbral candidato t se calcula ΔQₜ = Qₜ − Q̄ₜ^nulo, donde el nulo es la modularidad media del mismo detector sobre versiones del grafo que conservan los grados (intercambio de aristas). Se elige el máximo ΔQ. Esto corrige que los grafos dispersos aleatorios ya tengan una Q alta (Guimerà et al. 2004 [V]).
3. **Comunidades:** Leiden con modularidad (Traag et al. 2019 [V]); dirigida en grafos dirigidos (Leicht & Newman 2008 [V]).
4. **Explicación:** información mutua en bits y AMI (Vinh et al. 2010 [V]) entre cada variable y los clusters.

## 3. Experimentos

### 3.1 Ponderación (60 conjuntos sintéticos)

**Diseño.** k = 4 clusters y seis variables: una informativa y una de ruido por tipo. Se varió n ∈ {100, 300}, la proporción de faltantes ∈ {0 %, 10 %} y los niveles de la categórica de ruido ∈ {3, 10}, con 5 semillas. Todas las estrategias pasan por la misma tubería, con dos grafos: kNN (k = 10, 40 conjuntos) y umbral automático (`candidates=8`, `null_samples=3`, sólo n = 100, 20 conjuntos).

**ARI frente a los clusters plantados.**

| Estrategia | kNN: mediana | kNN: cuartil inferior | Auto: mediana | Auto: cuartil inferior |
|---|---|---|---|---|
| `similarity_entropy` | 0.82 | 0.71 | 0.77 | 0.70 |
| inversa, estimador binario | 0.44 | 0.36 | 0.47 | 0.38 |
| `uniform` | 0.38 | 0.30 | 0.44 | 0.25 |
| `feature_entropy` | 0.38 | 0.19 | 0.53 | 0.44 |
| `inverse_similarity_entropy` (default) | **0.17** | 0.02 | **0.17** | 0.02 |

**Peso medio que recibe cada variable de ruido según su tipo** (kNN). Sin sesgo, las tres columnas serían iguales.

| Estrategia | Numérica | Categórica | Multi-etiqueta | Máx / mín |
|---|---|---|---|---|
| `uniform` | 0.17 | 0.17 | 0.17 | 1.0 |
| `feature_entropy` | 0.19 | 0.15 | 0.19 | 1.3 |
| `similarity_entropy` | 0.29 | 0.04 | 0.16 | 7.1 |
| `inverse_similarity_entropy` | 0.05 | **0.40** | 0.10 | 7.5 |
| inversa, estimador binario | 0.23 | **0.00** | 0.32 | ∞ |

**Peso de las variables informativas sobre el de las de ruido** (mediana): entre 0.82 y 1.06 en todas las estrategias. Ninguna le da más peso a lo que separa los clusters.

**El efecto del número de categorías.** Con la categórica de ruido de 10 niveles, la ponderación inversa cae a un ARI de 0.01 (sin faltantes) y 0.05 (con faltantes), frente a 0.26 y 0.22 con 3 niveles.

### 3.2 Datos de ejemplo y bloques plantados

En los datos sintéticos que trae la biblioteca (`load_libraries`, 48 bibliotecas, 4 grupos, con la variable de ruido `municipio` de 10 categorías) y en una versión de 300 filas (`make_libraries`):

| Estrategia | ARI, n = 48 | Clusters | ARI, n = 300 | Clusters |
|---|---|---|---|---|
| `similarity_entropy` | 0.89 | 7 | 0.99 | 5 |
| `uniform` | 0.68 | 6 | 0.72 | 4 |
| `feature_entropy` | 0.63 | 6 | 0.81 | 4 |
| `inverse_similarity_entropy` | 0.01 | 11 | 0.00 | 10 |

Con el default, los clusters salen por municipio: la variable de ruido recibe el 52 % del peso.

En una tabla con bloques plantados y sin variables de ruido (3 bloques de 20, umbral automático), `feature_entropy` y `similarity_entropy` recuperan los bloques (ARI 1.00), `uniform` llega a 0.78–0.88 y la inversa a 0.60–0.76. En grafos de bloques estocásticos (no dirigidos y dirigidos), `ipx.cluster(G)` recupera la partición con ARI ≥ 0.9.

### 3.3 El modelo nulo del umbral

Sobre un grafo aleatorio disperso (Erdős–Rényi, n = 120, p = 0.03), la modularidad cruda supera 0.4, pero ΔQ queda por debajo de 0.1: el nulo reconoce que no hay estructura. Este es el caso que haría fallar a la regla del prototipo (máxima Q cruda), que elegía el grafo más fragmentado.

### 3.4 Rendimiento

Tiempo de `ipx.cluster` con el umbral automático (p = 20, con `tracemalloc`, que infla los tiempos ~2×):

| n | Default (20 candidatos, 10 nulos) | 10 candidatos, 3 nulos | kNN |
|---|---|---|---|
| 50 | 22 s | 3.7 s | 0.1 s |
| 100 | 50 s | 8.0 s | 0.2 s |
| 200 | 151 s | 28 s | 0.4 s |

El 77 % del tiempo es Leiden de networkx (Python puro), que corre 220 veces por llamada; el intercambio de aristas ya está vectorizado y pesa el 17 %. La memoria no es un problema (< 30 MiB).

## 4. Discusión

**Por qué falla la ponderación inversa.** La similitud categórica sólo toma los valores 0 y 1: su histograma tiene como mucho dos bins y su entropía es baja por construcción, no porque la variable tenga estructura. Al invertirla, cualquier categórica, sobre todo si tiene muchas categorías, recibe un peso alto. Es el sesgo por tipo que critican van de Velden et al. (2024) y D'Orazio (2024), reintroducido por el estimador.

**Por qué el estimador binario no lo arregla.** Con similitudes 0/1, la entropía binaria es exactamente 0, y 1/0 se trata como peso 0. El estimador homogéneo elimina un sesgo y crea el opuesto: ignora las categóricas.

**Lo que sí funciona.** `similarity_entropy` logra el mejor ARI, pero por la misma razón invertida: premia las numéricas, y en estos diseños la numérica informativa separa bien. No hay evidencia de que ninguna estrategia de entropía mida la utilidad de una variable. La tubería (Gower con faltantes por pares, kNN o umbral con nulo, Leiden) sí recupera la estructura cuando los pesos no la tapan.

**Decisión del proyecto.** El responsable del proyecto decidió mantener `inverse_similarity_entropy` como default y rediseñar el estimador en una próxima versión. Una idea concreta es normalizar la entropía por su máximo según el tipo (log₂ 2 para categóricas, log₂ del número de bins para numéricas) antes de invertirla, y volver a correr el mismo benchmark.

## 5. Limitaciones

- Un solo diseño sintético: una variable informativa por tipo, ruido independiente y clusters equilibrados.
- No se comparó con los pesos de D'Orazio (2024) ni con `manydist` (van de Velden et al. 2024), porque no había un entorno de R preparado.
- No hay datos reales.
- El umbral automático con n = 100 se corrió con 8 candidatos y 3 nulos, no con los defaults, por su costo.

## 6. Conclusión

La tubería de `InfoplexPy` resuelve el problema práctico: agrupar con una línea tablas mixtas, grafos y multiplex, y explicar el resultado en bits. La hipótesis de que la entropía de las similitudes elige buenos pesos no se sostiene con el estimador actual: sesga hacia las categóricas y no distingue informativas de ruido. Hasta rediseñar el estimador, `uniform` o `feature_entropy` dan mejores resultados en estos datos.

## Reproducir

```bash
uv sync
uv run python benchmarks/weighting/run.py        # tablas de §3.1 (~4 min)
uv run python benchmarks/performance/run.py      # tabla de §3.4
uv run pytest tests/test_sbm.py tests/graphs/test_threshold.py
```

## Referencias

- Dash, M. & Liu, H. (2000). Feature Selection for Clustering. *PAKDD*, LNCS 1805, 110–121. doi:10.1007/3-540-45571-X_13 [V; la fórmula de entropía, NV]
- D'Orazio, M. (2021). arXiv:2101.02481 [V]
- D'Orazio, M. (2024). arXiv:2401.17041 [V]
- Gower, J. C. (1971). A General Coefficient of Similarity and Some of Its Properties. *Biometrics* 27(4):857–871. doi:10.2307/2528823 [V]
- Guimerà, R., Sales-Pardo, M. & Amaral, L. A. N. (2004). *PRE* 70:025101. doi:10.1103/PhysRevE.70.025101 [V]
- Leicht, E. A. & Newman, M. E. J. (2008). *PRL* 100:118703. doi:10.1103/PhysRevLett.100.118703 [V]
- Leydesdorff, L. (2008). *JASIST* 59(1):77–85. doi:10.1002/asi.20732 [V]
- Traag, V. A., Waltman, L. & van Eck, N. J. (2019). From Louvain to Leiden. *Sci. Rep.* 9:5233. doi:10.1038/s41598-019-41695-z [V]
- van de Velden, M., Iodice D'Enza, A., Markos, A. & Cavicchia, C. (2024). arXiv:2411.00429 [V]
- Vinh, N. X., Epps, J. & Bailey, J. (2010). *JMLR* 11:2837–2854 [V]
