---
template: neutro
title: "Clustering de Gower ponderado por entropía"
subtitle: "El algoritmo de InfoplexPy y lo que muestran los datos"
eyebrow: "Borrador de artículo"
date: "1 de diciembre de 2026"
organization: "The InfoplexPy developers"
---

> Borrador de artículo. Fecha: 2026-12-01. Todos los números salen de los scripts del repositorio (`benchmarks/weighting/run.py`, `benchmarks/performance/run.py`, `benchmarks/article/make_figures.py`) y de los tests; las referencias, de [`RESEARCH.md`](RESEARCH.md), con su marca de verificación.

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

```math
S_{ij} = \frac{\sum_k w_k \delta_{ijk} s_{ijk}}{\sum_k w_k \delta_{ijk}}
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

- **Grafo:** umbral sobre S, o los k vecinos más similares (kNN).
- **Umbral automático:** para cada umbral candidato t se calcula ΔQₜ = Qₜ − Q̄ₜ^nulo, donde el nulo es la modularidad media del mismo detector sobre versiones del grafo que conservan los grados (intercambio de aristas). Se elige el máximo ΔQ. Esto corrige que los grafos dispersos aleatorios ya tengan una Q alta (Guimerà et al. 2004 [V]).
- **Comunidades:** Leiden con modularidad (Traag et al. 2019 [V]); dirigida en grafos dirigidos (Leicht & Newman 2008 [V]).
- **Explicación:** información mutua en bits y AMI (Vinh et al. 2010 [V]) entre cada variable y los clusters.

## 3. Experimentos

### 3.1 Ponderación (60 conjuntos sintéticos)

**Diseño.** k = 4 clusters y seis variables: una informativa y una de ruido por tipo. Se varió n ∈ {100, 300}, la proporción de faltantes ∈ {0 %, 10 %} y los niveles de la categórica de ruido ∈ {3, 10}, con 5 semillas. Todas las estrategias pasan por la misma tubería, con dos grafos: kNN (k = 10, 40 conjuntos) y umbral automático (`candidates=8`, `null_samples=3`, sólo n = 100, 20 conjuntos).

La figura 1 muestra el ARI de cada estrategia frente a los clusters plantados. El default queda último con las dos construcciones de grafo (mediana 0.17), y `similarity_entropy` queda primera (0.82 con kNN y 0.77 con el umbral automático).

![ARI de cada estrategia de ponderación](figures/fig1_ari_ponderacion.png)

*Figura 1. ARI frente a los clusters plantados, por estrategia de ponderación. Punto grande: mediana; barra: cuartiles 25–75 %; puntos claros: cada conjunto. En naranja, el default.*

La figura 2 explica por qué: muestra el peso medio que recibe cada variable de ruido según su tipo. Sin sesgo, las tres barras de cada estrategia serían iguales a 1/6, como en `uniform`. El default le da a la categórica de ruido 0.40 (siete veces más que a la numérica); el estimador binario le da 0.00.

![Peso de cada variable de ruido por tipo](figures/fig2_sesgo_por_tipo.png)

*Figura 2. Peso medio normalizado de las variables de ruido, por tipo y estrategia (grafo kNN, 40 conjuntos). La línea punteada marca el reparto igual entre las seis variables.*

**Peso de las variables informativas sobre el de las de ruido** (mediana): entre 0.82 y 1.06 en todas las estrategias. Ninguna le da más peso a lo que separa los clusters.

**El efecto del número de categorías.** Con la categórica de ruido de 10 niveles, la ponderación inversa cae a un ARI de 0.01 (sin faltantes) y 0.05 (con faltantes), frente a 0.26 y 0.22 con 3 niveles.

### 3.2 Datos de ejemplo y bloques plantados

En los datos sintéticos que trae la biblioteca (`load_libraries`, 48 bibliotecas, 4 grupos, con la variable de ruido `municipio` de 10 categorías) y en una versión de 300 filas (`make_libraries`):

| Estrategia | n = 48: ARI (clusters) | n = 300: ARI (clusters) |
|---|---|---|
| `similarity_entropy` | 0.89 (7) | 0.99 (5) |
| `uniform` | 0.68 (6) | 0.72 (4) |
| `feature_entropy` | 0.63 (6) | 0.81 (4) |
| `inverse_similarity_entropy` | 0.01 (11) | 0.00 (10) |

Con el default, los clusters salen por municipio: la variable de ruido recibe el 52 % del peso.

En una tabla con bloques plantados y sin variables de ruido (3 bloques de 20, umbral automático), `feature_entropy` y `similarity_entropy` recuperan los bloques (ARI 1.00), `uniform` llega a 0.78–0.88 y la inversa a 0.60–0.76. En grafos de bloques estocásticos (no dirigidos y dirigidos), `ipx.cluster(G)` recupera la partición con ARI ≥ 0.9.

### 3.3 El modelo nulo del umbral

La figura 3 muestra el barrido de umbrales en los datos de ejemplo. La Q cruda sigue subiendo hasta los umbrales más altos, donde el grafo ya se está fragmentando; la Q del modelo nulo sube con ella. ΔQ tiene un máximo claro en 0.63 y se desploma en el umbral más alto, donde la Q cruda todavía vale 0.70.

![Barrido de umbrales con el modelo nulo](figures/fig3_umbral_modelo_nulo.png)

*Figura 3. Modularidad cruda, modularidad del modelo nulo y su diferencia ΔQ para cada umbral candidato en `load_libraries()` con `weighting='uniform'`. La línea punteada es el umbral elegido.*

Sobre un grafo aleatorio disperso (Erdős–Rényi, n = 120, p = 0.03), la modularidad cruda supera 0.4, pero ΔQ queda por debajo de 0.1: el nulo reconoce que no hay estructura. Este es el caso que haría fallar a la regla del prototipo (máxima Q cruda), que elegía el grafo más fragmentado.

### 3.4 Rendimiento

La figura 4 compara el tiempo de `ipx.cluster` con tres construcciones de grafo (p = 20). Con los defaults del umbral automático, n = 200 tardó 81 s en la corrida de la figura (50 s en otra: el tiempo varía con la carga de la máquina); con 10 candidatos y 3 nulos, 17.5 s; con kNN, 0.3 s. El tiempo con el umbral automático crece aproximadamente como n², así que la meta de n = 5 000 en menos de 120 s queda fuera de alcance.

![Tiempo de ipx.cluster según la construcción del grafo](figures/fig4_rendimiento.png)

*Figura 4. Tiempo de `ipx.cluster` en `make_libraries(n, n_noise_features=16)`, en escala logarítmica. Una corrida por punto en la máquina de desarrollo.*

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

El primer script imprime las tablas del benchmark de ponderación (unos 4 minutos); el segundo, la escala de tiempos; el tercero regenera las figuras 1 a 4 (unos 8 minutos).

```bash
uv sync
uv run python benchmarks/weighting/run.py
uv run python benchmarks/performance/run.py
uv run python benchmarks/article/make_figures.py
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
