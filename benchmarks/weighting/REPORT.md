# Benchmark de ponderación (SPEC §12.6) — insumo para Q2, Q10, Q11 y N1

> Script: `benchmarks/weighting/run.py` (`uv run python benchmarks/weighting/run.py`). Fecha: 2026-11-30.
> **Decisión del PO (2026-12-01):** se mantiene `inverse_similarity_entropy` como default y el estimador se rediseñará en otra iteración (R10, Q2). La propuesta de abajo (`uniform`) no se adoptó.

## Diseño

- **Datos sintéticos:** k = 4 clusters plantados y 6 variables, una informativa y una de ruido por cada tipo:
  - **numérica:** la informativa tiene la media desplazada 2.5σ por cluster; la de ruido es N(50, 10).
  - **categórica:** la informativa coincide con el cluster con probabilidad 0.7; la de ruido es uniforme sobre 3 o 10 niveles.
  - **multi-etiqueta:** la informativa tiene, por cluster, 3 etiquetas "firma" de 8 (p = 0.75 frente a 0.1); la de ruido usa p = 0.3 para cada etiqueta.
- **Condiciones:** n ∈ {100, 300} × NaN ∈ {0 %, 10 %} × ruido categórico con {3, 10} niveles × 5 semillas = 40 conjuntos.
- **Tubería idéntica para todas las estrategias:** `similarity_table(df, weighting=…)` → `ipx.cluster(similarity=S, random_state=0, …)` con dos construcciones de grafo:
  - `knn=10`: los 40 conjuntos;
  - umbral automático con `candidates=8, null_samples=3`: sólo n = 100 (20 conjuntos), por el costo de Q12.
- **Estrategias:**
  - `uniform`;
  - `feature_entropy`;
  - `similarity_entropy` (experimental);
  - `inverse_similarity_entropy` con el estimador actual (histograma Freedman–Diaconis + Miller–Madow, el default provisional);
  - `inverse_similarity_entropy` con el estimador binario homogéneo de Dash & Liu (N1).
- **D'Orazio 2024 / `manydist`: no se comparó.** En la máquina hay R 4.2.0, pero fuera del PATH y sin `manydist`. Instalarlo modificaba el entorno del PO, así que queda pendiente (ver "Pendiente").

## Resultados

### ARI frente a los clusters plantados

| Estrategia | `knn=10`: mediana | `knn=10`: q25 | auto: mediana | auto: q25 |
|---|---|---|---|---|
| `similarity_entropy` | **0.82** | 0.71 | **0.77** | 0.70 |
| `inverse_similarity_entropy` (binaria Dash & Liu) | 0.44 | 0.36 | 0.47 | 0.38 |
| `uniform` | 0.38 | 0.30 | 0.44 | 0.25 |
| `feature_entropy` | 0.38 | 0.19 | 0.53 | 0.44 |
| `inverse_similarity_entropy` (histograma, **default actual**) | **0.17** | 0.02 | **0.17** | 0.02 |

### ARI mediano por condición (`knn=10`)

| Estrategia | NaN 0 %, ruido cat. 3 niveles | NaN 0 %, 10 niveles | NaN 10 %, 3 niveles | NaN 10 %, 10 niveles |
|---|---|---|---|---|
| `feature_entropy` | 0.46 | 0.12 | 0.48 | 0.20 |
| `inverse_similarity_entropy` (binaria) | 0.43 | 0.43 | 0.44 | 0.44 |
| `inverse_similarity_entropy` (histograma) | 0.26 | 0.01 | 0.22 | 0.05 |
| `similarity_entropy` | 0.86 | 0.86 | 0.74 | 0.72 |
| `uniform` | 0.27 | 0.45 | 0.30 | 0.43 |

### Sesgo por tipo: peso medio (normalizado) de cada variable de ruido

| Estrategia | numérica | categórica | multi-etiqueta | máx/mín |
|---|---|---|---|---|
| `uniform` | 0.17 | 0.17 | 0.17 | 1.00 |
| `feature_entropy` | 0.19 | 0.15 | 0.19 | 1.30 |
| `similarity_entropy` | 0.29 | 0.04 | 0.16 | 7.08 |
| `inverse_similarity_entropy` (histograma) | 0.05 | **0.40** | 0.10 | 7.53 |
| `inverse_similarity_entropy` (binaria) | 0.23 | **0.00** | 0.32 | ∞ |

### Peso de las informativas sobre el de ruido (mediana)

| `uniform` | `feature_entropy` | `similarity_entropy` | inversa (histograma) | inversa (binaria) |
|---|---|---|---|---|
| 1.00 | 0.88 | 1.06 | 0.85 | 0.82 |

## Lectura

1. **El default actual es el peor y está sesgado (confirma N1).**
   - `inverse_similarity_entropy` con histograma le da a la categórica de ruido el 40 % del peso: su similitud es 0/1, así que su entropía es baja y 1/H es alto.
   - Con 10 niveles de ruido, el ARI cae a ≈ 0. Es lo que pasa con `municipio` en `load_libraries()`.
2. **El estimador homogéneo de Dash & Liu no lo arregla.**
   - Con similitudes 0/1, la entropía binaria es exactamente 0, así que **todas** las categóricas, informativas o no, reciben peso 0.
   - Elimina el sesgo del histograma, pero introduce otro: ignora las categóricas.
3. **`similarity_entropy` (w = H) obtiene el mejor ARI, pero está sesgada por tipo.**
   - Favorece a las numéricas (0.29 frente a 0.04 de la categórica).
   - Su ventaja depende de que, en este diseño, la numérica informativa separa bien los clusters. No hay evidencia de que mida "información" de la variable.
4. **Ninguna estrategia distingue informativas de ruido.** La razón de pesos es ≈ 1 en todas. En este diseño, los pesos por entropía (de la variable o de las similitudes) no capturan la utilidad de una variable para el clustering.
5. Entre las estrategias **sin sesgo por tipo significativo** (máx/mín < 2), `uniform` y `feature_entropy` empatan en la mediana con `knn` (0.38). `feature_entropy` gana con el umbral automático (0.53 frente a 0.44), pero colapsa cuando la categórica de ruido tiene muchos niveles (0.12–0.20), mientras que `uniform` es más estable.

## Propuesta R10 `[PROPUESTA]` (la decide el PO)

Aplicando la regla de decisión de la SPEC §12.6 (el mejor ARI mediano **sin** sesgo por tipo significativo):

- **Q2:** cambiar el default de `weighting` a **`uniform`**. No tiene sesgo por construcción, es más robusto en el cuartil inferior con `knn` y no depende del número de categorías. `feature_entropy` es la alternativa si se prefiere un default basado en información (gana con el umbral automático).
  - `inverse_similarity_entropy` queda como opción documentada, con la advertencia N1.
  - El estimador binario no se adopta.
- **Q10:** **mantener `similarity_entropy` como experimental**. Tiene el mejor ARI aquí, pero su sesgo por tipo y la falta de justificación teórica (contradice a Dash & Liu) impiden recomendarla. Merece un estudio aparte con más diseños.
- **Q11:** **no submuestrear pares en v0.1.** La similitud no es el cuello de botella (0.03 s con n = 300). El costo está en el umbral automático (Q12).
- **Para el posicionamiento del proyecto:** el benchmark **no respalda** que la ponderación por entropía de similitudes mejore a Gower uniforme en datos mixtos. Si es la contribución central, hace falta repensar el estimador. Una idea a evaluar es normalizar la entropía por su máximo según el tipo (log₂ 2 para categóricas, log₂ bins para numéricas) antes de invertirla.

## Limitaciones

- Es un solo diseño sintético: una variable informativa por tipo, ruido independiente y 4 clusters equilibrados.
- La fuerza relativa de las señales informativas favorece a ciertos tipos. Conviene variar qué tipo es el más informativo.
- No se comparó con D'Orazio 2024 / `manydist` ni con datos reales del PO (que deben correrse fuera del repositorio, AGENTS regla 9).

## Pendiente

- [ ] Comparación con `manydist` en R: instalar R ≥ 4.3 + `manydist` y agregar al script una salida de matrices de distancia de prueba.
- [ ] Variar el tipo más informativo y la fuerza de la señal.
- [ ] Decisión del PO sobre R10 / Q2 / Q10 / Q11.
