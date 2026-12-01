# SPEC — `enredado` v0.1

> Biblioteca de Python para *machine learning* sobre grafos con teoría de la información.
> Primer algoritmo: **clustering por similitud de Gower ponderada por entropía** (*entropy-weighted Gower clustering*; clase `EntropyGowerClustering`, R9).
> **Nombre de la biblioteca: pendiente (Q1).** `enredado` es el nombre de trabajo.

| Campo | Valor |
|---|---|
| Estado | v4: implementada (F0–F6); pendientes del PO: Q1, Q2/R10, Q12 |
| Fecha | 2026-11-30 |
| Alcance | v0.1 (primera versión publicable) |
| Fuente | `sandbox/multiplex_network.py`, `sandbox/draw_multiplex.py`, `sandbox/multiplex_network.puml` |
| Experiencia de uso | [`docs/USAGE.md`](USAGE.md) — **fuente de verdad de la API pública** |
| Investigación | [`docs/RESEARCH.md`](RESEARCH.md) — papers, librerías y evidencia de las decisiones R* |
| Avance | [`docs/ROADMAP.md`](ROADMAP.md) (tareas y estado) · reglas de documentación en [`AGENTS.md`](../AGENTS.md) |
| Licencia | BSD-3-Clause |
| Gestor | `uv` |
| Base de grafos | `networkx` |

Las marcas **[DECISIÓN]** son elecciones de diseño interno que el PO puede revertir; **[ABIERTA]** son preguntas que bloquean algo concreto (§15). Si esta SPEC y `USAGE.md` se contradicen en la API pública, manda `USAGE.md` y se corrige la SPEC.

---

## 1. Contexto

Hoy todo vive en un único archivo (`sandbox/multiplex_network.py`) que mezcla cuatro responsabilidades:

1. **Similitud** de Gower para datos mixtos (numéricos, categóricos, multi-etiqueta).
2. **Ponderación por entropía** de las variables (la parte innovadora).
3. **Construcción de grafo** desde la matriz de similitud (umbral fijo u optimizado por modularidad) y detección de comunidades.
4. **Red multiplex** (`MultiplexNetwork`) como contenedor de capas.

El problema: la multiplex sólo sabe crear capas con Gower, el algoritmo sólo produce `nx.Graph` no dirigidos y la detección de comunidades está escondida dentro de la "optimización de umbral". No sirve para grafos ya existentes, para grafos dirigidos ni para matrices.

### Por qué una biblioteca

Quien tiene datos **mixtos** (números, categorías, listas de etiquetas) y quiere encontrar grupos se topa con cuatro obstáculos:

1. **Nadie hace el recorrido completo.** Gower está en un paquete suelto (`gower`, que maneja mal los faltantes y no soporta multi-etiqueta); scikit-learn no lo tiene; las comunidades están en networkx o cdlib. Unir las piezas a mano es fácil de hacer mal (faltantes, escalas, nodos aislados).
2. **Los pesos de las variables se eligen a ojo.** Gower sin pesos desbalancea las contribuciones según el tipo de variable (RESEARCH §2.A).
3. **Los datos no siempre son una tabla:** grafos dirigidos, con aristas múltiples o con atributos; matrices precalculadas; varias capas. Cada caso exige otra herramienta.
4. **Los resultados no se explican.** Las librerías de comunidades devuelven particiones, pero no dicen qué variables explican cada grupo.

**Visión:** una biblioteca de *machine learning* sobre grafos con teoría de la información, construida sobre networkx y pandas, donde agrupar cualquier dato relacional toma una línea y el resultado se explica en bits. El primer algoritmo abre ese eje, y los siguientes lo extienden (ver ROADMAP, backlog).

## 2. Objetivos, usuarios y alcance

### Objetivos v0.1

- **O1. Fácil de usar.** Una función principal, `en.cluster`, acepta tablas, grafos de networkx, matrices y multiplex. Una línea basta para el caso común.
- **O2. networkx y pandas como moneda.** Todo lo que hay entre los pasos es un `pd.DataFrame` o un `nx.Graph`/`nx.DiGraph`. El único tipo nuevo para el usuario es el resultado `Clustering` (y `Multiplex`).
- **O3. Separación interna.** Teoría de la información, similitud, construcción de grafos, comunidades y multiplex son módulos independientes. La multiplex **no depende** de Gower.
- **O4. Los cuatro tipos de grafo de networkx** (`Graph`, `DiGraph`, `MultiGraph`, `MultiDiGraph`) con comportamiento explícito (§9).
- **O5. Corregir los defectos del prototipo** (§4).
- **O6. Explicable con información.** Pesos con su entropía e información mutua variable↔cluster, en bits.
- **O7. Calidad.** Cobertura ≥ 90 %, tests de propiedades, de regresión contra el prototipo y espejo de cada escenario de `USAGE.md`.
- **O8. Proyecto `uv`** con layout `src/`, construible y con CI.

### Metas medibles

| Objetivo | Métrica | Meta v0.1 |
|---|---|---|
| O1 | Líneas para el caso común | 1 (`en.cluster(df)`) |
| O2 | Tipos nuevos que debe aprender el usuario | 2 (`Clustering`, `Multiplex`) |
| O5 | Defectos D1–D11 con test de regresión | 100 % |
| — | ARI en SBM con atributos (tabla, grafo y dirigido) | ≥ 0.9 |
| — | Default de `weighting` elegido con el benchmark (§12.6) | Sin sesgo por tipo de variable |
| O6 | Pesos, umbral (con su barrido) e información mutua expuestos en toda corrida | Sí |
| — | n = 5 000, p = 20, `en.cluster(df)` (§11) | < 120 s y < 2 GB |
| O7 | Cobertura; ruff y mypy estricto; CI en Windows y Linux | ≥ 90 %; limpio; verde |

### Usuarios

| Perfil | Tiene | Quiere | Escenario en USAGE |
|---|---|---|---|
| **Analista de datos** (ciencias sociales, políticas públicas, sostenibilidad) | Una tabla mixta con faltantes, por ejemplo una encuesta de bibliotecas | Grupos interpretables sin elegir pesos ni umbrales a mano | Pasos 1 y 6 |
| **Científica/o de redes** | Grafos de networkx, a veces dirigidos o multiplex | Comunidades sin salir de networkx; combinar estructura con atributos | Pasos 2 y 5 |
| **Investigador/a** (incluido el PO) | Un método propio que quiere validar y publicar | Un algoritmo reproducible, comparable y citado con rigor | Pasos 4, 6 y 7 |
| **Ingeniero/a de ML** | Pipelines de scikit-learn | Un estimador compatible | Paso 7 |
| **Quien trae su propia métrica** | Una matriz de similitud o distancia precalculada | Llegar de la matriz a las comunidades sin escribir el grafo | Paso 3 |

### Riesgos

| Riesgo | Impacto | Mitigación |
|---|---|---|
| `1/H` reintroduce sesgo por tipo de variable (categórica 0/1 frente a numérica) (N1) | El default podría ser peor que `uniform` | Benchmark de F2 con regla de decisión explícita (§12.6); estimador homogéneo como alternativa |
| El umbral automático cuesta 220 ejecuciones del detector (R1) | No se alcanza la meta de §11 | Reducir `null_samples` o calcular el nulo sólo para los mejores candidatos |
| networkx 3.7 es reciente y exige Python ≥ 3.12 (R7) | Menos usuarios pueden instalarla | Aceptado: Leiden dirigido BSD lo justifica; se documenta |
| Citas sin verificar (RESEARCH §6) | Credibilidad de `docs/algorithm.md` | Pasada de verificación antes de escribirlo |
| El nombre se decide tarde (Q1) | Renombrar el código | Decidirlo antes de publicar; reemplazo global mientras no haya release |
| La idea tiene antecedentes (Dash & Liu) | Que se presente como más novedosa de lo que es | Posicionarla como extensión y citarla (R9) |

### Supuestos

- El PO valida el benchmark de ponderación y aporta sus experimentos o datasets reales, si existen.
- El repositorio vivirá en GitHub (lo requiere la CI de §13.4). La cuenta u organización está por definir.
- `sandbox/` queda congelado como referencia de los tests de paridad.

### No-objetivos v0.1

- Conexión a bases de datos (Neo4j, etc.).
- Grafos dispersos para *n* muy grande (> ~20 000 nodos). Se prepara la interfaz, no la implementación (§11).
- Algoritmos multiplex nativos (modularidad multicapa, supra-adyacencia). v0.1 agrega las capas y agrupa.
- `res.profile`, `en.compare` (NMI, variación de información) y el backend Infomap (extra GPL opcional) → v0.2. Leiden **sí** entra en v0.1, vía networkx (BSD).
- Wrapper de centralidades: networkx ya las tiene, y el grafo trae `distance` lista para usarlas.

## 3. Decisiones de API (simulación)

Tomadas paso a paso en la simulación (`USAGE.md`). Cada una tiene al menos un test (§12.5).

| # | Paso | Decisión |
|---|---|---|
| U1 | 1 | `en.cluster` devuelve un objeto `Clustering` (`labels`, `communities`, `graph`, `modularity`, …). |
| U2 | 1 | El grafo resultado lleva `community` en los nodos y `weight` en las aristas. Lleva también `distance = 1 − weight` cuando el peso es una similitud en [0, 1] construida por enredado. No copia columnas de la tabla. |
| U3 | 2 | Una sola función `en.cluster` que despacha según el tipo de entrada. |
| U4 | 2 | Con un `DiGraph` y un método sin soporte de dirigidos → `UnsupportedGraphError` con sugerencias. Nunca simetrizar en silencio. |
| U5 | 2 | Nunca se muta la entrada. `res.graph` es una copia; `res.annotate(G)` escribe en el grafo del usuario cuando lo pide. |
| U6 | 3 | Las matrices se declaran: `similarity=` / `distance=`. Un ndarray posicional es un `TypeError` con sugerencias. |
| U7 | 3 | Distancia → similitud configurable con `to_similarity=`: `'linear'` (default, 1 − D/max D), `'inverse'`, `'gaussian'` (`sigma='median'`) o un callable. |
| U8 | 4 | Pasos intermedios: `en.similarity(data, metric=...)` → `en.graph(...)` → `en.cluster(...)`. |
| U9 | 4 | `en.similarity` devuelve un DataFrame cuadrado etiquetado; los metadatos van en `S.attrs["enredado"]`. |
| U10 | 4 | Los parámetros del atajo `en.cluster` son planos. Un parámetro que no aplica a la entrada es un `TypeError`. |
| U11 | 5 | `metric=` nombra la similitud y `method=` el detector de comunidades. |
| U12 | 5 | `en.cluster(G, attributes=...)` exige `how='reweight' | 'combine' | 'replace'`. |
| U13 | 5 | `en.Multiplex` funciona como diccionario (`mx[k] = G`, `del`, `in`, `iter`, `len`) y tiene `add_layer(...)` para pasar opciones. |
| U14 | 5 | `en.cluster(mx)` agrega solo (`aggregate='sum'`, `layer_weights=`). |
| U15 | 6 | En v0.1 entran `res.weights` y `res.explain(data)`; `profile` y `compare` van a v0.2. |
| U16 | 6 | Entropía e información siempre en **bits** (log₂). |
| U17 | 7 | `random_state=None` por defecto, señalado en el `repr` como *not reproducible*. |
| U18 | 7 | Etiquetas canónicas: la comunidad 0 es la más grande. |
| U19 | 7 | `enredado.sklearn.EntropyGowerClustering` en v0.1, sin dependencia dura de sklearn. |
| U20 | 0 | `en.datasets` con datos **sintéticos**: `load_libraries`, `load_library_loans`, `load_library_agreements` (fijos, incluidos en el paquete) y `make_libraries` (generador). Todos los ejemplos de `USAGE.md` se pueden ejecutar. |

### 3.1 Decisiones de la investigación

Evidencia en [`RESEARCH.md`](RESEARCH.md) (§4 y §5).

| # | Decisión | Evidencia |
|---|---|---|
| R1 | `threshold='auto'` elige el umbral por **ΔQ = Q − Q_nulo**: la modularidad comparada con grafos aleatorizados que preservan la secuencia de grados (§7.10). No por Q cruda. | Guimerà et al. 2004; Good et al. 2010; Fortunato & Barthélemy 2007 |
| R2 | Detector por defecto: `method='leiden'` (networkx, `metric='modularity'`). Louvain queda como opción. | Traag et al. 2019 (Louvain puede dar comunidades desconectadas); networkx 3.7 tiene Leiden BSD y dirigido |
| R3 | Multi-etiqueta por defecto: `multilabel_metric='jaccard'`. `'cosine'` es opcional (paridad con el prototipo). | Leydesdorff 2008; Choi et al. 2010 |
| R4 | Licencia **BSD-3-Clause**. Las dependencias GPL (infomap, leidenalg) sólo como extras opcionales con import diferido; nunca AGPL. | Licencias del ecosistema (RESEARCH §3) |
| R5 | `Multiplex.aggregate` y `how='combine'` normalizan cada capa por su peso medio antes de agregar (`normalize='mean'`). | Taylor et al. 2016; Bothorel et al. 2015 |
| R6 | `explain` agrega `adjusted` (AMI, corregida por azar) y ordena por ella. | Vinh et al. 2010 |
| R7 | `networkx>=3.7`, lo que implica `requires-python>=3.12`. | Leiden dirigido sólo desde 3.7 (verificado: 3.5/3.6 lanzan `NotImplemented` con DiGraph); networkx 3.7 exige Python ≥ 3.12 |
| R8 | El default `weighting='inverse_similarity_entropy'` es **provisional** hasta el benchmark de F2 (§12.6). `similarity_entropy` queda como experimental. | Dash & Liu 2000/2002 respaldan 1/H; w = H los contradice |
| R10 | **Decisión del PO (2026-12-01):** se **mantiene** `weighting='inverse_similarity_entropy'` como default y el estimador se repensará en otra iteración (por ejemplo, entropía normalizada por tipo). No se adoptó la propuesta del benchmark (`uniform`). Evidencia: `inverse_similarity_entropy` sesga el peso hacia las categóricas (máx/mín 7.5, ARI mediano 0.17), y el estimador binario de Dash & Liu anula las categóricas. | `benchmarks/weighting/REPORT.md` |
| R9 | Sin la sigla "EGC" en la API ni en la documentación pública (`egc` está ocupado en PyPI). Clase `EntropyGowerClustering`. `docs/algorithm.md` cita a Dash & Liu como antecedente. | RESEARCH §1, §4 |

## 4. Diagnóstico del prototipo

Cada fila tiene un test asociado (§12) que reproduce el caso.

| # | Dónde | Defecto | Consecuencia | Resolución |
|---|---|---|---|---|
| D1 | `handle_missing_values` | Muta el `DataFrame` de entrada. | Efecto colateral sobre los datos del usuario. | Nunca mutar la entrada (U5). |
| D2 | `nan_strategy="ignore"` (default) | NaN numérico propaga NaN a toda la fila/columna. NaN categórico pasa a ser `"nan"` y coincide con otros NaN (similitud 1). | Matriz inválida o sesgada sin aviso. | Gower clásico por pares: la variable *k* se excluye del par (i, j) si falta en alguno (δᵢⱼₖ = 0). |
| D3 | Multi-etiqueta | `isnull(lista)` es ambiguo o lanza error. Una fila vacía tiene similitud 0 consigo misma. Sólo detecta `list`. | Errores o diagonal ≠ 1. | Detección de iterables no-string. Faltante ⇒ δ = 0. Vacío vs. vacío = 1 (§7.3). |
| D4 | `create_network` | Los nodos sin aristas sobre el umbral desaparecen. | Datos sin cluster. | Agregar siempre todos los nodos; un aislado es un singleton. |
| D5 | `normalize_features` | Con un dict, `feature_ranges` se toma en el orden del dict. Con un rango menor al real, la similitud sale negativa. | Similitudes erróneas silenciosas. | Alinear por nombre, recortar a [0, 1] y validar las claves. |
| D6 | Variantes `*_normalized` | División por cero cuando la suma es 0. Además, normalizar los pesos no cambia Gower (S = Σwₖsₖ/Σwₖ). | `inf`/`nan` y opciones redundantes. | Eliminarlas; los pesos se reportan normalizados a suma 1; si todos son 0 → error. |
| D7 | `compute_similarity_entropies` | Incluye la diagonal y cada par dos veces. | Entropía y pesos sesgados. | Usar sólo i < j (o todo i ≠ j si la matriz es asimétrica). |
| D8 | `calculate` | Tensor n×n×p (n = 10 000, p = 20 → ~16 GB). | No escala. | Acumulación por variable, O(n²) (§11). |
| D9 | `optimize_threshold` | Rejilla fija, `print`, sólo greedy, empate indefinido, `None` silencioso. | No es reproducible ni inspeccionable. | Rejilla por cuantiles, `res.scan`, mismo detector, desempate determinista, error explícito. |
| D10 | `MultiplexNetwork.__init__` | Default mutable `nodes_name=[]`; con una lista vacía, indexa fuera de rango. | Bug latente. | `Multiplex(nodes=None)` infiere los nodos de las capas. |
| D11 | `MultiplexNetwork.add_layer` | Acoplada a `SimilarityStrategy`; `**kwargs` mezclados. | No se puede agregar una capa que ya es un grafo. | La capa es cualquier grafo de networkx (U13). |
| D12 | `.puml` | Desactualizado y con dependencias circulares. | — | Reemplazado por §5.2. |
| D13 | `applymap` | Deprecado en pandas ≥ 2.1. | — | No usar. |

## 5. Arquitectura

### 5.1 Paquetes

La API pública son **funciones** en el espacio de nombres raíz (`en.cluster`, `en.similarity`, `en.graph`). Por eso los subpaquetes internos llevan `_`: un subpaquete `enredado/graph/`, al importarse, reemplazaría el atributo `enredado.graph` (la función) por el módulo. **[DECISIÓN]**

```
src/enredado/
├── __init__.py              # API pública (§6) + __version__
├── py.typed
├── exceptions.py            # jerarquía de errores (§10)
├── _api.py                  # cluster(): despacho por tipo de entrada, validación de parámetros planos
├── _result.py               # Clustering
├── _validation.py
│
├── information/             # PÚBLICO: teoría de la información, sólo numpy
│   ├── entropy.py           # discrete_entropy, histogram_entropy
│   └── mutual.py            # mutual_information
│
├── _similarity/             # tabla → matriz de similitud
│   ├── types.py             # FeatureType, inferencia
│   ├── kernels.py           # numérico, categórico, multi-etiqueta
│   ├── weighting.py         # estrategias de ponderación
│   ├── gower.py             # implementación de metric='gower'
│   ├── conversion.py        # distancia → similitud (to_similarity)
│   └── api.py               # similarity()
│
├── _graphs/                 # matriz → grafo; utilidades de tipo de grafo
│   ├── construction.py      # graph(): threshold, knn, mutual
│   ├── threshold.py         # selección automática de umbral
│   ├── attributes.py        # node_table(), reweight
│   └── utils.py             # colapso de multigrafos, simetrización, detección de tipo
│
├── _community/              # comunidades sobre cualquier grafo networkx
│   ├── backends.py          # registro: louvain, greedy_modularity, label_propagation
│   └── partition.py         # canonicalización de etiquetas
│
├── multiplex.py             # Multiplex
├── datasets/                # PÚBLICO: datos sintéticos de ejemplo (§7.14)
│   ├── __init__.py          # load_libraries, load_library_loans, load_library_agreements, make_libraries
│   ├── _generate.py         # generador (make_libraries y los grafos)
│   └── data/                # libraries.csv, library_loans.csv, library_agreements.csv
├── sklearn.py               # EntropyGowerClustering (wrapper)
└── viz/                     # extra [viz]
    └── multiplex3d.py
```

### 5.2 Reglas de dependencia

```mermaid
graph TD
    api[_api] --> similarity[_similarity]
    api --> graphs[_graphs]
    api --> community[_community]
    api --> result[_result]
    api --> multiplex
    result --> information
    similarity --> information
    multiplex --> graphs
    graphs -. "sólo conversion" .-> similarity
    community --> graphs
    sklearn --> api
    viz --> multiplex
```

- `information` importa sólo numpy (ni pandas ni networkx).
- `_similarity` no importa networkx (`similarity(G, ...)` recibe la tabla ya extraída por `_api` vía `_graphs.attributes.node_table`).
- `_community` no sabe de dónde vino el grafo.
- `multiplex` **no importa `_similarity`**: sólo maneja grafos.
- **[DECISIÓN]** `_graphs.construction` importa `_similarity.conversion` (distancia → similitud, sin networkx) y nada más de `_similarity`. `_graphs.utils`, que es lo que usa `multiplex`, no importa `_similarity`.
- `sklearn.py` no importa `sklearn`.
- `datasets` sólo importa numpy, pandas y networkx; **ningún** módulo de la biblioteca importa `datasets` (es sólo para usuarios, tests y benchmarks).
- `import enredado` no carga matplotlib.
- Se verifica con `tests/test_architecture.py` (§12.4).

## 6. API pública

```python
# enredado/__init__.py
from enredado._api import cluster
from enredado._api import similarity            # [DECISIÓN] ver abajo
from enredado._graphs.construction import graph
from enredado._graphs.attributes import node_table
from enredado._result import Clustering
from enredado.multiplex import Multiplex
from enredado import datasets, exceptions, information
__all__ = ["cluster", "similarity", "graph", "node_table",
           "Clustering", "Multiplex", "datasets", "exceptions", "information"]
```

Convención de import en la documentación: `import enredado as en`.

**[DECISIÓN]** `en.similarity` vive en `_api.py`, no en `_similarity/api.py`: acepta grafos y para eso llama a `node_table`, pero `_similarity` no puede importar networkx ni `_graphs` (§5.2). `_similarity/api.py` expone `similarity_table`, que sólo recibe DataFrames.

Lo que empieza con `_` es privado. SemVer; antes de 1.0, los cambios incompatibles suben el minor y quedan en `CHANGELOG.md`. Ninguna función pública imprime (usan el logger `"enredado"`) ni muta sus argumentos.

## 7. Especificación de funciones

### 7.1 `en.cluster`

```python
def cluster(
    data: pd.DataFrame | nx.Graph | Multiplex | None = None, /, *,
    # matrices (U6, U7)
    similarity: ArrayLike | pd.DataFrame | None = None,
    distance: ArrayLike | pd.DataFrame | None = None,
    nodes: Sequence[Hashable] | None = None,
    to_similarity: Literal["linear", "inverse", "gaussian"] | Callable = "linear",
    sigma: float | Literal["median"] = "median",
    # grafo con atributos (U12)
    attributes: Sequence[str] | None = None,
    how: Literal["reweight", "combine", "replace"] | None = None,
    # similitud (U11)
    metric: Literal["gower"] = "gower",
    weighting: str | WeightingStrategy = "inverse_similarity_entropy",   # [ABIERTA Q2]
    weights: Mapping[str, float] | None = None,
    feature_types: Mapping[str, str] | None = None,
    feature_ranges: Mapping[str, float] | None = None,
    missing: Literal["pairwise", "raise", "drop_columns"] = "pairwise",
    multilabel_metric: Literal["jaccard", "cosine"] = "jaccard",          # R3
    # construcción de grafo
    threshold: float | Literal["auto"] = "auto",
    knn: int | None = None,
    mutual: bool = False,
    candidates: int | Sequence[float] = 20,
    null_samples: int = 10,                                              # R1; 0 = Q cruda
    # multiplex (U14) y how='combine'
    aggregate: Literal["sum", "mean", "max", "count"] = "sum",
    layer_weights: Mapping[str, float] | None = None,
    normalize: Literal["mean", "sum"] | None = "mean",                   # R5
    # comunidades
    method: Literal["leiden", "louvain", "greedy_modularity", "label_propagation"] = "leiden",  # R2
    resolution: float = 1.0,
    directed: Literal["native", "symmetrize", "error"] = "native",
    weight: str = "weight",
    random_state: int | np.random.Generator | None = None,
) -> Clustering
```

**Despacho** (exactamente una de `data`, `similarity`, `distance`; si no → `TypeError`):

| Entrada | Pipeline | Parámetros que aplican |
|---|---|---|
| `DataFrame` | similarity → graph → comunidades | similitud, grafo, comunidades |
| `Graph`/`DiGraph`/`Multi*` sin `attributes` | comunidades | comunidades, `weight` |
| grafo + `attributes` + `how` | ver §7.5 | similitud, comunidades (+ grafo si `combine`/`replace`) |
| `similarity=` | graph → comunidades | `nodes`, grafo, comunidades |
| `distance=` | to_similarity → graph → comunidades | `nodes`, `to_similarity`, `sigma`, grafo, comunidades |
| `Multiplex` | aggregate → comunidades | `aggregate`, `layer_weights`, `normalize`, comunidades |
| `np.ndarray` posicional | `TypeError` con sugerencias (U6) | — |
| DataFrame cuadrado con `index.equals(columns)` | se trata como tabla y emite `UserWarning` sugiriendo `similarity=` | — |

- Un parámetro que no aplica a la entrada y difiere de su default → `TypeError` que nombra el parámetro y las entradas para las que sí aplica (U10). Se implementa con una tabla parámetro → entradas válidas en `_api.py`, no con `if`s dispersos.
- `threshold='auto'` se ignora (sin error) cuando se da `knn`. `threshold` numérico junto con `knn` → `TypeError`.
- Orden de nodos: el índice del DataFrame; `list(G.nodes)`; `nodes` o `range(n)` para matrices; `mx.nodes` para la multiplex.

### 7.2 `Clustering`

```python
@dataclass(frozen=True, repr=False)
class Clustering:
    labels: pd.Series                 # index = nodos, name='community', dtype int64, canónicas (U18)
    communities: list[set[Hashable]]  # communities[k] = nodos con label k
    modularity: float
    graph: nx.Graph | nx.DiGraph      # el grafo realmente agrupado (copia), con 'community' en nodos
    threshold: float | None           # None si no hubo construcción por umbral
    scan: pd.DataFrame | None         # sólo con threshold='auto'
    weights: pd.DataFrame | None      # sólo con similitud desde atributos
    similarity: pd.DataFrame | None   # matriz usada, si la hubo
    params: Mapping[str, Any]         # parámetros efectivos de la llamada
    summary: Sequence[tuple[str, str]]  # líneas del repr ([DECISIÓN])
    @property
    def n_clusters(self) -> int
    def annotate(self, G: nx.Graph, attr: str = "community") -> None
    def explain(self, data: pd.DataFrame | nx.Graph, *, attributes=None) -> pd.DataFrame
    def __repr__(self) -> str
```

- **Etiquetas canónicas:** se ordenan las comunidades por tamaño descendente y, en caso de empate, por la posición de su primer nodo en el orden de nodos. Se usan posiciones, no los nodos en sí, para no comparar tipos heterogéneos.
- **`graph`:** es el grafo sobre el que corrió el detector. Si hubo colapso de multigrafo o simetrización, es el grafo ya transformado, y el `repr` lo dice. Conserva los atributos de nodo y arista de la entrada y agrega `community`.
- **`distance`** se agrega a las aristas sólo cuando `weight` es una similitud en [0, 1] construida por enredado (entradas tabla, `similarity=`, `distance=`, `how='replace'`). Con un grafo del usuario o `how='reweight'`/`'combine'` no se agrega, porque 1 − w no tiene sentido para pesos arbitrarios. (U2)
- **`annotate(G)`:** escribe `attr` en los nodos de G que estén en `labels`. Es la única operación que muta, y lo hace porque se pide explícitamente. Los nodos de G que no estén en el resultado → `KeyError`.
- **`weights`:** DataFrame con índice = variables y columnas `weight` (suma 1), `entropy_bits` (NaN con `uniform`) y `type`.
- **`repr`:** sigue el formato de `USAGE.md`, con las líneas `input`, `similarity`, `graph` y `community` sólo cuando aplican. Si `random_state is None`, añade `(not reproducible)` (U17). **[DECISIÓN]** Las líneas se guardan en el campo `summary` y la clave se alinea siempre a 10 caracteres (el ancho de `similarity`), como en USAGE.

### 7.3 `en.similarity`

```python
def similarity(data: pd.DataFrame | nx.Graph, /, *, attributes: Sequence[str] | None = None,
               metric: Literal["gower"] = "gower", weighting=..., weights=None,
               feature_types=None, feature_ranges=None, missing="pairwise",
               multilabel_metric="jaccard", dtype=np.float64) -> pd.DataFrame
```

- Con un grafo, los datos salen de `node_table(G)`. `attributes=None` → todas las columnas (tabla) o todos los atributos (grafo).
- Devuelve un DataFrame (n × n) con `index` = `columns` = nodos y `S.attrs["enredado"] = {"metric", "weights": DataFrame, "feature_types": dict}`. Las operaciones de pandas pueden descartar `attrs`; nada en enredado depende de ellos, son informativos.
- **Default de `weighting`: el mismo en `en.similarity`, `en.cluster` y el wrapper sklearn**, para que el atajo y los pasos explícitos den el mismo resultado. Es `inverse_similarity_entropy`, provisional hasta el benchmark de F2 (R8, [ABIERTA Q2]).

**Tipos de variable** (sobreescribibles con `feature_types`):

| dtype / contenido | Tipo |
|---|---|
| numérico (no bool) | `numeric` |
| bool, object/str, category | `categorical` |
| object con valores no nulos `list`/`tuple`/`set`/`frozenset` | `multilabel` |
| mezcla de iterables y escalares | `FeatureTypeError` |

**Kernels por variable**: sᵢⱼₖ ∈ [0, 1] y δᵢⱼₖ ∈ {0, 1}:

| Tipo | sᵢⱼₖ | δᵢⱼₖ = 0 cuando |
|---|---|---|
| numeric | 1 − \|xᵢ − xⱼ\| / Rₖ, recortado a [0, 1]; Rₖ = max − min de los no faltantes, o el rango dado; si Rₖ = 0 → 1 | xᵢ o xⱼ es NaN |
| categorical | 1 si xᵢ = xⱼ, 0 si no | xᵢ o xⱼ faltante |
| multilabel `jaccard` (default, R3) | \|A∩B\| / \|A∪B\| | A o B faltante |
| multilabel `cosine` | \|A∩B\| / √(\|A\|·\|B\|) (Ochiai; como el prototipo) | A o B faltante |

Vacío vs. vacío = 1; vacío vs. no vacío = 0. `[]` **no** es faltante; sólo NaN/None lo son.

**Gower:** Sᵢⱼ = Σₖ wₖ δᵢⱼₖ sᵢⱼₖ / Σₖ wₖ δᵢⱼₖ. Si no hay ninguna variable comparable → NaN + `MissingDataWarning` (o `MissingDataError` con `missing='raise'`). `missing='drop_columns'` descarta las columnas con faltantes. **[DECISIÓN]** No existen `impute` ni `neutral`: imputar es preprocesamiento del usuario.

**Ponderación** (`weighting`; los `weights` explícitos tienen prioridad, una clave desconocida → `ValueError`, una columna sin clave → 1):

| Nombre | wₖ |
|---|---|
| `uniform` | 1 |
| `feature_entropy` | H(variable): `histogram_entropy` (numéricas), `discrete_entropy` de frecuencias (categóricas) o de etiquetas (multi-etiqueta) |
| `similarity_entropy` | `histogram_entropy({sᵢⱼₖ : i<j, δ=1})`. **Experimental**: premia variables sin estructura, al revés que Dash & Liu (R8). |
| `inverse_similarity_entropy` | 1/H si H > 0, si no 0. Antecedente: Dash & Liu (2000, 2002). |
| callable | protocolo `WeightingStrategy`: `fn(feature: pd.Series, similarity: ndarray, comparable: ndarray) -> float`, con la columna original, la matriz sᵢⱼₖ (n × n) y la máscara δᵢⱼₖ. Devuelve un peso finito ≥ 0. **[DECISIÓN]** |

`res.weights` / `S.attrs["enredado"]["weights"]` se ordena por `weight` descendente, como en USAGE Paso 6. **[DECISIÓN]** Con `missing='raise'`, el error salta cuando algún par queda sin variables comparables, no ante cualquier faltante (Gower por pares ya los maneja).

Los nombres `*_normalized` → `ValueError` explicando que no cambian el resultado (D6). Si todos los pesos son 0 → `ValueError`. Una variable constante tiene peso 0 con `inverse_similarity_entropy` (documentado como intencional).

**Riesgo conocido (RESEARCH N1):** la similitud categórica es 0/1, así que su histograma tiene como mucho 2 bins y su entropía no está en la misma escala que la de una numérica continua. `1/H` puede reintroducir el sesgo por tipo de variable que critican van de Velden et al. 2024 y D'Orazio 2024. El benchmark de F2 (§12.6) compara el estimador actual con uno homogéneo para todos los tipos (la entropía binaria de Dash & Liu, −[s log s + (1−s) log(1−s)] promediada sobre pares) y decide cuál se usa. Por eso el estimador de entropía de esta estrategia es un detalle interno, no una parte de la API.

**Propiedades garantizadas:** simetría; valores en [0, 1] ∪ {NaN}; diagonal 1 sin faltantes; invariancia al orden de columnas, a transformaciones afines positivas de una numérica y a la escala de los pesos; equivariancia a la permutación de filas.

### 7.4 `en.graph`

```python
def graph(*, similarity: ArrayLike | pd.DataFrame | None = None,
          distance: ArrayLike | pd.DataFrame | None = None,
          nodes: Sequence[Hashable] | None = None,
          threshold: float | None = None, knn: int | None = None, mutual: bool = False,
          symmetrize: bool = False,
          to_similarity="linear", sigma="median",
          self_loops: bool = False) -> nx.Graph | nx.DiGraph
```

| Modo | Arista | Tipo |
|---|---|---|
| `threshold=t` | Sᵢⱼ ≥ t | `Graph` si S es simétrica, `DiGraph` si no |
| `knn=k` | j ∈ kNN(i), i → j | `DiGraph` |
| `knn=k, mutual=True` | i ∈ kNN(j) y j ∈ kNN(i) | `Graph` |

- Hay que dar exactamente uno de `threshold` o `knn`; si no → `TypeError`. El umbral `'auto'` vive sólo en `en.cluster`, porque necesita un detector de comunidades: `en.graph` no depende de `_community`. **[DECISIÓN]** `threshold=0` da el grafo completo.
- `symmetrize=True` convierte el resultado dirigido en `Graph` con peso max(Sᵢⱼ, Sⱼᵢ). Se usa el máximo porque se combinan similitudes; en comunidades, `directed='symmetrize'` usa la suma porque combina flujos. Hay que documentarlo.
- Todos los nodos se agregan, incluidos los aislados (D4). NaN ⇒ sin arista. Empates de kNN: orden estable por posición. Las aristas llevan `weight` y `distance`.
- Validaciones: matriz cuadrada, `len(nodes) == n`, nodos únicos, similitud en [0, 1] (si no → `ValueError` que sugiere `distance=`), `0 ≤ threshold ≤ 1`, `1 ≤ knn < n`, distancia ≥ 0.
- Simetría: `np.allclose(S, S.T, equal_nan=True)`.

**`to_similarity`** (también en `en.cluster`):

| Valor | s = |
|---|---|
| `'linear'` | 1 − d / max(d) (si max = 0 → 1) |
| `'inverse'` | 1 / (1 + d) |
| `'gaussian'` | exp(−d² / 2σ²); `sigma='median'` = mediana de {dᵢⱼ : i ≠ j, dᵢⱼ > 0} |
| callable | f(D) aplicada a la matriz; el resultado se valida en [0, 1] |

### 7.5 Grafo con atributos (`how=`)

Sea S = `similarity(node_table(G)[attributes], ...)`.

| `how` | Resultado | Parámetros de grafo |
|---|---|---|
| `reweight` | Sólo las aristas de G, con w'(i,j) = w(i,j) · Sᵢⱼ (w = 1 si no hay peso). Las aristas con Sᵢⱼ NaN o 0 se eliminan. Se conserva el tipo de G (colapsando los multigrafos antes). | no aplican |
| `combine` | `Multiplex({"structure": G, "attributes": graph(similarity=S, ...)})` agregada con `aggregate`, `layer_weights` y `normalize` (por defecto `'mean'`, R5). | `threshold`/`knn`/`mutual`; `'auto'` se elige sobre la capa de atributos sola |
| `replace` | Equivale a `cluster(node_table(G)[attributes])`: ignora las aristas. | sí |

- `attributes` sin `how` → `TypeError` con las tres opciones (U12). `how` sin `attributes` → `TypeError`.
- Un nodo sin alguno de los atributos se trata como faltante (Gower por pares).
- En `combine`, la normalización por capa (R5) evita que la escala de los pesos estructurales domine sobre la similitud. `layer_weights` cumple el papel del α de EVA o SA-Cluster.
- En `reweight` no se normaliza: la partición que maximiza Q es invariante a reescalar globalmente los pesos.

### 7.6 `en.node_table`

`node_table(G, attributes=None) -> pd.DataFrame`: índice = `list(G.nodes)`, columnas = unión de las claves de los atributos (o las pedidas), NaN donde falte. Nunca muta G. **[DECISIÓN]** Un atributo pedido que no tiene ningún nodo → `KeyError` con los disponibles (casi siempre es un error de tipeo).

### 7.7 `en.Multiplex`

```python
class Multiplex(MutableMapping[str, nx.Graph]):
    def __init__(self, layers: Mapping[str, nx.Graph] | None = None, *,
                 nodes: Iterable[Hashable] | None = None)
    nodes: tuple[Hashable, ...]
    def __setitem__(self, name, graph)              # = add_layer(name, graph, overwrite=True)
    def add_layer(self, name: str, graph: nx.Graph, *, overwrite: bool = False,
                  missing_nodes: Literal["add", "error"] = "add",
                  extra_nodes: Literal["error", "drop"] = "error") -> None
    def aggregate(self, method: Literal["sum", "mean", "max", "count"] = "sum", *,
                  layer_weights: Mapping[str, float] | None = None,
                  normalize: Literal["mean", "sum"] | None = "mean",
                  weight: str = "weight") -> nx.Graph | nx.DiGraph
    def to_multigraph(self) -> nx.MultiGraph | nx.MultiDiGraph   # arista con atributo 'layer'
    @property
    def is_directed(self) -> bool
    def __repr__(self) -> str                       # formato de USAGE.md §5b
```

- Con `nodes` dado, el conjunto es fijo: un nodo de una capa que no está → `extra_nodes`; un nodo que falta en una capa → se agrega aislado (`missing_nodes='add'`). Sin `nodes`, el conjunto es la unión de las capas, en orden de inserción.
- Cada capa se **copia** al insertarla. Las capas pueden ser de cualquier tipo de grafo y mezclarse.
- `aggregate`: los multigrafos se colapsan; si alguna capa es dirigida, el resultado es `DiGraph` y las no dirigidas se convierten con ambas direcciones; `count` = número de capas con la arista; `mean` divide por el número de capas.
- `normalize` (R5) se aplica por capa **antes** de `layer_weights` y de agregar:
  - `'mean'` (default) divide los pesos de la capa por su peso medio de arista, de modo que cada capa tiene peso medio 1.
  - `'sum'` divide por la fuerza total, de modo que cada capa suma 1.
  - `None` deja los pesos como vienen.
  - Una capa sin aristas no se normaliza.
  - Con `method='count'`, `normalize` no aplica.
- `layer_weights` con una clave desconocida → `KeyError`.
- **[DECISIÓN]** Con `method='count'` el peso es el número de capas con la arista: no se aplican ni `normalize` ni `layer_weights`.
- `mx["x"]` con una capa inexistente → `KeyError` que lista las capas disponibles.

### 7.8 `res.explain(data)`

Devuelve un DataFrame con índice = variables, ordenado por `adjusted` descendente (R6), y columnas:

- `mutual_info_bits`: I(F; C) con estimador *plug-in* en bits. Las numéricas se discretizan con los bins Freedman–Diaconis de `histogram_entropy`. Se excluyen las filas con F faltante.
- `normalized`: I(F; C) / H(C), en [0, 1]: la fracción de la incertidumbre del cluster que explica la variable. **[DECISIÓN]**
- `adjusted`: AMI (Vinh et al. 2010), corregida por azar con la información mutua esperada bajo el modelo hipergeométrico y normalización aritmética, como el default de sklearn. Es adimensional. Corrige la ventaja de las variables con muchas categorías. Se implementa con `math.lgamma`, sin scipy ni sklearn, y se valida contra `sklearn.metrics.adjusted_mutual_info_score` en los tests.
- `top_value_by_cluster`: para cada cluster, el valor (o bin) con mayor *lift* p(v|c)/p(v), con soporte ≥ 2. Si ninguno pasa el umbral de lift (> 1.5), se muestra "—".
- Multi-etiqueta: cada etiqueta se trata como un indicador binario; se reporta la de mayor I y su nombre aparece en `top_value_by_cluster`. **[DECISIÓN]** En `top_value_by_cluster` se busca, para cada cluster, la etiqueta (de todas) con mayor lift.
- `data` puede ser la tabla original o un grafo con atributos; los nodos se alinean con `labels.index` (falta un nodo → `KeyError`).
- Documentar que `explain` describe asociación, no valida los clusters: los metadatos no son la verdad de fondo (Peel et al. 2017).

### 7.9 `enredado.information`

```python
discrete_entropy(counts, *, base=2, correction="miller_madow") -> float
histogram_entropy(values, *, bins="fd", base=2, correction="miller_madow") -> float
mutual_information(x, y, *, base=2) -> float          # x, y discretos (códigos enteros)
```

```python
adjusted_mutual_information(x, y) -> float               # AMI, adimensional (R6)
```

- `base=2` por defecto (U16). La corrección de Miller–Madow (m − 1)/(2N) está en nats, así que se divide por ln(base).
- `histogram_entropy`: elimina NaN; vacío → 0.0; Freedman–Diaconis con fallback a √n cuando IQR = 0; mínimo 1 bin.
- *Notas de método (para `docs/algorithm.md`):*
  - La entropía de un histograma depende de los bins, así que las de numéricas y categóricas no están en la misma escala. Afecta a `feature_entropy` y, por N1, a `inverse_similarity_entropy`.
  - Miller–Madow supone muestras independientes, pero los O(n²) pares de similitud no lo son (Paninski 2003).

### 7.10 Selección automática de umbral (interno, `_graphs/threshold.py`)

**Motivación (R1):** la Q cruda no es comparable entre grafos con distinta densidad. Los grafos aleatorios dispersos tienen Q alta (Guimerà et al. 2004), así que maximizar Q sobre el umbral favorece grafos fragmentados. Por eso se mide cuánto **excede** Q a la de un modelo nulo con la misma secuencia de grados.

- **Candidatos:** `candidates` cuantiles (20 por defecto) de {Sᵢⱼ : i < j}, deduplicados; o la lista que da el usuario. **[DECISIÓN]** Los cuantiles se toman en la mitad superior (q ∈ (0.5, 1)): por debajo de la mediana el grafo tiene densidad > 0.5 y el nulo de grados fijos no está definido.
- **Para cada candidato t:**
  1. G_t ← grafo por umbral t.
  2. Q_t ← modularidad de la partición que da el detector, con el **mismo** `method`, `resolution` y `random_state` que el resultado final (dirigida si corresponde).
  3. Nulo: `null_samples` grafos aleatorizados de G_t que preservan la secuencia de grados. Se generan con intercambios de aristas equivalentes a `nx.double_edge_swap` (no dirigido) y `nx.directed_edge_swap` (dirigido), con ≈ 10·|E| intercambios; cada arista conserva su peso. **[DECISIÓN]** Es una reimplementación vectorizada (`randomize`), porque networkx tardaba segundos por nulo en grafos densos; como máximo hace 10 intentos por intercambio pedido, y si no alcanza, el nulo no está definido. Un candidato con densidad > 0.5 se descarta sin intentarlo. Q_nulo(t) es la media de la modularidad del mismo detector sobre esos grafos.
  4. ΔQ_t = Q_t − Q_nulo(t).
- **Criterio:** máximo ΔQ; en caso de empate, el umbral **más bajo**.
- **`null_samples=0`:** se desactiva el nulo y se usa Q cruda (comportamiento del prototipo, documentado como no recomendado). En `scan`, `null_mean` y `null_std` quedan NaN y `delta_q` = `modularity`.
- **Casos degenerados:**
  - Un candidato sin aristas aparece en `scan` con NaN y se descarta.
  - Si G_t no admite intercambios (grafo completo o demasiado pequeño), Q_nulo = NaN y el candidato se descarta. **[DECISIÓN]** Se registra en el logger `"enredado"` (nivel INFO) en lugar de un `UserWarning`: con la rejilla por defecto, el candidato más disperso suele ser demasiado pequeño, y un aviso en cada llamada sería ruido.
  - Si ningún candidato es válido → `ThresholdSelectionError`.
- **Semillas:** las de los nulos se derivan de `random_state`, así que el resultado es reproducible.
- **Costo:** `candidates × (1 + null_samples)` ejecuciones del detector, 220 por defecto. Entra en el objetivo de §11 para n = 5 000, a verificar en el benchmark.
- **`res.scan`** tiene las columnas `threshold, n_edges, n_components, n_isolated, n_communities, modularity, null_mean, null_std, delta_q`.
- *Nota de método (guía de usuario):* el nulo corrige el sesgo de densidad, pero no el límite de resolución ni la degeneración de Q. `scan` expone componentes y aislados para que el usuario lo inspeccione. Para v0.2 se evalúa como alternativa la validación cruzada con la map equation (Neuman et al. 2022).

### 7.11 Comunidades (interno, `_community/`)

| `method` | networkx | Dirigido nativo | Estocástico |
|---|---|---|---|
| `leiden` (default, R2) | `community.leiden_communities(..., metric="modularity")` | Sí | Sí |
| `louvain` | `community.louvain_communities` | Sí | Sí |
| `greedy_modularity` | `community.greedy_modularity_communities` | Sí | No |
| `label_propagation` | `community.asyn_lpa_communities` | No¹ | Sí |

Verificado en local (RESEARCH §3.2):
- `leiden_communities` existe desde networkx 3.5, pero con DiGraph lanza `NotImplemented` hasta la 3.6. Funciona dirigido desde la **3.7** (R7).
- En 3.7 su métrica por defecto es **CPM**, así que enredado debe pasar siempre `metric="modularity"` para que `resolution` y `modularity` signifiquen lo mismo en todos los backends.

¹ `asyn_lpa_communities` corre sobre un DiGraph, pero propaga sólo por los sucesores, lo cual no es un algoritmo dirigido bien fundado. enredado lo declara como no dirigido y aplica la política U4.

- `register_backend(name, fn, *, supports_directed)` es interno en v0.1; se hará público cuando entren Leiden e Infomap (v0.2).
- La partición siempre cubre todos los nodos; los aislados son singletons.

### 7.12 `enredado.sklearn.EntropyGowerClustering`

- `__init__(**params)` acepta los mismos parámetros planos que `en.cluster` (excepto `data`/`similarity`/`distance`/`nodes`), los guarda sin validarlos y los expone en `get_params()`/`set_params()`.
- `fit(X)` llama a `en.cluster(X, **params)`, guarda `result_` y `labels_` (ndarray) y devuelve `self`. `fit_predict(X)`. Los atributos antes de `fit` → `NotFittedError`.
- No importa sklearn; la compatibilidad se prueba con `sklearn.base.clone` en los tests.
- Nombre de la clase: `EntropyGowerClustering` (R9). El módulo `enredado.sklearn` cambia de nombre junto con el paquete ([ABIERTA Q1]).

### 7.13 `enredado.viz` (extra `[viz]`)

`plot_multiplex_3d(mx, *, layout=nx.spring_layout, ax=None, seed=None) -> Axes`, portado de `LayeredNetworkGraph`. No dibuja en `__init__`; marca las capas dirigidas; si falta matplotlib → `ImportError` con `uv add "enredado[viz]"`.

### 7.14 `en.datasets` (U20)

Datos **sintéticos** de bibliotecas ficticias con grupos plantados. Sirven para que los ejemplos de `USAGE.md` y del README se puedan ejecutar, para los tests y para demostraciones.

```python
def load_libraries(*, return_truth: bool = False) -> pd.DataFrame | tuple[pd.DataFrame, pd.Series]
def load_library_loans() -> nx.DiGraph
def load_library_agreements() -> nx.MultiGraph
def make_libraries(n_samples: int = 48, *, n_clusters: int = 4, missing_rate: float = 0.05,
                   n_noise_features: int = 0, random_state=None
                   ) -> tuple[pd.DataFrame, pd.Series]
```

**Tabla (`load_libraries`)**: 48 filas, índice `id` = `B01`…`B48`, 4 grupos plantados.

| Columna | Tipo | Papel en los datos | Para qué sirve en los ejemplos |
|---|---|---|---|
| `municipio` | categorical, unas 10 categorías | **Ruido**: independiente del grupo | Mostrar que `explain.adjusted` corrige la MI cruda (USAGE Paso 6) |
| `usuarios_mes` | numeric, con ~5 % de NaN | Informativa (media distinta por grupo) | Gower por pares con faltantes |
| `tipo` | categorical (`publica`, `comunitaria`, `escolar`, `universitaria`) | Informativa | — |
| `servicios` | multilabel, del conjunto {`internet`, `prestamo`, `talleres`, `sala_infantil`, `archivo`, `wifi`} | Informativa (probabilidades por grupo); incluye algunos `[]` | Distinguir `[]` (válido) de NaN (faltante) |

- `return_truth=True` devuelve también `truth`: una `pd.Series` (`name="true_cluster"`, índice = `id`).
- **[DECISIÓN]** Los nombres de columnas y los valores van en español (identidad del ejemplo, coherente con `USAGE.md`). Los identificadores de la API siguen en inglés (glosario de `AGENTS.md`). Q4 lo confirma: la versión en inglés de la documentación de usuario usa los mismos datos, sin traducir columnas ni valores.

**Grafos**: los mismos 48 nodos, más densos dentro de cada grupo plantado (SBM).
- `load_library_loans()` → `nx.DiGraph`, `weight` entero de 1 a 50 (número de préstamos), con asimetría i→j ≠ j→i.
- `load_library_agreements()` → `nx.MultiGraph`, aristas con `kind` ∈ {`convenio`, `proyecto`} y `weight` ≥ 1; algunas parejas tienen aristas paralelas (USAGE Paso 2).

**`make_libraries`**: el mismo esquema de columnas para cualquier `n_samples` y `n_clusters`.
- `n_noise_features` agrega columnas `ruido_1…ruido_k` de tipos mezclados, independientes del grupo.
- `missing_rate` controla los NaN en todas las columnas salvo `servicios`, donde una fracción se vuelve NaN y otra `[]`.
- Siempre devuelve `(df, truth)`.
- Lo usan `tests/conftest.py` y los tests de SBM. El benchmark de ponderación (§12.6) tiene su propio generador, porque necesita controlar tipo × informativa/ruido por separado.

**Almacenamiento**:
- Los `load_*` leen CSV incluidos en `datasets/data/` con `importlib.resources`; **no** regeneran los datos al importar, porque numpy no garantiza que el flujo de números aleatorios sea idéntico entre versiones.
  - En `libraries.csv`, `servicios` se serializa como `internet;prestamo`: `[]` se escribe literal y la celda vacía es NaN.
  - `library_loans.csv` tiene las columnas `source,target,weight`; `library_agreements.csv`, `source,target,kind,weight`.
- Los CSV se generan con `scripts/generate_datasets.py` (que llama a `_generate.py` con semilla fija) y se versionan en el repositorio. Regenerarlos es manual y deliberado.
- Los datos son ficticios. Los municipios son nombres reales, pero las bibliotecas y sus valores no existen. La licencia es la del paquete (BSD-3).

**Tests**: esquema y tipos de cada columna; `[]` frente a NaN al cargar; 48 nodos en los tres conjuntos; `loans` dirigido y con pesos enteros; aristas paralelas en `agreements`; los CSV están dentro de la wheel; `make_libraries` es reproducible con la misma semilla; `en.cluster(df)` recupera `truth` con ARI ≥ 0.9 sobre `make_libraries(n_samples=300)`.

## 8. Ejemplos canónicos

Los ejemplos de `USAGE.md` son la referencia. Cada sección de ese documento tiene un test espejo en `tests/usage/` (§12.5).

## 9. Soporte de tipos de grafo

| Entrada | Comunidades | Modularidad | `Multiplex.aggregate` |
|---|---|---|---|
| `Graph` | directo | no dirigida | directo |
| `DiGraph` | `directed='native'`: backend dirigido, o `UnsupportedGraphError` con sugerencias (U4). `'symmetrize'`: `Graph` con w(i,j) + w(j,i). `'error'`: siempre lanza. | dirigida (Leicht–Newman) en `native` | resultado `DiGraph` |
| `MultiGraph` | colapsa a `Graph` sumando pesos | no dirigida | colapsa |
| `MultiDiGraph` | colapsa a `DiGraph`, luego como `DiGraph` | según política | colapsa |
| sin atributo `weight` | peso 1 | — | peso 1 |
| peso negativo | `ValueError` | — | `ValueError` |
| 0 nodos | `ValueError` | — | — |
| sin aristas | todos singletons, modularidad 0 (documentar si networkx no la define) | — | — |
| auto-bucles | se conservan | — | se conservan |

El colapso y la simetrización viven sólo en `_graphs/utils.py`.

## 10. Errores

```
EnredError(Exception)
├── ValidationError(EnredError, ValueError)
│   ├── FeatureTypeError
│   └── MissingDataError
├── UnsupportedGraphError(EnredError, TypeError)
├── ThresholdSelectionError(EnredError, RuntimeError)
└── NotFittedError(EnredError, AttributeError)
MissingDataWarning(UserWarning)
```

- Una entrada ambigua o un parámetro que no aplica → `TypeError` estándar.
- Los mensajes siguen el formato de `USAGE.md`: qué pasó, el valor recibido y **las opciones concretas para resolverlo**. Los textos de los ejemplos de `USAGE.md` se testean literalmente (la primera línea) o por fragmentos clave.
- Se valida en el borde público; lo privado asume entradas válidas.

## 11. Rendimiento

- **Memoria O(n²):** Gower acumula el numerador Σwδs y el denominador Σwδ variable por variable. Las estrategias de similitud hacen dos pasadas (entropía por variable → descartar → acumular con pesos).
- `dtype=np.float32` opcional.
- Vectorización: numéricas por *broadcasting*; categóricas con `pd.factorize` + comparación; multi-etiqueta con una matriz binaria B (n×L) e intersecciones `B @ B.T`.
- Objetivo (máquina de desarrollo): n = 5 000, p = 20, `en.cluster(df)` con `threshold='auto'` (incluido el nulo, R1) < 120 s y < 2 GB de pico. **[ABIERTA Q12] No se cumple:** con los defaults, n = 200 tarda ~150 s, y el 77 % del tiempo es Leiden de networkx (Python puro) en las 220 corridas del escaneo. La memoria está bien. Mediciones y opciones en `benchmarks/performance/REPORT.md`. Benchmark con `@pytest.mark.slow`. Si no se cumple, primero se reduce `null_samples` o los candidatos del nulo (p. ej. calcularlo sólo para los 5 mejores Q), antes de cambiar la API.
- Fuera de `_similarity/gower.py` no se asume una matriz densa, para permitir kNN disperso en v0.2.

## 12. Tests

Herramientas: `pytest`, `pytest-cov`, `hypothesis`, `scikit-learn` (sólo dev: ARI, `clone`).

```
tests/
├── conftest.py                    # fixtures sobre en.datasets (make_libraries), SBM no dirigido y dirigido, grafo con atributos
├── information/                   # entropy, mutual
├── similarity/                    # types, kernels, weighting, gower, conversion
├── graphs/                        # construction, threshold, attributes, utils
├── community/                     # backends, partition
├── test_api_dispatch.py           # en.cluster: despacho, ambigüedad, parámetros no aplicables
├── test_result.py                 # Clustering: labels, repr, annotate, explain
├── test_multiplex.py
├── test_sklearn.py
├── datasets/                      # §7.14
├── usage/                         # un archivo por paso de USAGE.md (0–7)
├── regression/test_prototype_parity.py
├── viz/                           # se salta sin matplotlib
└── test_architecture.py
```

### 12.1 Unitarios

- Entropía: uniforme de *k* → log₂ k (+ MM exacta en bits); un solo valor → 0; vacío → 0; NaN ignorados. Información mutua: X = Y → H(X); variables independientes → ≈ 0.
- Gower: ejemplo de 4×3 calculado a mano, con y sin faltantes; un par sin variables comparables → NaN + advertencia.
- Multi-etiqueta: `{a,b}` vs `{b,c}` → coseno 0.5, Jaccard 1/3; `[]` vs `[]` → 1; `None` excluido.
- Ponderación: una variable constante tiene peso 0; los pesos explícitos ganan; claves desconocidas, todos los pesos 0 y `*_normalized` → error.
- `to_similarity`: valores conocidos para los tres modos; un callable fuera de [0, 1] → error.
- `en.graph`: aislados presentes; aristas no crecientes con el umbral; kNN da out-degree k; mutual ⊆ knn; NaN sin arista; `threshold` + `knn` → error.
- `how`: `reweight` sólo tiene aristas de G; `replace` = `cluster(node_table)`; `combine` = cluster de la multiplex equivalente.
- Umbral con nulo (R1):
  - los grafos aleatorizados preservan la secuencia de grados (in y out en el caso dirigido);
  - `delta_q = modularity − null_mean`;
  - `null_samples=0` reproduce el criterio de Q cruda;
  - un grafo completo produce la advertencia y el descarte;
  - con un grafo disperso aleatorio (Erdős–Rényi) como entrada, ΔQ ≈ 0 aunque Q cruda sea alta.
- Leiden: siempre se llama con `metric="modularity"` (mock del backend); las comunidades devueltas son conexas (test sobre SBM).
- `aggregate(normalize=...)`: dos capas idénticas con escalas ×1 y ×1000 contribuyen por igual con `'mean'`; con `None` domina la de ×1000.
- `explain.adjusted` coincide con `sklearn.metrics.adjusted_mutual_info_score` (`np.allclose`); `mutual_info_bits` coincide con `mutual_info_score / ln 2`.

### 12.2 Matriz de tipos de grafo

Parametrizada: {Graph, DiGraph, MultiGraph, MultiDiGraph} × {leiden, louvain, greedy_modularity, label_propagation} × {native, symmetrize, error}. Verifica la tabla de §9, la cobertura total de nodos y que la entrada no cambia.

### 12.3 Propiedades (hypothesis)

Sobre DataFrames mixtos generados (n ∈ [2, 30], con NaN): las propiedades de §7.3; la entrada nunca se muta (`df.equals(copia)`, `nx.utils.graphs_equal`); las etiquetas cubren todos los nodos y son canónicas (los tamaños no crecen con la etiqueta).

### 12.4 Integración y calidad

- **SBM con atributos** (3 bloques): `en.cluster(df)` con ARI ≥ 0.9 (semilla fija); variante dirigida con `knn`; `en.cluster(G)` sobre la estructura del SBM con ARI ≥ 0.9.
- **Reproducibilidad:** misma semilla → `labels.equals`.
- **sklearn:** `clone`, `get_params`/`set_params` ida y vuelta.
- **Paridad con el prototipo:** sin faltantes y con `multilabel_metric='cosine'`, Gower con `uniform` y `feature_entropy` coincide con `sandbox/multiplex_network.py` (`np.allclose`, con las entropías convertidas a nats para comparar). `similarity_entropy` difiere por D7, y eso se documenta. D1–D11 tienen cada uno un test. **[DECISIÓN]** El prototipo falla con listas de más de una etiqueta o vacías (`isnull(lista)`, D3) y con pandas 3 (`applymap`, D13), así que la paridad usa listas de una sola etiqueta y esos fallos quedan como tests de regresión.
- **Arquitectura:** en un proceso limpio, `import enredado` no carga matplotlib ni sklearn; `enredado.multiplex` no carga `enredado._similarity`; `enredado.information` no carga pandas ni networkx; `enredado.graph` es una función, no un módulo. **[DECISIÓN]** Importar un subpaquete ejecuta `enredado/__init__`, que carga toda la biblioteca, así que las reglas de `information` y `multiplex` se verifican sobre el grafo de imports transitivo (estático); sólo `import enredado` se verifica en un proceso limpio.
- **Privacidad** (`tests/test_privacy.py`, regla 9 de `AGENTS.md`): recorre los archivos versionados (`git ls-files`; si no hay git, el árbol menos lo ignorado) y falla si encuentra:
  - rutas absolutas de usuario (`C:\Users\`, `/home/`, `/Users/`);
  - direcciones de correo fuera de una lista blanca vacía por defecto;
  - archivos `.env`;
  - CSV, XLSX, Parquet o JSON de datos fuera de `src/enredado/datasets/data/`;
  - palabras de conexión a bases (`neo4j://`, `bolt://`, `password=`).

  Complementa a gitleaks en pre-commit (§13.1), que busca credenciales. **[DECISIÓN]** `AGENTS.md`, `docs/SPEC.md` y el propio test quedan exceptuados sólo de los patrones de rutas y de conexión, porque los citan para definir la regla. La excepción va en una lista explícita dentro del test, no en un comodín.

### 12.5 Espejo de `USAGE.md` y decisiones U1–U20

`tests/usage/` reproduce cada bloque de código de `USAGE.md` (**[DECISIÓN]** agrupados en `test_step0_1_2.py`, `test_step3_4.py` y `test_step5_6_7.py`, con una función por paso) con `en.datasets` y verifica tipos, formas, nombres de atributos y textos de error. Cada decisión U1–U20 queda cubierta por al menos un test, referenciado en un comentario `# U<n>`.

### 12.6 Benchmark de ponderación (F2, decide Q2 y N1)

Es un script reproducible en `benchmarks/weighting/` (no forma parte de la suite rápida). Los resultados van en `benchmarks/weighting/REPORT.md`, y la decisión que producen se registra como R10 en §3.1 (y se cierra Q2 en §15).

- **Datos sintéticos:** k clusters plantados; variables mixtas, algunas **informativas** (dependen del cluster) y otras de **ruido**, en todas las combinaciones de tipo (numérica / categórica / multi-etiqueta × informativa / ruido); varios n y proporciones de NaN.
- **Estrategias comparadas:**
  - `uniform`;
  - `inverse_similarity_entropy` con el estimador actual (histograma FD + MM);
  - `inverse_similarity_entropy` con el estimador homogéneo de Dash & Liu;
  - `feature_entropy`;
  - pesos de D'Orazio 2024, como referencia externa en R, si es viable; si no, se documenta.
- **Métricas:**
  - ARI de `en.cluster` frente a los clusters plantados;
  - **sesgo por tipo**: peso medio que recibe una variable de ruido según su tipo, que idealmente es igual entre tipos;
  - peso informativas / peso ruido.
- **Regla de decisión:** el default es la estrategia con mejor ARI mediano **sin** sesgo por tipo significativo. Si `inverse_similarity_entropy` muestra sesgo con el estimador actual pero no con el homogéneo, se adopta el homogéneo.

### 12.7 Umbrales

Cobertura ≥ 90 % global y ≥ 95 % en `_similarity`, `_community` y `_api.py`. `@pytest.mark.slow` excluido por defecto y ejecutado en CI nocturno.

## 13. Proyecto y herramientas

### 13.1 Repositorio

```
enredado/
├── pyproject.toml
├── uv.lock
├── README.md                  # en inglés, traducción de README.es.md
├── README.es.md               # se deriva de docs/USAGE.md
├── CHANGELOG.md
├── LICENSE                    # BSD-3-Clause (R4), "Copyright (c) 2026, The enredado developers"
├── .python-version
├── .gitattributes             # finales de línea LF
├── .gitignore                 # __pycache__, .venv, .env, data/ y salidas locales
├── .pre-commit-config.yaml    # ruff, ruff-format, mypy, gitleaks (privacidad, AGENTS regla 9)
├── .github/workflows/ci.yml
├── docs/
│   ├── SPEC.md                # diseño: sólo español
│   ├── RESEARCH.md
│   ├── ROADMAP.md
│   ├── USAGE.md               # usuario: el español manda
│   ├── USAGE.en.md            # traducción al inglés, se actualiza en el mismo cambio
│   ├── algorithm.md           # descripción formal; cita a Dash & Liu, D'Orazio y van de Velden (R9)
│   └── algorithm.en.md
├── AGENTS.md                  # reglas: la documentación dirige al código
├── benchmarks/weighting/      # §12.6; resultados en REPORT.md
├── benchmarks/performance/   # §11; resultados en REPORT.md
├── mkdocs.yml                 # sitio de documentación de usuario (es + en), grupo docs
├── scripts/generate_datasets.py   # regenera los CSV de en.datasets (§7.14)
├── src/enredado/...
├── tests/...
├── examples/
└── sandbox/                   # prototipo congelado, excluido del build
```

### 13.2 `pyproject.toml` (base)

```toml
[project]
name = "enredado"
version = "0.1.0.dev0"
description = "Machine learning on graphs with information theory"
readme = "README.md"
license = "BSD-3-Clause"
license-files = ["LICENSE"]
authors = [{ name = "The enredado developers" }]   # sin correos personales (AGENTS regla 9)
requires-python = ">=3.12"                 # lo impone networkx 3.7 (R7)
dependencies = [
    "numpy>=1.26",
    "pandas>=2.1",
    "networkx>=3.7",                       # Leiden dirigido (R2, R7)
]

[project.optional-dependencies]
viz = ["matplotlib>=3.8"]
# v0.2: infomap = ["infomap>=2.16"]   # GPL-3.0+, opcional e importado de forma diferida (R4)

[dependency-groups]
dev = [
    "pytest>=8",
    "pytest-cov>=5",
    "hypothesis>=6.100",
    "scikit-learn>=1.4",
    "ruff>=0.6",
    "mypy>=1.10",
    "pandas-stubs",
    "pre-commit>=3.7",
]

[build-system]
requires = ["uv_build>=0.8,<0.12"]
build-backend = "uv_build"

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra --strict-markers --cov=enredado --cov-report=term-missing -m 'not slow'"
markers = ["slow: benchmarks y casos grandes"]

[tool.ruff]
line-length = 100
target-version = "py312"
[tool.ruff.lint]
select = ["E", "F", "W", "I", "B", "UP", "N", "NPY", "PD", "SIM", "RUF", "D"]
[tool.ruff.lint.pydocstyle]
convention = "numpy"

[tool.mypy]
strict = true
packages = ["enredado"]
```

### 13.3 Comandos

```bash
uv sync
uv run pytest
uv run pytest -m slow
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv build
```

### 13.4 CI

Matriz {ubuntu, windows} × Python {3.12, 3.13, 3.14} con `astral-sh/setup-uv`: `uv sync --locked`, ruff, mypy, pytest. networkx 3.7 excluye Python 3.14.1, así que hay que fijar un parche distinto. Un job con `uv sync --resolution lowest-direct` valida las versiones mínimas (networkx 3.7, matriz de §12.2).

## 14. Plan de implementación

| Fase | Entregable | Depende de |
|---|---|---|
| F0 | Esqueleto `uv`, CI, `exceptions.py`, `_validation.py`, `test_architecture.py` | — |
| F1 | `information` (entropía, información mutua) | F0 |
| F2 | `_similarity` + `en.similarity` + paridad con el prototipo + **benchmark de ponderación (§12.6) que cierra Q2** | F1 |
| F3 | `_graphs` (construction, utils, attributes) + `_community` + `en.graph` + `en.node_table` + matriz §12.2 | F0 |
| F4 | `Clustering` + `en.cluster` (tabla, grafo, matrices) + umbral auto + `explain` + `tests/usage` pasos 1–4, 6, 7 | F2, F3 |
| F5 | `Multiplex` + `how=` + `tests/usage` paso 5 | F4 |
| F6 | `enredado.sklearn`, `viz`, README (es + en) desde `USAGE.md`, `USAGE.en.md`, `docs/algorithm.md` (es + en), release 0.1.0 | F4, F5 |

F2 y F3 pueden avanzar en paralelo.

## 15. Preguntas abiertas

| # | Pregunta | Bloquea | Cómo se cierra |
|---|---|---|---|
| Q1 | **Nombre definitivo de la biblioteca** (paquete, import y alias). `enredado` es el nombre de trabajo (antes `enred`) y con él se construye desde F0. | Publicación (F6) | Decisión del PO. Candidatos: `enredado`, `madeja`, `renyi`, `entropx`, todos libres en PyPI (`enredado` verificado el 2026-11-30). |
| Q2 | ¿Con qué estimador de entropía se calcula el default `inverse_similarity_entropy` para que no sesgue por tipo (N1)? | Siguiente iteración | El PO decidió mantener el default (R10). Queda abierto rediseñar el estimador; se evalúa con `benchmarks/weighting/run.py`. |
| Q12 | Rendimiento de `threshold='auto'`: el objetivo de §11 no se cumple (n = 200 ≈ 150 s). ¿Bajar defaults (`candidates`, `null_samples`), escaneo en dos etapas, backend Leiden acelerado opcional, `knn` por defecto para n grande o reescribir el objetivo? | — | **El PO decidió dejarla abierta (2026-12-01):** es una limitación conocida de la 0.1; no se cambian los defaults. Opciones en `benchmarks/performance/REPORT.md`. |

Cerradas:
- **Con la simulación:** Q5 (scipy: la supra-adyacencia pasa a v0.2), Q7 (sin `impute`/`neutral`) y Q8 (grafo atribuido → `how=`).
- **Con el benchmark (R10, decisiones del PO del 2026-12-01):** se mantiene el default `inverse_similarity_entropy` (el estimador sigue abierto en Q2); Q10 → `similarity_entropy` se mantiene como experimental; Q11 → no se submuestrean pares en v0.1.
- **Con la investigación (§3.1):** nombre de la clase → `EntropyGowerClustering`, sin la sigla EGC (R9); Q3 → BSD-3-Clause (R4); Q4 → inglés en código, docstrings y errores; documentos de diseño sólo en español; documentación de usuario (README, USAGE, `algorithm.md`, sitio) en español e inglés, donde manda el español (confirmada por el PO el 2026-11-30); Q6 → Jaccard (R3); Q9 → normalizar por capa con `normalize='mean'` (R5).

## 16. Criterios de aceptación v0.1

**[DECISIÓN del PO, 2026-12-01]** Los criterios se separan en dos: la 0.1 local (implementación, cerrada) y la publicación (Fase P del ROADMAP), que depende del remoto de GitHub, de Q1 y de Q12.

### v0.1 local

- [x] Benchmark de ponderación ejecutado; `REPORT.md` escrito; decisión registrada como R10 en §3.1 (se mantiene el default; el estimador queda abierto en Q2).
- [x] Las decisiones R1–R9 tienen tests o artefactos referenciados.
- [x] `docs/algorithm.md` cita los antecedentes (Dash & Liu, D'Orazio, van de Velden).
- [x] Cobertura ≥ 90 %; ruff y mypy estricto limpios. (96 %.)
- [x] Todos los bloques de `USAGE.md` tienen un test espejo que pasa.
- [x] Las decisiones U1–U20 y los defectos D1–D11 tienen tests referenciados.
- [x] Los cuatro tipos de grafo pasan la matriz de §12.2.
- [x] Las reglas de dependencia de §5.2 se verifican en `test_architecture.py`.
- [x] Paridad numérica con el prototipo (§12.4).
- [x] `uv build` produce una wheel que se instala e importa en un entorno limpio.
- [x] README, `USAGE` y `algorithm` en español e inglés (Q4), con la versión en inglés al día respecto de la española.
- [x] `tests/test_privacy.py` y gitleaks en verde (AGENTS regla 9).
- [x] Uso en Windows / Python 3.12 en verde (`uv run pytest`).
- [x] SBM: ARI ≥ 0.9 en grafo y dirigido; en tabla con `feature_entropy`. Con el default `inverse_similarity_entropy` no se alcanza: el PO lo mantiene (R10) y se revisa con el rediseño del estimador (Q2, v0.2); el caso queda como `xfail` estricto.

### Publicación (Fase P)
- [ ] `uv sync && uv run pytest` en verde en la CI: Windows y Linux, Python 3.12–3.14.
- [ ] Nombre definitivo decidido (Q1) y aplicado en el código y los documentos.
- [ ] Rendimiento de §11 (Q12) resuelto o con el objetivo reescrito.
- [ ] Documentación publicada.
- [ ] Publicado en PyPI.
