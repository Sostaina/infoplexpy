# ROADMAP — InfoplexPy

> Dónde estamos y qué falta. Cada tarea es una casilla: `- [ ]` pendiente, `- [x]` hecha.
> Las tareas apuntan a su contrato en [`SPEC.md`](SPEC.md) (§) y a sus decisiones (U*, R*, D*).
> **Regla:** al terminar una tarea se marca aquí **en el mismo cambio** que la implementa (ver [`AGENTS.md`](../AGENTS.md)).

**Estado actual:** la 0.1 local está cerrada (F0–F6) y publicada en `Sostaina/infoplexpy`. En la Fase P faltan el hosting de la documentación, Q12 y PyPI.

| Fase | Qué entrega | Estado |
|---|---|---|
| D | Documentación de definición | ✅ |
| F0 | Esqueleto del proyecto | ✅ |
| F1 | Teoría de la información | ✅ |
| F2 | Similitud + benchmark de ponderación | ✅ |
| F3 | Grafos y comunidades | ✅ |
| F4 | `ipx.cluster` y resultado | ✅ (rendimiento → Fase P, Q12) |
| F5 | Multiplex y grafos atribuidos | ✅ |
| F6 | sklearn, viz, docs y release 0.1.0 | ✅ local (publicación → Fase P) |
| P | Publicación: remoto, CI, hosting, Q12, PyPI | ⬜ espera el remoto |

F2 y F3 pueden avanzar en paralelo después de F1 y F0.

---

## Decisiones pendientes

### Resueltas por el PO (2026-11-30)
- [x] Nombre de trabajo: `enredado` (antes `enred`), alias `en`
- [x] Repositorio: `git init` local, se trabaja en la rama `dev`
- [x] Licencia BSD-3-Clause, titular "The InfoplexPy developers"
- [x] Q4: inglés en el código; documentos de diseño en español; documentación de usuario en español e inglés, donde manda el español
- [x] Sacar `sandbox/jackard_analysis.py`, que exponía el esquema de una base de datos real (AGENTS regla 9)

### Antes de publicar (Fase P)
- [ ] **Q12: rendimiento de `threshold='auto'`** (n = 200 ≈ 150 s; objetivo n = 5 000 < 120 s). El PO decidió dejarla abierta como limitación conocida de la 0.1 (2026-12-01). Opciones en `benchmarks/performance/REPORT.md`
- [x] Q1: nombre definitivo **InfoplexPy** (PO, 2026-12-01): `pip install infoplexpy`, `import infoplex as ipx`; `infoplexpy` e `infoplex` libres en PyPI
- [x] Cuenta u organización de GitHub y remoto: `Sostaina/infoplexpy`, público, ramas `main` (por defecto) y `dev` (PO, 2026-12-01)
- [x] Correo de los commits: se publica con el correo de la configuración de git, sin reescribir el historial (PO, 2026-12-01)

### Se cierran con el benchmark de F2 (decide el PO sobre el `REPORT.md`)
> Benchmark ejecutado: **propuesta R10** → default `uniform`, `similarity_entropy` sigue experimental, sin submuestreo. El default actual es el peor (ARI mediano 0.17). Ver `benchmarks/weighting/REPORT.md`.
- [x] Q2: el PO mantiene el default (R10, 2026-12-01); el rediseño del estimador pasa al backlog v0.2
- [x] Q10: `similarity_entropy` se mantiene como experimental (PO, 2026-12-01)
- [x] Q11: no se submuestrean pares en v0.1 (PO, 2026-12-01)
- [x] Experimentos con datos reales del PO: no por ahora (PO, 2026-12-01). Si aparecen, se agregan como tarea nueva y se corren fuera del repositorio (AGENTS regla 9)

### Para revisar por el PO (no bloquean; marcadas `[DECISIÓN]` en la SPEC)
> El PO pidió revisarlas una a una en otra sesión (2026-12-01). Siguen vigentes como están en la SPEC hasta entonces; no bloquean la 0.1 local.
- [ ] Un par sin variables comparables → NaN + advertencia
- [ ] Sin `impute` ni `neutral`
- [ ] `threshold='auto'` sólo en `ipx.cluster`
- [ ] En caso de empate de umbrales, se elige el más bajo
- [ ] `explain.normalized = I/H(C)`; multi-etiqueta → la etiqueta más informativa
- [ ] Subpaquetes internos con `_`
- [ ] `ipx.similarity` vive en `_api.py` (acepta grafos; `_similarity` no importa networkx)
- [ ] Firma de `WeightingStrategy`: `fn(feature, similarity, comparable) -> float`
- [ ] `res.weights` ordenado por peso descendente; `missing='raise'` salta sólo con pares sin variables comparables
- [ ] `node_table` con un atributo inexistente → `KeyError`
- [ ] `_graphs.construction` importa `_similarity.conversion` (SPEC §5.2)
- [ ] Paridad con el prototipo con listas de una sola etiqueta (el prototipo falla con listas más largas o vacías)
- [ ] Umbral automático: candidatos en la mitad superior de las similitudes; densidad > 0.5 → nulo indefinido; intercambio de aristas propio y vectorizado; descartes al logger en lugar de `UserWarning` (SPEC §7.10)
- [ ] `Clustering.summary` (líneas del `repr`) y clave alineada a 10 caracteres
- [ ] `aggregate('count')` ignora `normalize` y `layer_weights`
- [ ] `explain`: en multi-etiqueta, `top_value_by_cluster` busca la etiqueta de mayor lift entre todas
- [ ] Tests espejo de USAGE agrupados en tres archivos (una función por paso)
- [ ] Tests de arquitectura de `information` y `multiplex`: estáticos sobre el grafo de imports (SPEC §12.4)
- [ ] `test_privacy.py` exceptúa a `AGENTS.md` y `SPEC.md` de los patrones de rutas y conexión (lista explícita)

---

## Fase D — Definición

- [x] SPEC v1 a partir del prototipo (`docs/SPEC.md`)
- [x] Simulación de uso paso a paso → `docs/USAGE.md` (U1–U19)
- [x] Investigación de papers y librerías → `docs/RESEARCH.md`
- [x] Decisiones de la investigación R1–R9 en la SPEC §3.1
- [x] Verificación en local del soporte dirigido en networkx (3.2.1, 3.5–3.7)
- [x] Usuarios, metas medibles, riesgos y supuestos en SPEC §1–2 (se descartó un PRD separado: duplicaba la SPEC)
- [x] ROADMAP (este documento)
- [x] `AGENTS.md` con las reglas de documentación
- [x] Reabrir el nombre como pregunta abierta en la SPEC §15 y en la §7.12
- [x] Registro de decisiones: vive en SPEC §3, §3.1, §4 y §15 (se descartó un `docs/decisions.md` aparte porque duplicaba la SPEC)
- [x] Glosario español → inglés en `AGENTS.md`
- [x] Datos de ejemplo sintéticos `ipx.datasets` (U20): USAGE Paso 0 y SPEC §7.14
- [x] Regla de privacidad (regla 9) y reglas de sesión autónoma en `AGENTS.md`
- [x] Verificar las citas pendientes (RESEARCH §6): DOI de Khan et al. y de SA-Cluster y citas [C] verificados; la fórmula de Dash & Liu sigue [NV] (fuentes primarias de pago)

## Fase F0 — Esqueleto (SPEC §13)

- [x] `uv init --lib`, layout `src/infoplex/`, `.python-version` (3.12)
- [x] `pyproject.toml` según la SPEC §13.2 (BSD-3, `networkx>=3.7`, grupos dev, ruff, mypy, pytest)
- [x] `LICENSE` BSD-3-Clause, "Copyright (c) 2026, The InfoplexPy developers"
- [x] `exceptions.py` con la jerarquía de la SPEC §10
- [x] `_validation.py` (utilidades compartidas)
- [x] `tests/test_architecture.py` con las reglas de dependencia de la SPEC §5.2
- [x] `.gitattributes` (LF) y `.gitignore` (`__pycache__`, `.venv`, `.env`, `data/`, salidas locales)
- [x] `.pre-commit-config.yaml` (ruff, ruff-format, mypy, gitleaks)
- [x] `tests/test_privacy.py` según la SPEC §12.4 (AGENTS regla 9)
- [x] CI de GitHub Actions: {ubuntu, windows} × {3.12, 3.13, 3.14} + job `lowest-direct` + gitleaks + build (escrita; corre cuando exista el remoto)
- [x] `CHANGELOG.md` inicial
- [x] `sandbox/` excluido del build

## Fase F1 — Teoría de la información (SPEC §7.9)

- [x] `discrete_entropy` (bits, Miller–Madow convertida a la base)
- [x] `histogram_entropy` (FD, fallback √n, NaN, vacío)
- [x] `mutual_information` (bits)
- [x] `adjusted_mutual_information` (AMI con `math.lgamma`, R6)
- [x] Tests: valores conocidos, paridad con sklearn (MI / ln 2, AMI)
- [x] `infoplex.information` no importa pandas ni networkx (test de arquitectura)

## Fase F2 — Similitud (SPEC §7.3, §7.14, §12.6)

- [x] `datasets/_generate.py`: `make_libraries` (esquema de la SPEC §7.14, grupos plantados, `[]` frente a NaN) y generadores de los grafos (SBM dirigido y multigrafo)
- [x] `scripts/generate_datasets.py` y los CSV versionados en `datasets/data/`
- [x] `load_libraries` (`return_truth`), `load_library_loans`, `load_library_agreements` con `importlib.resources`
- [x] Tests de `datasets` (esquema, `[]` frente a NaN, tipos de grafo, CSV dentro de la wheel)

- [x] `types.py`: `FeatureType` e inferencia (incluido `FeatureTypeError`)
- [x] `kernels.py`: numérico (recorte, rango 0), categórico, multi-etiqueta Jaccard (default, R3) y coseno
- [x] `weighting.py`: `uniform`, `feature_entropy`, `similarity_entropy` (experimental), `inverse_similarity_entropy`, callable; errores de `*_normalized` (D6)
- [x] `gower.py`: acumulación O(n²) en dos pasadas (D8), δᵢⱼₖ por pares (D2), NaN + `MissingDataWarning`
- [x] `conversion.py`: `to_similarity` (`linear`, `inverse`, `gaussian` con `sigma='median'`, callable) (U7)
- [x] `ipx.similarity(df | G, attributes=, metric=)` → DataFrame etiquetado con `attrs["infoplex"]` (U9)
- [x] Tests de propiedades (hypothesis) de la SPEC §7.3
- [x] Tests de regresión D1, D2, D3, D5, D6, D7, D13
- [x] Paridad con el prototipo (`multilabel_metric="cosine"`, sin NaN) (SPEC §12.4)
- [x] **Benchmark de ponderación** `benchmarks/weighting/` (SPEC §12.6). **[DECISIÓN]** Se ejecutó después de F4, porque mide el ARI de `ipx.cluster`
  - [x] Generador sintético: clusters plantados, variables informativas y de ruido de cada tipo, NaN
  - [x] Estimador homogéneo de Dash & Liu como alternativa (N1): anula las categóricas, no se adopta
  - [x] Comparación con D'Orazio 2024 / `manydist` (si es viable; si no, documentarlo): no fue viable en la sesión (R sin `manydist`); documentado en el REPORT
  - [x] Ejecutar, escribir `benchmarks/weighting/REPORT.md` y registrar R10 en la SPEC §3.1 como `[PROPUESTA]`
  - [x] **El PO decide R10** (2026-12-01): se mantiene `inverse_similarity_entropy`; Q2 pasa a ser el rediseño del estimador (v0.2); Q10 → `similarity_entropy` sigue experimental; Q11 → sin submuestreo en v0.1
  - [x] Actualizar los defaults en la SPEC, USAGE y el código según el resultado (sin cambios: el PO mantiene el default)

## Fase F3 — Grafos y comunidades (SPEC §7.4, §7.6, §7.11, §9)

- [x] `_graphs/utils.py`: detección de tipo, colapso de multigrafos, simetrización (suma)
- [x] `ipx.graph(similarity= | distance=, threshold= | knn=, mutual=, symmetrize=)`: todos los nodos (D4), NaN sin arista, `weight` + `distance`
- [x] `ipx.node_table(G, attributes=)`
- [x] `_community/backends.py`: `leiden` (con `metric="modularity"`, R2), `louvain`, `greedy_modularity`, `label_propagation`
- [x] Política `directed='native' | 'symmetrize' | 'error'` con errores accionables (U4)
- [x] `_community/partition.py`: etiquetas canónicas (U18)
- [x] Test de la matriz de tipos de grafo × métodos × políticas (SPEC §12.2)
- [x] Test: Leiden devuelve comunidades conexas (SBM)

## Fase F4 — `ipx.cluster` y resultado (SPEC §7.1, §7.2, §7.8, §7.10)

- [x] `_graphs/threshold.py`: candidatos por cuantiles, nulo por intercambio de aristas, ΔQ, desempate, `scan` (R1, D9)
- [x] `Clustering`: atributos, `n_clusters`, `annotate`, `repr` con aviso de `random_state` (U1, U5, U17)
- [x] `res.explain(data)`: `mutual_info_bits`, `normalized`, `adjusted`, `top_value_by_cluster` (U15, R6)
- [x] `ipx.cluster` con despacho por tipo de entrada (U3) y tabla parámetro → entradas válidas (U10)
- [x] Errores de ambigüedad: ndarray posicional (U6), DataFrame cuadrado (advertencia), `threshold` + `knn`
- [x] `distance` en las aristas sólo para similitudes construidas por InfoplexPy (U2)
- [x] `tests/usage/` pasos 0, 1, 2, 3, 4, 6 y 7
- [x] SBM: ARI ≥ 0.9 en tabla, grafo y dirigido (`knn`). En tabla, con `feature_entropy`: con el default provisional queda como `xfail` ligado a Q2

## Fase F5 — Multiplex y grafos atribuidos (SPEC §7.5, §7.7)

- [x] `Multiplex` (MutableMapping, `add_layer`, copia de capas, política de nodos) (U13, D10, D11)
- [x] `aggregate(method, layer_weights, normalize='mean')` (R5)
- [x] `to_multigraph()`
- [x] `ipx.cluster(mx, aggregate=, layer_weights=, normalize=)` (U14)
- [x] `how='reweight' | 'combine' | 'replace'` y su error sin `how` (U12)
- [x] `tests/usage/` paso 5

## Fase F6 — Release 0.1.0

- [x] `infoplex.sklearn.EntropyGowerClustering` (`get_params`/`set_params`, `clone` en los tests) (U19)
- [x] `viz.plot_multiplex_3d` (extra `[viz]`)
- [x] `README.es.md` derivado de `USAGE.md` y `README.md` (inglés) como su traducción (Q4)
- [x] `docs/USAGE.en.md`: traducción de `USAGE.md` (Q4)
- [x] `docs/algorithm.en.md`: traducción de `docs/algorithm.md` (Q4)
- [x] `docs/articulo.md`: borrador de artículo con el algoritmo y los resultados de los benchmarks
- [x] Figuras del artículo (`benchmarks/article/make_figures.py` → `docs/figures/`) y exportación a `.docx` con `md-to-docs` (plantilla `neutro`)
- [x] `docs/algorithm.md`: descripción formal y antecedentes (R9)
- [x] Herramienta de documentación: **[DECISIÓN]** mkdocs-material (MIT), `mkdocs.yml` con navegación es/en y grupo `docs`
- [x] Cobertura ≥ 90 % (96 %) y mypy estricto (SPEC §16)
- [x] `uv build` + instalación limpia (verificada en un entorno nuevo: import, `ipx.cluster` y el error de `viz` sin el extra)

## Fase P — Publicación (decisión del PO, 2026-12-01: fuera de la 0.1 local)

Arranca cuando exista el remoto de GitHub. Las decisiones que la bloquean están arriba, en "Antes de publicar".

- [x] Remoto de GitHub (`Sostaina/infoplexpy`) y correo de los commits (decisión del PO: sin cambios)
- [x] CI verde en GitHub Actions: {ubuntu, windows} × {3.12, 3.13, 3.14} + `lowest-direct` + privacidad + build (corrida 46650462130). Correcciones: **[DECISIÓN]** piso `pandas>=2.2` (2.1.0 no tiene wheels para 3.12), gitleaks como CLI (la action exige licencia en organizaciones), `setup-uv@v10.4.0`. Pendiente: los `push` no disparan la CI, sólo `workflow_dispatch` (revisar la configuración de Actions de la organización)
- [ ] Hosting de la documentación (`mkdocs.yml` listo)
- [ ] Q12: rendimiento (n = 5 000, p = 20; < 120 s, < 2 GB), hoy limitación conocida. Ver `benchmarks/performance/REPORT.md`
- [x] Q1: nombre definitivo aplicado en el código y los documentos
- [ ] Publicar en PyPI

---

## Después de v0.1 (backlog)

### v0.2
- [ ] Estimador de entropía sin sesgo por tipo para `inverse_similarity_entropy` (Q2); validarlo con `benchmarks/weighting/run.py`
- [ ] Backend `infomap` como extra GPL opcional
- [ ] `res.profile(df)`, `ipx.compare(a, b)` (NMI, VI, ARI)
- [ ] Variables ordinales (Podani 1999)
- [ ] Similitudes asimétricas (inclusión de conjuntos) → grafos dirigidos
- [ ] `similarity.transform(X, Y)`
- [ ] Selección de umbral por validación cruzada con la map equation (Neuman et al. 2022)
- [ ] `infoplex.preprocessing` (imputación), si hace falta
- [ ] Modularidad multislice y supra-adyacencia para `Multiplex`
- [ ] Reducibilidad de capas por entropía de von Neumann (De Domenico et al. 2015)

### v0.3
- [ ] Escala: kNN aproximado (`pynndescent`) y similitud dispersa para n > 20 000
