# Investigación — papers y librerías relacionadas con `InfoplexPy`

> Fecha: 2026-11-30. Insumo para cerrar las preguntas abiertas de [`SPEC.md` §15](SPEC.md#15-preguntas-abiertas).
> Marcas de verificación: **[V]** confirmado en esta investigación (búsqueda web / PyPI / GitHub / código fuente); **[C]** clásico citado con DOI conocido, no re-verificado en esta sesión; **[NV]** no verificado — revisar antes de citar formalmente.

---

## 1. Resumen ejecutivo

1. **Novedad.** La idea central —usar la entropía de la distribución de similitudes por pares para valorar variables (baja entropía = más estructura)— **ya existe**: Dash & Liu (1997, 2000, 2002), para *seleccionar* variables. Lo que no aparece publicado es la combinación concreta: **entropía inversa como peso continuo dentro de Gower mixto** (numérico + categórico + multi-etiqueta) → grafo → comunidades. Hay que posicionarlo como *extensión de Dash & Liu a pesos en Gower mixto* y citarlos.
2. **Riesgo metodológico propio.** En variables categóricas la similitud es 0/1 (histograma de 2 bins), así que su entropía no es comparable con la de una numérica. `1/H` puede reintroducir el sesgo por tipo de variable que la literatura reciente critica en Gower (van de Velden et al. 2024; D'Orazio 2021, 2024).
3. **Umbral por máxima modularidad.** No encontré respaldo formal. Hay problemas documentados: Q es alta en grafos dispersos aleatorios, el paisaje de Q es degenerado y existe el límite de resolución. La literatura prefiere kNN como construcción por defecto.
4. **Hueco real en el ecosistema.** No hay Gower en scikit-learn (los PRs se cerraron sin fusionar). El paquete `gower` no aplica δᵢⱼₖ con NaN, no tiene multi-etiqueta ni pesos automáticos. Ninguna librería hace tabla → similitud → grafo → comunidades, y ninguna explica comunidades con información mutua sobre los atributos.
5. **Licencias.** El núcleo del ecosistema es BSD-3 (networkx, sklearn, scipy). Leiden e Infomap externos son GPL. **networkx 3.7 ya trae Leiden en Python puro, con licencia BSD**.
6. **Nombre.** `enred` (el primer nombre de trabajo) y `enredado` (el actual, verificado el 2026-11-30) están libres en PyPI. `egc` está ocupado. El PO eligió **InfoplexPy** el 2026-12-01 (`infoplexpy` e `infoplex`, libres en PyPI ese día).

---

## 2. Papers

### A. Gower y extensiones

| Ref | Por qué importa |
|---|---|
| [V] Gower (1971). "A General Coefficient of Similarity and Some of Its Properties". *Biometrics* 27(4):857–871. doi:10.2307/2528823 | Base. Los pesos wₖ ya están en la definición original. |
| [V] Podani (1999). *Taxon* 48:331–340 | Extensión a variables ordinales. Es la referencia si `InfoplexPy` soporta ordinales (v0.2). |
| [V] Kaufman & Rousseeuw (1990). *Finding Groups in Data*. Wiley. doi:10.1002/9780470316801 | `daisy`/PAM, ordinales por rango. |
| [V] Hennig & Liao (2013). *JRSS C* 62(3):309–369. doi:10.1111/j.1467-9876.2012.01066.x | Escalar tipos de variable para que contribuyan de forma comparable. |
| [V] D'Orazio (2021). arXiv:2101.02481 | Sin pesos, Gower desbalancea las contribuciones según el tipo. |
| [V] D'Orazio (2024). arXiv:2401.17041 | **Competidor directo**: pesos de Gower automáticos que igualan contribuciones. |
| [V] van de Velden, Iodice D'Enza, Markos & Cavicchia (2024). arXiv:2411.00429 | **Referencia a superar**: Gower y otros sesgan según el tipo y la escala. Proponen una distancia "insesgada" (paquete R `manydist`). |
| [V] Foss, Markatou, Ray & Heching (2016). *Mach. Learn.* doi:10.1007/s10994-016-5575-7 | KAMILA: equilibra continuas y categóricas. |
| [V] Liu et al. (2024). *BMC Med Res Methodol* 24:305. doi:10.1186/s12874-024-02427-8 | Gower modificado y ponderado, con pesos por NMI promedio (redundancia, no entropía de similitudes). |

### B. Ponderación por entropía

| Ref | Por qué importa |
|---|---|
| [V] Dash, Liu & Yao (1997). "Dimensionality reduction of unsupervised data". *ICTAI*, 532–539. doi:10.1109/TAI.1997.632300 | Origen de la medida de entropía de similitudes. |
| [V] Dash & Liu (2000). "Feature Selection for Clustering". *PAKDD*, LNCS 1805, 110–121. doi:10.1007/3-540-45571-X_13 | **Antecedente directo.** Sᵢⱼ = exp(−α·Dᵢⱼ), E = −Σ[S log S + (1−S) log(1−S)]; entropía baja ⇒ estructura de clusters ⇒ variable útil. *Fórmula [NV]: no se pudo leer en las fuentes primarias (2000 ni 1997, ambas de pago); sólo en fuentes secundarias.* |
| [V] Dash, Choi, Scheuermann & Liu (2002). "Feature selection for clustering – a filter solution". *ICDM*, 115–122. doi:10.1109/ICDM.2002.1183893 | Versión de filtro, independiente del algoritmo. |
| [V] Khan, Mishra & Mohanty (2023). "An entropy-based weighted dissimilarity metric for numerical data clustering using the distribution of intra feature differences". *Knowledge-Based Systems* 280:110967. doi:10.1016/j.knosys.2023.110967 | Pondera por la entropía de la distribución de diferencias por pares. **Muy cercano**, pero sólo para numéricas. Datos bibliográficos verificados; el método no se leyó en el texto completo. |
| [V] Kustiyahningsih et al. (2026). *MethodsX* 17:104170. doi:10.1016/j.mex.2026.104170 | Gower + EWM clásico (w ∝ 1 − H(variable)). "Gower ponderado por entropía de la variable" ya se usa en la práctica. |
| [V] Que, Jiang, Yang & An (2021). "A Similarity Measurement with Entropy-Based Weighting for Clustering Mixed Numerical and Categorical Datasets". *Algorithms* 14(6):184. doi:10.3390/a14060184 | Pondera por entropía en datos mixtos discretizados. |
| [V] Huang, Ng, Rong & Li (2005). *TPAMI* 27(5). doi:10.1109/TPAMI.2005.95 · Jing, Ng & Huang (2007). *TKDE* 19(8). doi:10.1109/TKDE.2007.1048 | W-k-means / EWKM. **Ojo:** ahí la entropía regulariza los pesos, no mide los datos. **No** son antecedentes directos. |
| [V] Paninski (2003). *Neural Computation* 15(6):1191–1253. doi:10.1162/089976603321780272 | Miller–Madow falla cuando el número de bins es comparable a n. Además, los O(n²) pares no son independientes. |

### C. Similitud de conjuntos (multi-etiqueta)

| Ref | Por qué importa |
|---|---|
| [V] Choi, Cha & Tappert (2010). *J. Systemics, Cybernetics and Informatics* 8(1):43–48 | Jaccard, Dice y Ochiai (coseno) son de la misma familia: ignoran los ceros compartidos. |
| [V] Hamers et al. (1989). *IP&M* 25:315–318 | El coseno da ≈ 2× Jaccard en casos típicos y casi el mismo orden. |
| [V] Leydesdorff (2008). *JASIST* 59(1):77–85. doi:10.1002/asi.20732 | Recomienda Jaccard: sólo usa intersección y unión. |
| [V] van Eck & Waltman (2009). *JASIST* 60(8):1635–1651. doi:10.1002/asi.21075 | Si las etiquetas llevan frecuencia, prefieren *association strength*. |

### D. Construcción del grafo y selección de umbral

| Ref | Por qué importa |
|---|---|
| [V] von Luxburg (2007). "A tutorial on spectral clustering". *Stat. Comput.* 17(4):395–416. doi:10.1007/s11222-007-9033-z | El grafo por umbral (ε) se comporta mal con densidades heterogéneas. **Recomienda kNN por defecto.** |
| [V] Maier, Hein & von Luxburg (2009). *TCS* 410(19). doi:10.1016/j.tcs.2009.01.009 | k debe ser relativamente grande. kNN mutuo y simétrico difieren sobre todo para el cluster principal. |
| [V] Neuman, Jonsson, Calatayud & Rosvall (2022/23). *Appl. Netw. Sci.* doi:10.1007/s41109-022-00516-5 | **Alternativa sólida**: elegir el umbral por validación cruzada con la *map equation*, no por máxima Q. |
| [V] Musmeci et al. arXiv:1311.1924 | En matrices densas de similitud, la modularidad estándar da soluciones triviales. |
| [V] Guimerà, Sales-Pardo & Amaral (2004). *PRE* 70:025101. doi:10.1103/PhysRevE.70.025101 | Los grafos aleatorios dispersos tienen Q alta. Un umbral alto puede inflar Q sin estructura real. |
| [V] Fortunato & Barthélemy (2007). *PNAS* 104(1):36–41. doi:10.1073/pnas.0605965104 | Límite de resolución. |
| [V] Good, de Montjoye & Clauset (2010). *PRE* 81(4):046106. doi:10.1103/PhysRevE.81.046106 | El paisaje de Q es degenerado. |

### E. Modularidad y detección de comunidades

| Ref | Por qué importa |
|---|---|
| [V] Leicht & Newman (2008). *PRL* 100:118703. doi:10.1103/PhysRevLett.100.118703 | Modularidad dirigida. Es la que usa networkx; tiene críticas (LinkRank). |
| [V] Dugué & Perez (2015). hal-01231784 · *Physica A* 603 (2022) | Louvain dirigido. Es la ganancia que implementa networkx. |
| [V] Blondel, Guillaume, Lambiotte & Lefebvre (2008). *J. Stat. Mech.* P10008. doi:10.1088/1742-5468/2008/10/P10008 | Louvain. |
| [V] Traag, Waltman & van Eck (2019). *Sci. Rep.* 9:5233. doi:10.1038/s41598-019-41695-z | **Louvain puede dar comunidades desconectadas**, Leiden no. |
| [V] Rosvall & Bergstrom (2008). *PNAS* 105(4):1118–1123. doi:10.1073/pnas.0706851105 | Infomap: teoría de la información y dirigido nativo. |
| [V] Reichardt & Bornholdt (2006). *PRE* 74(1):016110. doi:10.1103/PhysRevE.74.016110 | Parámetro de resolución γ. |

### F. Grafos atribuidos (estructura + atributos)

| Ref | Por qué importa |
|---|---|
| [V] Bothorel, Cruz, Magnani & Micenková (2015). *Network Science* 3(3):408–444. doi:10.1017/nws.2015.9 | Survey. Las familias de métodos coinciden con nuestro `how=`: re-ponderar aristas (≈ `reweight`, y mencionan multiplicar pesos), combinación lineal con α (≈ `combine`) y otras. Sobre normalización dicen poco. |
| [V] Zhou, Cheng & Yu (2009). *PVLDB* 2(1):718–729. doi:10.14778/1687627.1687709 | SA-Cluster: aprende la contribución de los atributos frente a la estructura. |
| [V] Yang, McAuley & Leskovec (2013). *ICDM*. doi:10.1109/ICDM.2013.167 | CESNA: modelo generativo; la escala queda dentro de la verosimilitud. |
| [V] Combe et al. (2015). *IDA*, LNCS. doi:10.1007/978-3-319-24465-5_16 | I-Louvain: suma dos modularidades, así que comparten escala por construcción. |
| [V] Citraro & Rossetti (2020). *Appl. Netw. Sci.* 5:55. doi:10.1007/s41109-020-00302-1 | EVA: α·Q + (1−α)·pureza. Está en cdlib. |
| [V] Peel, Larremore & Clauset (2017). *Sci. Adv.* 3(5):e1602548. doi:10.1126/sciadv.1602548 | Los metadatos **no** son la verdad de fondo. Es una advertencia para `explain`. |

### G. Multiplex

| Ref | Por qué importa |
|---|---|
| [V] Kivelä et al. (2014). *J. Complex Netw.* 2(3):203–271. doi:10.1093/comnet/cnu016 | Terminología. |
| [V] Mucha et al. (2010). *Science* 328(5980):876–878. doi:10.1126/science.1184819 | Modularidad *multislice* con un modelo nulo por capa. Evita el problema de escalas al agregar. |
| [V] De Domenico, Nicosia, Arenas & Latora (2015). *Nat. Commun.* 6:6864. doi:10.1038/ncomms7864 | Qué capas agregar, usando la entropía de von Neumann. Es un candidato de teoría de la información para v0.2. |
| [V] Taylor, Shai, Stanley & Mucha (2016). *PRL* 116:228301 | Agregar puede mejorar la detectabilidad; **el método de agregación y la escala cambian el resultado**. |

### H. Información para comparar y explicar clusters

| Ref | Por qué importa |
|---|---|
| [V] Strehl & Ghosh (2002). *JMLR* 3:583–617 (sin DOI) | NMI. |
| [V] Meilă (2007). *J. Multivar. Anal.* 98(5):873–895. doi:10.1016/j.jmva.2006.11.013 | Variación de información: es una métrica verdadera. |
| [V] Vinh, Epps & Bailey (2010). *JMLR* 11:2837–2854 | **AMI**: la MI cruda favorece variables con muchas categorías. Corregirla por azar es importante en `explain`. |

---

## 3. Librerías

### 3.1 Tabla resumen

| Librería | Qué hace | API | Dirigido / atributos | Licencia | Actividad | Relevancia |
|---|---|---|---|---|---|---|
| `gower` | Matriz de Gower | funcional `gower_matrix(X, weight=, cat_features=)` | — | MIT | 0.1.2, 2022 | **Alta**: lo que superamos |
| sklearn | — | PRs #16834 y #9555 cerrados; issue #5884 abierto | — | BSD-3 | — | Hueco que cubrimos |
| `kmodes` | k-prototypes | estimador | — | MIT | 0.12.2, 2022 | Baseline |
| `scikit-learn-extra` | KMedoids precomputado | estimador | — | BSD-3 | 0.3.0, 2023 | Baseline |
| `hdbscan` / `sklearn HDBSCAN` | Densidad, `metric="precomputed"` | estimador | — | BSD-3 | activa | Baseline |
| `prince` | FAMD | estimador | — | MIT | 0.23.1, 2026 | Baseline |
| **networkx.community** | Louvain, **Leiden**, greedy, LPA, modularidad | funcional → `list[set]` | ver §3.2 | BSD-3 | 3.7, 2026-09 | **Base** |
| `python-louvain` | Louvain | funcional → dict | sólo no dirigido | BSD-3 | estancada (2022) | Baja |
| **cdlib** | Más de 40 algoritmos + evaluación | funcional → `NodeClustering` | `eva`/`ilouvain` sólo no dirigidos | BSD-2 **pero exige igraph (GPL)** | 0.4.1, 2026 | **Alta**: convenciones |
| `igraph` / `leidenalg` | Motor C / Leiden (+ multiplex) | OO / funcional | sí | GPL-2 / GPL-3 | activas | Media (sólo opcional) |
| **`infomap`** | Map equation | `infomap.run(G)` → `Result` inmutable; `find_communities` → `list[set]` | sí | GPL-3.0+ | 2.16.1, 2026-11 | Alta (opcional v0.2) |
| `graspologic` | Leiden en Rust | funcional | Leiden sólo no dirigido | MIT | 3.4.4, 2025 | Media |
| `pymnet` / `multinetx` | Multicapa | OO | — | GPL-3 | 2024 / 2018 | Sólo conceptos |
| `py3plex` | Multicapa con DSL | DSL | [NV] | MIT | 2026-11 | Media |
| `uunet` | Port de multinet (R) | funcional | [NV] | Apache-2.0 | 2024 | Baja |
| `sklearn kneighbors_graph` | Grafo kNN, `metric="precomputed"` | funcional → CSR | asimétrico | BSD-3 | — | Alta (reutilizable) |
| `pynndescent` | kNN aproximado | OO | — | BSD-2 | 0.7.0, 2026 | v0.3 (escala) |
| `scipy.stats.entropy` | Entropía con `base=` | funcional | — | BSD-3 | — | Alta |
| `sklearn.metrics` MI/NMI/AMI | Información entre particiones | funcional, **en nats** | — | BSD-3 | — | Alta (convertir a bits) |
| `dit` | Información discreta, PID | OO | — | BSD-3 | 2.4, 2026 | Opcional futuro |
| `pyitlib` | Estimadores discretos | funcional | — | MIT | 0.3.1, 2025 | Media |
| `infomeasure` | Medidas de información | funcional | — | **AGPL-3** | 2026 | **Evitar** |

### 3.2 networkx: comunidades y tipos de grafo

Verificado ejecutando código en local (3.2.1 y 3.7) y leyendo el código fuente (tag 3.7):

| Función | DiGraph | MultiGraph | MultiDiGraph | Nota |
|---|---|---|---|---|
| `louvain_communities` | ✅ dirigida | ✅ | ✅ | Ganancia de Dugué–Perez |
| `greedy_modularity_communities` | ✅ dirigida | ✅ | ✅ | La documentación no lo dice, pero el código lo maneja |
| `leiden_communities` (3.7) | ✅ | ✅ (suma pesos) | ✅ | **La métrica por defecto es CPM, no modularidad**: hay que pasar `metric="modularity"`. [V] Las notas de 3.5 lo agregan sólo como algoritmo de backend (PR #7743); la implementación de networkx llega en 3.7 (PR #8509). |
| `asyn_lpa_communities` | ⚠️ corre | ✅ | ⚠️ corre | En dirigidos sólo usa sucesores (`G[node]`): semántica dudosa |
| `label_propagation_communities` | ❌ | ✅ | ❌ | `NetworkXNotImplemented` |
| `fast_label_propagation_communities` | ✅ | [NV] | [NV] | Dirigido explícito |
| `modularity` | ✅ Leicht–Newman | ✅ | ✅ | — |
| `map_equation` | — | — | — | Sólo en `main` (¿3.8?), **sólo mide**, no detecta [NV] |

### 3.3 Lo que hace única a `InfoplexPy`

1. Gower **con δᵢⱼₖ correcto**, multi-etiqueta y **pesos por entropía de similitudes**, con salida etiquetada. No existe en PyPI ni en sklearn.
2. Tubería completa tabla → similitud → grafo → comunidades sobre networkx. Las demás librerías cubren sólo un tramo.
3. Grafos atribuidos **y dirigidos** con `how=`. cdlib (`eva`/`ilouvain`) sólo cubre no dirigidos y un criterio fijo.
4. `Multiplex` tipo dict sobre networkx con licencia permisiva (pymnet y multinetx son GPL).
5. `explain`: comunidades explicadas en bits sobre los atributos originales. Ninguna librería revisada lo hace.

### 3.4 Convenciones a imitar

- **cdlib `NodeClustering`**: resultado con `communities`, `method_name`, `method_parameters`, `to_node_community_map()` y `to_json()`. Para v0.2, métodos de comparación (`nmi`, `ami`, `vi`, `ari`) en el resultado.
- **infomap**: resultado inmutable y entrada polimórfica, como nuestro `ipx.cluster`.
- **networkx**: `weight=`, `resolution=`, salida `list[set]`.
- **sklearn**: `metric="precomputed"`, `labels_`.
- **Bits explícitos**: sklearn calcula en nats, así que hay que dividir por ln 2. `base=` como parámetro, como `scipy.stats.entropy` y `cdlib.rmi(logbase=2)`.

---

## 4. Recomendaciones para las preguntas abiertas

| # | Pregunta | Evidencia | Recomendación |
|---|---|---|---|
| **Q1** | Nombre | `enred`, `enredado` y `entropy-gower` están libres en PyPI; `egc` está **ocupado** (benchmark de clustering de grafos). El antecedente es Dash & Liu. | Nombre de trabajo `enredado` (el PO lo cambió desde `enred` el 2026-11-30); el definitivo sigue abierto (SPEC §15). Evitar "EGC" como sigla pública. Clase `EntropyGowerClustering`; en la documentación, *entropy-weighted Gower clustering*, citando a Dash & Liu. |
| **Q2** | Default de `weighting` | `inverse_similarity_entropy` tiene la lógica de Dash & Liu (baja entropía ⇒ estructura). `similarity_entropy` (w = H) **la contradice** y no tiene respaldo. Hay riesgo de sesgo categórica-vs-numérica (histogramas de 2 bins frente a muchos). | Default **provisional** `inverse_similarity_entropy`, **condicionado a un benchmark en F2** contra `uniform`, D'Orazio 2024 y `manydist`, con datos sintéticos donde se conoce qué variables tienen estructura. Mantener `similarity_entropy` marcado como experimental o eliminarlo. Ver N1. |
| **Q3** | Licencia | El núcleo del ecosistema es BSD-3. Las dependencias GPL sólo pueden ir como *extras* importados de forma perezosa. | **BSD-3-Clause.** Leiden por networkx (BSD). Infomap y leidenalg como extras opcionales, con nota en el README. Nunca usar `infomeasure` (AGPL) ni hacer obligatorio cdlib (arrastra igraph GPL). |
| **Q4** | Idioma | El ecosistema (networkx, sklearn, cdlib) está en inglés. | Inglés en código, docstrings y errores; docs de diseño en español. El PO lo amplió el 2026-11-30: la documentación de usuario va en español e inglés (SPEC §15). |
| **Q6** | Coseno o Jaccard | Jaccard es el estándar para conjuntos sin ponderar, es una métrica y es interpretable (Leydesdorff 2008). El coseno ordena casi igual pero da valores ≈ 2×. | **Jaccard por defecto**, coseno como opción. La paridad con el prototipo se prueba pasando `multilabel_metric="cosine"` explícitamente (ya previsto en §12.4). |
| **Q9** | Normalizar en `combine` | Sumar capas con escalas distintas cambia el resultado (Taylor et al. 2016). Los métodos sólidos lo evitan por construcción (I-Louvain, CESNA, multislice). En `reweight`, Q es invariante a la escala global de w. | **Sí**: normalizar cada capa antes de agregar (dividir por el peso medio de las aristas, o fuerza total = 1) y exponer `layer_weights` como el α de EVA. Agregar `normalize=True` también en `Multiplex.aggregate`. `reweight` no requiere normalizar. |

## 5. Hallazgos nuevos que afectan la SPEC

| # | Hallazgo | Propuesta |
|---|---|---|
| N1 | Con `inverse_similarity_entropy`, las categóricas (similitud 0/1) y las numéricas (continuas) dan entropías en escalas distintas. | Investigar en F2 un estimador homogéneo, por ejemplo la entropía binaria de Dash & Liu E = −Σ[S log S + (1−S) log(1−S)] promediada, que está definida igual para cualquier tipo. Decidir según el benchmark. |
| N2 | El umbral por máxima Q no tiene respaldo formal: Q es inflada en grafos dispersos y su paisaje es degenerado. von Luxburg recomienda kNN. | Opciones: (a) cambiar el default de `ipx.cluster` a `knn` con k ≈ √n o similar; (b) mantener `threshold='auto'` pero comparando Q contra un nulo (grafos aleatorizados con la misma secuencia de grados, ΔQ o z-score); (c) mantenerlo como está y documentar las limitaciones. |
| N3 | Louvain puede dar comunidades desconectadas. networkx 3.7 trae Leiden (BSD, dirigido), pero por defecto con CPM. | Evaluar `method="leiden"` (con `metric="modularity"`) como default. Requiere `networkx>=3.7` (versión en que entró [NV]). |
| N4 | La MI cruda favorece variables con muchas categorías (Vinh et al. 2010). | En `explain`, agregar una columna `adjusted` (AMI en bits) y ordenar por ella. |
| N5 | `asyn_lpa_communities` corre sobre DiGraph usando sólo sucesores. | Mantener `label_propagation` como "no soporta dirigidos" (política U4). |
| N6 | Miller–Madow asume muestras independientes; los O(n²) pares no lo son (Paninski 2003). | Documentarlo en `docs/algorithm.md`. Opcional: estimar la entropía sobre una submuestra de pares. |
| N7 | Hay antecedentes de la idea central. | `docs/algorithm.md` debe citar a Dash & Liu, D'Orazio y van de Velden, y posicionar la contribución. |
| N8 | Los metadatos no son la verdad de fondo (Peel et al. 2017). | En la documentación de `explain`: describe asociación, no causalidad ni validación. |

## 6. Pendiente de verificar

- La fórmula exacta de Dash & Liu (2000): sólo se vio en fuentes secundarias (las primarias son de pago). Verificado el 2026-11-30: los datos bibliográficos de 2000 y 1997, pero no la fórmula.
- La publicación de `map_equation` en networkx.
- Verificado el 2026-11-30 contra Crossref, DBLP y las notas de versión de networkx: Khan et al. (2023), *Algorithms* 2021, SA-Cluster, los clásicos antes marcados [C] y la versión de `leiden_communities`.
- La API multicapa de infomap y py3plex; el soporte dirigido de pymnet y uunet.
- Disponibilidad de `InfoplexPy` en conda-forge y marcas registradas.
