# AGENTS.md

Instrucciones para cualquier agente (humano o IA) que trabaje en este repositorio.

## El proyecto

Biblioteca de Python de **machine learning sobre grafos con teoría de la información**, construida sobre networkx y pandas. Primer algoritmo: clustering por similitud de Gower ponderada por entropía.

- **Nombre:** `InfoplexPy` es el nombre del proyecto (`pip install infoplexpy`, `import infoplex as ipx`). Decidido por el PO (Q1).
- **Estado:** en implementación (ver el avance en `docs/ROADMAP.md`). `sandbox/` contiene el prototipo original.
- **Gestor:** `uv`. **Python:** ≥ 3.12. **Licencia:** BSD-3-Clause, titular "The InfoplexPy developers".
- **Git:** se trabaja en la rama `dev`; `main` es la rama por defecto. Remoto: `github.com/Sostaina/infoplexpy` (público).

## La documentación es el artefacto principal

En este proyecto la documentación **no acompaña al código: lo dirige**. El código implementa lo que dicen los documentos; si algo no está documentado, no se implementa.

| Documento | Responde | Manda sobre |
|---|---|---|
| [`docs/SPEC.md`](docs/SPEC.md) | ¿Por qué y para quién (§1–2)? ¿Cómo funciona exactamente? | Alcance, metas, contratos, comportamiento, errores, arquitectura, tests |
| [`docs/USAGE.md`](docs/USAGE.md) | ¿Cómo se usa? | **La API pública.** Si la SPEC la contradice, manda USAGE |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | ¿Dónde vamos? ¿Qué falta? | Estado y orden de trabajo |
| [`docs/RESEARCH.md`](docs/RESEARCH.md) | ¿Qué dice la evidencia? | Justificación de las decisiones R* |

**El registro de decisiones vive en la SPEC**, no en un documento aparte: §3 (U*, de la simulación de uso), §3.1 (R*, de la investigación y los benchmarks), §4 (D*, defectos del prototipo) y §15 (preguntas abiertas y cerradas). Los resultados de los benchmarks van en el `REPORT.md` de cada carpeta de `benchmarks/`, y la decisión que producen se registra como R* en la SPEC §3.1.

### Reglas

1. **Primero el documento, después el código.**
   - Un cambio en la API pública empieza en `USAGE.md`.
   - Un cambio de comportamiento empieza en `SPEC.md`.
   - Un cambio de alcance empieza en `SPEC.md` §2.
2. **Toda tarea sale del ROADMAP.** Si un trabajo no está en `ROADMAP.md`, primero se agrega como tarea.
3. **Marcar al terminar.** La casilla `- [ ]` → `- [x]` se marca **en el mismo cambio** que completa la tarea, no después.
4. **Toda decisión tiene un ID y queda registrada.**
   - Los prefijos son U (API/uso), R (investigación), D (defecto del prototipo) y `[DECISIÓN]` (diseño interno).
   - Las preguntas sin resolver van como `[ABIERTA Qn]` en la SPEC §15 y como casilla en ROADMAP "Decisiones pendientes".
5. **No decidir en silencio.**
   - Si al implementar aparece una ambigüedad que los documentos no resuelven, se detiene y se pregunta al PO.
   - Si la ambigüedad es menor, se toma la decisión, se marca `[DECISIÓN]` en la SPEC y se avisa.
6. **Coherencia.** Al cambiar un documento, revisar que los demás no queden contradiciéndolo (referencias §, IDs, defaults, ejemplos).
7. **Los tests referencian los documentos.**
   - Cada bloque de `USAGE.md` tiene un test espejo en `tests/usage/`.
   - Cada decisión U*, R* y D* tiene al menos un test con un comentario `# U<n>` / `# R<n>` / `# D<n>`.
8. **Evidencia, no memoria.** Las afirmaciones sobre papers o librerías van en `RESEARCH.md` con su marca de verificación ([V], [C], [NV]). No se inventan citas.
9. **Nada privado en el repositorio (regla dura, sin excepciones).**
   - **No se versiona:**
     - datos reales de personas, organizaciones o clientes, ni siquiera una muestra o una versión "anonimizada" a mano;
     - esquemas, consultas o nombres de campos de bases de datos ajenas al proyecto;
     - credenciales, tokens, archivos `.env`;
     - rutas locales de la máquina (`C:\Users\…`, `/home/…`);
     - correos o nombres de personas, salvo los autores citados en `RESEARCH.md` y los nombres que el PO haya autorizado.
   - Los datos de ejemplo son **sólo sintéticos** (`ipx.datasets`). Los experimentos con datos reales se corren fuera del repositorio; al repositorio entran sólo resultados agregados (métricas), sin identificadores.
   - **Verificación obligatoria antes de cada commit:**
     - revisar el diff completo (`git diff --cached`) buscando lo anterior;
     - desde F0, además: `uv run pre-commit run --all-files` (incluye gitleaks) y `uv run pytest tests/test_privacy.py` (SPEC §12.4).
   - Si aparece algo privado, no se commitea. Si ya está en el historial, se avisa al PO: reescribir el historial es decisión suya.

## Flujo de trabajo

1. Tomar **una** tarea de `ROADMAP.md` cuyas dependencias estén hechas.
2. Leer las secciones de la SPEC que la tarea referencia (y USAGE si toca la API).
3. Implementar código + tests.
4. Correr la verificación completa (abajo).
5. Marcar la tarea en el ROADMAP y actualizar los documentos afectados.
6. Revisión independiente: correctitud, tests, coherencia entre documentos y código, y privacidad (regla 9).
7. Un commit por tarea en `dev`, con la verificación en verde.

Si hay agentes especializados, el trabajo se reparte así: quien mantiene los documentos no escribe código, quien implementa no edita los documentos de diseño (salvo marcar su tarea), y quien revisa no edita.

## Comandos

```bash
uv sync                                         # entorno + dependencias de desarrollo
uv run pytest                                   # tests rápidos
uv run pytest -m slow                           # benchmarks y casos grandes
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv build
uv run pre-commit run --all-files                # ruff, mypy, gitleaks y privacidad (regla 9)
uv run --group docs mkdocs build                # sitio de documentación de usuario
```

## Convenciones de código

Resumen; el detalle está en la SPEC.

- Layout `src/`. La API pública son funciones en la raíz (`ipx.cluster`, `ipx.similarity`, `ipx.graph`, `ipx.node_table`) más `Clustering`, `Multiplex` y el módulo `ipx.datasets`. Los subpaquetes internos llevan `_` (SPEC §5.1).
- Respetar las reglas de dependencia de la SPEC §5.2; `tests/test_architecture.py` las verifica.
- Nunca mutar las entradas del usuario. Nunca usar `print` (usar el logger `"infoplex"`).
- Los errores dicen qué pasó, qué valor llegó y **cómo resolverlo** (formato de `USAGE.md`).
- Entropía e información en **bits**.
- Idioma (Q4, cerrada):
  - **Código** (identificadores, docstrings estilo NumPy, mensajes de error, logs): inglés.
  - **Documentos de diseño** (`AGENTS.md`, `SPEC.md`, `ROADMAP.md`, `RESEARCH.md`): sólo español.
  - **Documentación de usuario** (README, `USAGE.md`, `algorithm.md`, sitio de docs): español e inglés. **Manda el español**; la versión en inglés es una traducción que se actualiza en el mismo cambio (SPEC §13.1).
- Tipado estricto (mypy `strict`); cobertura ≥ 90 %.
- Sin dependencias GPL o AGPL obligatorias; las GPL sólo como extras opcionales con import diferido.
- `sandbox/` está **congelado**: es la referencia de los tests de paridad. No se modifica ni se importa desde `src/`.

## Glosario (documentos en español → código en inglés)

Usar siempre el término de la derecha en identificadores, parámetros, docstrings y mensajes de error. Si hace falta un término nuevo, se agrega aquí antes de usarlo.

| Español (docs) | Código (inglés) | Notas |
|---|---|---|
| similitud | `similarity` | Valores en [0, 1]; mayor = más parecido |
| distancia | `distance` | ≥ 0; se convierte con `to_similarity` |
| peso (de arista) | `weight` | Atributo de arista; en grafos de InfoplexPy es una similitud |
| peso (de variable) | `weights` / `weighting` | `weights` = valores explícitos; `weighting` = estrategia |
| variable / columna | `feature` / `column` | `feature` en la API (`feature_types`), `column` al hablar del DataFrame |
| tipo de variable | `FeatureType` | `numeric`, `categorical`, `multilabel` |
| multi-etiqueta | `multilabel` | Una sola palabra, sin guion |
| faltante | `missing` | Sólo NaN/None; `[]` **no** es faltante |
| umbral | `threshold` | |
| vecinos más cercanos | `knn` | `mutual` para kNN mutuo |
| grafo | `graph` | |
| nodo / arista | `node` / `edge` | |
| dirigido | `directed` | |
| capa | `layer` | En `Multiplex` |
| agregar (capas) | `aggregate` | |
| normalizar | `normalize` | |
| comunidad / cluster | `community` / `cluster` | `community` para el atributo de nodo y el detector; `cluster` para la función y el resultado (`Clustering`) |
| etiqueta (de cluster) | `labels` | No confundir con las etiquetas de una variable multi-etiqueta |
| detector / método de comunidades | `method` | `leiden`, `louvain`, … |
| métrica de similitud | `metric` | `gower`, … |
| modelo nulo | `null` | `null_samples`, `null_mean` |
| barrido (de umbrales) | `scan` | |
| entropía | `entropy` | Siempre en bits; sufijo `_bits` cuando se reporta |
| información mutua | `mutual_info` | `adjusted` = AMI |
| resolución | `resolution` | Parámetro de modularidad |
| semilla | `random_state` | |
| explicar | `explain` | |
| datos de ejemplo | `datasets` | `load_*` = datos fijos incluidos; `make_*` = generador |

## Sesión de trabajo autónomo

Cuando el PO no está presente, se aplican todas las reglas anteriores y además estas:

1. **Orden.** Se avanza por el ROADMAP en orden de fases (F0 → F1 → F2 ∥ F3 → F4 → F5 → F6), tomando sólo tareas con las dependencias hechas.
2. **Bloqueos.** "Detenerse y preguntar" (regla 5) se convierte en:
   - registrar la ambigüedad como `[ABIERTA Qn]` en la SPEC §15 y como casilla en ROADMAP "Decisiones pendientes";
   - dejar la tarea sin marcar y seguir con otra independiente.

   Las ambigüedades menores se resuelven con `[DECISIÓN]` y se agregan a la lista "Para revisar por el PO" del ROADMAP.
3. **Lo que sólo decide el PO.** El agente no cierra estas preguntas aunque tenga el resultado:
   - Q2, Q10 y Q11: el agente corre el benchmark, escribe el `REPORT.md` y propone el R10 como `[PROPUESTA]`, pero no cambia los defaults;
   - el remoto de GitHub.
4. **Prohibido en autonomía:**
   - `git push`, agregar remotos, reescribir el historial, publicar en PyPI;
   - modificar `sandbox/`;
   - traer datos reales (regla 9);
   - cambiar la API pública sin pasar primero por `USAGE.md`.
5. **Verificación.** Cada commit pasa la verificación completa (§ Comandos) y la de privacidad (regla 9). Si un test no se puede poner en verde, la tarea queda sin marcar y el problema se anota en el ROADMAP.
6. **Cierre de la sesión.** El último mensaje resume:
   - las tareas cerradas (con sus commits);
   - las `[DECISIÓN]` nuevas;
   - las preguntas abiertas nuevas;
   - lo que quedó en rojo o sin hacer.

## Herramientas prohibidas

- **Nunca usar Claude Artifacts** (ni Claude Docs ni ningún documento o página alojada en claude.ai) para nada de este proyecto. Todo documento, artículo o informe se escribe como archivo en el repositorio (Markdown en `docs/` o donde corresponda).

## Commits y pull requests

- Rama de trabajo: `dev`. Mensajes en español que describen el cambio y la tarea del ROADMAP que cierran.
- **Sin marcas de IA:** ni trailers `Co-Authored-By` de asistentes, ni footers "Generated with …", ni enlaces de sesión.
