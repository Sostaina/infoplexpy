# Benchmark de rendimiento — `ipx.cluster` (SPEC §11)

> Script: `benchmarks/performance/run.py`. Fecha: 2026-11-30. Máquina de desarrollo (Windows 11, Python 3.12, networkx 3.7).
> Los tiempos incluyen `tracemalloc`, que los infla ~2×. Sirven para ver la escala, no como cifra absoluta.

## Resultado

`make_libraries(n, n_noise_features=16)`: p = 20 columnas mixtas.

| n | default (`candidates=20`, `null_samples=10`) | `candidates=10`, `null_samples=3` | `knn=10` |
|---|---|---|---|
| 50 | 22.2 s | 3.7 s | 0.1 s |
| 100 | 49.8 s | 8.0 s | 0.2 s |
| 200 | 151.2 s | 28.1 s | 0.4 s |

Memoria pico: < 30 MiB en todos los casos. La memoria no es el problema.

**Objetivo de la SPEC §11 (n = 5 000 en < 120 s): no se cumple, y está órdenes de magnitud por encima.** Con el umbral automático por defecto, el tiempo crece aproximadamente como n².

## Dónde se va el tiempo

Perfil con n = 120 (`cProfile`), 47 s en total:

| Componente | Tiempo | Cuántas veces |
|---|---|---|
| `networkx.community.leiden_communities` (Python puro) | 36 s (77 %) | 220 = 20 candidatos × (1 + 10 nulos) |
| Intercambio de aristas del nulo (`randomize`, ya vectorizado) | 8 s (17 %) | 200 |
| Resto (similitud, grafos, modularidad) | 3 s | — |

La similitud de Gower no pesa: 0.03 s con n = 300.

## Qué ya se hizo (dentro de la SPEC)

- **Intercambio de aristas propio y vectorizado.** `double_edge_swap` de networkx tardaba ~5 s por nulo en grafos densos, por los intentos rechazados. El nuevo tarda 0.07 s.
- **Candidatos en la mitad superior de la distribución de similitudes.** Por debajo de la mediana, la densidad supera 0.5 y el nulo con grados fijos no está definido. Antes, la mitad de los candidatos se desperdiciaba.

## Opciones para el PO ([ABIERTA Q12])

1. **Bajar los defaults** a `candidates=10` y `null_samples=3`: unas 5× más rápido. Hay que revisar si la estimación de ΔQ sigue siendo estable con 3 nulos.
2. **Escaneo en dos etapas:** una rejilla gruesa y luego un refinamiento alrededor del mejor ΔQ.
3. **Leiden acelerado como extra opcional**, por ejemplo un backend en Rust con licencia permisiva. Hay que investigar las licencias y registrarlo en RESEARCH antes de decidir; no se verificó.
4. **Default `knn` para n grande**, por ejemplo n > 2 000, en lugar de `threshold='auto'`. Es 100× más rápido, pero cambia la API (U10) y el criterio de R1.
5. **Reescribir el objetivo de §11**, por ejemplo n = 1 000 en < 120 s con los defaults, y n = 5 000 sólo con `knn`.

Hasta que el PO decida, los defaults no cambian.
