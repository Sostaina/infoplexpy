# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/) (before 1.0, breaking changes bump the minor).

## [0.1.0] - 2026-12-01

### Added
- `ipx.cluster`: one entry point for tables, networkx graphs (the four types), similarity or
  distance matrices, graphs with node attributes (`how='reweight' | 'combine' | 'replace'`)
  and `ipx.Multiplex`. Parameters that do not apply to the input raise `TypeError`.
- `ipx.similarity`: Gower similarity for mixed data (numeric, categorical, multilabel) with
  pairwise handling of missing values and entropy-based feature weights, in bits.
- `ipx.graph`: threshold, kNN and mutual kNN graphs; distance → similarity conversions.
- Automatic threshold by modularity excess over a degree-preserving null model (`res.scan`).
- Community detection with Leiden (modularity), Louvain, greedy modularity and label
  propagation, with an explicit policy for directed graphs.
- `Clustering` result: canonical labels, `annotate`, `explain` (mutual information and AMI).
- `ipx.Multiplex`: dict-like container of layers with `aggregate` (per-layer normalization)
  and `to_multigraph`.
- `infoplex.information`: entropy (Miller–Madow) and mutual information in bits, AMI.
- `ipx.datasets`: synthetic libraries data (`load_libraries`, `load_library_loans`,
  `load_library_agreements`, `make_libraries`).
- `infoplex.sklearn.EntropyGowerClustering`, compatible with scikit-learn without importing it.
- `infoplex.viz.plot_multiplex_3d` (extra `[viz]`).
- Project skeleton: `uv` build, BSD-3-Clause license, error hierarchy, CI, privacy checks.

### Known issues
- The default `weighting='inverse_similarity_entropy'` is provisional and performs poorly
  on the weighting benchmark (open question Q2).
- `threshold='auto'` is slow for large inputs (open question Q12); use `knn=`.
