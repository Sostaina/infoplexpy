# The algorithm — *entropy-weighted Gower clustering*

> Formal description of the first algorithm of `enredado` (working name) and its background (SPEC R9).
> English translation of [algorithm.md](algorithm.md). The Spanish version is the reference; if they differ, algorithm.md wins.
> References come from [`RESEARCH.md`](RESEARCH.md) and keep their mark: [V] verified, [C] classic not re-verified, [NV] not verified.

## 1. The pipeline

```
mixed table ──► weighted Gower similarity ──► graph ──────────► communities ──► explanation in bits
             (entropy weights, pairwise δ)  (threshold or kNN)    (Leiden)    (mutual information, AMI)
```

Each stage produces a standard object (a `DataFrame` or a networkx graph), so you can enter or leave at any point (`en.similarity`, `en.graph`, `en.cluster`).

## 2. Gower similarity with mixed data

For rows *i*, *j* and features *k* = 1…p:

$$S_{ij} = \frac{\sum_k w_k\,\delta_{ijk}\,s_{ijk}}{\sum_k w_k\,\delta_{ijk}}$$

- $s_{ijk} \in [0, 1]$ is the similarity on feature *k*:
  - **numeric:** $1 - |x_{ik} - x_{jk}| / R_k$, clipped to [0, 1], where $R_k$ is the observed range (or the one given in `feature_ranges`);
  - **categorical:** 1 if the values are equal and 0 otherwise;
  - **multilabel:** Jaccard $|A \cap B| / |A \cup B|$ by default (Leydesdorff 2008 [V]; Choi et al. 2010 [V]), or Ochiai/cosine as an option. Two empty sets have similarity 1.
- $\delta_{ijk} = 0$ when the value of *i* or *j* is missing: the feature is excluded only from that pair (Gower 1971 [V]). If a pair has no comparable feature, $S_{ij}$ is NaN and produces no edge.
- $w_k \ge 0$ is the feature's weight. Gower already included weights in the original definition; the problem is how to choose them.

## 3. Entropy weights

| Strategy | $w_k$ | Comment |
|---|---|---|
| `uniform` | 1 | Classic Gower. |
| `feature_entropy` | $H(X_k)$ | Entropy of the feature itself: histogram for numeric features and frequencies for categorical and label features. |
| `similarity_entropy` | $H(\{s_{ijk}\}_{i<j})$ | **Experimental.** Rewards features whose similarity is spread out. |
| `inverse_similarity_entropy` | $1 / H(\{s_{ijk}\}_{i<j})$ (0 if H = 0) | **Provisional** default (R8, [ABIERTA Q2]). |

Entropies are computed in **bits**, over the comparable pairs *i < j* (without the diagonal and each pair only once, D7). Numeric features use a histogram with the Freedman–Diaconis rule and the Miller–Madow correction.

### Background

- **Dash & Liu** (Dash, Liu & Yao 1997 [V]; Dash & Liu 2000 [V]; Dash, Choi, Scheuermann & Liu 2002 [V]) use the entropy of the distribution of pairwise similarities to **select** features: low entropy indicates cluster structure. In their formulation, $S_{ij} = \exp(-\alpha D_{ij})$ and $E = -\sum[S \log S + (1-S)\log(1-S)]$. This formula was only confirmed in secondary sources [NV].
- `inverse_similarity_entropy` takes that idea from *selecting* to *weighting* continuously, inside a mixed Gower (numeric, categorical and multilabel). We did not find this specific combination published (RESEARCH §1). Khan, Mishra & Mohanty (2023) [V] weight with the entropy of pairwise differences, but only for numeric features.
- There are weighting methods for mixed Gower that **equalize the contributions per feature type**: Hennig & Liao (2013) [V], D'Orazio (2021, 2024) [V] and the "unbiased" distance of van de Velden, Iodice D'Enza, Markos & Cavicchia (2024) [V]. This is the baseline to beat. In practice, classic weighting by feature entropy is also used (Kustiyahningsih et al. 2026 [V]).

### Known limitations

- **Different entropy scales per type (RESEARCH N1).** Categorical similarity only takes the values 0 and 1, so its histogram has at most 2 bins and its entropy is not on the same scale as that of a numeric feature. `1/H` can bias the weights by feature type again, which is exactly what van de Velden et al. and D'Orazio criticize.
- **What the weighting benchmark found** ([`benchmarks/weighting/REPORT.md`](../benchmarks/weighting/REPORT.md)), with synthetic data with one informative feature and one noise feature per type:
  - `inverse_similarity_entropy` gives a categorical noise feature 40 % of the weight and has the worst ARI (median 0.17).
  - The Dash & Liu binary entropy is 0 for 0/1 similarities, so it cancels out all categorical features.
  - No entropy strategy distinguishes informative features from noise.
  - It was proposed (R10, pending decision) to use `uniform` as the default.
- **Non-independent pairs.** Miller–Madow assumes independent samples, but the O(n²) similarity pairs are not (Paninski 2003 [V]).
- **Dependence on bins.** The entropy of a histogram depends on the bins, so this also affects `feature_entropy`.

## 4. From similarity to graph

- **Threshold:** there is an edge when $S_{ij} \ge t$. If S is symmetric, the graph is undirected; otherwise, directed.
- **kNN:** each node is linked to its *k* most similar neighbors (directed graph). With `mutual=True`, only reciprocal neighbors remain. von Luxburg (2007) [V] recommends kNN by default, because the threshold graph behaves poorly with heterogeneous densities.
- All nodes remain in the graph, including isolated ones (D4). Each edge carries `weight` = S and `distance` = 1 − S.

### Automatic threshold (R1)

Maximizing raw modularity Q over the threshold favors fragmented graphs: sparse random graphs already have a high Q (Guimerà, Sales-Pardo & Amaral 2004 [V]). That is why, for each candidate threshold *t* (quantiles of the upper half of the similarities):

$$\Delta Q_t = Q_t - \overline{Q}^{\text{nulo}}_t$$

$\overline{Q}^{\text{nulo}}_t$ is the mean modularity of the same detector over randomized versions of $G_t$ that preserve the degree sequence (edge swapping, ≈ 10·|E| swaps). The maximum ΔQ is chosen and, in case of a tie, the lowest threshold. The whole scan is kept in `res.scan`.

The null model corrects the density bias. It does **not** correct the resolution limit (Fortunato & Barthélemy 2007 [V]) or the degeneracy of the Q landscape (Good, de Montjoye & Clauset 2010 [V]). That is why `scan` also exposes the components and the isolated nodes. An alternative for v0.2 is cross-validation with the *map equation* (Neuman et al. 2022/23 [V]).

## 5. Communities

- **Leiden** (Traag, Waltman & van Eck 2019 [V]) with modularity as the objective function. Louvain (Blondel et al. 2008 [V]) can produce disconnected communities; Leiden cannot.
- Directed graphs use the directed modularity of Leicht & Newman (2008) [V]. A directed graph is never symmetrized unless requested (U4).
- Labels are canonical: community 0 is the largest.

## 6. Graphs with attributes and multiplex

- `how='reweight'` multiplies each edge by the attribute similarity ("connected **and** similar"). `how='combine'` adds a similarity layer ("connected **or** similar"). These are two of the families reviewed by Bothorel, Cruz, Magnani & Micenková (2015) [V].
- When aggregating layers, each one is normalized to mean weight 1 before summing. The aggregation method and the scale change the result (Taylor, Shai, Stanley & Mucha 2016 [V]). `layer_weights` plays the role of EVA's α (Citraro & Rossetti 2020 [V]).

## 7. Explaining the clusters in bits

For each feature *F* and the partition *C*, `res.explain` reports:

- $I(F; C)$ with the *plug-in* estimator, in bits. Numeric features are discretized with the Freedman–Diaconis bins.
- $I(F; C) / H(C)$: the fraction of the cluster's uncertainty that the feature explains.
- **AMI**, the mutual information corrected for chance (Vinh, Epps & Bailey 2010 [V]). Raw mutual information favors features with many categories. The table is sorted by AMI.

`explain` describes **association**: it does not validate the clusters, because metadata is not the ground truth (Peel, Larremore & Clauset 2017 [V]).
