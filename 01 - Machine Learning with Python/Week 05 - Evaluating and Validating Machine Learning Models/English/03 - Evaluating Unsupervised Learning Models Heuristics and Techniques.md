# Evaluating Unsupervised Learning Models Heuristics and Techniques

Course: Machine Learning with Python — Week 05: Evaluating and Validating Machine Learning Models
Video 3 of 6 (7 min) — Arabic version: [[03 - Evaluating Unsupervised Learning Models Heuristics and Techniques - عربي]]

## The idea in short

Unsupervised models (clustering, dimensionality reduction) have no predefined labels or ground truth, so evaluation is harder and partly subjective. You are judging the quality of the patterns the model found: how well it groups similar points, and how much information a reduced representation keeps. There is no one-size-fits-all approach — combine heuristics, metrics, ground truth comparisons when available, visualization, and domain expertise.

Stability matters too: a reliable model produces similar clusters across varied data subsets or small perturbations of the data.

## Ways to judge cluster quality

- Internal metrics: use only the input data itself.
- External metrics: compare clusters against ground truth labels, when you have them.
- Stability / generalizability: check consistency across data variations.
- Visualization: scatter plots, dendrograms, and projections (PCA, t-SNE, UMAP).
- Cluster-assisted learning: refine clusters using supervised evaluation.
- Domain expertise: a human who knows the field interprets whether the clusters make sense.

## Internal metrics

- Silhouette score: compares cohesion (how close a point is to its own cluster) with separation (how far it is from other clusters). Ranges from -1 to 1; higher means better-defined clusters.
- Davies-Bouldin index: the average ratio of a cluster's compactness to its separation from the nearest cluster. Lower is better (more distinct and compact).
- Inertia (k-means): the sum of within-cluster variances. Lower means more compact clusters, but inertia always drops as you add clusters, so it is a tradeoff, not a score to minimize blindly.

In the video, k-means on dense, distinctly separated blobs gives an average silhouette score of 0.84 and a Davies-Bouldin index of 0.22 — excellent clustering. On distinct but more dispersed blobs, silhouette drops to 0.58 (with a few negative coefficients, hinting at misassignments) and Davies-Bouldin rises to 0.6 — reasonable, not great. In a silhouette plot each bar is one cluster's silhouette coefficients, and the red dashed line marks the average.

A silhouette plot for well-separated blobs — wide bars, high average:

![](../Charts/chart-silhouette.png)

## External metrics

These need known labels to compare against:

- Adjusted Rand index: similarity between true labels and clustering outcomes, from -1 to 1. 1 = perfect alignment, 0 = random clustering, negative = worse than random.
- Normalized mutual information: shared information between cluster assignments and true labels, 0 to 1. 1 = perfect agreement, 0 = no shared information.
- Fowlkes-Mallows index: the geometric mean of precision and recall over pairs of points. Higher is better.

## Evaluating dimensionality reduction

For PCA, t-SNE, or UMAP, ask how much important information the reduced data retains:

- Explained variance ratio (PCA): how much variance each principal component captures; use the cumulative curve to decide how many components you need.
- Reconstruction error: how accurately the original data can be rebuilt from the reduced representation. Lower is better.
- Neighborhood preservation: how well relationships between points survive the move to lower dimensions — important for manifold methods like t-SNE and UMAP.

On the iris dataset, PC1 nearly separates the three species by itself, which you could never see directly in the original four features. The bar plot of explained variance per component, with the cumulative curve dashed in red, shows the first two components account for most of the variance and the rest add little.

Explained variance per component on iris, with the cumulative curve:

![](../Charts/chart-pca-variance.png)

## Code (sklearn)

```python
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             adjusted_rand_score)

labels = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(X)
print(silhouette_score(X, labels))       # internal, higher is better
print(davies_bouldin_score(X, labels))   # internal, lower is better
print(adjusted_rand_score(y_true, labels))  # external, needs true labels
```

> [!tip]- Hint
> Internal metrics can disagree with reality: a high silhouette score only says the clusters are compact and separated in the feature space you chose. Sanity-check with a plot and with domain knowledge before trusting them.

## Try it yourself

1. Silhouette 0.84 with Davies-Bouldin 0.22, versus silhouette 0.58 with Davies-Bouldin 0.6. Which clustering is better, and what do the negative silhouette coefficients in the second case suggest?
2. Your PCA cumulative curve reaches 96% at two components. What does that let you do, and what do you lose?

## Links

- Previous: [[02 - Regression Metrics and Evaluation Techniques]]
- Next: [[04 - Cross-Validation and Advanced Model Validation Techniques]]
