# Cheat Sheet - Week 04: Building Unsupervised Learning Models

## Clustering basics

- Unsupervised: group points by similarity, no labels.
- Classification learns from labeled data; clustering finds patterns in unlabeled data (e.g. segment customers into 3 clusters without knowing who defaulted).
- Uses: exploratory analysis / customer segmentation, pattern recognition (image segmentation), anomaly and fraud detection, feature engineering, data summarization and compression (replace points with cluster centers), finding distinguishing features.

## The three families

- Partition-based: non-overlapping groups, minimal variance. Example: k-means. Efficient, scales to big data.
- Density-based: clusters of any shape, handles noise. Example: DBSCAN.
- Hierarchical: tree of nested clusters (dendrogram). Agglomerative merges bottom-up, divisive splits top-down. Good for small to mid-sized data.
- Shape test: on make_moons half-circles, partition-based cuts across the shapes; density-based follows the curves.
- Dog genetics example: 900+ dogs, 85 breeds, 200 wolves, 48,000 markers, hierarchical tree.
- Canadian cities: Montreal + Ottawa merge first, then Toronto joins, then Vancouver + Edmonton.

## K-means

- Iterative, centroid-based. k = number of clusters, chosen by you.
- Steps: pick k random centroids -> assign each point to nearest centroid -> move centroid to cluster mean -> repeat until centroids stop moving (convergence; video demo converged by iteration 3).
- Objective: minimize total within-cluster variance.

$$
\sum_{i=1}^{k} \sum_{x \in C_i} \lVert x - \mu_i \rVert^2
$$

- Higher k: smaller clusters, more detail. Lower k: larger clusters, less detail.
- Assumes convex clusters of roughly equal size. Struggles with imbalanced clusters (200 vs 10 points: small centroid drifts and eats the big cluster), non-convex shapes, noise/outliers.
- Blob experiments: std 1 and 4 separate well; std 15 is indistinguishable, k-means still returns k clusters. Wrong k merges or splits real clusters.
- Choosing k: elbow method (plot inertia vs k, find the bend), silhouette analysis (cohesion vs separation), Davies-Bouldin index (average similarity to most similar cluster).

## DBSCAN and HDBSCAN

- DBSCAN = Density-Based Spatial Clustering of Applications with Noise. Finds connected high-density regions, any shape, labels noise.
- Parameters: eps (neighborhood radius), min_samples (n).
- Core point: at least n points including itself within eps. Border point: inside a core point's neighborhood but not core itself. Noise point: isolated, label -1.
- Not iterative: one pass, labels never updated. No need to know the number of clusters.
- Canadian museums: DBSCAN eps=0.15, min_samples=3, about 10 clusters, but dense east lumped into one.
- HDBSCAN: hierarchical DBSCAN, no eps to pick, less sensitive to noise. Uses cluster stability (persistence across density thresholds), condensed tree keeps most stable clusters. Museums run: min_samples=10, min_cluster_size=3, more detail in the dense east.

## Dimension reduction + clustering + feature engineering

- Reduce dimensions before distance-based clustering: high dimensions make points sparse and distances meaningless.
- Eigenfaces: PCA on 966 faces, top 150 eigenfaces as orthonormal basis, project, train SVM. Keeps key features, cuts compute.
- Project clusters to 2D/3D with PCA / t-SNE / UMAP to visualize and judge quality.
- Cluster features to find redundancy: similar features in one cluster, keep one representative (feature selection). Video sim: 5 features, means 1/5/10, variance 1 (feature 4 variance 2); features 1-3 redundant, k-means k=3 on features finds it.

## PCA vs t-SNE vs UMAP

- PCA: linear, assumes linear correlation. New uncorrelated principal components, orthogonal, ordered by variance explained. First few hold most information, rest is noise. Fast, good preprocessing.
- t-SNE: nonlinear, preserves local similarity (near points stay near), great for visualizing clusters in images/text. Does not scale well, sensitive to hyperparameters.
- UMAP: nonlinear, manifold graph, preserves local and global structure, scales better than t-SNE, often better clustering. Separate package: umap-learn.
- Four 3D blobs test: PCA separated best (blobs linearly correlated); t-SNE forced 4 very distinct clusters; UMAP kept the genuine yellow/purple overlap.

## sklearn quick reference

```python
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering, HDBSCAN
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

KMeans(n_clusters=3, n_init=10, random_state=0)   # .inertia_ = objective
DBSCAN(eps=0.3, min_samples=5)                    # label -1 = noise
AgglomerativeClustering(n_clusters=3)
HDBSCAN(min_cluster_size=5)
PCA(n_components=2)                               # .explained_variance_ratio_
TSNE(n_components=2, random_state=0)
```

## Links

- [[01 - Clustering Strategies and Real-World Applications]]
- [[02 - K-means and More on K-means]]
- [[03 - DBSCAN and HDBSCAN Clustering]]
- [[04 - Clustering, Dimension Reduction, and Feature Engineering]]
- [[05 - Dimension Reduction Algorithms]]
