# K-means and More on K-means

Course: Machine Learning with Python — Week 04: Building Unsupervised Learning Models
Video 2 of 5 (7 min) — Arabic version: [[02 - K-means and More on K-means - عربي]]

## The idea in short

K-means is an iterative, centroid-based clustering algorithm. It partitions the data into k non-overlapping clusters, where k is a parameter you choose. The clusters are built to have minimal variance around their centroids and maximum dissimilarity between clusters. The centroid of a cluster is the average position of all its points, and points nearest to a centroid belong to its cluster. A higher k means smaller clusters with more detail; a lower k means larger clusters with less detail.

Three blobs found by k-means with k = 3, centroids marked with red X:

![](../Charts/chart-kmeans-centroids.png)

## How the algorithm works

1. Initialize: choose k, and randomly select k starting centroid locations (they can be data points or other points in the feature space).
2. Compute the distance from every point to every centroid.
3. Assign each point to the cluster with the nearest centroid.
4. Update each centroid to the mean of its cluster's points.
5. Repeat steps 2–4 until the centroid positions stabilize or you hit the maximum number of iterations.

In the video's demo, two circular clusters (red and blue) start with two random gold centroids. With each iteration the centroids move closer to their final positions; iterations 3 and 4 are identical, so k-means has already converged by iteration 3. A few points end up mislabeled, but overall the separation is good.

The objective k-means minimizes is the within-cluster variance for all clusters at once — the sum over clusters and points of the squared distance to the centroid:

$$
\sum_{i=1}^{k} \sum_{x \in C_i} \lVert x - \mu_i \rVert^2
$$

## When k-means struggles

- Imbalanced clusters: in the video's experiment, the red cluster has 200 points and the blue one only 10. The first iteration looks quite good, but then the small cluster's centroid drifts toward the large cluster and its cluster keeps consuming more and more of the large cluster's points.
- Non-convex shapes: k-means assumes clusters are convex (any line between two points in the cluster stays inside it) and contain roughly the same number of points.
- Noise and outliers: variance is sensitive to outliers, so k-means can perform poorly when the data is noisy.

The imbalanced case — 200 points against 10:

![](../Charts/chart-kmeans-imbalanced.png)

As a partition-based algorithm, k-means is efficient and scales well to big data.

## Experiments: blob spread and wrong k

Three datasets from sklearn's make_blobs, each with three blobs, but with standard deviation increasing from 1 to 4 to 15. With k = 3, k-means separates the blobs well at standard deviation 1 and 4; where the blobs overlap, the clusters have errors. At standard deviation 15 the blobs are visually indistinguishable, and no clustering algorithm could untangle them — but k-means still returns three clusters, because that is what it was told to do. As the spread grows, the centroids k-means finds get closer together.

What if k differs from the real number of classes? With k = 2 on three blobs: at standard deviation 1, k-means identifies one blob correctly and merges the other two into one cluster, with its centroid between them. Same story at standard deviation 4. At standard deviation 15 it just imposes two clusters on indistinguishable data. When k is too large, the results are unacceptable too. Choosing k matters.

## How to choose k

Choosing k is difficult for complex data, but feasible when the data is separable. In two or three dimensions you can see separability; in higher dimensions you cannot visualize it directly, though scatter plots between pairs of variables can give some insight. Heuristic techniques for judging a given k:

- Silhouette analysis: measures how similar a point is to its own cluster (cohesion) compared to other clusters (separation).
- Elbow method: plot the k-means objective (inertia) for different numbers of clusters and look for the bend.
- Davies-Bouldin index: measures each cluster's average similarity ratio with the cluster most similar to it.

The elbow method on three blobs — inertia drops fast until k = 3, then flattens:

![](../Charts/chart-elbow.png)

## Code (sklearn)

```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

kmeans = KMeans(n_clusters=3, n_init=10, random_state=0)
labels = kmeans.fit_predict(X)
print(kmeans.inertia_)            # objective: within-cluster variance
print(silhouette_score(X, labels))
```

> [!tip]- Hint
> K-means always returns exactly k clusters, even when the data has no real structure. A result is not proof the clusters are real — check the elbow or silhouette first.

## Try it yourself

1. In the demo, iterations 3 and 4 look identical. What does that tell you, and what is it called?
2. Your data has one huge cluster and one tiny cluster. Why might k-means still split the huge one?

## Links

- Previous: [[01 - Clustering Strategies and Real-World Applications]]
- Next: [[03 - DBSCAN and HDBSCAN Clustering]]
