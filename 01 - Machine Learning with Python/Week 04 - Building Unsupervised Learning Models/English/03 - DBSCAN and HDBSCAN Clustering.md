# DBSCAN and HDBSCAN Clustering

Course: Machine Learning with Python — Week 04: Building Unsupervised Learning Models
Video 3 of 5 (6 min) — Arabic version: [[03 - DBSCAN and HDBSCAN Clustering - عربي]]

## The idea in short

DBSCAN stands for Density-Based Spatial Clustering of Applications with Noise. Instead of centroids, it looks for connected regions of relatively high density. It can discover clusters of any shape, size, or density, and it separates points that belong to a cluster from points that should be labeled as noise. That makes it useful when the data has noise or outliers, or when you do not know the number of clusters in advance.

Centroid-based methods like k-means produce spherical, convex clusters and assign every point to a cluster — even an outlier that does not fit anywhere gets forced into one. Real patterns can have arbitrary shapes, shapes within shapes, and noise. Density-based clustering handles those cases.

## How DBSCAN works

You choose two parameters:

- epsilon (eps): the radius of each point's neighborhood.
- min_samples (n): the minimum number of points you want inside a neighborhood.

Then every point is labeled as one of three types:

- Core point: at least n points (including itself) inside its epsilon neighborhood. Core points are the focal points of clusters.
- Border point: inside the neighborhood of a core point, but without enough neighbors to be a core point itself. Border points join the core point's cluster but are less densely connected.
- Noise point: isolated from all core point neighborhoods. It belongs to no cluster.

Clusters grow outward from core points by including their neighbors. DBSCAN is not iterative: it grows clusters in one pass and never updates a label once assigned. Anything left unassigned at the end is noise.

The three point types on the two half-moons (n = 4): core points in the dense middle, border points on the outer reaches, noise left over:

![](../Charts/chart-dbscan-points.png)

In the video's step-by-step simulation on the half-moons, all points start black (treated as noise). Then most of one moon is labeled blue, then most of the other moon orange, and finally a small third cluster appears in green, isolated from the rest. The leftover black points are the noise DBSCAN identified.

## HDBSCAN: DBSCAN without the epsilon headache

HDBSCAN is a hierarchical variant of DBSCAN. It is less sensitive to noise and outliers, and you do not have to pick an epsilon radius. The key idea is cluster stability: how much a cluster persists without changing as the neighborhood size is adjusted over a range of radii. HDBSCAN measures stability to find locally optimal neighborhood radii, which gives more robust, meaningful clusters.

Under the hood it combines agglomerative and density-based clustering: each point starts as its own cluster (effectively noise), then clusters are progressively merged into a hierarchy as the density threshold is lowered. The resulting tree is simplified into a condensed tree that keeps only the most stable clusters across density levels.

## Example: Canadian museums

DBSCAN was run on latitudes and longitudes of Canadian museums (Statistics Canada data) with min_samples = 3 and epsilon = 0.15 scaled units. It found around 10 clusters that look reasonable — except in the dense east, where the population density is much higher and most of the region got lumped into a single cluster. One fixed epsilon cannot fit both sparse and dense regions.

HDBSCAN, run with min_samples = 10 and minimum cluster size = 3, adapts the neighborhood size to local density. It found more distinct clusters, distinguished connected sets of points lying on curves, and gave much more detail in the dense east. The result is more coherent and less noisy. By tuning the parameters you balance three things: mitigating outliers, capturing detail, and controlling the number of clusters.

## Code (sklearn)

```python
from sklearn.cluster import DBSCAN

db = DBSCAN(eps=0.3, min_samples=5)
labels = db.fit_predict(X)
# label -1 means noise
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = list(labels).count(-1)
```

HDBSCAN is in sklearn too (`from sklearn.cluster import HDBSCAN`), with `min_cluster_size` as its main parameter instead of epsilon.

> [!tip]- Hint
> DBSCAN's result depends heavily on eps: too small and everything is noise, too large and separate clusters merge into one. If densities vary a lot across your data, that is exactly the case HDBSCAN was built for.

## Try it yourself

1. A point has 3 neighbors within epsilon, and min_samples is 5, but it sits inside a core point's neighborhood. Core, border, or noise?
2. Why did DBSCAN lump the dense east of Canada into one cluster while HDBSCAN split it up?

## Links

- Previous: [[02 - K-means and More on K-means]]
- Next: [[04 - Clustering, Dimension Reduction, and Feature Engineering]]
