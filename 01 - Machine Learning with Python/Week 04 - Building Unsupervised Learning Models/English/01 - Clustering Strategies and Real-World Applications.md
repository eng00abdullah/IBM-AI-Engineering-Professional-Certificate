# Clustering Strategies and Real-World Applications

Course: Machine Learning with Python — Week 04: Building Unsupervised Learning Models
Video 1 of 5 (7 min) — Arabic version: [[01 - Clustering Strategies and Real-World Applications - عربي]]

## The idea in short

Clustering is an unsupervised technique: it groups data points into clusters based on similarity, without any labels telling it the right answer. It can work with one feature or many features. Typical uses: identifying music genres, segmenting user groups, analyzing market segments.

## Clustering vs classification

Take a dataset of historical customer features with loan default status. Classification is supervised: a decision tree learns from the labeled history to predict whether a new customer will default. Clustering does something similar but with unlabeled data: a k-means model segments customers with similar characteristics into three clusters, without ever knowing who defaulted — that information is not available to it and is not part of its design.

## What clustering is used for

- Exploratory data analysis: uncover natural groupings, like customer segmentation for targeted marketing.
- Pattern recognition: group similar objects, for example image segmentation to detect medical abnormalities.
- Anomaly detection: outliers stand apart from the clusters, which helps detect fraud or equipment malfunctions.
- Feature engineering: create new features or reduce dimensionality, improving model performance and interpretability.
- Data summarization: replace many data points with a small number of representative cluster centers. This also reduces data size, which is useful for image compression.
- Feature identification: find which features actually distinguish the clusters.

## The three families of clustering

- Partition-based: divide the data into non-overlapping groups. The most common method is k-means, which finds k clusters with minimal variance. Efficient and scales well to large datasets.
- Density-based: build clusters of any shape, so they suit irregular clusters and noisy datasets. Example: DBSCAN.
- Hierarchical: organize the data into a tree of nested clusters, shown as a dendrogram. The two main algorithms are agglomerative (merges clusters) and divisive (splits them). Intuitive and effective for small to mid-sized datasets.

The shape of the data decides which family works. On two interlocking half-circles (sklearn's make_moons), partition-based clustering struggles and cuts the shapes with a straight-ish boundary, while density-based clustering follows the curves and separates them:

![](../Charts/chart-moons-compare.png)

## Hierarchical clustering and the dendrogram

A chart by UCLA biologists shows genetic data from over 900 dogs across 85 breeds and 200 wild grey wolves, analyzed with 48,000 genetic markers. Hierarchical clustering groups the animals by genetic similarity in a tree-like structure, where each node is a cluster of smaller child clusters.

There are two strategies for building the tree:

- Divisive (top-down): start with all observations in one root cluster, then keep splitting into smaller child clusters.
- Agglomerative (bottom-up): each observation starts as its own cluster, and similar clusters merge into larger parent clusters.

## How agglomerative clustering works

1. Choose a distance metric between clusters, for example the distance between their centroids.
2. Start with N clusters, one data point each.
3. Compute the distance matrix: an n × n matrix of distances d(i, j) between every pair of points.
4. Repeat until you reach the desired number of clusters, or everything is one cluster: merge the two closest clusters, then update the distance matrix with the new distances.

Divisive clustering is the mirror image: start with the whole dataset as one cluster, partition it into smaller clusters by similarity, and keep splitting each cluster in two until a stopping criterion (such as a minimum cluster size) is reached.

## Example: six Canadian cities

Group six cities in Canada by the distances between them. Start with six clusters, one per city. The distance matrix shows Montreal and Ottawa are closest, so they merge first into an Ottawa–Montreal cluster, and the matrix is updated with distances to this new cluster (taken as the midpoint between the two cities). Next, Ottawa–Montreal and Toronto are closest, forming a Toronto–Ottawa–Montreal cluster. Then Vancouver and Edmonton merge, and so on until everything is one cluster. The dendrogram shows the whole merging history:

![](../Charts/chart-dendrogram.png)

## Code (sklearn)

```python
from sklearn.cluster import KMeans, AgglomerativeClustering

kmeans = KMeans(n_clusters=3, n_init=10, random_state=0)
labels = kmeans.fit_predict(X)

agg = AgglomerativeClustering(n_clusters=3)
labels = agg.fit_predict(X)
```

> [!tip]- Hint
> No labels means no accuracy score. Judge a clustering by whether the groups make sense for the problem — and by metrics like silhouette, which comes up in the next video.

## Try it yourself

1. A bank has customer data but no record of who defaulted. Is segmenting the customers clustering or classification, and why?
2. In the Canadian cities example, which two cities merge first, and what approach (agglomerative or divisive) is being used?

## Links

- Next: [[02 - K-means and More on K-means]]
