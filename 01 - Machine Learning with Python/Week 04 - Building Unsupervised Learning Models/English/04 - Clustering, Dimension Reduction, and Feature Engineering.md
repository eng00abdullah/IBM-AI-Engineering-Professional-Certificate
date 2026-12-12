# Clustering, Dimension Reduction, and Feature Engineering

Course: Machine Learning with Python — Week 04: Building Unsupervised Learning Models
Video 4 of 5 (4 min) — Arabic version: [[04 - Clustering, Dimension Reduction, and Feature Engineering - عربي]]

## The idea in short

Clustering, dimension reduction, and feature engineering are complementary techniques. Together they improve model performance, quality, and interpretability:

- Clustering helps with feature selection and creation, and supports dimension reduction for efficiency and scalability.
- Dimension reduction simplifies the visualization of high-dimensional clustering, aids feature engineering, and reduces the number of features a model needs.

## Dimension reduction before clustering

Dimension reduction is commonly a preprocessing step for clustering. High-dimensional data is hard for distance-based algorithms like k-means and DBSCAN: as dimensionality increases, volume expands rapidly, points become sparse and less similar to each other, and you need much more data to fill the gaps. Reducing dimensions first with PCA, t-SNE, or UMAP simplifies the structure and improves the clustering outcome.

## Example: eigenfaces for face recognition

PCA is performed on an unlabeled face dataset, extracting the top 150 eigenfaces from a total of 966 faces. These 150 eigenfaces form an orthonormal basis for the face feature space. The faces are projected onto this basis, and an SVM is trained on the projected features to recognize faces — accurately predicting 12 faces in the video's illustration. The point: dimension reduction keeps the key features for identifying faces while cutting the computational load.

## Visualizing clusters you cannot see

Clustering results cannot be visualized directly beyond three dimensions. Dimension reduction projects the clusters into two or three dimensions so you can draw scatter plots and judge the clustering quality visually. Reducing dimensionality often makes clusters easier to interpret, revealing patterns that were obscured in the higher-dimensional space.

## Clustering features for feature selection

Clustering can be applied to features, not just to observations. If you cluster similar or correlated features, each cluster is a set of features carrying redundant information. Pick one representative feature from each cluster and you cut the feature count while preserving the valuable information. Clusters can also hint at feature engineering moves: if the data has distinct subgroups, specific feature interactions or transformations might help the predictive model.

The video's simulation: five features generated from normal distributions with three different means (1, 5, and 10) and variance 1, except feature 4, which has variance 2. Features 1 to 3 are statistically very similar, with the same mean and variance, while features 4 and 5 stand out:

![](../Charts/chart-feature-clusters.png)

Running k-means on the features themselves (not the data values) with k = 3 clusters them correctly. Cluster 1 holds the redundant features, so for modeling you would keep only one of them. That is feature selection as part of feature engineering — and it is also a form of dimension reduction.

## Code (sklearn)

```python
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# reduce first, then cluster
X_reduced = PCA(n_components=10).fit_transform(X)
labels = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(X_reduced)
```

> [!tip]- Hint
> Distance stops meaning much in very high dimensions — everything looks far from everything else. If k-means or DBSCAN gives mush on wide data, reduce dimensions first, then cluster.

## Try it yourself

1. In the eigenfaces example, how many eigenfaces were kept, out of how many faces, and which classifier was trained on top?
2. Features 1 to 3 end up in one cluster. What do you do with them before modeling, and why?

## Links

- Previous: [[03 - DBSCAN and HDBSCAN Clustering]]
- Next: [[05 - Dimension Reduction Algorithms]]
