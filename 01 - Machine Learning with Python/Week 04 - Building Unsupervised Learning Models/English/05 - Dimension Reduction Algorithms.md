# Dimension Reduction Algorithms

Course: Machine Learning with Python — Week 04: Building Unsupervised Learning Models
Video 5 of 5 (4 min) — Arabic version: [[05 - Dimension Reduction Algorithms - عربي]]

## The idea in short

Dimension reduction algorithms reduce the number of features in a dataset without sacrificing critical information. High-dimensional data is hard to analyze and visualize, so these algorithms simplify it for machine learning models. The three covered here — PCA, t-SNE, and UMAP — transform the original dimensions into new features rather than just dropping columns.

## PCA: Principal Component Analysis

PCA is a linear algorithm that assumes the features are linearly correlated. It transforms the features into a new set of uncorrelated variables called principal components, retaining as much variance as possible while simplifying the data and reducing noise. The principal components are orthogonal to each other and define a new coordinate system for the feature space. They are ordered by importance — how much of the variance each one explains. The first few components often contain most of the information, and the rest tend to represent noise.

How much variance each component explains (digits data) — the first components carry most of it:

![](../Charts/chart-pca-scree.png)

## t-SNE

T-Distributed Stochastic Neighbor Embedding maps high-dimensional points into a lower-dimensional space. It is good at finding clusters in complex data that you want to visualize in two or three dimensions, and works well with data like images and text. It focuses on preserving the similarity of points that are close together, and cares less about distant points; similarity is measured by proximity, the distance between pairs of points. The downsides: t-SNE does not scale well and is sensitive to its hyperparameters, so it can be difficult to tune.

## UMAP

Uniform Manifold Approximation and Projection is a nonlinear algorithm, often used as an alternative to t-SNE. It builds a high-dimensional graph representation of the data based on manifold theory, which assumes the data lies on a lower-dimensional manifold embedded in the higher-dimensional space. Then it optimizes a low-dimensional graph that best preserves the relationships between points. UMAP scales better than t-SNE and preserves the global structure of the data as well as the local structure, often giving better clustering results than t-SNE.

## Head to head: four blobs in 3D

The video simulates data with sklearn's make_blobs: four clusters in three dimensions, with a little overlap between the yellow and purple clusters and the other two well separated. Projecting to two dimensions with each algorithm:

- PCA separates the blobs effectively. The blobs are normally distributed and differ only in their means and variances, so they are linearly correlated — exactly the situation PCA is built for.
- t-SNE finds four very distinct clusters and separates the blobs mostly well, with several mislabeled points inside the purple cluster coming from the green and yellow ones. That mixing is expected, since two clusters slightly overlapped in the original data.
- UMAP does not perfectly separate three of the clusters: yellow and green overlap slightly with purple. For yellow and purple that is correct behavior, since they were not fully separated in the 3D input either. UMAP does slightly better than t-SNE here, because t-SNE forced four very distinct clusters even where the data genuinely overlaps.

The same four 3D blobs projected with PCA and with t-SNE:

![](../Charts/chart-pca-vs-tsne.png)

## Code (sklearn)

```python
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

X_pca = PCA(n_components=2).fit_transform(X)
X_tsne = TSNE(n_components=2, random_state=0).fit_transform(X)
```

UMAP lives in its own package (`pip install umap-learn`, then `import umap`), not in sklearn.

> [!tip]- Hint
> Reach for PCA when you want a fast, linear reduction you can also feed into another model. Reach for t-SNE or UMAP when the goal is to *see* clusters in 2D — and remember their axes have no units, so do not read distances between far-apart clusters too literally.

## Try it yourself

1. Why did PCA work so well on the four blobs, and what property of the blobs made that predictable?
2. t-SNE separated the overlapping yellow and purple blobs into very distinct clusters. Why is that not necessarily a good thing?

## Links

- Previous: [[04 - Clustering, Dimension Reduction, and Feature Engineering]]
