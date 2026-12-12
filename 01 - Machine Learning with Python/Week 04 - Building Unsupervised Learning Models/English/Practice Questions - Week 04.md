# Practice Questions - Week 04

Answer each question first, then open the folded answer to check yourself.

## 1. A bank segments customers into three groups with k-means, without knowing who defaulted on a loan. Is this clustering or classification, and why?

> [!note]- Answer
> Clustering. The data is unlabeled — the model groups customers by similarity on its own. Classification is supervised and learns from labeled history, like a decision tree trained on past defaults.

## 2. Name the three families of clustering and give one example algorithm for each.

> [!note]- Answer
> Partition-based (k-means), density-based (DBSCAN), and hierarchical (agglomerative or divisive).

## 3. On the make_moons half-circles, why does k-means fail while DBSCAN succeeds?

> [!note]- Answer
> K-means is partition-based and assumes convex, roughly spherical clusters, so it cuts across the curved shapes. DBSCAN follows connected high-density regions, so it traces each half-circle as one cluster.

## 4. In the Canadian cities example, which two cities merge first, and is the approach agglomerative or divisive?

> [!note]- Answer
> Montreal and Ottawa merge first because they are closest in the distance matrix. It is agglomerative: bottom-up, starting from one cluster per city and merging the closest pair each step.

## 5. List the steps of the k-means algorithm in order.

> [!note]- Answer
> Choose k and random starting centroids; compute distances from every point to every centroid; assign each point to its nearest centroid; move each centroid to the mean of its points; repeat until the centroids stop moving (convergence) or max iterations is reached.

## 6. What does k-means minimize, mathematically?

> [!note]- Answer
> The total within-cluster variance: the sum over all clusters and all points in them of the squared distance from the point to its cluster centroid, $\sum_i \sum_{x \in C_i} \lVert x - \mu_i \rVert^2$. In sklearn this value is `inertia_`.

## 7. One cluster has 200 points and another has 10. What goes wrong with k-means, and why?

> [!note]- Answer
> K-means assumes clusters have roughly the same number of points. The small cluster's centroid drifts toward the large cluster and gradually consumes its points, so the split ends up wrong even though the first iteration looked good.

## 8. Three blobs have standard deviation 15 and overlap completely, but k-means with k = 3 still returns three clusters. What does that teach you?

> [!note]- Answer
> K-means always returns exactly k clusters, even when the data has no separable structure. A clustering result is not proof the clusters are real — you need checks like the elbow method or silhouette analysis.

## 9. Name three heuristic techniques for choosing k, and what each one measures.

> [!note]- Answer
> Elbow method: plot the objective (inertia) against k and find the bend. Silhouette analysis: how similar a point is to its own cluster (cohesion) versus other clusters (separation). Davies-Bouldin index: each cluster's average similarity ratio with the cluster most similar to it.

## 10. In DBSCAN with min_samples = 5, a point has 3 neighbors within eps and lies inside a core point's neighborhood. What type of point is it?

> [!note]- Answer
> A border point. It does not have enough neighbors (5 including itself) to be a core point, but it belongs to the core point's cluster. A point isolated from every core neighborhood would be noise (label -1).

## 11. DBSCAN on Canadian museums lumped the dense east into one cluster. Why, and how does HDBSCAN fix it?

> [!note]- Answer
> DBSCAN uses one fixed epsilon for the whole dataset, which cannot fit both sparse and dense regions. HDBSCAN adapts to local density using cluster stability across density thresholds, so it splits the dense east into distinct clusters. The video used eps = 0.15 and min_samples = 3 for DBSCAN, and min_samples = 10 with minimum cluster size 3 for HDBSCAN.

## 12. In the eigenfaces example, how many eigenfaces were kept out of how many faces, and what was trained on the projected data?

> [!note]- Answer
> The top 150 eigenfaces from 966 faces, forming an orthonormal basis. The faces were projected onto that basis and an SVM was trained to recognize them.

## 13. Five features have means 1, 5, and 10; features 1 to 3 are statistically almost identical. K-means with k = 3 on the features puts 1 to 3 in one cluster. What do you do next, and what is this technique called?

> [!note]- Answer
> Keep only one of features 1 to 3 and drop the redundant ones. Clustering features to remove redundancy is feature selection, part of feature engineering (and a form of dimension reduction).

## 14. Why did PCA beat t-SNE on the four 3D blobs, and when would you pick t-SNE or UMAP instead?

> [!note]- Answer
> The blobs are normally distributed and differ only in mean and variance, so they are linearly correlated — exactly what linear PCA assumes. Pick t-SNE or UMAP for nonlinear structure and visualizing clusters in 2D; UMAP also preserves global structure and scales better than t-SNE.
