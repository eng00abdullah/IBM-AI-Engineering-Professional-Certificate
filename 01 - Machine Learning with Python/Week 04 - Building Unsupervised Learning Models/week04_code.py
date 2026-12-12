# Week 04 - Building Unsupervised Learning Models
# Run: ~/venvs/ml/bin/python week04_code.py
# Needs: pip install scikit-learn numpy
# Note: HDBSCAN and UMAP from the videos are not installed in this venv,
# so they are covered in the notes only.

import numpy as np
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.datasets import load_digits, make_blobs, make_moons
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

np.random.seed(0)

# ---------- 1. K-means: choosing k with elbow + silhouette (video 2) ----------
X_blobs, y_blobs = make_blobs(n_samples=300, centers=[[0, 0], [6, 6], [0, 7]],
                              cluster_std=1.0, random_state=0)
print("1. KMeans on three blobs: choosing k")
for k in range(1, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X_blobs)
    line = f"   k={k}: inertia = {km.inertia_:.1f}"
    if k >= 2:
        line += f", silhouette = {silhouette_score(X_blobs, km.labels_):.3f}"
    print(line)
km3 = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X_blobs)
sizes = np.bincount(km3.labels_)
print("   k=3 cluster sizes =", sizes,
      "| adjusted rand vs true blobs =",
      round(adjusted_rand_score(y_blobs, km3.labels_), 3))

# ---------- 2. Moons: k-means fails, DBSCAN follows the shape (videos 1, 3) ----------
X_moons, y_moons = make_moons(n_samples=300, noise=0.08, random_state=0)
km_moons = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X_moons)
db_moons = DBSCAN(eps=0.18, min_samples=5).fit(X_moons)
n_db_clusters = len(set(db_moons.labels_)) - (1 if -1 in db_moons.labels_ else 0)
n_noise = int(np.sum(db_moons.labels_ == -1))
print("\n2. Two half-moons: partition-based vs density-based")
print("   KMeans adjusted rand vs true moons =",
      round(adjusted_rand_score(y_moons, km_moons.labels_), 3))
print(f"   DBSCAN found {n_db_clusters} clusters, {n_noise} noise points,"
      " adjusted rand =",
      round(adjusted_rand_score(y_moons, db_moons.labels_), 3))

# ---------- 3. DBSCAN point types: core / border / noise (video 3) ----------
X_m, _ = make_moons(n_samples=300, noise=0.12, random_state=0)
db = DBSCAN(eps=0.15, min_samples=4).fit(X_m)
n_core = len(db.core_sample_indices_)
n_noise = int(np.sum(db.labels_ == -1))
n_border = len(X_m) - n_core - n_noise
print("\n3. DBSCAN point types (eps=0.15, min_samples=4, noisy moons)")
print(f"   core = {n_core}, border = {n_border}, noise = {n_noise}")

# ---------- 4. Hierarchical clustering: agglomerative (video 1) ----------
agg = AgglomerativeClustering(n_clusters=3).fit(X_blobs)
print("\n4. AgglomerativeClustering on the three blobs")
print("   cluster sizes =", np.bincount(agg.labels_),
      "| adjusted rand vs true blobs =",
      round(adjusted_rand_score(y_blobs, agg.labels_), 3))

# ---------- 5. Clustering features for feature selection (video 4) ----------
# Five features as in the video: means 1/5/10, variance 1, feature 4 var 2.
rng = np.random.default_rng(0)
specs = [(1, 1), (1, 1), (1, 1), (5, 2), (10, 1)]  # (mean, variance)
features = np.column_stack(
    [rng.normal(mean, np.sqrt(var), 1000) for mean, var in specs])
# Cluster the features themselves, using their mean and std as coordinates.
feature_stats = np.column_stack([features.mean(axis=0),
                                 features.std(axis=0)])
km_feat = KMeans(n_clusters=3, n_init=10, random_state=0).fit(feature_stats)
print("\n5. KMeans on the features themselves (k=3)")
for i, label in enumerate(km_feat.labels_, start=1):
    print(f"   feature {i}: mean = {features[:, i-1].mean():.2f}, "
          f"std = {features[:, i-1].std():.2f} -> cluster {label}")

# ---------- 6. PCA: explained variance on digits (videos 4, 5) ----------
digits = load_digits()
X_scaled = StandardScaler().fit_transform(digits.data)
pca = PCA().fit(X_scaled)
ratios = pca.explained_variance_ratio_
cumulative = np.cumsum(ratios)
n_for_90 = int(np.argmax(cumulative >= 0.90)) + 1
print("\n6. PCA on digits (64 features)")
print("   explained variance ratio, first 5 components =",
      np.round(ratios[:5], 3))
print("   cumulative variance, first 10 components =",
      round(float(cumulative[9]), 3))
print(f"   components needed for 90% variance = {n_for_90} of 64")

# ---------- 7. t-SNE embedding of digits (video 5) ----------
X_sub = X_scaled[:500]
y_sub = digits.target[:500]
X_tsne = TSNE(n_components=2, perplexity=30, random_state=0).fit_transform(X_sub)
print("\n7. t-SNE on 500 digits samples")
print("   embedding shape =", X_tsne.shape)
print("   trustworthiness (local structure kept) =",
      round(trustworthiness(X_sub, X_tsne, n_neighbors=5), 3))
