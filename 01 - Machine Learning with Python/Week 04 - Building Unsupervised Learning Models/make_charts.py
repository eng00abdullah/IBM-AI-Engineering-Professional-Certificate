# Generates the charts shown in the Week 04 videos.
# Run: ~/venvs/ml/bin/python make_charts.py
# Output: PNG files in Charts/, embedded in the notes.

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import load_digits, make_blobs, make_moons
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

plt.rcParams["figure.dpi"] = 150
rng = np.random.default_rng(0)

# ---------- 1. Video 1: partition-based vs density-based on make_moons ----------
X_moons, _ = make_moons(n_samples=300, noise=0.08, random_state=0)
km_labels = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(X_moons)
db_labels = DBSCAN(eps=0.18, min_samples=5).fit_predict(X_moons)
fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)
axes[0].scatter(X_moons[:, 0], X_moons[:, 1], c=km_labels, s=18, cmap="tab10")
axes[0].set_title("Partition-based (k-means):\ncuts across the shapes")
axes[1].scatter(X_moons[:, 0], X_moons[:, 1], c=db_labels, s=18, cmap="tab10")
axes[1].set_title("Density-based (DBSCAN):\nfollows the curves")
for ax in axes:
    ax.set_xlabel("feature 1")
axes[0].set_ylabel("feature 2")
fig.suptitle("make_moons: shape decides which clustering family works")
fig.tight_layout()
fig.savefig("Charts/chart-moons-compare.png")
plt.close(fig)

# ---------- 2. Video 1: agglomerative dendrogram, six Canadian cities ----------
# Approximate distances (km) between the six cities in the video.
cities = ["Vancouver", "Edmonton", "Toronto", "Ottawa", "Montreal", "Quebec City"]
# condensed distance matrix, order: pairs (0,1),(0,2),...,(4,5)
dist = np.array([
    820,   # Vancouver-Edmonton
    3350,  # Vancouver-Toronto
    3550,  # Vancouver-Ottawa
    3700,  # Vancouver-Montreal
    3900,  # Vancouver-Quebec City
    2700,  # Edmonton-Toronto
    2900,  # Edmonton-Ottawa
    3050,  # Edmonton-Montreal
    3250,  # Edmonton-Quebec City
    450,   # Toronto-Ottawa
    540,   # Toronto-Montreal
    800,   # Toronto-Quebec City
    200,   # Ottawa-Montreal (closest: merges first, as in the video)
    700,   # Ottawa-Quebec City
    500,   # Montreal-Quebec City
], dtype=float)
Z = linkage(dist, method="average")
fig, ax = plt.subplots(figsize=(8, 4.5))
dendrogram(Z, labels=cities, ax=ax)
ax.set_ylabel("distance (km)")
ax.set_title("Agglomerative clustering: Montreal + Ottawa merge first")
fig.tight_layout()
fig.savefig("Charts/chart-dendrogram.png")
plt.close(fig)

# ---------- 3. Video 2: k-means on three blobs, centroids as red X ----------
X_blobs, _ = make_blobs(n_samples=300, centers=[[0, 0], [6, 6], [0, 7]],
                        cluster_std=1.0, random_state=0)
km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X_blobs)
fig, ax = plt.subplots()
ax.scatter(X_blobs[:, 0], X_blobs[:, 1], c=km.labels_, s=20, cmap="tab10")
ax.scatter(km.cluster_centers_[:, 0], km.cluster_centers_[:, 1],
           marker="X", s=160, color="red", edgecolor="black",
           label="centroids")
ax.set_xlabel("feature 1")
ax.set_ylabel("feature 2")
ax.set_title("K-means, k = 3: points grouped around their centroid")
ax.legend()
fig.tight_layout()
fig.savefig("Charts/chart-kmeans-centroids.png")
plt.close(fig)

# ---------- 4. Video 2: imbalanced clusters, 200 vs 10 points ----------
big = rng.normal([0.0, 0.0], 1.0, (200, 2))
small = rng.normal([3.5, 0.0], 0.4, (10, 2))
X_imb = np.vstack([big, small])
km_imb = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X_imb)
fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)
axes[0].scatter(big[:, 0], big[:, 1], s=18, color="red", label="200 points")
axes[0].scatter(small[:, 0], small[:, 1], s=30, color="blue",
                label="10 points")
axes[0].set_title("True clusters: 200 vs 10")
axes[0].legend()
axes[1].scatter(X_imb[:, 0], X_imb[:, 1], c=km_imb.labels_, s=18,
                cmap="tab10")
axes[1].scatter(km_imb.cluster_centers_[:, 0], km_imb.cluster_centers_[:, 1],
                marker="X", s=140, color="red", edgecolor="black")
axes[1].set_title("K-means result: the small cluster\nconsumes part of the big one")
for ax in axes:
    ax.set_xlabel("feature 1")
axes[0].set_ylabel("feature 2")
fig.suptitle("K-means struggles with imbalanced clusters")
fig.tight_layout()
fig.savefig("Charts/chart-kmeans-imbalanced.png")
plt.close(fig)

# ---------- 5. Video 2: elbow method ----------
inertias = []
ks = range(1, 9)
for k in ks:
    model = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X_blobs)
    inertias.append(model.inertia_)
fig, ax = plt.subplots()
ax.plot(list(ks), inertias, marker="o")
ax.annotate("elbow at k = 3", (3, inertias[2]),
            xytext=(4.2, inertias[2] + 900),
            arrowprops=dict(arrowstyle="->"), fontsize=10)
ax.set_xlabel("k (number of clusters)")
ax.set_ylabel("inertia (within-cluster variance)")
ax.set_title("Elbow method: inertia drops fast, then flattens")
fig.tight_layout()
fig.savefig("Charts/chart-elbow.png")
plt.close(fig)

# ---------- 6. Video 3: DBSCAN core / border / noise points (n = 4) ----------
X_m, _ = make_moons(n_samples=300, noise=0.12, random_state=0)
db = DBSCAN(eps=0.15, min_samples=4).fit(X_m)
core_mask = np.zeros(len(X_m), dtype=bool)
core_mask[db.core_sample_indices_] = True
noise_mask = db.labels_ == -1
border_mask = ~core_mask & ~noise_mask
fig, ax = plt.subplots()
ax.scatter(X_m[core_mask, 0], X_m[core_mask, 1], s=26, color="blue",
           label=f"core points ({core_mask.sum()})")
ax.scatter(X_m[border_mask, 0], X_m[border_mask, 1], s=26, color="orange",
           label=f"border points ({border_mask.sum()})")
ax.scatter(X_m[noise_mask, 0], X_m[noise_mask, 1], s=40, marker="x",
           color="black", label=f"noise ({noise_mask.sum()})")
# show one epsilon neighborhood around a core point
core_idx = db.core_sample_indices_[len(db.core_sample_indices_) // 2]
ax.add_patch(Circle(X_m[core_idx], 0.15, fill=False, edgecolor="red",
                    linestyle="--"))
ax.annotate("epsilon\nneighborhood", X_m[core_idx],
            xytext=(X_m[core_idx, 0] + 0.35, X_m[core_idx, 1] + 0.35),
            fontsize=9, color="red")
ax.set_xlabel("feature 1")
ax.set_ylabel("feature 2")
ax.set_title("DBSCAN point types (min_samples = 4)")
ax.legend()
fig.tight_layout()
fig.savefig("Charts/chart-dbscan-points.png")
plt.close(fig)

# ---------- 7. Video 4: five features, three of them redundant ----------
fig, ax = plt.subplots()
feature_specs = [(1, 1), (1, 1), (1, 1), (5, 2), (10, 1)]  # (mean, variance)
for i, (mean, var) in enumerate(feature_specs, start=1):
    values = rng.normal(mean, np.sqrt(var), 1000)
    ax.hist(values, bins=40, alpha=0.55, label=f"feature {i} (mean {mean})")
ax.set_xlabel("value")
ax.set_ylabel("count")
ax.set_title("Five features: 1-3 are redundant, 4 and 5 stand out")
ax.legend()
fig.tight_layout()
fig.savefig("Charts/chart-feature-clusters.png")
plt.close(fig)

# ---------- 8. Video 5: PCA explained variance (digits) ----------
digits = load_digits()
pca_full = PCA().fit(digits.data)
ratios = pca_full.explained_variance_ratio_[:15]
cumulative = np.cumsum(pca_full.explained_variance_ratio_)[:15]
fig, ax = plt.subplots()
ax.bar(range(1, 16), ratios, alpha=0.7, label="per component")
ax.plot(range(1, 16), cumulative, color="red", marker="o",
        label="cumulative")
ax.set_xlabel("principal component")
ax.set_ylabel("explained variance ratio")
ax.set_title("PCA on digits: first components carry most variance")
ax.legend()
fig.tight_layout()
fig.savefig("Charts/chart-pca-scree.png")
plt.close(fig)

# ---------- 9. Video 5: four 3D blobs projected with PCA vs t-SNE ----------
centers = np.array([[0, 0, 0], [5, 5, 5], [0, 6, 0], [6, 0, 6]], dtype=float)
X_3d, y_3d = make_blobs(n_samples=600, centers=centers, cluster_std=1.6,
                        random_state=0)
X_pca = PCA(n_components=2, random_state=0).fit_transform(X_3d)
X_tsne = TSNE(n_components=2, perplexity=30, random_state=0).fit_transform(X_3d)
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=y_3d, s=16, cmap="tab10")
axes[0].set_title("PCA (linear)")
axes[1].scatter(X_tsne[:, 0], X_tsne[:, 1], c=y_3d, s=16, cmap="tab10")
axes[1].set_title("t-SNE (nonlinear)")
for ax in axes:
    ax.set_xlabel("component 1")
    ax.set_ylabel("component 2")
fig.suptitle("Four 3D blobs projected to 2D")
fig.tight_layout()
fig.savefig("Charts/chart-pca-vs-tsne.png")
plt.close(fig)

print("charts done")
