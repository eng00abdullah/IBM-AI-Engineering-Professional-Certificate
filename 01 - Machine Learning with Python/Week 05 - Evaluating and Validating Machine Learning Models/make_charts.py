# Generates the charts shown in the Week 05 videos.
# Run: ~/venvs/ml/bin/python make_charts.py
# Output: PNG files in Charts/, embedded in the notes.

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris, make_blobs, make_classification
from sklearn.decomposition import PCA
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import precision_recall_curve, silhouette_samples, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy import stats

plt.rcParams["figure.dpi"] = 150
rng = np.random.default_rng(0)

# ---------- 1. Video 1: confusion matrix, pass/fail example ----------
# Consistent with the video: accuracy 70%, recall 4/7 = 57.1% (TP=4, FN=3, FP=3, TN=10)
cm = np.array([[10, 3], [3, 4]])  # rows: true fail/pass, cols: predicted fail/pass
fig, ax = plt.subplots(figsize=(5.2, 4.4))
ax.imshow(cm, cmap="viridis", vmin=0, vmax=12)
labels = [["TN = 10", "FP = 3"], ["FN = 3", "TP = 4"]]
for i in range(2):
    for j in range(2):
        ax.text(j, i, labels[i][j], ha="center", va="center",
                color="white" if cm[i, j] > 5 else "black", fontsize=13)
ax.set_xticks([0, 1], ["predicted fail", "predicted pass"])
ax.set_yticks([0, 1], ["true fail", "true pass"])
ax.set_title("Confusion matrix: pass/fail example\naccuracy 70%, recall 4/7 = 57.1%")
fig.tight_layout()
fig.savefig("Charts/chart-confusion-matrix.png")
plt.close(fig)

# ---------- 2. Video 1: precision vs recall tradeoff over thresholds ----------
X, y = make_classification(n_samples=1000, n_features=10, n_informative=5,
                           weights=[0.9, 0.1], random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
clf = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
proba = clf.predict_proba(Xte)[:, 1]
prec, rec, thr = precision_recall_curve(yte, proba)
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.plot(thr, prec[:-1], label="precision")
ax.plot(thr, rec[:-1], label="recall")
ax.set_xlabel("decision threshold")
ax.set_ylabel("score")
ax.set_title("Raising the threshold trades recall for precision")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("Charts/chart-precision-recall-tradeoff.png")
plt.close(fig)

# ---------- 3. Video 2: regression errors around the fitted line ----------
x = np.linspace(40, 100, 40)
y_true = 0.8 * x + 15 + rng.normal(0, 6, size=x.shape)
reg = LinearRegression().fit(x.reshape(-1, 1), y_true)
y_pred = reg.predict(x.reshape(-1, 1))
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for xi, yt, yp in zip(x, y_true, y_pred):
    ax.plot([xi, xi], [yt, yp], color="grey", lw=0.9, alpha=0.7)
ax.scatter(x, y_true, color="tab:blue", s=28, label="actual grades")
ax.plot(x, y_pred, color="tab:red", lw=2, label="fitted line")
ax.set_xlabel("midterm score")
ax.set_ylabel("final exam grade")
ax.set_title("Errors: predicted minus actual, point by point")
ax.legend()
fig.tight_layout()
fig.savefig("Charts/chart-regression-errors.png")
plt.close(fig)

# ---------- 4. Video 2: original vs Box-Cox vs log target fits ----------
n = 300
x1 = rng.normal(0, 1, n)
y_raw = np.exp(0.7 * x1 + rng.normal(0, 0.45, n))  # log-normal target
y_bc, _ = stats.boxcox(y_raw)
y_log = np.log(y_raw)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharex=True)
for ax, yy, title in zip(axes, [y_raw, y_bc, y_log],
                         ["original target", "Box-Cox target", "log target"]):
    r = LinearRegression().fit(x1.reshape(-1, 1), yy)
    xs = np.linspace(-2.5, 2.5, 50)
    ax.scatter(x1, yy, s=10, alpha=0.6)
    ax.plot(xs, r.predict(xs.reshape(-1, 1)), color="tab:red", lw=2)
    ax.set_title(f"{title}\nR2 = {r.score(x1.reshape(-1, 1), yy):.2f}")
    ax.set_xlabel("feature")
fig.suptitle("Transforming a skewed target improves the linear fit")
fig.tight_layout()
fig.savefig("Charts/chart-r2-transforms.png")
plt.close(fig)

# ---------- 5. Video 3: silhouette plot, well-separated blobs ----------
Xb, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.6, random_state=0)
labels = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(Xb)
sil = silhouette_samples(Xb, labels)
avg = silhouette_score(Xb, labels)
fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
axes[0].scatter(Xb[:, 0], Xb[:, 1], c=labels, s=16, cmap="tab10")
axes[0].set_title("k-means clusters")
y_lower = 10
for c in range(3):
    vals = np.sort(sil[labels == c])
    y_upper = y_lower + len(vals)
    axes[1].fill_betweenx(np.arange(y_lower, y_upper), 0, vals, alpha=0.8)
    y_lower = y_upper + 10
axes[1].axvline(avg, color="red", ls="--", label=f"average = {avg:.2f}")
axes[1].set_xlabel("silhouette coefficient")
axes[1].set_ylabel("points per cluster")
axes[1].set_title("Silhouette plot")
axes[1].legend()
fig.suptitle("Well-separated blobs: high silhouette score")
fig.tight_layout()
fig.savefig("Charts/chart-silhouette.png")
plt.close(fig)

# ---------- 6. Video 3: PCA explained variance on iris ----------
iris = load_iris()
Xs = StandardScaler().fit_transform(iris.data)
pca = PCA().fit(Xs)
evr = pca.explained_variance_ratio_
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.bar(range(1, 5), evr, alpha=0.75, label="per component")
ax.plot(range(1, 5), np.cumsum(evr), color="red", ls="--", marker="o",
        label="cumulative")
ax.set_xticks(range(1, 5), ["PC1", "PC2", "PC3", "PC4"])
ax.set_ylabel("explained variance ratio")
ax.set_title("Iris PCA: first two components hold most of the variance")
ax.legend()
fig.tight_layout()
fig.savefig("Charts/chart-pca-variance.png")
plt.close(fig)

# ---------- 7. Video 4: K-fold cross-validation diagram ----------
K = 5
fig, ax = plt.subplots(figsize=(7.2, 3.8))
for fold in range(K):
    for part in range(K):
        color = "tab:orange" if part == fold else "tab:blue"
        ax.add_patch(Rectangle((part, K - 1 - fold), 0.92, 0.8, color=color))
ax.set_xlim(-0.1, K)
ax.set_ylim(-0.4, K)
ax.set_xticks(np.arange(K) + 0.46, [f"fold {i+1}" for i in range(K)])
ax.set_yticks(np.arange(K) + 0.4, [f"round {K-i}" for i in range(K)])
ax.set_title("5-fold CV: orange = validation fold, blue = training folds")
for spine in ax.spines.values():
    spine.set_visible(False)
fig.tight_layout()
fig.savefig("Charts/chart-kfold.png")
plt.close(fig)

# ---------- 8. Video 4: skewed target, Box-Cox and log transforms ----------
y_skew = rng.lognormal(mean=0.5, sigma=0.9, size=2000)
y_bc2, _ = stats.boxcox(y_skew)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
for ax, yy, title in zip(axes, [y_skew, y_bc2, np.log(y_skew)],
                         ["skewed target", "Box-Cox transform", "log transform"]):
    ax.hist(yy, bins=40, color="tab:blue", alpha=0.8)
    ax.set_title(title)
fig.suptitle("Transforms reduce the skewness of the target")
fig.tight_layout()
fig.savefig("Charts/chart-skewed-target.png")
plt.close(fig)

# ---------- 9. Video 5: sparse coefficients, low SNR (video simulation) ----------
p, n = 100, 80
true_coef = np.zeros(p)
true_coef[[5, 25, 45, 65, 85]] = [3.0, -2.5, 2.0, 2.8, -2.2]
Xr = rng.normal(0, 1, (n, p))
yr = Xr @ true_coef + rng.normal(0, 3.0, n)  # low SNR
models = {"linear": LinearRegression(), "ridge": Ridge(alpha=10.0),
          "lasso": Lasso(alpha=0.3, max_iter=5000)}
fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
for ax, (name, m) in zip(axes, models.items()):
    m.fit(Xr, yr)
    ax.scatter(range(p), true_coef, color="black", s=22, label="true")
    ax.scatter(range(p), m.coef_, color="tab:red", s=14, alpha=0.75, label=name)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_title(name)
    ax.set_xlabel("feature index")
    ax.legend(fontsize=8)
axes[0].set_ylabel("coefficient")
fig.suptitle("Sparse coefficients, low SNR: lasso finds the zeros")
fig.tight_layout()
fig.savefig("Charts/chart-coefficient-shrinkage.png")
plt.close(fig)

# ---------- 10. Video 5: regularization path (coefficients vs alpha) ----------
alphas = np.logspace(-2, 2.5, 40)
fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
for ax, Model, title in [(axes[0], Ridge, "ridge (L2)"),
                         (axes[1], Lasso, "lasso (L1)")]:
    paths = []
    for a in alphas:
        m = Model(alpha=a, max_iter=5000) if Model is Lasso else Model(alpha=a)
        paths.append(m.fit(Xr, yr).coef_)
    paths = np.array(paths)
    for j in range(p):
        lw = 1.6 if true_coef[j] != 0 else 0.5
        alpha_line = 0.9 if true_coef[j] != 0 else 0.35
        ax.plot(alphas, paths[:, j], lw=lw, alpha=alpha_line)
    ax.set_xscale("log")
    ax.set_xlabel("lambda (alpha)")
    ax.set_title(title)
    ax.axhline(0, color="grey", lw=0.8)
axes[0].set_ylabel("coefficient")
fig.suptitle("Bigger lambda shrinks coefficients; lasso zeroes them out")
fig.tight_layout()
fig.savefig("Charts/chart-regularization-path.png")
plt.close(fig)

# ---------- 11. Video 6: leakage vs proper pipeline schematic ----------
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
for ax in axes:
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
# left: leaky
ax = axes[0]
ax.set_title("Leakage: statistics from all the data", fontsize=11)
ax.add_patch(Rectangle((1, 7), 8, 2, color="tab:red", alpha=0.35))
ax.text(5, 8, "whole dataset\n(train + test)", ha="center", va="center")
ax.add_patch(Rectangle((1, 4), 8, 2, color="tab:red", alpha=0.55))
ax.text(5, 5, "feature = average price\nof ALL homes", ha="center", va="center")
ax.add_patch(Rectangle((1, 1), 8, 2, color="tab:red", alpha=0.8))
ax.text(5, 2, "great test score,\nfails in production", ha="center",
        va="center", color="white")
for y0 in (7, 4):
    ax.add_patch(FancyArrowPatch((5, y0), (5, y0 - 1), arrowstyle="->",
                                 mutation_scale=16))
# right: proper
ax = axes[1]
ax.set_title("Proper: fit on train only", fontsize=11)
ax.add_patch(Rectangle((0.5, 7), 4.2, 2, color="tab:blue", alpha=0.5))
ax.text(2.6, 8, "train set", ha="center", va="center", color="white")
ax.add_patch(Rectangle((5.3, 7), 4.2, 2, color="tab:green", alpha=0.5))
ax.text(7.4, 8, "test set\n(untouched)", ha="center", va="center",
        color="white")
ax.add_patch(Rectangle((0.5, 4), 4.2, 2, color="tab:blue", alpha=0.75))
ax.text(2.6, 5, "fit pipeline\non train", ha="center", va="center",
        color="white")
ax.add_patch(Rectangle((5.3, 4), 4.2, 2, color="tab:green", alpha=0.75))
ax.text(7.4, 5, "apply to test", ha="center", va="center", color="white")
ax.add_patch(Rectangle((1, 1), 8, 2, color="tab:green", alpha=0.9))
ax.text(5, 2, "honest estimate of\nreal-world performance", ha="center",
        va="center", color="white")
ax.add_patch(FancyArrowPatch((2.6, 7), (2.6, 6), arrowstyle="->",
                             mutation_scale=16))
ax.add_patch(FancyArrowPatch((4.7, 5), (5.3, 5), arrowstyle="->",
                             mutation_scale=16))
ax.add_patch(FancyArrowPatch((5, 4), (5, 3), arrowstyle="->",
                             mutation_scale=16))
fig.tight_layout()
fig.savefig("Charts/chart-data-leakage.png")
plt.close(fig)

# ---------- 12. Video 6: time-series split, 4 folds ----------
fig, ax = plt.subplots(figsize=(7.2, 3.8))
for fold in range(4):
    train_end = 2 + fold  # expanding training window
    for part in range(6):
        if part < train_end:
            color = "tab:blue"
        elif part == train_end:
            color = "tab:orange"
        else:
            color = "lightgrey"
        ax.add_patch(Rectangle((part, 3 - fold), 0.92, 0.8, color=color))
ax.set_xlim(-0.1, 6)
ax.set_ylim(-0.4, 4)
ax.set_xticks(np.arange(6) + 0.46, [f"t{i+1}" for i in range(6)])
ax.set_yticks(np.arange(4) + 0.4, [f"split {4-i}" for i in range(4)])
ax.set_title("Time-series split: train on the past, validate on the future")
for spine in ax.spines.values():
    spine.set_visible(False)
fig.tight_layout()
fig.savefig("Charts/chart-timeseries-split.png")
plt.close(fig)

print("charts done")
