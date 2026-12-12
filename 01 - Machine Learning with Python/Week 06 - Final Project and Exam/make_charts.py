# Generates the charts for the Week 06 wrap-up note and cheat sheet.
# Run: ~/venvs/ml/bin/python make_charts.py
# Output: PNG files in Charts/, embedded in the notes.

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["figure.dpi"] = 150

C_SUP = "#2e7d6b"
C_UNS = "#7d4a9e"
C_BOX = "#eef3f6"
C_EDGE = "#44546a"


def box(ax, x, y, w, h, text, fc=C_BOX, tc="black", fs=10, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.03",
                                fc=fc, ec=C_EDGE, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, fontweight="bold" if bold else "normal")


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->",
                                 mutation_scale=13, color=C_EDGE, lw=1.2))


# ---------- 1. Algorithm map of the whole course ----------
fig, ax = plt.subplots(figsize=(10.5, 6.2))
ax.set_xlim(0, 10.5); ax.set_ylim(0, 6.2); ax.axis("off")
box(ax, 4.15, 5.45, 2.2, 0.55, "Machine Learning", fc=C_EDGE, tc="white", fs=12, bold=True)
box(ax, 1.6, 4.55, 3.2, 0.55, "Supervised (labeled data)", fc=C_SUP, tc="white", fs=11, bold=True)
box(ax, 5.9, 4.55, 3.4, 0.55, "Unsupervised (no labels)", fc=C_UNS, tc="white", fs=11, bold=True)
arrow(ax, 4.9, 5.45, 3.4, 5.12); arrow(ax, 5.6, 5.45, 7.4, 5.12)

box(ax, 0.25, 3.75, 2.9, 0.5, "Regression\n(continuous target)", fs=10, bold=True)
box(ax, 3.45, 3.75, 2.9, 0.5, "Classification\n(categorical target)", fs=10, bold=True)
arrow(ax, 2.6, 4.55, 1.8, 4.28); arrow(ax, 3.9, 4.55, 4.7, 4.28)
box(ax, 0.25, 1.55, 2.9, 2.0,
    "Linear regression\nMultiple / polynomial\nRidge / Lasso\nRegression tree\nKNN / SVM (regressor)", fs=9.5)
box(ax, 3.45, 1.55, 2.9, 2.0,
    "Logistic regression\nKNN\nSVM\nDecision tree\nRandom forest / XGBoost", fs=9.5)
arrow(ax, 1.7, 3.75, 1.7, 3.58); arrow(ax, 4.9, 3.75, 4.9, 3.58)

box(ax, 6.65, 3.75, 2.9, 0.5, "Clustering\n(find groups)", fs=10, bold=True)
box(ax, 6.65, 2.55, 2.9, 0.95, "K-means\nDBSCAN / HDBSCAN\nHierarchical", fs=9.5)
arrow(ax, 7.6, 4.55, 7.9, 4.28); arrow(ax, 8.1, 3.75, 8.1, 3.53)
box(ax, 6.65, 1.55, 2.9, 0.8, "Dimension reduction\nPCA, t-SNE, UMAP", fs=9.5)
arrow(ax, 8.1, 2.55, 8.1, 2.38)

ax.text(5.25, 0.95, "Evaluate everything: train/validation/test split, cross-validation,\n"
        "metrics matched to the task, no data leakage",
        ha="center", va="center", fontsize=10.5,
        bbox=dict(boxstyle="round,pad=0.45", fc="#fdf3e3", ec="#c98a2d", lw=1.2))
ax.set_title("The algorithms of this course, by problem type", fontsize=13, pad=10)
fig.tight_layout()
fig.savefig("Charts/chart-algorithm-map.png")
plt.close(fig)

# ---------- 2. Model selection flowchart ----------
fig, ax = plt.subplots(figsize=(9.5, 6.4))
ax.set_xlim(0, 9.5); ax.set_ylim(0, 6.4); ax.axis("off")
box(ax, 3.55, 5.65, 2.4, 0.55, "Do you have labels?", fc=C_EDGE, tc="white", fs=11, bold=True)
box(ax, 1.1, 4.75, 3.0, 0.55, "Yes: supervised learning", fc=C_SUP, tc="white", fs=10.5, bold=True)
box(ax, 5.6, 4.75, 3.0, 0.55, "No: unsupervised learning", fc=C_UNS, tc="white", fs=10.5, bold=True)
arrow(ax, 4.3, 5.65, 2.9, 5.33); arrow(ax, 5.2, 5.65, 6.9, 5.33)

box(ax, 0.7, 3.85, 3.8, 0.55, "Target continuous or categorical?", fs=10.5, bold=True)
arrow(ax, 2.6, 4.75, 2.6, 4.43)
box(ax, 0.15, 2.8, 2.3, 0.85, "Continuous:\nregression\n(MAE, RMSE, R2)", fs=9.5)
box(ax, 2.75, 2.8, 2.3, 0.85, "Categorical:\nclassification\n(precision, recall, F1)", fs=9.5)
arrow(ax, 1.9, 3.85, 1.4, 3.68); arrow(ax, 3.3, 3.85, 3.8, 3.68)

box(ax, 5.6, 3.85, 3.0, 0.55, "Groups or fewer features?", fs=10.5, bold=True)
arrow(ax, 7.1, 4.75, 7.1, 4.43)
box(ax, 5.15, 2.8, 1.95, 0.85, "Groups:\nclustering\n(silhouette)", fs=9.5)
box(ax, 7.4, 2.8, 1.95, 0.85, "Fewer features:\nPCA / t-SNE\n(explained var.)", fs=9.5)
arrow(ax, 6.5, 3.85, 6.2, 3.68); arrow(ax, 7.7, 3.85, 8.2, 3.68)

box(ax, 1.9, 1.55, 5.7, 0.85,
    "Then, whatever you picked: split train/validation/test,\ntune with cross-validation, test once, watch for leakage",
    fc="#fdf3e3", fs=10.5)
for x in (1.3, 3.9, 6.1, 8.3):
    arrow(ax, x, 2.8, 4.75, 2.43)
ax.set_title("Choosing a model: start from the problem, not the algorithm",
             fontsize=13, pad=10)
fig.tight_layout()
fig.savefig("Charts/chart-model-selection.png")
plt.close(fig)

# ---------- 3. The ML pipeline ----------
fig, ax = plt.subplots(figsize=(10.5, 2.9))
ax.set_xlim(0, 10.5); ax.set_ylim(0, 2.9); ax.axis("off")
steps = ["Data", "Preprocess\n(clean, scale,\nencode)", "Split\ntrain / val / test",
         "Train\n(fit)", "Validate\n(cross-validation,\ntune)", "Test once\n(final score)",
         "Deploy\n(predict)"]
w, gap, y, h = 1.32, 0.16, 1.05, 1.05
x = 0.12
for i, s in enumerate(steps):
    fc = C_SUP if i in (3, 4) else C_BOX
    tc = "white" if i in (3, 4) else "black"
    box(ax, x, y, w, h, s, fc=fc, tc=tc, fs=9.5, bold=(i in (3, 4)))
    if i < len(steps) - 1:
        arrow(ax, x + w + 0.01, y + h / 2, x + w + gap - 0.01, y + h / 2)
    x += w + gap
ax.annotate("", xy=(2.6, 0.62), xytext=(8.9, 0.62),
            arrowprops=dict(arrowstyle="->", color="#c98a2d", lw=1.4,
                            connectionstyle="arc3,rad=0.12"))
ax.text(5.25, 0.28, "iterate: errors on validation send you back to features and models "
        "(never to the test set)", ha="center", fontsize=10, color="#8a5a12")
ax.set_title("The machine learning pipeline, end to end", fontsize=13, pad=8)
fig.tight_layout()
fig.savefig("Charts/chart-pipeline.png")
plt.close(fig)

print("charts done")
