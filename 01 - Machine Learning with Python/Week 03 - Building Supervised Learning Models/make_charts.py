# Generates the charts shown in the Week 03 videos.
# Run: ~/venvs/ml/bin/python make_charts.py
# Output: PNG files in Charts/, embedded in the notes.

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch

plt.rcParams["figure.dpi"] = 150
rng = np.random.default_rng(0)

# ---------- 1. Video 1: two classes and the decision boundary ----------
c1 = rng.normal([1.5, 2.0], 0.6, (30, 2))
c2 = rng.normal([4.0, 4.0], 0.6, (30, 2))
fig, ax = plt.subplots()
ax.scatter(c1[:, 0], c1[:, 1], s=35, label="class A")
ax.scatter(c2[:, 0], c2[:, 1], s=35, marker="x", label="class B")
xs = np.linspace(0, 6, 100)
ax.plot(xs, -xs + 5.5, color="red", label="decision boundary")
ax.scatter([3.0], [2.5], s=90, marker="*", color="black", zorder=5,
           label="new point")
ax.set_xlabel("feature 1")
ax.set_ylabel("feature 2")
ax.set_title("Classification: the decision boundary separates the classes")
ax.legend()
fig.tight_layout()
fig.savefig("Charts/chart-class-boundary.png")
plt.close(fig)

# ---------- 2. Video 2: the tennis decision tree ----------
fig, ax = plt.subplots(figsize=(8, 5))
ax.set_xlim(0, 10)
ax.set_ylim(0, 6)
ax.axis("off")

def box(x, y, w, h, text, facecolor="white"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.08",
                                facecolor=facecolor, edgecolor="black"))
    ax.text(x, y, text, ha="center", va="center", fontsize=9)

def arrow(x1, y1, x2, y2, label=None):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->",
                                 color="black", lw=1))
    if label:
        ax.text((x1 + x2) / 2 + 0.15, (y1 + y2) / 2, label, fontsize=8)

box(5, 5.4, 2.2, 0.7, "Outlook?")
box(1.8, 3.9, 2.2, 0.7, "Humidity?")
box(5.0, 3.9, 2.0, 0.7, "Yes", facecolor="#d9ead3")
box(8.2, 3.9, 2.2, 0.7, "Wind?")
box(0.9, 2.2, 1.4, 0.7, "No", facecolor="#f4cccc")
box(2.9, 2.2, 1.4, 0.7, "Yes", facecolor="#d9ead3")
box(7.3, 2.2, 1.4, 0.7, "Yes", facecolor="#d9ead3")
box(9.1, 2.2, 1.4, 0.7, "No", facecolor="#f4cccc")
arrow(4.3, 5.05, 2.3, 4.25, "sunny")
arrow(5.0, 5.05, 5.0, 4.25, "overcast")
arrow(5.7, 5.05, 7.7, 4.25, "rainy")
arrow(1.4, 3.55, 1.0, 2.55, "high")
arrow(2.2, 3.55, 2.8, 2.55, "normal")
arrow(7.8, 3.55, 7.4, 2.55, "weak")
arrow(8.6, 3.55, 9.0, 2.55, "strong")
ax.set_title("Tennis decision tree: Outlook -> Humidity / Wind -> Play?")
fig.tight_layout()
fig.savefig("Charts/chart-tennis-tree.png")
plt.close(fig)

# ---------- 3. Video 3: regression tree step prediction (house size vs price) ----------
size = np.array([900, 1100, 1300, 1600, 1800, 2100, 2300, 2600, 2900, 3200])
price = np.array([185, 205, 225, 240, 255, 300, 320, 380, 410, 440])
fig, ax = plt.subplots()
ax.scatter(size, price, s=40, label="houses")
ax.hlines(215, 800, 1500, colors="red", label="leaf prediction: $215k")
ax.hlines(252, 1500, 2500, colors="red")
ax.hlines(410, 2500, 3400, colors="red")
ax.vlines([1500, 2500], 150, 470, colors="gray", linestyles="--")
ax.annotate("one leaf: 200, 220, 210, 230, 240\naverage = $220k",
            (1150, 330), fontsize=9)
ax.set_xlabel("house size (sq ft)")
ax.set_ylabel("price ($1000s)")
ax.set_title("Regression tree: piecewise-constant predictions")
ax.set_ylim(150, 480)
ax.legend()
fig.tight_layout()
fig.savefig("Charts/chart-regtree.png")
plt.close(fig)

# ---------- 4. Video 4: SVM margin with support vectors ----------
c1 = rng.normal([1.5, 1.5], 0.5, (20, 2))
c2 = rng.normal([3.5, 3.5], 0.5, (20, 2))
fig, ax = plt.subplots()
ax.scatter(c1[:, 0], c1[:, 1], s=35, label="circles")
ax.scatter(c2[:, 0], c2[:, 1], s=35, marker="^", label="triangles")
xs = np.linspace(0, 5, 100)
ax.plot(xs, -xs + 5, color="black", label="hyperplane")
ax.plot(xs, -xs + 5.7, color="gray", linestyle="--")
ax.plot(xs, -xs + 4.3, color="gray", linestyle="--")
ax.annotate("margin", (2.9, 2.6), fontsize=9)
for p in ([2.2, 2.8], [2.8, 2.2]):
    ax.add_patch(Circle(p, 0.28, fill=False, edgecolor="red", lw=1.5))
ax.text(2.2, 3.2, "support\nvectors", fontsize=8, color="red", ha="center")
ax.set_xlabel("feature 1")
ax.set_ylabel("feature 2")
ax.set_title("SVM: the hyperplane maximizes the margin")
ax.set_xlim(0, 5)
ax.set_ylim(0, 5)
ax.legend()
fig.tight_layout()
fig.savefig("Charts/chart-svm-margin.png")
plt.close(fig)

# ---------- 5. Video 4: kernel trick, concentric circles ----------
theta = rng.uniform(0, 2 * np.pi, 60)
r_in = rng.uniform(0, 0.9, 60)
r_out = rng.uniform(1.6, 2.5, 60)
fig, ax = plt.subplots()
ax.scatter(r_in * np.cos(theta), r_in * np.sin(theta), s=30, color="red",
           label="inner class")
ax.scatter(r_out * np.cos(theta), r_out * np.sin(theta), s=30, color="blue",
           label="outer class")
ax.set_aspect("equal")
ax.set_xlabel("feature 1")
ax.set_ylabel("feature 2")
ax.set_title("Concentric circles: no straight line can separate them")
ax.legend()
fig.tight_layout()
fig.savefig("Charts/chart-kernel.png")
plt.close(fig)

# ---------- 6. Video 5: KNN majority vote, K = 3 ----------
red = rng.normal([1.5, 2.0], 0.7, (18, 2))
blue = rng.normal([3.5, 3.5], 0.7, (18, 2))
query = np.array([2.7, 2.6])
fig, ax = plt.subplots()
ax.scatter(red[:, 0], red[:, 1], s=40, color="red", label="red class")
ax.scatter(blue[:, 0], blue[:, 1], s=40, color="blue", label="blue class")
ax.scatter([query[0]], [query[1]], s=120, marker="*", color="black",
           zorder=5, label="new point")
circle = Circle(query, 1.05, fill=False, edgecolor="black", linestyle="--")
ax.add_patch(circle)
ax.annotate("K = 3: 2 red, 1 blue\n-> classified red", (3.0, 1.3), fontsize=9)
ax.set_xlabel("feature 1")
ax.set_ylabel("feature 2")
ax.set_title("KNN: the K nearest neighbors vote")
ax.legend()
fig.tight_layout()
fig.savefig("Charts/chart-knn.png")
plt.close(fig)

# ---------- 7. Video 6: dartboards, bias vs variance ----------
fig, axes = plt.subplots(2, 2, figsize=(7, 7))
titles = ["low bias, low variance", "low bias, high variance",
          "high bias, low variance", "high bias, high variance"]
centers = [(0.0, 0.0), (0.0, 0.0), (0.5, 0.5), (0.5, 0.5)]
spreads = [0.12, 0.45, 0.12, 0.45]
for ax, title, center, spread in zip(axes.flat, titles, centers, spreads):
    for r in [1.0, 0.66, 0.33]:
        ax.add_patch(Circle((0, 0), r, fill=False, edgecolor="black", lw=1))
    # keep every dart on the board (radius < 0.95 from the center)
    pts = []
    while len(pts) < 8:
        p = rng.normal(center, spread, 2)
        if np.hypot(p[0], p[1]) < 0.95:
            pts.append(p)
    pts = np.array(pts)
    ax.scatter(pts[:, 0], pts[:, 1], s=25, color="red", zorder=5)
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle("Dartboards: bias is how on-target, variance is how spread out")
fig.tight_layout()
fig.savefig("Charts/chart-dartboard.png")
plt.close(fig)

# ---------- 8. Video 6: OLS fit, bias 0.22 vs shifted fit, bias 4.22 ----------
x = np.linspace(0, 10, 40)
y_true = 0.5 * x + 1.0
y_obs = y_true + rng.normal(0, 0.8, size=x.shape)
ols = np.polyfit(x, y_obs, 1)
fig, ax = plt.subplots()
ax.scatter(x, y_obs, s=20, label="data")
ax.plot(x, np.polyval(ols, x), color="blue",
        label="OLS fit (bias 0.22)")
ax.plot(x, np.polyval(ols, x) - 4, color="red",
        label="same model shifted down 4 (bias 4.22)")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("Prediction bias: how far predictions sit from the truth")
ax.legend()
fig.tight_layout()
fig.savefig("Charts/chart-ols-bias.png")
plt.close(fig)

# ---------- 9. Video 6: bias and variance vs model complexity ----------
cplx = np.linspace(0, 10, 200)
bias = 4.5 * np.exp(-0.55 * cplx)
variance = 0.06 * cplx ** 2
total = bias + variance + 0.8
fig, ax = plt.subplots()
ax.plot(cplx, bias, color="blue", label="bias (falls)")
ax.plot(cplx, variance, color="green", label="variance (rises)")
ax.plot(cplx, total, color="red", linestyle="--", label="total error")
best = cplx[np.argmin(total)]
ax.axvline(best, color="black", linestyle=":", label=f"sweet spot (~{best:.1f})")
ax.set_xlabel("model complexity")
ax.set_ylabel("error")
ax.set_title("Bias-variance tradeoff: underfit <-> overfit")
ax.legend()
fig.tight_layout()
fig.savefig("Charts/chart-bias-variance.png")
plt.close(fig)

# ---------- 10. Video 6: bagging, many wiggly fits and their average ----------
x = np.linspace(0, 10, 200)
y_true = np.sin(x) * 2 + 0.1 * x
fig, ax = plt.subplots()
ax.plot(x, y_true, color="black", lw=1.5, label="true pattern")
fits = []
for _ in range(8):
    xs = rng.uniform(0, 10, 12)
    ys = np.sin(xs) * 2 + 0.1 * xs + rng.normal(0, 1.2, size=xs.shape)
    coef = np.polyfit(xs, ys, 5)
    fit = np.polyval(coef, x)
    fits.append(fit)
    ax.plot(x, fit, color="gray", alpha=0.5, lw=1)
avg = np.mean(fits, axis=0)
ax.plot(x, avg, color="red", linestyle="--", lw=2,
        label="bagged average (smoother)")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("Bagging: averaging many fits cuts the variance")
ax.legend()
fig.tight_layout()
fig.savefig("Charts/chart-bagging.png")
plt.close(fig)

print("charts done")
