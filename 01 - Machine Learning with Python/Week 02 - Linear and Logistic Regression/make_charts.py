# Generates the charts shown in the Week 02 videos.
# Run: ~/venvs/ml/bin/python make_charts.py
# Output: PNG files in this same folder, embedded in the notes.

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (needed for 3D plots)

plt.rcParams["figure.dpi"] = 150

# ---------- 1. Video 2: scatter plot + best fit line (engine size vs fuel use) ----------
engine = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5])
fuel = np.array([2.7, 3.8, 5.3, 6.4, 7.9, 9.0, 10.5, 11.6, 13.1, 14.2])
theta1 = np.sum(engine * fuel) / np.sum(engine ** 2)  # slope through origin, ~2.6
theta0 = np.mean(fuel - theta1 * engine)
x_line = np.linspace(0.5, 6.0, 100)
fig, ax = plt.subplots()
ax.scatter(engine, fuel, s=40, label="actual data")
ax.plot(x_line, theta0 + theta1 * x_line, label="best fit line")
ax.set_xlabel("Engine size")
ax.set_ylabel("Fuel consumption")
ax.set_title("Simple linear regression: fuel consumption vs engine size")
ax.legend()
fig.tight_layout()
fig.savefig("Charts/chart-scatter-line.png")
plt.close(fig)

# ---------- 2. Video 2: MSE cost curve vs theta1 (convex, one minimum) ----------
t1 = np.linspace(0, 5, 200)
mse = np.mean((fuel[:, None] - t1[None, :] * engine[:, None]) ** 2, axis=0)
fig, ax = plt.subplots()
ax.plot(t1, mse)
ax.axvline(theta1, color="red", linestyle="--", label=f"minimum at theta1 = {theta1:.2f}")
ax.set_xlabel("theta1")
ax.set_ylabel("MSE")
ax.set_title("MSE cost function vs theta1")
ax.legend()
fig.tight_layout()
fig.savefig("Charts/chart-mse-curve.png")
plt.close(fig)

# ---------- 3. Video 3: bowl-shaped cost surface J(theta1, theta2) ----------
th1 = np.linspace(-1, 5, 60)
th2 = np.linspace(-1, 7, 60)
T1, T2 = np.meshgrid(th1, th2)
J = (T1 - 2.0) ** 2 + (T2 - 3.0) ** 2
fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(T1, T2, J, cmap="viridis", alpha=0.9)
ax.scatter([2.0], [3.0], [0.0], color="red", s=60, label="minimum (2, 3)")
ax.set_xlabel("theta1")
ax.set_ylabel("theta2")
ax.set_zlabel("Cost J")
ax.set_title("Cost function bowl: J(theta1, theta2)")
fig.tight_layout()
fig.savefig("Charts/chart-bowl.png")
plt.close(fig)

# ---------- 4. Video 4: polynomial fits degree 1, 2, 10 (underfit / good / overfit) ----------
rng = np.random.default_rng(0)
x = np.linspace(0, 10, 100)
y_true = 0.5 * x ** 2 - 2 * x + 3
x_train = rng.uniform(0, 10, 15)
y_train = 0.5 * x_train ** 2 - 2 * x_train + 3 + rng.normal(0, 5, size=x_train.shape)
fig, ax = plt.subplots()
ax.scatter(x_train, y_train, s=25, label="training data")
for degree, color in [(1, "orange"), (2, "green"), (10, "red")]:
    coef = np.polyfit(x_train, y_train, degree)
    ax.plot(x, np.polyval(coef, x), color=color, label=f"degree {degree}")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("Polynomial regression: degree 1 (underfit), 2 (good), 10 (overfit)")
ax.legend()
fig.tight_layout()
fig.savefig("Charts/chart-poly.png")
plt.close(fig)

# ---------- 5. Video 5: sigmoid S-curve ----------
z = np.linspace(-6, 6, 200)
sigmoid = 1 / (1 + np.exp(-z))
fig, ax = plt.subplots()
ax.plot(z, sigmoid)
ax.scatter([0], [0.5], color="red", zorder=5)
ax.annotate("z = 0, sigmoid = 0.5", (0, 0.5), textcoords="offset points",
            xytext=(15, -25))
ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
ax.set_xlabel("z = theta^T x")
ax.set_ylabel("sigmoid(z)")
ax.set_title("Sigmoid function")
ax.set_ylim(-0.05, 1.05)
fig.tight_layout()
fig.savefig("Charts/chart-sigmoid.png")
plt.close(fig)

# ---------- 6. Video 6: log loss vs predicted probability ----------
p = np.linspace(0.01, 0.99, 200)
loss_y1 = -np.log(p)
loss_y0 = -np.log(1 - p)
fig, ax = plt.subplots()
ax.plot(p, loss_y1, label="actual class y = 1")
ax.plot(p, loss_y0, label="actual class y = 0")
ax.set_xlabel("predicted probability of class 1")
ax.set_ylabel("log loss")
ax.set_title("Log loss: confident wrong predictions cost the most")
ax.set_ylim(0, 5)
ax.legend()
fig.tight_layout()
fig.savefig("Charts/chart-logloss.png")
plt.close(fig)

print("charts done")
