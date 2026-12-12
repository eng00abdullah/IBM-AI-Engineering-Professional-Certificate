# Week 02 - Linear and Logistic Regression
# Run: ~/venvs/ml/bin/python week02_code.py
# Needs: pip install scikit-learn numpy

import numpy as np
from sklearn.datasets import make_regression, load_breast_cancer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

np.random.seed(0)

# ---------- 1. Simple linear regression: engine size -> fuel consumption ----------
# Fake data that looks like the video example: bigger engine, more fuel used.
engine_size = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5])
fuel = np.array([2.7, 3.8, 5.3, 6.4, 7.9, 9.0, 10.5, 11.6, 13.1, 14.2])

# Gradient descent by hand (video 2): find theta1 that minimizes MSE.
theta1 = 0.0
lr = 0.001
for i in range(2000):
    pred = theta1 * engine_size
    grad = (-2 / len(engine_size)) * np.sum(engine_size * (fuel - pred))
    theta1 -= lr * grad
print("1. Simple linear regression by hand")
print("   theta1 (slope) =", round(theta1, 2))

# Same thing with sklearn, with intercept.
model = LinearRegression().fit(engine_size.reshape(-1, 1), fuel)
print("   sklearn: slope =", round(model.coef_[0], 2), " intercept =", round(model.intercept_, 2))
print("   MSE =", round(mean_squared_error(fuel, model.predict(engine_size.reshape(-1, 1))), 2))

# ---------- 2. Multiple linear regression: several features -> CO2 ----------
# Features: engine size, cylinders, fuel consumption. Target: CO2.
X, y = make_regression(n_samples=200, n_features=3, noise=10.0, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
multi = LinearRegression().fit(X_train, y_train)
print("\n2. Multiple linear regression")
print("   coefficients =", np.round(multi.coef_, 2), " intercept =", round(multi.intercept_, 2))
print("   test MSE =", round(mean_squared_error(y_test, multi.predict(X_test)), 2))

# ---------- 3. Polynomial regression: degree 1 vs 2 vs 10 (overfitting) ----------
# Data follows a quadratic trend, like the video example.
# Small training set (15 points) so a high-degree model clearly overfits.
rng = np.random.default_rng(0)
x_train = rng.uniform(0, 10, 15)
y_train = 0.5 * x_train ** 2 - 2 * x_train + 3 + rng.normal(0, 5, size=x_train.shape)
x_test = np.linspace(0, 10, 200)
y_test = 0.5 * x_test ** 2 - 2 * x_test + 3 + rng.normal(0, 5, size=x_test.shape)
x_train = x_train.reshape(-1, 1)
x_test = x_test.reshape(-1, 1)
print("\n3. Polynomial regression (quadratic data)")
for degree in [1, 2, 10]:
    poly = make_pipeline(PolynomialFeatures(degree), LinearRegression())
    poly.fit(x_train, y_train)
    train_mse = mean_squared_error(y_train, poly.predict(x_train))
    test_mse = mean_squared_error(y_test, poly.predict(x_test))
    print(f"   degree {degree}: train MSE = {train_mse:.1f}, test MSE = {test_mse:.1f}")

# ---------- 4. Logistic regression: tumor malignant / benign ----------
# Same example as video 5: radius, texture, smoothness predict malignant or benign.
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=0)
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
clf.fit(X_train, y_train)
pred = clf.predict(X_test)
proba = clf.predict_proba(X_test)
print("\n4. Logistic regression (breast cancer data)")
print("   accuracy =", round(accuracy_score(y_test, pred), 3))
print("   log loss =", round(log_loss(y_test, proba), 3))
print("   first 5 predicted probabilities of class 1:",
      np.round(proba[:5, 1], 2))
