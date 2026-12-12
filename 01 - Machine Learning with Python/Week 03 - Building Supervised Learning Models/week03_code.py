# Week 03 - Building Supervised Learning Models
# Run: ~/venvs/ml/bin/python week03_code.py
# Needs: pip install scikit-learn numpy

import numpy as np
from sklearn.datasets import load_diabetes, load_digits, load_iris
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

np.random.seed(0)

# ---------- 1. Decision tree: the tennis example from video 2 ----------
# Outlook, humidity, wind -> play tennis? (classic 14-day dataset)
tennis = [
    # outlook: 0 sunny, 1 overcast, 2 rainy; humidity: 0 high, 1 normal
    # wind: 0 weak, 1 strong; play: 0 no, 1 yes
    (0, 0, 0, 0), (0, 0, 1, 0), (1, 0, 0, 1), (2, 0, 0, 1),
    (2, 1, 0, 1), (2, 1, 1, 0), (1, 1, 1, 1), (0, 0, 0, 0),
    (0, 1, 0, 1), (2, 0, 0, 1), (0, 1, 1, 1), (1, 0, 1, 1),
    (1, 1, 0, 1), (2, 0, 1, 0),
]
X_t = np.array([r[:3] for r in tennis])
y_t = np.array([r[3] for r in tennis])
tree = DecisionTreeClassifier(criterion="entropy", max_depth=4,
                              random_state=0)
tree.fit(X_t, y_t)
print("1. Tennis decision tree (video 2)")
print(export_text(tree, feature_names=["outlook", "humidity", "wind"],
                  class_names=["no", "yes"]))
print("   training accuracy =", round(accuracy_score(y_t, tree.predict(X_t)), 3))

# ---------- 2. Decision tree classifier: iris (multi-class, like the drug data) ----------
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=0)
clf = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=0)
clf.fit(X_train, y_train)
print("\n2. DecisionTreeClassifier (iris, 3 classes)")
print("   test accuracy =", round(accuracy_score(y_test, clf.predict(X_test)), 3))

# ---------- 3. Regression tree: diabetes progression ----------
diab = load_diabetes()
X_train, X_test, y_train, y_test = train_test_split(
    diab.data, diab.target, test_size=0.2, random_state=0)
print("\n3. DecisionTreeRegressor (diabetes data)")
for depth in [2, 4, None]:
    reg = DecisionTreeRegressor(max_depth=depth, random_state=0)
    reg.fit(X_train, y_train)
    pred = reg.predict(X_test)
    print(f"   max_depth={depth}: test MSE = "
          f"{mean_squared_error(y_test, pred):.1f}, "
          f"R2 = {r2_score(y_test, pred):.3f}")

# ---------- 4. SVM with RBF kernel: handwritten digits ----------
digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    digits.data, digits.target, test_size=0.2, random_state=0)
svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, random_state=0))
svm.fit(X_train, y_train)
print("\n4. SVC with RBF kernel (digits data)")
print("   test accuracy =", round(accuracy_score(y_test, svm.predict(X_test)), 3))
print("   support vectors per class =", svm[-1].n_support_)

# ---------- 5. KNN: choosing K, and why scaling matters ----------
# Same iris data, but one feature stretched x1000 so it dominates distances.
X_bad = iris.data.copy()
X_bad[:, 0] = X_bad[:, 0] * 1000
X_train, X_test, y_train, y_test = train_test_split(
    X_bad, iris.target, test_size=0.2, random_state=0)
print("\n5. KNeighborsClassifier (iris, one feature stretched x1000)")
for k in [1, 3, 5, 9]:
    raw = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
    scaled = make_pipeline(StandardScaler(),
                           KNeighborsClassifier(n_neighbors=k))
    scaled.fit(X_train, y_train)
    print(f"   K={k}: no scaling accuracy = "
          f"{accuracy_score(y_test, raw.predict(X_test)):.3f}, "
          f"with scaling = "
          f"{accuracy_score(y_test, scaled.predict(X_test)):.3f}")

# ---------- 6. Bagging vs boosting: RandomForest vs GradientBoosting ----------
X_train, X_test, y_train, y_test = train_test_split(
    digits.data, digits.target, test_size=0.2, random_state=0)
rf = RandomForestClassifier(n_estimators=100, random_state=0)
rf.fit(X_train, y_train)
gb = GradientBoostingClassifier(random_state=0)
gb.fit(X_train, y_train)
print("\n6. Ensembles (digits data)")
print("   RandomForest (bagging) test accuracy =",
      round(accuracy_score(y_test, rf.predict(X_test)), 3))
print("   GradientBoosting (boosting) test accuracy =",
      round(accuracy_score(y_test, gb.predict(X_test)), 3))
