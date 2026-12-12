# Week 05 - Evaluating and Validating Machine Learning Models
# Run: ~/venvs/ml/bin/python week05_code.py
# Needs: pip install scikit-learn numpy

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris, make_blobs, make_classification, make_regression
from sklearn.decomposition import PCA
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, adjusted_rand_score, auc,
                             confusion_matrix, davies_bouldin_score, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_curve,
                             silhouette_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

np.random.seed(0)

# ---------- 1. Classification metrics + ROC/AUC (video 1) ----------
X, y = make_classification(n_samples=1000, n_features=10, n_informative=5,
                           weights=[0.9, 0.1], random_state=0)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y)  # 75/25 split
clf = LogisticRegression(max_iter=1000).fit(X_train, y_train)
pred = clf.predict(X_test)
proba = clf.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, proba)
print("1. Logistic regression on imbalanced data (90/10)")
print("   confusion matrix [[TN FP] [FN TP]] =", confusion_matrix(y_test, pred).tolist())
print(f"   accuracy  = {accuracy_score(y_test, pred):.3f}")
print(f"   precision = {precision_score(y_test, pred):.3f}")
print(f"   recall    = {recall_score(y_test, pred):.3f}")
print(f"   F1        = {f1_score(y_test, pred):.3f}")
print(f"   ROC AUC   = {auc(fpr, tpr):.3f}")

# ---------- 2. Regression metrics (video 2) ----------
Xr, yr = make_regression(n_samples=400, n_features=3, noise=18.0, random_state=0)
Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    Xr, yr, test_size=0.25, random_state=0)
reg = LinearRegression().fit(Xr_train, yr_train)
yr_pred = reg.predict(Xr_test)
mse = mean_squared_error(yr_test, yr_pred)
print("2. Linear regression metrics")
print(f"   MAE  = {mean_absolute_error(yr_test, yr_pred):.2f}")
print(f"   MSE  = {mse:.2f}")
print(f"   RMSE = {np.sqrt(mse):.2f}  (same units as the target)")
print(f"   R2   = {r2_score(yr_test, yr_pred):.3f}")

# ---------- 3. Unsupervised evaluation: internal + external (video 3) ----------
Xb, yb = make_blobs(n_samples=300, centers=3, cluster_std=0.6, random_state=0)
labels = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(Xb)
print("3. K-means on well-separated blobs")
print(f"   silhouette score      = {silhouette_score(Xb, labels):.3f}")
print(f"   Davies-Bouldin index  = {davies_bouldin_score(Xb, labels):.3f}")
print(f"   adjusted Rand vs true = {adjusted_rand_score(yb, labels):.3f}")
iris = load_iris()
pca = PCA().fit(StandardScaler().fit_transform(iris.data))
print("   iris PCA explained variance ratio =",
      np.round(pca.explained_variance_ratio_, 3).tolist())
print(f"   first two components keep {pca.explained_variance_ratio_[:2].sum():.1%} of variance")

# ---------- 4. Cross-validation comparison (video 4) ----------
Xi, yi = load_iris(return_X_y=True)
models = {
    "logistic regression": make_pipeline(StandardScaler(),
                                         LogisticRegression(max_iter=1000)),
    "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC()),
}
print("4. 5-fold cross-validation accuracy on iris (mean +/- std)")
for name, model in models.items():
    scores = cross_val_score(model, Xi, yi, cv=5)
    print(f"   {name:20s} {scores.mean():.3f} +/- {scores.std():.3f}")

# ---------- 5. Ridge vs lasso regularization path (video 5) ----------
rng = np.random.default_rng(0)
p, n = 100, 80
true_coef = np.zeros(p)
true_coef[[5, 25, 45, 65, 85]] = [3.0, -2.5, 2.0, 2.8, -2.2]
Xs = rng.normal(0, 1, (n, p))
ys = Xs @ true_coef + rng.normal(0, 3.0, n)  # sparse coefficients, low SNR
Xs_train, Xs_test, ys_train, ys_test = train_test_split(
    Xs, ys, test_size=0.3, random_state=0)  # 70/30, like the video
print("5. Sparse coefficients, low SNR: test MSE by model")
for name, model in [("linear", LinearRegression()),
                    ("ridge alpha=10", Ridge(alpha=10.0)),
                    ("lasso alpha=0.3", Lasso(alpha=0.3, max_iter=5000))]:
    model.fit(Xs_train, ys_train)
    mse_m = mean_squared_error(ys_test, model.predict(Xs_test))
    zeros = int(np.sum(np.abs(model.coef_) < 1e-8))
    print(f"   {name:16s} test MSE = {mse_m:8.2f}   exact-zero coefs = {zeros}/100")
print("   lasso alpha sweep (test MSE):")
for alpha in [0.01, 0.1, 0.3, 1.0, 3.0]:
    m = Lasso(alpha=alpha, max_iter=5000).fit(Xs_train, ys_train)
    print(f"      alpha={alpha:<5} MSE = "
          f"{mean_squared_error(ys_test, m.predict(Xs_test)):.2f}")
