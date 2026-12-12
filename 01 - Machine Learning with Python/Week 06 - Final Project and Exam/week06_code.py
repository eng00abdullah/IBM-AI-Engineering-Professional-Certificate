# Week 06 - Final Project and Exam: end-to-end recap pipeline
# Run: ~/venvs/ml/bin/python week06_code.py
# Needs: pip install scikit-learn numpy
# One small script that uses the whole course: split, scale inside a
# pipeline, compare three classifiers with cross-validation, tune the
# winner lightly, then touch the test set exactly once.

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

np.random.seed(0)

# ---------- 1. Data + split (Weeks 1-2, 5) ----------
X, y = make_classification(n_samples=1200, n_features=12, n_informative=7,
                           n_redundant=3, weights=[0.75, 0.25], random_state=0)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y)
print(f"train {X_train.shape[0]} rows, test {X_test.shape[0]} rows, "
      f"positive rate train {y_train.mean():.3f} / test {y_test.mean():.3f}")

# ---------- 2. Compare classifiers with cross-validation (Weeks 2-3, 5) ----------
# Scaler lives inside the pipeline, so it is refit on each training fold
# only: no leakage (Week 5).
candidates = {
    "Logistic regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)),
    "KNN (k=7)": make_pipeline(
        StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC()),
    "Random forest": RandomForestClassifier(n_estimators=200, random_state=0),
}
print("\n5-fold CV on the training set (accuracy):")
results = {}
for name, model in candidates.items():
    scores = cross_val_score(model, X_train, y_train, cv=5)
    results[name] = scores.mean()
    print(f"  {name:20s} {scores.mean():.4f} +- {scores.std():.4f}")

best_name = max(results, key=results.get)
print(f"\nBest by cross-validation: {best_name}")

# ---------- 3. Tune the winner's key hyperparameter (Week 5) ----------
# Only SVM and KNN get a small grid here; the pattern is the same for any
# model: tune on training data with CV, never on the test set.
if best_name.startswith("SVM"):
    grid = {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.1]}
    search = GridSearchCV(candidates[best_name], grid, cv=5)
elif best_name.startswith("KNN"):
    grid = {"kneighborsclassifier__n_neighbors": [3, 5, 7, 11, 15]}
    search = GridSearchCV(candidates[best_name], grid, cv=5)
elif best_name.startswith("Logistic"):
    grid = {"logisticregression__C": [0.01, 0.1, 1, 10]}
    search = GridSearchCV(candidates[best_name], grid, cv=5)
else:
    grid = {"max_depth": [None, 5, 10], "min_samples_leaf": [1, 3]}
    search = GridSearchCV(candidates[best_name], grid, cv=5)
search.fit(X_train, y_train)
print(f"Tuned {best_name}: best params {search.best_params_}, "
      f"CV accuracy {search.best_score_:.4f}")

# ---------- 4. Test set, touched exactly once (Week 5) ----------
pred = search.predict(X_test)
print(f"\nFinal test accuracy: {accuracy_score(y_test, pred):.4f}")
print("Confusion matrix (rows true, cols predicted):")
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, digits=3))
