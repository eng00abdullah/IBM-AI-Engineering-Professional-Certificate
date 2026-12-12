# Scikit-learn Machine Learning Ecosystem

Course: Machine Learning with Python — Week 01: Introduction to Machine Learning
Video 8 of 8 (5 min) — Arabic version: [[08 - Scikit-learn Machine Learning Ecosystem - عربي]]

## The idea in short

The ML ecosystem is the set of tools, frameworks, libraries, platforms, and processes that support building, deploying, and managing ML models. In Python, the core stack is NumPy, pandas, SciPy, Matplotlib, and scikit-learn.

## The Python stack

| Library | Built on | What it does |
| ---- | ---- | ---- |
| NumPy | - | Efficient numerical computing on large multi-dimensional arrays |
| pandas | NumPy, Matplotlib | Data analysis, cleaning, visualization, DataFrames |
| SciPy | NumPy | Scientific computing: optimization, integration, linear regression |
| Matplotlib | NumPy | Visualization, highly customizable plots |
| scikit-learn | NumPy, SciPy, Matplotlib | Classical ML models |

## Scikit-learn

- Free ML library for Python, with classification, regression, clustering, and dimensionality reduction algorithms.
- Excellent documentation and a large community.
- Most of the ML pipeline is already implemented: data cleaning, scaling, feature selection and extraction, train/test splitting, model setup and fitting, hyperparameter tuning with cross-validation, prediction, evaluation, and exporting the model.
- A model takes just a few lines of code.

## The sklearn workflow from the video

Example: a dataset X and a target Y, both NumPy arrays.

```python
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix
import pickle

# 1. Scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 2. Split: 33% for testing
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, Y, test_size=0.33, random_state=0)

# 3. Create a classifier (support vector classification)
clf = SVC(gamma=0.001, C=100.)

# 4. Train it
clf.fit(X_train, y_train)

# 5. Predict on the test set
y_pred = clf.predict(X_test)

# 6. Evaluate with a confusion matrix
print(confusion_matrix(y_test, y_pred))

# 7. Save the model to use later
with open("model.pkl", "wb") as f:
    pickle.dump(clf, f)
```

The full runnable version of this workflow is in `week01_code.py` at the week root.

## Diagram

```mermaid
flowchart LR
    A[Raw data] --> B[Preprocess: clean, scale, select features]
    B --> C[Split train / test]
    C --> D[Fit model]
    D --> E[Predict]
    E --> F[Evaluate]
    F --> G[Export model]
```

> [!tip]- Hint
> Every sklearn model works the same way: create it, call fit on training data, call predict on new data. Once you learn this pattern, you can use almost any model in the library.

## Try it yourself

1. What does `fit` do, and what does `predict` do?
2. Why do we split the data into train and test sets instead of testing on the training data?

## Links

- Previous: [[07 - Tools for Machine Learning]]
- Next: [[Cheat Sheet - Week 01]]
