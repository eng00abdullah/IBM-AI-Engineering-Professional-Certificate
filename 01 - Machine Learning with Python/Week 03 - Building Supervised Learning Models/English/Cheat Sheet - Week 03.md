# Cheat Sheet - Week 03: Building Supervised Learning Models

## Classification

- Supervised task: predict a class label (a category), not a number.
- Training: learn a mapping from features to labels; find the decision boundary that separates the classes.
- Examples: dog vs cat image, diabetes yes/no, spam vs not spam.

## KNN

- Lazy, non-parametric: memorizes training data, predicts at query time.
- Classification: majority vote of the K nearest neighbors.
- Regression: average of the K nearest neighbors' target values.
- Small K: high variance, sensitive to noise, can overfit. Large K: smoother boundary, higher bias, can underfit.
- Rule of thumb: $K \approx \sqrt{n}$, or pick K with cross-validation.
- Distance metrics: Euclidean (straight line), Manhattan (grid lines), Minkowski (generalizes both).
- Feature scaling matters: unscaled features with big ranges dominate the distance.
- Weights: `"uniform"` (equal) or `"distance"` (closer neighbors count more).

## Decision trees

- Internal node: test on a feature. Branch: outcome of the test. Leaf: prediction.
- Works for classification and regression, numerical and categorical data.
- Split criteria (classification): information gain, Gini impurity, entropy.

$$
Entropy = -\sum_{i} p_i \log_2 p_i, \qquad Gini = 1 - \sum_{i} p_i^2
$$

- Goal: pure leaves, maximum information gain / minimum impurity.
- Pruning stops overfitting: pre-pruning (max_depth, min_samples_leaf) or post-pruning (grow full, then cut).
- Hyperparameters: max_depth, min_samples_split, min_samples_leaf.
- Tennis example: Outlook -> Sunny: Humidity (High: No, Normal: Yes); Overcast: Yes; Rainy: Wind (Weak: Yes, Strong: No).
- Drug example: first split Na/K ratio <= 15.28; leaves Drug Y / A / B / C / X.

## Regression trees

- Same structure, but leaves predict a number: the average of the target values in the leaf.
- Example: leaf with $200k, $220k, $210k, $230k, $240k predicts $220k.
- Split criterion: variance reduction / MSE.

$$
MSE = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
$$

- Predictions are piecewise constant: same value for every instance in a leaf.
- Pruning: max_depth, min_samples_leaf, cost-complexity pruning.

## SVM

- Finds the hyperplane that maximizes the margin between classes.
- Support vectors: the points closest to the hyperplane; they alone define it.
- Kernel trick: map data to a higher-dimensional space where it becomes linearly separable, then project back. Kernels: linear, polynomial, RBF.
- C: trade-off between margin size and classification errors. Small C: wider margin, more errors. Large C: stricter, can overfit.
- Gamma (RBF): how far one example's influence reaches. Small gamma: smooth boundary. Large gamma: complex boundary.
- Soft margin: slack variables allow some misclassifications for a better margin.
- Good for high-dimensional data and small samples; slow on large data; needs tuning.

## Bias and variance

- Bias: how on-target predictions are (systematic error, accuracy). Low bias = predictions centered on the truth.
- Variance: how spread out predictions are across different training sets (precision). Low variance = predictions cluster tightly.
- OLS fit bias 0.22; same model shifted down 4 units: bias 4.22.
- As complexity rises: bias falls, variance rises. Sweet spot in the middle.
- Low complexity: high bias, underfitting. High complexity: high variance, overfitting.
- Irreducible error (random noise) can never be removed.

## Ensembles

- Weak learner: slightly better than random, high bias, low variance, underfits.
- Strong learner: low bias, high variance, overfits.
- Bagging (bootstrap aggregating): train the same algorithm on bootstrapped subsets, average predictions. Reduces variance, fights overfitting. Base learners: high variance, low bias, trained in parallel.
- Random forests: bagging with decision trees. Shallow trees, averaging cuts variance.
- Boosting: weak learners in sequence, each corrects the previous one's errors. Misclassified examples get higher weight. Reduces bias, fights underfitting. Base learners: low variance, high bias.
- Popular boosting: Gradient Boosting, XGBoost, AdaBoost.

## sklearn quick reference

```python
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

DecisionTreeClassifier(criterion="entropy", max_depth=4)
DecisionTreeRegressor(max_depth=4)
SVC(kernel="rbf", C=1.0)
KNeighborsClassifier(n_neighbors=5, weights="uniform")
RandomForestClassifier(n_estimators=100)
GradientBoostingClassifier()
```

## Links

- [[01 - Classification]]
- [[02 - Decision Trees]]
- [[03 - Regression Trees]]
- [[04 - Supervised Learning with SVMs]]
- [[05 - Supervised Learning with KNN]]
- [[06 - Bias, Variance, and Ensemble Models]]
