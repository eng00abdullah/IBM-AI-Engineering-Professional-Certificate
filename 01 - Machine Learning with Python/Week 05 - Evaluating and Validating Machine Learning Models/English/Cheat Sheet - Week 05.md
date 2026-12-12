# Cheat Sheet - Week 05: Evaluating and Validating Machine Learning Models

## Train-test split

- Never train on all the data. Training set 70-80% to fit, test set held back to estimate generalization on unseen data.
- Evaluation compares predictions to ground truth labels, during training (optimize a metric) and after (estimate generalization).

## Classification metrics

- Confusion matrix: true labels on y-axis, predicted on x-axis. TP, TN on the diagonal (correct); FP = predicted positive, actually negative; FN = predicted negative, actually positive.
- Accuracy = correct / total. Pass/fail example: 70%. KNN on iris: 93%, hot diagonal.
- Precision = TP / (TP + FP). Watch it when false positives are expensive (movie recommendations).
- Recall = TP / (TP + FN). Pass/fail example: 4/7 = 57.1%. Watch it when missing positives is expensive (medicine, false negatives).
- F1 = 2 * precision * recall / (precision + recall), the harmonic mean. Use when both matter equally.
- Weighted average: class metrics weighted by support (class size). Setosa scored 1.0 on all metrics.
- Accuracy lies on imbalanced data; check the confusion matrix and per-class precision/recall.

## Regression metrics

- Error = predicted - actual, per point.
- MAE = mean absolute error. Treats all errors evenly.
- MSE = mean squared error. Punishes large errors heavily.
- RMSE = sqrt(MSE). Same units as the target, easiest to interpret.
- R2 = explained variance / total variance. 1 = perfect, 0 = always predicting the mean, negative = worse than the mean. Easy to explain ("explains 85% of the variation") but assumes linearity; can mislead on nonlinear models.
- No single metric is enough: plot actual vs predicted.
- Transforming a skewed (log-normal) target with Box-Cox or log improves R2 and all error metrics.

## Evaluating unsupervised models

- No labels, so evaluation is partly subjective. Combine internal metrics, external metrics, stability checks, visualization, and domain expertise.
- Internal: silhouette score (-1 to 1, higher better; cohesion vs separation), Davies-Bouldin index (lower better), inertia (lower = more compact, but always drops with more clusters).
- Video blobs: dense and separated -> silhouette 0.84, Davies-Bouldin 0.22. Dispersed -> silhouette 0.58 (some negative coefficients = possible misassignments), Davies-Bouldin 0.6.
- External (need true labels): adjusted Rand index (-1 to 1; 1 perfect, 0 random), normalized mutual information (0 to 1), Fowlkes-Mallows (geometric mean of pairwise precision/recall).
- Dimensionality reduction: explained variance ratio and cumulative curve (PCA), reconstruction error (lower better), neighborhood preservation (t-SNE/UMAP). Iris: PC1 nearly separates the species; first two components hold most variance.

## Cross-validation and validation

- Hyperparameters = optional model settings. Picking the one that does best on the test set = fitting to the test set = overfitting.
- Data snooping: checking test performance before finishing optimization. A form of data leakage.
- Three-way split: training set (fit + tune), validation set(s) (measure while tuning), test set (final evaluation, touched once).
- Single validation set problems: overfits to that set, may be unrepresentative, unstable scores.
- K-fold CV (K = 5 to 10): train on K-1 folds, validate on the held fold, rotate, aggregate. Every point is used for both training and validation; more robust generalization estimate.
- Stratified CV for imbalanced classes: preserves class distribution in every fold.
- Skewed regression target: log or Box-Cox transform before fitting.

## Regularization

- Regularized cost = MSE + lambda * penalty. Lambda controls penalty strength; bigger lambda, smaller coefficients.
- Linear regression: no penalty, sensitive to noise and outliers.
- Ridge: L2 penalty, lambda * sum of squared coefficients. Shrinks, rarely zeroes.
- Lasso: L1 penalty, lambda * sum of absolute coefficients. Zeroes some coefficients exactly = feature selection, great for sparse coefficients.
- Simulations (100 features, 5 truly non-zero): lasso best in all scenarios; linear fine at high SNR, poor at low SNR (overshoots zeros, wrong signs); ridge steady in all cases. Low SNR: lasso and ridge clear winners.
- Video test comparison (70% train): lasso MSE about 30x smaller than ridge and linear.
- In sklearn lambda is called alpha; choose it by cross-validation.

## Data leakage and pitfalls

- Leakage: training data contains information unavailable at prediction time (e.g. feature = average price of ALL homes). Test set is contaminated too, so only production reveals it.
- Mitigate: no global statistics from the whole dataset; keep train/validation/test separated; every feature must exist at prediction time; fit pipelines per training fold inside CV; time-series split for temporal data (train always precedes test).
- Safe pattern: split first, Pipeline(scaler, PCA, KNN) inside GridSearchCV, evaluate once on held-back test.
- Feature importance pitfalls: correlated features share importance; unscaled data distorts rankings; correlation is not causation; interactions get missed or split between features.
- Other pitfalls: raw data without feature engineering, wrong/misread metrics, ignored class imbalance, blind AutoML trust, what-if scenarios on non-causal features.

## sklearn quick reference

```python
from sklearn.model_selection import (train_test_split, cross_val_score,
                                     StratifiedKFold, GridSearchCV,
                                     TimeSeriesSplit)
from sklearn.metrics import (confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score,
                             mean_absolute_error, mean_squared_error,
                             r2_score, silhouette_score,
                             davies_bouldin_score, adjusted_rand_score)
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import Pipeline

Ridge(alpha=10.0)        # alpha = lambda
Lasso(alpha=0.3)         # zeroes coefficients
cross_val_score(model, X, y, cv=5)
GridSearchCV(pipe, grid, cv=5)   # pipeline refit per fold: no leakage
```

## Links

- [[01 - Classification Metrics and Evaluation Techniques]]
- [[02 - Regression Metrics and Evaluation Techniques]]
- [[03 - Evaluating Unsupervised Learning Models Heuristics and Techniques]]
- [[04 - Cross-Validation and Advanced Model Validation Techniques]]
- [[05 - Regularization in Regression and Classification]]
- [[06 - Data Leakage and Other Pitfalls]]
