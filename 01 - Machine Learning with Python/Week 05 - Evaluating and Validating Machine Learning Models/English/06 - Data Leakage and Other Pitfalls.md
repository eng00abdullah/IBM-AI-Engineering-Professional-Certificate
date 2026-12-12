# Data Leakage and Other Pitfalls

Course: Machine Learning with Python — Week 05: Evaluating and Validating Machine Learning Models
Video 6 of 6 (8 min) — Arabic version: [[06 - Data Leakage and Other Pitfalls - عربي]]

## The idea in short

Data leakage happens when the training data contains information that would not be available in the real world at prediction time. The model looks misleadingly good during training and validation — and since the test set contains the same leaked information, evaluation does not catch it. You only find out in production, when the model performs worse than the test results promised.

The video's example: predicting house prices, you engineer a feature from the average of actual home prices over the entire dataset. The model was taught with data leaked from the future that it cannot access after deployment.

Leakage (statistics from all the data) versus the proper fit-on-train-only flow:

![](../Charts/chart-data-leakage.png)

Data snooping is the close cousin from the cross-validation video: the training process contains information about the test set, or the model sees data it should not have — for example using tomorrow's stock price to predict today's, or engineering features on the entire dataset. Data processing pipelines should be run independently on training and test data.

## How to mitigate leakage

- Avoid features like global averages or other statistics derived from the entire dataset.
- Keep training, validation, and test sets properly separated — no overlap or contamination.
- Make sure every feature will actually be available when the deployed model makes real-world predictions.
- Implement cross-validation carefully so data does not leak across folds. Fit the pipeline separately on each training fold and apply the fitted pipeline to its validation fold.
- For time-dependent data, use a time-series split instead of a random train-test split: training data must always precede test data.

## The safe pattern in code

The video's example: split first, then build a pipeline (scaler, PCA, KNN classifier), then grid-search hyperparameters with cross-validation — with the pipeline itself passed into the grid search, so it is refit separately on each training fold and applied to the matching validation fold. After finding the best parameters, evaluate once on the held-back test set for an unbiased estimate of performance in the wild.

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)
pipe = Pipeline([("scaler", StandardScaler()),
                 ("pca", PCA()),
                 ("knn", KNeighborsClassifier())])
grid = {"pca__n_components": [2, 5, 10], "knn__n_neighbors": [3, 5, 9]}
search = GridSearchCV(pipe, grid, cv=5).fit(X_train, y_train)
print(search.best_params_, search.score(X_test, y_test))
```

For temporal data, swap in `TimeSeriesSplit` and pass it as `cv=tscv` to the grid search. In the video it splits the data into four folds keeping temporal order: each split trains on a portion of the past and validates on the future, with the training set expanding each time.

Time-series split: the training window expands, validation is always in the future:

![](../Charts/chart-timeseries-split.png)

## Feature importance pitfalls

- Redundant, highly correlated features share importance, so each looks less influential than it really is. Blindly keeping only the "most important" ones can degrade results.
- Scale sensitivity: algorithms like linear regression do not naturally account for feature scale, so unscaled data distorts importance rankings.
- Correlation is not causation: an important feature does not necessarily drive the outcome.
- Interactions: some models rank features individually and miss combined effects. Two features that look useless alone for linear regression can be powerful through their product; a random forest detects the interaction implicitly and shares the importance between them, hiding that the product is the real explanatory variable.

## Other modeling pitfalls

- Using raw data without feature selection or transformation — you never discover the optimal model.
- Choosing the wrong evaluation metric, or misinterpreting metrics.
- Ignoring class imbalance, which biases predictions toward the majority class.
- Blind reliance on AutoML: the tools are powerful, but you still need to understand your data and the model they build.
- What-if scenarios on non-causal features: if the model lacks features with a causal impact on the target, predictions about hypothetical changes can be highly misleading.

> [!tip]- Hint
> A test score that looks too good to be true usually is. Before celebrating, ask of every feature: "Will I know this value at the moment I have to predict?" If the answer is no, it is leakage.

## Try it yourself

1. You standardize the whole dataset, then split into train and test. Is that leakage? How do you fix it with a pipeline?
2. A model predicts churn using "days since last login" computed at the end of the month, but it will run daily in production. Where is the leak?

## Links

- Previous: [[05 - Regularization in Regression and Classification]]
