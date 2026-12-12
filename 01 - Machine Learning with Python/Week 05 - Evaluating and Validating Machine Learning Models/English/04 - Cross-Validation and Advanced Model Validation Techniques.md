# Cross-Validation and Advanced Model Validation Techniques

Course: Machine Learning with Python — Week 05: Evaluating and Validating Machine Learning Models
Video 4 of 6 (6 min) — Arabic version: [[04 - Cross-Validation and Advanced Model Validation Techniques - عربي]]

## The idea in short

Model validation is about optimizing your model — tuning its hyperparameters, the optional settings that affect how it fits — without destroying its ability to predict well on unseen data. The trap: if you try different hyperparameters and pick the one that performs best on the test data, you have effectively fit the model to the test data. It will overfit and will not generalize.

Checking performance on the test data before you finish optimizing is called data snooping, a form of data leakage. The fix is to decouple tuning from final evaluation: tune on training/validation data, and touch the test set once, at the very end.

## Three-way split

Segment the data into at least three parts:

- Training set: trains the model, including optimizing hyperparameters.
- Validation set(s): subsets of the training data used during optimization to measure performance.
- Test set: held-back unseen data for the final evaluation, after training and validation are done.

The basic algorithm: split into training and testing data; split the training data further into a training set and a validation set; repeatedly train on the training set and measure on the validation set to optimize hyperparameters; then evaluate the best model once on the completely unseen test data. Now you have a validated model and an honest estimate of how it will generalize.

## Problems with a single validation set

- The model can overfit to that one specific validation set.
- If the model needs a lot of training data, little is left for validation and testing, so the subsets may not represent the population.
- Performance may not be stable across different validation sets.

## K-fold cross-validation

Divide the data into K equal-sized folds. For each candidate set of hyperparameters and each fold: train on the other K-1 folds, test on the selected fold, store the score. Aggregate the scores over all folds and pick the hyperparameters with the best aggregate. Typically K is 5 to 10.

Every data point is used for both training and validation, which greatly increases data utilization. Varying the validation fold reduces overfitting (it smooths out quirks of one chosen subset) and gives a more robust estimate of generalizability.

Five rounds of 5-fold CV — each fold takes a turn as the validation set:

![](../Charts/chart-kfold.png)

## Imbalanced classes and skewed targets

In classification with many observations in one class and very few in another, use stratified cross-validation: it preserves the class distribution in every fold, preventing biased evaluation.

The regression analog is a highly skewed target. Many models assume the target is roughly normally distributed, so transform it first — log or Box-Cox — to reduce the skewness, then fit on the transformed target. In the video's histograms, the skewed target has many low values and a long tail; both transforms make the distribution much more symmetric, and linear regression fits the transformed versions better.

A skewed target before and after Box-Cox and log transforms:

![](../Charts/chart-skewed-target.png)

## Code (sklearn)

```python
from sklearn.model_selection import cross_val_score, StratifiedKFold

scores = cross_val_score(model, X, y, cv=5)
print(scores.mean(), scores.std())

# imbalanced classification: keep class ratios in every fold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
scores = cross_val_score(model, X, y, cv=skf)
```

> [!tip]- Hint
> The test set is a one-time exam. Every peek at it while tuning turns it into training data and inflates your score. Tune with cross-validation, then evaluate once.

## Try it yourself

1. You tune 50 hyperparameter combinations and report the best test accuracy. Why is that number optimistic, and what should you have done instead?
2. Your classes are split 95/5. What goes wrong with plain K-fold, and which variant fixes it?

## Links

- Previous: [[03 - Evaluating Unsupervised Learning Models Heuristics and Techniques]]
- Next: [[05 - Regularization in Regression and Classification]]
