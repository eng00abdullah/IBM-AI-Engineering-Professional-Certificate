# Regularization in Regression and Classification

Course: Machine Learning with Python — Week 05: Evaluating and Validating Machine Learning Models
Video 5 of 6 (7 min) — Arabic version: [[05 - Regularization in Regression and Classification - عربي]]

## The idea in short

Regularization prevents overfitting by constraining the model during training — specifically, by suppressing the size of its coefficients. You optimize a modified cost function:

$$
\text{regularized cost} = \text{mean squared error} + \lambda \times \text{penalty term}
$$

Here $\lambda$ (lambda) controls how strongly the penalty counts, and the penalty measures the size of the coefficients. Bigger lambda means smaller coefficients and a simpler, less overfit model.

## Linear, ridge, and lasso

Ordinary linear regression predicts with a linear combination of features, $\hat{y} = \theta_0 + \theta_1 x_1 + \theta_2 x_2 + \dots + \theta_n x_n$, where the $\theta$ weights are the coefficients (with a constant 1 in the feature matrix for the intercept $\theta_0$). It minimizes MSE with no penalty at all.

Ridge and lasso are regularized versions that differ only in the penalty:

- Ridge: L2 penalty, the sum of squared coefficients. It shrinks coefficients toward zero but rarely to exactly zero.

$$
\text{cost}_{\text{ridge}} = \text{MSE} + \lambda \sum_{j} \theta_j^2
$$

- Lasso: L1 penalty, the sum of absolute values. It can shrink some coefficients to exactly zero, which makes it a feature selector — useful when coefficients are sparse (only a few variables really matter) and for data compression.

$$
\text{cost}_{\text{lasso}} = \text{MSE} + \lambda \sum_{j} \lvert \theta_j \rvert
$$

As lambda grows, coefficients shrink; lasso paths hit zero and stay there, ridge paths only approach it:

![](../Charts/chart-regularization-path.png)

## What the simulations show

The video simulates 100 features where only 5 coefficients are truly non-zero (sparse), at high and low signal-to-noise ratio (SNR), and also non-sparse coefficients:

- High SNR, sparse: all three methods predict the non-zero coefficients well. Lasso finds the zero coefficients exactly; linear and ridge struggle a bit with the zeros, linear slightly better than ridge.
- Low SNR, sparse: linear regression performs very poorly — it overestimates the true coefficients, overshoots the zeros, and assigns large negative coefficients where they should be zero. Ordinary linear regression is sensitive to noisy data. Ridge and lasso predict the non-zero coefficients similarly well, but lasso is much better at finding the zeros. Even in low SNR, lasso is a great feature selector.
- Non-sparse, high SNR: all three do well, ridge erring slightly more.
- Non-sparse, low SNR: linear again does poorly, even producing negative coefficients when all true coefficients are positive. Ridge slightly outperforms lasso on the non-zero coefficients, but lasso is still better at the zeros.

Sparse true coefficients (black) against what each method estimates in low SNR:

![](../Charts/chart-coefficient-shrinkage.png)

In the video's test-set comparison (trained on 70% of the data, moderately noisy target), lasso's predictions concentrate much more tightly around the ideal 45-degree line, and its MSE is about 30 times smaller than ridge's and plain linear regression's. The summary table: lasso performs best in all scenarios; plain linear regression is fine at high SNR and poor at low SNR; ridge holds its rating in all cases; at low SNR, lasso and ridge are the clear winners.

## Code (sklearn)

```python
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error

for name, model in [("linear", LinearRegression()),
                    ("ridge", Ridge(alpha=10.0)),      # alpha = lambda
                    ("lasso", Lasso(alpha=0.3, max_iter=5000))]:
    model.fit(X_train, y_train)
    print(name, mean_squared_error(y_test, model.predict(X_test)))
```

In sklearn, lambda is called `alpha`. Pick it with cross-validation (previous video), not by peeking at the test set.

> [!tip]- Hint
> Lasso zeroing a coefficient is a feature-selection decision, not proof the feature is useless — with correlated features, lasso tends to keep one and drop the rest. Check stability across folds before deleting columns for good.

## Try it yourself

1. Why can lasso set coefficients to exactly zero while ridge only shrinks them? (Think about the shape of the L1 vs L2 penalty near zero.)
2. Lambda is huge. What does the model predict, and what happens to train and test error?

## Links

- Previous: [[04 - Cross-Validation and Advanced Model Validation Techniques]]
- Next: [[06 - Data Leakage and Other Pitfalls]]
