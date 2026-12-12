# Regression Metrics and Evaluation Techniques

Course: Machine Learning with Python — Week 05: Evaluating and Validating Machine Learning Models
Video 2 of 6 (6 min) — Arabic version: [[02 - Regression Metrics and Evaluation Techniques - عربي]]

## The idea in short

Regression models predict continuous numerical values, like exam grades, and they make prediction errors. Evaluating a regression model means measuring how close its predictions $\hat{y}_i$ are to the actual values $y_i$. In the video's example you predict final exam grades from midterm scores: the blue dots are the grades you received, the line is the fitted regression, and the gaps between the dots and the line are the errors (predicted minus actual).

The errors are the vertical gaps between the points and the fitted line:

![](../Charts/chart-regression-errors.png)

## The four metrics

- MAE (Mean Absolute Error): the average absolute difference between the fitted values and the observed values.

$$
\text{MAE} = \frac{1}{n}\sum_{i=1}^{n} \lvert y_i - \hat{y}_i \rvert
$$

- MSE (Mean Squared Error): the squared differences, averaged (the video divides by the number of points minus the number of model parameters). Squaring punishes large errors much more than small ones.

$$
\text{MSE} = \frac{1}{n}\sum_{i=1}^{n} (y_i - \hat{y}_i)^2
$$

- RMSE (Root Mean Squared Error): the square root of MSE. It is popular because it has the same units as the target variable, so it is easier to interpret than MSE.
- R-squared ($R^2$, coefficient of determination): the proportion of the variance in the target that the model explains. It ranges from 0 (badly fit) to 1 (perfect). Real-world models land in between; there is no perfect model.

## R-squared in detail

Explained variance is the sum of squared differences between the predictions and the mean of the actual target. Total variance ($\sigma^2$) measures how spread out the target values are around their mean. R-squared compares the two:

$$
R^2 = \frac{\text{explained variance}}{\text{total variance}} = 1 - \frac{\text{unexplained variance}}{\text{total variance}}
$$

- Perfect predictor ($\hat{y}_i = y_i$ for all i): explained variance equals total variance, unexplained variance is zero, $R^2 = 1$.
- Simplistic model that always predicts the mean: explained variance is zero, so $R^2 = 0$.
- Negative $R^2$: the model is worse than just predicting the mean — unexplained variance exceeds total variance.

$R^2$ is easy to explain to non-technical people ("the model explains 85% of the variation in the outcome"), but it assumes the target is linearly related to the features, so it can mislead for nonlinear models.

## No single metric is enough

No single evaluation metric gives a universally good measure of goodness of fit — you also need to visualize. Plot actual against predicted values and look at how tightly the points hug the line.

The video fits linear regression to a simulated log-normal (exponentially distributed) target in three versions: the original target, a Box-Cox transformed target, and a log transformed target. Each transformation concentrates the data more around the best-fit line, and the metrics agree with the picture: $R^2$ increases significantly and MAE, MSE, and RMSE all improve substantially.

The same idea on simulated data — transforming a skewed target improves the fit:

![](../Charts/chart-r2-transforms.png)

## Code (sklearn)

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score)

reg = LinearRegression().fit(X_train, y_train)
pred = reg.predict(X_test)
print("MAE ", mean_absolute_error(y_test, pred))
print("MSE ", mean_squared_error(y_test, pred))
print("RMSE", np.sqrt(mean_squared_error(y_test, pred)))
print("R2  ", r2_score(y_test, pred))
```

> [!tip]- Hint
> MAE and RMSE answer different questions. RMSE punishes a few huge errors; MAE treats all errors evenly. If RMSE is much bigger than MAE, you probably have some large outliers in the errors.

## Try it yourself

1. Your model has RMSE = 19.7 grade points. In plain words, what does that say about its predictions?
2. A model gets $R^2 = -0.2$ on the test set. What simple baseline beats it, and by how much in $R^2$ terms?

## Links

- Previous: [[01 - Classification Metrics and Evaluation Techniques]]
- Next: [[03 - Evaluating Unsupervised Learning Models Heuristics and Techniques]]
