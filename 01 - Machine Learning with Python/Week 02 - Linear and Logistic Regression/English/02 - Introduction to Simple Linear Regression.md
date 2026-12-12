# Introduction to Simple Linear Regression

Course: Machine Learning with Python — Week 02: Linear and Logistic Regression
Video 2 of 6 (5 min) — Arabic version: [[02 - Introduction to Simple Linear Regression - عربي]]

## The idea in short

Simple linear regression fits a straight line through data with one feature and one target. Example: fuel consumption of a car from its engine size. The line is decided by two parameters, and we find the best values for them by minimizing the error.

## The model

$$
\hat{y} = \theta_0 + \theta_1 x
$$

- $\hat{y}$ is the predicted value, $x$ is the feature (engine size).
- $\theta_1$ is the slope (coefficient): how much fuel consumption increases when engine size increases by one unit.
- $\theta_0$ is the intercept (bias): the predicted fuel consumption when engine size is zero.

The scatter plot from the video: the dots are the actual data, the line is the model.

![](../Charts/chart-scatter-line.png)

## How do we find theta0 and theta1?

Finding the best line is an optimization problem. We need an objective function that measures how good the line is.

### Mean Squared Error (MSE)

$$
MSE = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
$$

It is the average of the squared differences between actual and predicted values. When $\theta_0$ and $\theta_1$ are at their best values, MSE is at its minimum.

The MSE cost curve from the video: one bowl, one minimum at theta1 = 2.6.

![](../Charts/chart-mse-curve.png)

### Gradient descent

- MSE is convex in $\theta_1$: it has one global minimum.
- Start with an initial $\theta_1$, compute the gradient of MSE at that point.
- If the gradient is positive, decrease $\theta_1$. If it is negative, increase $\theta_1$.
- Step size depends on the learning rate. Small learning rate: many iterations to converge. Large learning rate: can diverge.
- In the video example: learning rate 0.001, $\theta_1$ starts at 0 and converges to about 2.6.

## Diagram

```mermaid
flowchart LR
    A[Start with theta1] --> B[Compute MSE gradient]
    B --> C{Gradient sign?}
    C -->|positive| D[Decrease theta1]
    C -->|negative| E[Increase theta1]
    D --> B
    E --> B
```

## Nonlinear data with a linear model

Simple linear regression can also handle nonlinear relationships by using polynomial features. Using the square of engine size as a feature gives a linear relationship between $x^2$ and fuel consumption, which is the same as fitting a quadratic curve to the original data.

## Applications

House prices from size, sales from advertising spending, demand forecasting, stock returns vs market returns, patient outcomes from medical measurements, customer behavior in marketing.

> [!tip]- Hint
> MSE is squared on purpose: big errors get punished much more than small ones, and the square makes the function smooth so gradient descent can work on it.

## Try it yourself

1. If $\theta_1 = 0$, what does the model predict for every $x$?
2. Why does a very large learning rate make gradient descent diverge?

## Links

- Previous: [[01 - Introduction to Regression]]
- Next: [[03 - Introduction to Multiple Linear Regression]]
