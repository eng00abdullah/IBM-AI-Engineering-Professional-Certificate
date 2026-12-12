# Cheat Sheet - Week 02: Linear and Logistic Regression

## Simple linear regression

$$
\hat{y} = \theta_0 + \theta_1 x
$$

- $\theta_1$: slope / coefficient. Change in $\hat{y}$ for one unit of $x$.
- $\theta_0$: intercept / bias. Prediction when $x = 0$.

## Mean Squared Error

$$
MSE = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
$$

Average of squared errors. We minimize it. Convex in $\theta_1$, one global minimum.

## Gradient descent

$$
\theta_j := \theta_j - \alpha \frac{\partial J}{\partial \theta_j}
$$

- $\alpha$ = learning rate. Small: slow convergence. Large: can diverge.
- Gradient positive: decrease theta. Gradient negative: increase theta.
- Example from the videos: learning rate 0.001, $\theta_1$ starts at 0, converges to about 2.6.

## Multiple linear regression

$$
\hat{y} = \theta_0 + \theta_1 x_1 + \theta_2 x_2 + ... + \theta_n x_n
$$

One coefficient per feature, plus one bias.

## Polynomial regression

$$
\hat{y} = \theta_0 + \theta_1 x + \theta_2 x^2 + \theta_3 x^3 + ...
$$

- Degree 2: parabola. Degree 3: cubic. Degree 4: quartic.
- Nonlinear in $x$, linear in the parameters, so linear regression still fits it.
- Higher degree = more flexible = more overfitting risk.

## Overfitting

- Model fits training noise, good on train, bad on new data.
- Degree 1 on quadratic data: underfit. Degree 2: good fit. Degree 10: overfit.
- Detect: cross-validation, learning curves (train error much lower than validation error).
- Avoid: simpler models, L1/L2 regularization, more data, ensembles, early stopping.

## Logistic regression

$$
\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad z = \theta^T x
$$

- Output is a probability between 0 and 1. $\sigma(0) = 0.5$.
- Threshold 0.5: above means class 1, below means class 0.
- Decision boundary: the line / hyperplane separating the two classes.
- Assumes the data is linearly separable.

## Log loss

$$
J(\theta) = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log(\hat{p}_i) + (1 - y_i) \log(1 - \hat{p}_i) \right]
$$

- Rewards confident correct predictions, punishes confident wrong ones.
- Minimize it to train the model.

## Gradient descent vs SGD

- GD: gradient over the whole dataset each step. Slow on big data.
- SGD: gradient on a random subset. Faster, scales well, wanders around the minimum, can escape local minima.
- Improve SGD: decrease the learning rate over time, or increase the sample size.

## Links

- [[01 - Introduction to Regression]]
- [[02 - Introduction to Simple Linear Regression]]
- [[03 - Introduction to Multiple Linear Regression]]
- [[04 - Polynomial and Non-Linear Regression]]
- [[05 - Introduction to Logistic Regression]]
- [[06 - Training a Logistic Regression Model]]
