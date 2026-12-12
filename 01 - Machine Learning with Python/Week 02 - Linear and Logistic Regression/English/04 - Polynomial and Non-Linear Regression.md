# Polynomial and Non-Linear Regression

Course: Machine Learning with Python — Week 02: Linear and Logistic Regression
Video 4 of 6 (7 min) — Arabic version: [[04 - Polynomial and Non-Linear Regression - عربي]]

## The idea in short

A linear model draws a straight line, but real data is often curved. Polynomial regression fixes this by adding powers of the feature (like $x^2$) as extra features. The model is still linear in its parameters, so we can fit it with the same linear regression tools.

## Polynomial regression

General form with one feature:

$$
\hat{y} = \theta_0 + \theta_1 x + \theta_2 x^2 + \theta_3 x^3 + ...
$$

- The degree of the polynomial decides the shape: degree 2 is a parabola, degree 3 is a cubic curve, degree 4 is a quartic curve.
- Higher degree means more flexibility to fit complex data, but also more risk of overfitting.

## Other nonlinear transforms

- Logarithm: transforms data so a straight line fits the transformed data.
- Exponential: for data that grows faster and faster over time.
- Sigmoid: S-shaped curve, used for population growth and disease spread.
- Radial basis function: bell-shaped curve, for data with a localized pattern.

## Overfitting

Overfitting is when a model is too complex and fits the training data too closely, including its noise and random fluctuations. It does well on training data and badly on new unseen data.

Example from the video: data follows a quadratic trend. Fit polynomials of degree 1, 2, 3, and 10.

- Degree 1 underfits: it cannot capture the trend.
- Degree 2 fits well.
- Degree 10 overfits: it captures the noise.

The three fits from the video on the same data: degree 1 underfits, degree 2 fits well, degree 10 overfits.

![](../Charts/chart-poly.png)

## Diagram

```mermaid
flowchart LR
    A[Degree 1: underfit] --> B[Degree 2: good fit]
    B --> C[Degree 10: overfit]
```

## Detecting overfitting

- Cross-validation: split data into training and validation sets. If the model is good on training but bad on validation, it is likely overfitting.
- Learning curves: plot performance against training set size. If training error is much lower than validation error, the model is overfitting.

## How to avoid overfitting

- Use simpler models.
- Regularization (L1 and L2): penalize large parameter values so the model cannot fit the noise.
- Use more training data.
- Ensemble methods (random forests, gradient boosting): combine several models.
- Early stopping: stop training when validation performance stops improving.

> [!tip]- Hint
> Polynomial regression is nonlinear in the input $x$ but linear in the parameters theta. That is the whole trick: you get curves while still using linear regression math.

## Try it yourself

1. Data follows a straight line. What happens if you fit a degree 10 polynomial to it?
2. Your model has 99% accuracy on training data and 60% on validation data. What is probably wrong?

## Links

- Previous: [[03 - Introduction to Multiple Linear Regression]]
- Next: [[05 - Introduction to Logistic Regression]]
