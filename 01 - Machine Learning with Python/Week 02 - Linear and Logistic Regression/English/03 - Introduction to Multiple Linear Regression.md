ٍ# Introduction to Multiple Linear Regression

Course: Machine Learning with Python — Week 02: Linear and Logistic Regression
Video 3 of 6 (7 min) — Arabic version: [[03 - Introduction to Multiple Linear Regression - عربي]]

## The idea in short

Same idea as simple linear regression, but with more than one feature. Example: predict CO2 emissions from engine size, cylinders, and fuel consumption together. Each feature gets its own coefficient.

## The model

$$
\hat{y} = \theta_0 + \theta_1 x_1 + \theta_2 x_2 + \theta_3 x_3
$$

- $x_1, x_2, x_3$ are the features (engine size, cylinders, fuel consumption).
- $\theta_1, \theta_2, \theta_3$ are the coefficients, one per feature.
- $\theta_0$ is the bias (intercept).
- The goal is to find the values of all the thetas that give the best predictions.

## How do we find the parameters?

The objective function is still the MSE, the average of squared differences between actual and predicted values. The hard part is optimizing several parameters at the same time.

### Gradient descent with many parameters

- Start with random values for all thetas.
- Compute the gradient of the MSE at the current values.
- Update each parameter: $\theta_j := \theta_j - \alpha \frac{\partial J}{\partial \theta_j}$, where $\alpha$ is the learning rate.
- Repeat until the parameters converge to the values that minimize MSE.

### The bowl picture

Think of the cost function as a bowl-shaped surface in the parameter values. The best parameters are the coordinates of the lowest point of the bowl, at the center. The gradient points uphill (steepest ascent), so the negative of the gradient points downhill (steepest descent), and that is the direction we move in.

The cost function as a bowl, like in the video. The best parameters are at the lowest point in the center.

![](../Charts/chart-bowl.png)

## Diagram

```mermaid
flowchart LR
    A[Random thetas] --> B[Compute MSE gradient]
    B --> C[Update: theta = theta - lr * gradient]
    C --> D{Converged?}
    D -->|no| B
    D -->|yes| E[Best thetas]
```

## Practical example from the video

Car fuel consumption data: engine size, cylinders, fuel consumption city, fuel consumption highway, fuel consumption combined, CO2 emissions. The model uses the five features to predict CO2, with parameters $\theta_0$ to $\theta_5$.

## Applications

- Finance: stock prices from interest rates, inflation, company earnings.
- Healthcare: patient outcomes from medical measurements.
- Marketing: sales from advertising spending, price, promotions.
- House price from bedrooms, bathrooms, size, location. Salary from experience, education, job title. Student performance from study time, attendance, previous grades.

> [!tip]- Hint
> Adding more features does not always help. A feature that has nothing to do with the target only adds noise and makes the optimization harder.

## Try it yourself

1. Write the model equation for predicting a house price from size, bedrooms, and age of the house.
2. Why is optimizing three parameters harder than optimizing one?

## Links

- Previous: [[02 - Introduction to Simple Linear Regression]]
- Next: [[04 - Polynomial and Non-Linear Regression]]
