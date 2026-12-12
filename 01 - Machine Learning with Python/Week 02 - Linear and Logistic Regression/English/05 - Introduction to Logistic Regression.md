# Introduction to Logistic Regression

Course: Machine Learning with Python — Week 02: Linear and Logistic Regression
Video 5 of 6 (6 min) — Arabic version: [[05 - Introduction to Logistic Regression - عربي]]

## The idea in short

Logistic regression is for classification, not for predicting numbers. It predicts the probability that something belongs to a class. Example: given a patient age, sex, and cholesterol level, what is the probability they have heart disease?

## Regression vs classification

- Regression predicts a continuous value (price, temperature, emissions).
- Classification predicts a category. When the target is binary (yes/no, 0/1), linear regression is the wrong tool because its output is continuous. Logistic regression is used instead.

## The sigmoid function

Logistic regression takes a linear model and passes it through the sigmoid function to get a probability between 0 and 1.

$$
\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad z = \theta^T x
$$

- $\sigma(z)$ has an S shape.
- When $z = 0$, $\sigma(z) = 0.5$. When $z$ is positive, the output is above 0.5. When $z$ is negative, it is below 0.5.
- The output is compared to a threshold, usually 0.5: above it means class 1, below it means class 0.

The sigmoid curve from the video: S-shaped, it passes through 0.5 when z = 0.

![](../Charts/chart-sigmoid.png)

## Diagram

```mermaid
flowchart LR
    A[Features x] --> B[Linear model: z = theta^T x]
    B --> C[Sigmoid]
    C --> D[Probability 0 - 1]
    D --> E{> 0.5?}
    E -->|yes| F[Class 1]
    E -->|no| G[Class 0]
```

## Decision boundary

The decision boundary is the line (or hyperplane, with more features) that separates the two classes. Logistic regression assumes the data is linearly separable: one straight line can separate the classes.

## Example: tumor classification

A tumor is classified as malignant or benign from features like radius, texture, and smoothness. A linear regression model would be wrong here because the target is categorical. Logistic regression uses these features to predict the class.

## Applications

Buy or not buy, has a disease or not, pass or fail an exam, spam or not spam, default on a loan or not, customer churn or not, credit card fraud or not.

> [!tip]- Hint
> Logistic regression is called regression but it is a classification algorithm. The name comes from the fact that it is built on a linear regression model plus the sigmoid.

## Try it yourself

1. Why can we not use plain linear regression to predict yes/no?
2. If the model outputs 0.8, what does that number mean? What class do we predict with threshold 0.5?

## Links

- Previous: [[04 - Polynomial and Non-Linear Regression]]
- Next: [[06 - Training a Logistic Regression Model]]
