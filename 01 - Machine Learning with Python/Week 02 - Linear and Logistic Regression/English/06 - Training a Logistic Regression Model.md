# Training a Logistic Regression Model

Course: Machine Learning with Python — Week 02: Linear and Logistic Regression
Video 6 of 6 (6 min) — Arabic version: [[06 - Training a Logistic Regression Model - عربي]]

## The idea in short

Training means finding the parameters theta that make the model predict classes with the smallest error. We measure the error with a cost function called log loss, and we minimize it with gradient descent.

## Training steps

1. Start with an initial set of parameters theta (can be random).
2. Predict the probability that the class is 1 for each observation.
3. Measure the error between predicted and actual classes. This is the cost function.
4. Find a new theta that reduces the error.
5. Repeat until the log loss is small enough or we reach a maximum number of iterations.

## Log loss

Log loss measures how well the predicted probabilities match the actual classes.

$$
J(\theta) = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log(\hat{p}_i) + (1 - y_i) \log(1 - \hat{p}_i) \right]
$$

- $y_i$ is the actual class (0 or 1), $\hat{p}_i$ is the predicted probability of class 1.
- The minus sign is there because log of a number between 0 and 1 is negative.
- Log loss rewards confident correct predictions and punishes confident wrong ones. If the model says 0.99 for class 1 and the actual class is 1, the loss is tiny. If it says 0.99 and the actual class is 0, the loss is huge.
- Stop training when the log loss is satisfactory.

## Gradient descent

Gradient descent adjusts theta step by step in the direction of the steepest descent of the log loss, using its derivative. The learning rate controls how big each step is.

- The gradient of the log loss surface points uphill, so the negative gradient points downhill.
- The steeper the slope, the bigger the step. Near the minimum the slope is close to zero.

## Stochastic gradient descent (SGD)

Plain gradient descent computes the gradient over the whole dataset on every iteration, which is slow for large data. SGD approximates the gradient using a random subset of the data.

- Faster and scales well.
- Less accurate per step, and it wanders around the minimum for a while.
- More likely to skip over local minima and find the global minimum.
- You can improve convergence by decreasing the learning rate as you get closer, or by gradually increasing the size of the random sample.

The log loss curves from the video: when the model is confident and wrong, the loss shoots up.

![](../Charts/chart-logloss.png)

## Diagram

```mermaid
flowchart LR
    A[Init theta] --> B[Predict probabilities]
    B --> C[Compute log loss]
    C --> D[Gradient descent step]
    D --> E{Loss small enough?}
    E -->|no| B
    E -->|yes| F[Trained model]
```

> [!tip]- Hint
> If the loss goes up instead of down, the learning rate is probably too big. If it goes down very slowly, the learning rate is probably too small.

## Try it yourself

1. The model predicts 0.9 for an observation whose actual class is 0. Is the log loss for this observation small or large? Why?
2. Why is SGD faster than plain gradient descent on a big dataset?

## Links

- Previous: [[05 - Introduction to Logistic Regression]]
- Next: [[Cheat Sheet - Week 02]]
