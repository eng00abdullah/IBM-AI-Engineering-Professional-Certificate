# Practice Questions - Week 02

Answer each question first, then open the folded answer to check yourself.

## 1. What does regression predict, a number or a category?

> [!note]- Answer
> A number (a continuous value). Predicting a category is classification.

## 2. What is the difference between simple and multiple regression?

> [!note]- Answer
> Simple regression uses one independent variable. Multiple regression uses more than one.

## 3. In $\hat{y} = \theta_0 + \theta_1 x$, what do $\theta_0$ and $\theta_1$ mean?

> [!note]- Answer
> $\theta_1$ is the slope: how much $\hat{y}$ changes when $x$ increases by one unit. $\theta_0$ is the intercept (bias): the prediction when $x = 0$.

## 4. What does MSE measure, and what do we do with it?

> [!note]- Answer
> MSE is the average of squared differences between actual and predicted values. It measures how bad the model is, and we minimize it to find the best parameters.

## 5. The gradient of MSE at the current $\theta_1$ is positive. What should we do to $\theta_1$?

> [!note]- Answer
> Decrease it. A positive gradient means the cost goes up as theta goes up, so we move theta down.

## 6. What goes wrong with a very large learning rate?

> [!note]- Answer
> The steps are too big, so gradient descent can overshoot the minimum and diverge instead of converging.

## 7. Data follows a quadratic trend. You fit polynomials of degree 1, 2, and 10. Which underfits, which fits well, which overfits?

> [!note]- Answer
> Degree 1 underfits, degree 2 fits well, degree 10 overfits (it captures the noise).

## 8. Name two ways to detect overfitting.

> [!note]- Answer
> Cross-validation (good on training, bad on validation), and learning curves (training error much lower than validation error).

## 9. Name three ways to avoid overfitting.

> [!note]- Answer
> Simpler models, L1/L2 regularization, more training data, ensemble methods, early stopping. Any three.

## 10. What does the sigmoid function do? What is $\sigma(0)$?

> [!note]- Answer
> It maps any real number to a value between 0 and 1. $\sigma(0) = 0.5$.

## 11. Why can we not use plain linear regression for a yes/no problem?

> [!note]- Answer
> Because the target is categorical, not continuous. Linear regression outputs a continuous value, so it cannot give a class. Logistic regression outputs a probability and uses a threshold.

## 12. What is log loss, and what does it punish?

> [!note]- Answer
> Log loss measures how well predicted probabilities match actual classes. It punishes confident wrong predictions the most.

## 13. Why is SGD faster than plain gradient descent on a big dataset?

> [!note]- Answer
> Plain gradient descent computes the gradient over the whole dataset on every step. SGD uses a random subset, so each step is much cheaper.

## 14. What is a decision boundary?

> [!note]- Answer
> The line (or hyperplane with more features) that separates the two classes in logistic regression.
