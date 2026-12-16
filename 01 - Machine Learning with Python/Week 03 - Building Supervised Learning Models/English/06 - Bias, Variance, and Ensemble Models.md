# Bias, Variance, and Ensemble Models

Course: Machine Learning with Python — Week 03: Building Supervised Learning Models
Video 6 of 6 (6 min) — Arabic version: [[06 - Bias, Variance, and Ensemble Models - عربي]]

## The idea in short

Bias and variance are the two ways a model can be wrong, and they pull in opposite directions. Understanding them explains underfitting, overfitting, and why ensemble methods work.

## Dartboards: bias and variance as accuracy and precision

The video uses four dartboards. Think of each dart as a prediction from a model trained on a different sample of data.

- Bias is how on-target the darts are: low bias means the darts land near the center, high bias means they land systematically off to one side. In model terms, bias is the systematic error that comes from wrong simplifying assumptions — like assuming a straight line when the real pattern curves.
- Variance is how spread out the darts are: low variance means the darts cluster tightly together, high variance means they scatter widely. In model terms, variance is how much the model's predictions change when it is trained on a different sample of data.

The four boards cover every combination: low bias with low variance is the goal (tight cluster on the bullseye), low bias with high variance is accurate on average but inconsistent, high bias with low variance is consistently wrong in the same direction, and high bias with high variance is wrong and inconsistent.

![](../Charts/chart-dartboard.png)

> [!tip]- Hint
> The dartboard is just intuition: bias = systematic error from wrong simplifying assumptions, variance = how much the model changes with different training data. A model can be precise but biased — hitting the same wrong spot every time.

## Prediction bias, with numbers

Prediction bias is the average difference between what the model predicts and the actual target values. A perfect predictor has zero bias. The video shows a chart with blue data points and a linear ordinary least squares (OLS) fit: the blue line has a bias of 0.22. The red line is the same model shifted down by 4 units, and its bias jumps to 4.22. Same shape, same variance — but the shifted model is systematically off, so its bias is much higher.

The plot below shows the two lines: the blue OLS fit sits on the data, the red shifted line sits below it.

![](../Charts/chart-ols-bias.png)

## Prediction variance

Prediction variance measures how much a model's predictions change when it is trained on different subsets of the same dataset. A high-variance model is very sensitive to which training data it happened to get, so it overfits: it tracks noise and outliers in the training data instead of the real pattern.

The video shows orange data points that follow a non-linear pattern, with several models each fitted on a randomly sampled training set. If the variance were near zero, the curves would line up almost perfectly. Instead they differ, especially at the beginning and the end of the data — that wobble is prediction variance, a sign the predictions are unstable.

## The tradeoff

This plot shows how bias and variance move as the model gets more complex and fits the training data better: as complexity rises, bias (blue curve) falls while variance (green curve) rises.

![](../Charts/chart-bias-variance.png)

- Low complexity: bias is high, so predictions are poor even on the training data. That is underfitting.
- High complexity: variance is high, so the model is too sensitive to the training data and does badly on unseen data. That is overfitting.
- The vertical dashed line marks the sweet spot, where complexity is just right and total error is lowest. Some error can never be removed, like random noise in the data.

## Weak learners and strong learners

A weak learner is a model that performs only slightly better than random guessing: high bias and low variance, so it underfits. A strong learner has low bias and high variance, so it tends to overfit. Bagging and boosting are ensemble methods that balance the two. Decision and regression trees are the usual base learners, because their bias and variance are easy to adjust by changing their depth.

## Bagging: averaging cuts variance

Bagging (bootstrap aggregating) trains the same algorithm many times on bootstrapped subsets of the data — random samples drawn with replacement — and then averages the predictions. The video shows a family of curves from repeated fits: you can see the variance at both ends. Averaging them, shown as the dashed curve, cuts the prediction variance a lot and lowers the risk of overfitting.

The plot below shows several wiggly fits on the same data and their smoother average.

![](../Charts/chart-bagging.png)

Random forests is a bagging method: many decision trees trained on bootstrapped datasets. The trees do not need to be deep. Shallow trees have high prediction variance, and averaging reduces that variance a lot while only slightly increasing bias — so the focus is on keeping bias low.

## Boosting: correcting errors cuts bias

Boosting builds a series of weak learners, each one correcting the errors of the previous one. After each round, the weights of the misclassified examples go up and the weights of the correctly classified ones go down, so the next learner focuses on the mistakes. The final model is a weighted sum of the weak learners. By systematically reducing the prediction error, boosting lowers bias. Popular boosting algorithms are Gradient Boosting, XGBoost, and AdaBoost.

## Bagging vs boosting

Boosting increases model complexity and decreases bias; bagging reduces variance. In short:

- Bagging fights overfitting: it combines high-variance, low-bias base learners trained in parallel on bootstrapped samples, and averaging them reduces variance.
- Boosting fights underfitting: it trains low-variance, high-bias base learners one after another, each building on the previous result, gradually reducing bias.

## Try it yourself

1. A model's predictions are tightly clustered but 5 units below the true value on every test point. Is that high bias or high variance?
2. Why does averaging many trees in a random forest reduce variance but not bias much?

## Links

- Previous: [[05 - Supervised Learning with KNN]]
