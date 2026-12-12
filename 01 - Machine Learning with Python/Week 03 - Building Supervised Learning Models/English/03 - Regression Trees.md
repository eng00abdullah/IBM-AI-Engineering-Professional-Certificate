# Regression Trees

Course: Machine Learning with Python — Week 03: Building Supervised Learning Models
Video 3 of 6 (6 min) — Arabic version: [[03 - Regression Trees - عربي]]

## The idea in short

A regression tree is a decision tree that predicts a continuous number instead of a class label. The structure is the same — internal nodes test features, branches are the outcomes, leaves are predictions — but a leaf predicts a numerical value, usually the average of the target values in that leaf.

## Example: house prices

To predict a house price from the number of bedrooms, the size, and the location, a regression tree might first split on size: below 2,000 square feet goes one way, above goes the other. Further splits use bedrooms or location. At each leaf, the predicted price is the average price of the houses in that leaf. This lets the tree capture non-linear relationships between the features and the price.

## How it picks a split

Classification trees split on information gain or Gini impurity. Regression trees split on variance reduction, or equivalently mean squared error (MSE):

$$
MSE = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
$$

At each node the algorithm tries every possible split on every feature and keeps the one that reduces the variance inside the resulting subsets the most. It repeats this recursively until a stopping rule is met, like reaching a maximum depth or having too few samples left in a node.

### Example: used car prices

For used cars, with mileage, age, and brand as features, the tree might first split on mileage: high-mileage cars tend to be cheaper, low-mileage cars more expensive. Then it splits further on age or brand to refine the prediction. Each leaf predicts the average price of the cars in it.

## What a leaf predicts

A leaf holds a set of training examples, and the prediction is the mean of their target values. For example, if a leaf contains five houses priced at $200,000, $220,000, $210,000, $230,000, and $240,000, a new house falling into that leaf is predicted to cost $220,000 — the average. Averaging smooths out individual variation and gives a robust prediction.

The step plot below shows how this works: the prediction is flat inside each leaf and jumps at the split points. That is why regression tree predictions are piecewise constant.

![](../Charts/chart-regtree.png)

## Overfitting and pruning

Like classification trees, regression trees overfit if they grow too deep: they memorize the training data, noise included, and generalize badly. To prevent that, use pruning: limit the maximum depth, require a minimum number of samples per leaf, or use cost-complexity pruning. The result is a simpler tree that does better on unseen data.

## Advantages and disadvantages

Advantages: easy to interpret, handles numerical and categorical data, captures non-linear relationships, needs little data preprocessing.

Disadvantages: tends to overfit, sensitive to small changes in the data, and predictions are piecewise constant — the model gives the same value to every instance in a leaf, so it cannot follow a smooth trend.

## Code (sklearn)

```python
from sklearn.tree import DecisionTreeRegressor

reg = DecisionTreeRegressor(max_depth=4)
reg.fit(X_train, y_train)
predictions = reg.predict(X_test)
```

The video uses a used-car dataset to predict prices from features like mileage and age.

> [!tip]- Hint
> A regression tree can only predict values it has seen as leaf averages — it can never predict a price higher than the most expensive leaf average, so it extrapolates badly outside the training range.

## Try it yourself

1. A leaf has houses priced at $200,000, $220,000, $210,000, $230,000, and $240,000. What does the tree predict for a new house in this leaf?
2. Why does a regression tree use MSE as its split criterion instead of Gini impurity?

## Links

- Previous: [[02 - Decision Trees]]
- Next: [[04 - Supervised Learning with SVMs]]
