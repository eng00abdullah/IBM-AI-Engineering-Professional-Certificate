# Decision Trees

Course: Machine Learning with Python — Week 03: Building Supervised Learning Models
Video 2 of 6 (7 min) — Arabic version: [[02 - Decision Trees - عربي]]

## The idea in short

A decision tree is a supervised algorithm that works for both classification and regression. It is a tree-like model: each internal node is a test on a feature, each branch is the outcome of that test, and each leaf is a predicted outcome. Trees are popular because they are intuitive, easy to interpret, and they handle both numerical and categorical data. The tree is built by recursively splitting the data into subsets, trying to make each subset as homogeneous as possible in the target variable.

## Example: will we play tennis?

Predict whether a person will play tennis from the weather. The tree starts at the root node, which tests outlook:

- If outlook is sunny, test humidity: high humidity means "No", normal humidity means "Yes".
- If outlook is overcast, the prediction is "Yes" directly.
- If outlook is rainy, test wind: weak wind means "Yes", strong wind means "No".

Following the path from the root to a leaf tells you exactly why the model predicted what it did.

The full tree from the video:

![](../Charts/chart-tennis-tree.png)

## How the tree is built: recursive partitioning

At each node, the algorithm picks the best feature to split on, using a criterion such as information gain, Gini impurity, or entropy.

- Information gain measures how much a feature reduces the uncertainty about the target.
- Gini impurity measures the probability of misclassifying a randomly chosen element if it were labeled according to the distribution of labels in the node.
- Entropy measures the amount of uncertainty or disorder in the data.

The goal is to pick splits that maximize information gain or minimize impurity, so the leaves end up pure — all examples in a leaf belong to the same class.

$$
Entropy = -\sum_{i} p_i \log_2 p_i, \qquad Gini = 1 - \sum_{i} p_i^2
$$

## A bigger example: which drug?

Take a drug dataset with patient age, sex, blood pressure, cholesterol, and sodium-to-potassium ratio (Na/K), and predict which drug the patient should take. The tree starts by testing the Na/K ratio: if it is less than or equal to 15.28, go one way, otherwise go the other. It keeps splitting on age, cholesterol, and blood pressure until it reaches a leaf that predicts one drug: Drug Y, Drug A, Drug B, Drug C, or Drug X. One tree can handle several features and several classes at once.

## Pruning: stopping overfitting

A tree that grows too deep memorizes the training data, including its noise, and performs badly on new data. That is overfitting. Pruning removes branches that add little value:

- Pre-pruning stops the tree from growing too deep in the first place, by setting limits like maximum depth or minimum samples per leaf.
- Post-pruning grows the full tree first, then removes branches that do not improve performance on validation data.

## Hyperparameters

The settings that control how the tree is built:

- Maximum depth of the tree.
- Minimum number of samples required to split a node.
- Minimum number of samples required to be at a leaf node.

A very deep tree overfits, a very shallow tree underfits. Tuning these values is what makes the difference between a tree that memorizes and a tree that generalizes.

## Advantages and disadvantages

Advantages: easy to understand and interpret, little data preprocessing needed, handles numerical and categorical data, captures non-linear relationships.

Disadvantages: easy to overfit with deep trees, sensitive to small changes in the data, and usually weaker than random forests or gradient boosting on complex datasets. Still, trees are a fundamental algorithm — and the building block of the ensemble methods in video 6.

## Code (sklearn)

```python
from sklearn.tree import DecisionTreeClassifier

clf = DecisionTreeClassifier(criterion="entropy", max_depth=4)
clf.fit(X_train, y_train)
predictions = clf.predict(X_test)
```

The video uses the drug dataset, with the drug prescribed as the target.

> [!tip]- Hint
> If a tree overfits, do not just accept it — first try limiting max_depth or raising min_samples_leaf before jumping to a fancier model.

## Try it yourself

1. In the tennis tree, what is the prediction when outlook is sunny and humidity is high?
2. Why does a leaf with mixed classes (say 4 Yes and 1 No) have higher impurity than a pure leaf?

## Links

- Previous: [[01 - Classification]]
- Next: [[03 - Regression Trees]]
