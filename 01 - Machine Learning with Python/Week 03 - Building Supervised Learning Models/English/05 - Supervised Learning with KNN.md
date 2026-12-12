# Supervised Learning with KNN

Course: Machine Learning with Python — Week 03: Building Supervised Learning Models
Video 5 of 6 (6 min) — Arabic version: [[05 - Supervised Learning with KNN - عربي]]

## The idea in short

K-nearest neighbors (KNN) is a simple, intuitive supervised algorithm for classification and regression. It is non-parametric and lazy: it does not build an explicit model during training. It just memorizes the training data and makes its prediction at query time, from the closest examples. The K is the number of nearest neighbors to consider.

## Majority vote

Picture a scatter plot with two classes, red points and blue points, and a new unlabeled point. KNN looks at the K nearest neighbors of the new point, using a distance metric like Euclidean distance.

- With K = 3, it takes the 3 closest points. If 2 are red and 1 is blue, the new point is classified red by majority vote.
- With K = 5, it takes the 5 closest points and again takes the majority class.

The plot below shows the K = 3 case: the dashed circle holds the 3 nearest neighbors, 2 red and 1 blue, so the new point is red.

![](../Charts/chart-knn.png)

## Choosing K

The choice of K decides the shape of the model:

- A small K, like 1, makes the model very sensitive to noise and outliers: high variance, and it can overfit.
- A large K smooths the decision boundary, lowering variance but raising bias, and it can underfit.
- A common rule of thumb is to take K as the square root of the number of training samples, or to use cross-validation: split the data into folds, train on some and validate on the rest, and pick the K that performs best.

## Distance metrics and scaling

The most common metric is Euclidean distance, the straight-line distance between two points. Others are Manhattan distance, measured along grid lines, and Minkowski distance, which generalizes both. The metric matters, especially when features have different scales — that is why feature scaling (standardization or normalization) is important for KNN. Without scaling, a feature with a large range dominates the distance calculation and the other features barely count.

## KNN for regression

KNN also works for regression. Instead of a majority vote, the prediction is the average of the target values of the K nearest neighbors. To predict a house price, KNN regression looks at the K most similar houses and averages their prices. It works well when the relationship between features and target is local.

## Neighbor weighting

By default every neighbor counts equally. But you can also use distance weighting, where closer neighbors count more than farther ones. In sklearn this is the `weights` parameter: `"uniform"` for equal weighting, `"distance"` for distance-based weighting. Distance weighting helps when the neighbors sit at very different distances from the query point.

## Advantages and disadvantages

Advantages: simple to understand and implement, makes no assumptions about the data distribution, and handles multi-class problems naturally.

Disadvantages: expensive on large datasets, because every prediction needs distances to all training points; sensitive to irrelevant features and to the curse of dimensionality, where distances stop being meaningful in high dimensions; and it needs feature scaling and a careful choice of K.

## Code (sklearn)

```python
from sklearn.neighbors import KNeighborsClassifier

clf = KNeighborsClassifier(n_neighbors=5, weights="uniform")
clf.fit(X_train, y_train)
predictions = clf.predict(X_test)
```

The video builds a KNN classifier, evaluates its accuracy, and visualizes the decision boundary.

> [!tip]- Hint
> KNN has no real training step — "fitting" just stores the data. All the work happens at prediction time, which is why it gets slow on big datasets.

## Try it yourself

1. The 5 nearest neighbors of a new point are: red, blue, red, blue, red. With K = 5, what is the prediction? What about K = 3 using only the 3 closest?
2. One feature ranges from 0 to 1000 and another from 0 to 1. Why would KNN struggle without scaling?

## Links

- Previous: [[04 - Supervised Learning with SVMs]]
- Next: [[06 - Bias, Variance, and Ensemble Models]]
