# Supervised Learning with SVMs

Course: Machine Learning with Python — Week 03: Building Supervised Learning Models
Video 4 of 6 (7 min) — Arabic version: [[04 - Supervised Learning with SVMs - عربي]]

## The idea in short

A support vector machine (SVM) is a supervised algorithm for classification and regression. It finds the optimal hyperplane — the decision boundary — that best separates the classes in feature space. The hyperplane is chosen to maximize the margin, the distance between the hyperplane and the closest data points from each class. Those closest points are called support vectors, and they are what define the hyperplane.

## Margin and support vectors

Take a simple two-dimensional example with two classes, circles and triangles. Many lines could separate them, but SVM picks the one with the largest margin. The support vectors are the points closest to the hyperplane, and they matter:

- Move a support vector and the hyperplane shifts.
- Move any other point and nothing changes — as long as it stays a non-support-vector point and the optimal solution does not change. Move it far enough to become a support vector, and the hyperplane can shift.

The margin is what makes the classifier robust: a wide margin means new points have room to fall on the right side.

The plot below shows the idea: the solid line is the hyperplane, the dashed lines mark the margin, and the circled points are the support vectors.

![](../Charts/chart-svm-margin.png)

## The kernel trick

Many real problems are not linearly separable: no straight line can separate the classes. A classic case is data in concentric circles, with one class in the inner circle and the other in the outer ring.

The plot below shows that problem: a straight line cannot cut the inner circle away from the outer ring.

![](../Charts/chart-kernel.png)

The kernel trick handles this by implicitly mapping the data into a higher-dimensional space, where it becomes linearly separable. A hyperplane is found there, and when it is projected back to the original space it becomes a non-linear decision boundary. The trick is efficient because the transformation is never computed explicitly. Common kernels are the linear kernel, the polynomial kernel, and the radial basis function (RBF) kernel. RBF is the most popular because it handles complex, non-linear boundaries.

## Hyperparameters: C and gamma

- C controls the trade-off between maximizing the margin and minimizing classification errors. A small C allows a larger margin but may misclassify more points. A large C tries to classify everything correctly, which shrinks the margin and can overfit.
- Gamma is used with the RBF kernel and defines how far the influence of a single training example reaches. A small gamma means each example influences a wide area, giving smoother boundaries. A large gamma means each example influences only its neighborhood, giving more complex boundaries.

Picking C and gamma well matters a lot, and it is usually done with cross-validation or grid search.

## Soft margin

In real data the classes often overlap, so perfect separation is impossible. The soft margin allows some misclassifications in exchange for a better overall margin and better generalization. It uses slack variables that let points sit on the wrong side of the margin or even of the hyperplane, with a penalty for each violation. C controls that penalty: a higher C punishes violations more and makes the margin stricter, a lower C tolerates more violations for a wider margin.

## Advantages and disadvantages

SVMs work well on high-dimensional data like text classification or image recognition, and when there are few samples relative to the number of features. On the other hand, they can be slow on large datasets, they struggle with noisy data or heavily overlapping classes, and choosing the right kernel and hyperparameters takes careful tuning.

## Code (sklearn)

```python
from sklearn.svm import SVC

clf = SVC(kernel="rbf", C=1.0)
clf.fit(X_train, y_train)
predictions = clf.predict(X_test)
```

The video builds an SVM classifier on a dataset like handwritten digits and evaluates it with accuracy.

> [!tip]- Hint
> Only the support vectors decide where the hyperplane sits — most of the training data could be deleted and the model would stay exactly the same, as long as no other point becomes a support vector.

## Try it yourself

1. Why does moving a non-support-vector point not change the SVM hyperplane?
2. The data is two concentric circles. Which kernel would you try first, linear or RBF, and why?

## Links

- Previous: [[03 - Regression Trees]]
- Next: [[05 - Supervised Learning with KNN]]
