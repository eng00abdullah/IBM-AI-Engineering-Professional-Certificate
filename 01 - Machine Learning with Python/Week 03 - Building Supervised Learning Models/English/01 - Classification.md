# Classification

Course: Machine Learning with Python — Week 03: Building Supervised Learning Models
Video 1 of 6 (5 min) — Arabic version: [[01 - Classification - عربي]]

## The idea in short

Classification is a supervised learning task where the model puts new observations into predefined categories. The output is a category (a class label), not a number. Think of sorting a photo into "dog" or "cat" based on features like color, size, or shape.

The model learns from a dataset of labeled examples: each example has input features and a label. Training means finding the best decision boundary that separates the classes, so that for new data the model can predict the label from the features.

The plot below shows two classes and the boundary between them. A new point falls on one side of the line, and that side decides its class.

![](../Charts/chart-class-boundary.png)

## K-nearest neighbors (KNN)

KNN is one of the simplest classification algorithms. When a new point arrives, it looks at the K closest points in the training data and takes the majority class among them.

- If K = 1, the new point gets the class of its single nearest neighbor.
- If K = 5, it gets the majority class of the 5 nearest neighbors.
- The best K is usually picked with cross-validation: split the data into subsets, train on some and validate on the rest, repeat for different values of K, and keep the K that performs best.

### Example: diabetes

Suppose we want to classify a patient as having diabetes or not, using features like BMI and age. The data has circles for patients without diabetes and crosses for patients with diabetes. A new patient has a BMI of 30 and is 50 years old. With K = 3, the model finds the 3 closest patients; if 2 of them have diabetes, the new patient is classified as having diabetes.

## Decision trees

A decision tree builds a tree of decisions. Each internal node tests a feature, each branch is the outcome of that test, and each leaf is a class label. For diabetes, the root node might test whether BMI is less than 30; the next nodes test age or glucose level to narrow the classification down. Trees are easy to interpret and to visualize, and they show which features matter most for the classification.

## Support vector machines (SVM)

An SVM draws a hyperplane that separates the classes, and it picks the hyperplane that maximizes the margin — the distance between the hyperplane and the nearest data points from each class, called support vectors. SVMs are strong on high-dimensional data and complex boundaries. For cat vs dog images, an SVM might use color histograms or edge features to separate the two classes.

## Logistic regression

Despite the name, logistic regression is a classification algorithm, not a regression algorithm. It estimates the probability that an instance belongs to a class, using the sigmoid function to map any number to a value between 0 and 1. The prediction uses a threshold, usually 0.5: above it means class 1, below it means class 0. For diabetes, a probability of 0.7 is above 0.5, so the patient is classified as having diabetes.

Logistic regression is also useful when you want to understand how features relate to the probability of a class. The coefficients show the strength and direction of each feature's effect, which helps identify risk factors like BMI, age, or glucose level. It works well when the data is linearly separable, but it can struggle with more complex, non-linear boundaries.

> [!tip]- Hint
> Logistic regression is classification, not regression — the name comes from the logistic (sigmoid) function it uses, not from what it predicts.

## Try it yourself

1. A new patient has BMI 30 and age 50. With K = 3, the 3 nearest patients are: diabetes, no diabetes, diabetes. What is the prediction?
2. Why is a threshold of 0.5 used in logistic regression, and what happens if the predicted probability is exactly 0.5?

## Links

- Next: [[02 - Decision Trees]]
