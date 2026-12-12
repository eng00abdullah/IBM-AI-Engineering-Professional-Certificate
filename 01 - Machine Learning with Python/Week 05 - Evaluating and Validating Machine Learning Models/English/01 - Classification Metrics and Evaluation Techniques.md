# Classification Metrics and Evaluation Techniques

Course: Machine Learning with Python — Week 05: Evaluating and Validating Machine Learning Models
Video 1 of 6 (7 min) — Arabic version: [[01 - Classification Metrics and Evaluation Techniques - عربي]]

## The idea in short

Evaluating a supervised model means checking how well it predicts outcomes for data it has never seen. You compare the model's predictions against the ground truth labels, both while training (the model optimizes some metric) and after training (to estimate how well it generalizes). Never feed the model all of your data: hold some back for testing.

## Train-test split

Split the dataset into two parts:

- Training set: around 70 to 80 percent of the data, used to train the model.
- Test set: the rest, used to evaluate how well the model generalizes to new, unseen data.

In classification the model predicts categorical labels, and the metrics below measure how well those predictions match the actual labels.

## Accuracy and the confusion matrix

Accuracy is the ratio of correctly predicted instances to the total number of instances:

$$
\text{accuracy} = \frac{\text{correct predictions}}{\text{all predictions}}
$$

In the video's will-I-pass-or-fail-my-biology-test example (pass = green, fail = red, mistakes highlighted in grey), the model gets 70% accuracy.

The confusion matrix breaks the result down class by class. True labels go on the y-axis, predicted labels on the x-axis, and the boxes count true positives (TP), true negatives (TN), false positives (FP), and false negatives (FN). In the pass/fail example: TP = predicted pass and actually passed; TN = predicted fail and actually failed; FP = predicted pass but actually failed; FN = predicted fail but actually passed.

The pass/fail confusion matrix behind the 70% accuracy (recall = 4/7):

![](../Charts/chart-confusion-matrix.png)

The video also shows a KNN classifier on the iris dataset with 93% accuracy. Its confusion matrix is drawn as a heat map (purple = low counts, yellow = high counts), and the diagonal entries — the predictions the classifier got right — are hot, which is what you want. For predicted setosa, for example, the column shows how many of those predictions should really have been setosa, versicolor, or virginica.

## Precision, recall, and F1

Precision is the fraction of predicted positives that are actually positive:

$$
\text{precision} = \frac{TP}{TP + FP}
$$

Precision matters more when a false positive is expensive. Example from the video: a movie recommendation engine where promoting a movie costs money — recommending a movie the user is not interested in (a false positive) is a cost with no benefit.

Recall is the fraction of actual positives the model correctly found:

$$
\text{recall} = \frac{TP}{TP + FN}
$$

In the pass/fail example the model got 4 of the 7 true pass observations right, so recall is 4/7 = 57.1%. Recall matters more when the opportunity cost of missing a positive is high — in medicine, for example, false negatives (missing a sick patient) are dangerous.

You cannot always optimize both at once. Moving the decision threshold trades one against the other:

![](../Charts/chart-precision-recall-tradeoff.png)

When precision and recall are equally important — say, treating patients you wrongly classified as ill — use the F1 score, the harmonic (balanced) mean of the two:

$$
F_1 = 2 \cdot \frac{\text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}
$$

For the iris KNN, setosa scored a perfect 1 on precision, recall, and F1. The summary table also shows a weighted average, where each class's metric is weighted by its support (the number of flowers in that class).

## Code (sklearn)

```python
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y)
clf = LogisticRegression(max_iter=1000).fit(X_train, y_train)
pred = clf.predict(X_test)
print(confusion_matrix(y_test, pred))
print(accuracy_score(y_test, pred), precision_score(y_test, pred),
      recall_score(y_test, pred), f1_score(y_test, pred))
```

> [!tip]- Hint
> Accuracy alone can lie on imbalanced data: if 90% of cases are negative, predicting "negative" for everything already scores 90% accuracy with recall 0. Always look at the confusion matrix and at precision/recall for the class you care about.

## Try it yourself

1. A model has TP = 40, FP = 10, FN = 20, TN = 30. Compute accuracy, precision, recall, and F1 by hand.
2. For a spam filter, which hurts more: a false positive or a false negative? Which metric would you watch?

## Links

- Next: [[02 - Regression Metrics and Evaluation Techniques]]
