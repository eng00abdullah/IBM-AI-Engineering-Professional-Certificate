# Practice Questions - Week 06

Answer each question first, then open the folded answer to check yourself. These cover the whole course, like the final exam.

## 1. A hospital wants to predict how many days a patient will stay, and separately whether they will be readmitted within 30 days. Which task is regression, which is classification, and why?

> [!note]- Answer
> Length of stay is a continuous number, so it is regression. Readmission is a yes/no label, a categorical target, so it is classification. The target type decides, not the algorithm.

## 2. What are the four ways models learn named in the course, and which two did the course cover in depth?

> [!note]- Answer
> Supervised, unsupervised, semi-supervised, and reinforcement learning. The course covered supervised (Weeks 2-3) and unsupervised (Week 4) in depth.

## 3. In simple linear regression, what do the slope and intercept mean, and what does gradient descent minimize?

> [!note]- Answer
> The intercept is the predicted value when x = 0; the slope is how much the prediction changes per unit increase in x. Gradient descent minimizes the cost function, the mean squared error between predictions and actual values.

## 4. Why scale features before gradient descent, KNN, or SVM, but not before a decision tree?

> [!note]- Answer
> Gradient descent converges slowly and unevenly when feature scales differ wildly; KNN and SVM are distance-based, so a large-scale feature dominates the distance. A decision tree only asks threshold questions per feature, so scale does not change its splits.

## 5. Logistic regression outputs 0.83 for a loan applicant. What does that number mean, and what class is predicted with the usual threshold?

> [!note]- Answer
> It is the estimated probability of the positive class (for example, default or approval, depending on labeling): 83%. With the usual 0.5 threshold, the positive class is predicted.

## 6. A KNN model with K = 1 gets 100% training accuracy but poor test accuracy. What is happening, and what do you try?

> [!note]- Answer
> Overfitting (high variance): with K = 1 the model memorizes each training point, including noise. Increase K and choose it by cross-validation; also make sure features are scaled.

## 7. How does a decision tree decide its splits, and how do random forest and XGBoost improve on a single tree?

> [!note]- Answer
> It picks the split that maximizes information gain (reduces impurity/randomness in the child nodes). Random forest averages many trees trained on bootstrap samples and random feature subsets, cutting variance. XGBoost builds trees sequentially, each correcting the previous errors, cutting error further.

## 8. Your data forms two crescent moons. K-means fails but DBSCAN works. Why?

> [!note]- Answer
> K-means assumes roughly spherical, similarly sized clusters around centroids, so it cuts through the crescents. DBSCAN groups by density, so it follows the crescent shapes and labels sparse points as noise.

## 9. PCA on a dataset gives explained variance ratios 0.73, 0.23, 0.04. How many components do you keep to retain at least 95% of the variance?

> [!note]- Answer
> The first two: 0.73 + 0.23 = 0.96, which is at least 95%. Keeping two components also makes the data plottable.

## 10. A fraud model has precision 0.90 and recall 0.40. Explain both numbers to a manager in one sentence each.

> [!note]- Answer
> Precision 0.90: of every 10 transactions flagged as fraud, 9 really are fraud. Recall 0.40: the model catches only 40% of all actual fraud, missing 60%.

## 11. A regression model reports MAE = 5, RMSE = 9, R2 = 0.85. What does each tell you?

> [!note]- Answer
> Predictions are off by 5 units on average (MAE). RMSE of 9, much larger than MAE, means some errors are big, since squaring punishes them. R2 = 0.85 means the model explains 85% of the target's variance.

## 12. Why tune hyperparameters with cross-validation instead of a single validation split, and why never tune on the test set?

> [!note]- Answer
> A single validation set can be unrepresentative and you can overfit to it; K-fold CV rotates the validation fold so every point is validated once, giving a robust estimate. Tuning on the test set is data snooping: the test score stops being an honest estimate of unseen-data performance.

## 13. Ridge and Lasso both regularize. What is the practical difference, and when do you prefer Lasso?

> [!note]- Answer
> Ridge (L2) shrinks all coefficients toward zero but rarely to exactly zero. Lasso (L1) forces some coefficients to exactly zero, performing feature selection. Prefer Lasso when many features are probably irrelevant (sparse coefficients).

## 14. You standardize the whole dataset, then split, then report a great test score. Name the problem and the fix.

> [!note]- Answer
> Data leakage: the scaler learned the test set's mean and variance, information unavailable at prediction time. Fix: split first and put the scaler inside a Pipeline so it is fit on training folds only and applied to validation/test data.
