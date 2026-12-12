# Practice Questions - Week 05

Answer each question first, then open the folded answer to check yourself.

## 1. Why split the data into a training set and a test set instead of training on everything, and what are the usual proportions?

> [!note]- Answer
> Training on everything leaves no unseen data to estimate how well the model generalizes. The training set is around 70 to 80 percent of the data and is used to fit the model; the test set is held back to evaluate predictions against ground truth on data the model never saw.

## 2. In the pass/fail example the model got 4 of the 7 true pass cases right, with 70% accuracy overall. What is the recall, and what does the confusion matrix add beyond accuracy?

> [!note]- Answer
> Recall = TP / (TP + FN) = 4/7 = 57.1%. The confusion matrix breaks results down by class (TP, TN, FP, FN), showing exactly which mistakes the model makes, while accuracy is a single number that can hide them — especially on imbalanced data.

## 3. A movie recommendation engine pays to promote each recommended movie. A hospital screens patients for a serious illness. Which one should prioritize precision, which recall, and why?

> [!note]- Answer
> The recommendation engine should prioritize precision: a false positive (recommending a movie the user does not want) is a cost with no benefit. The hospital should prioritize recall: a false negative (missing a sick patient) is the dangerous, high-opportunity-cost error.

## 4. When is the F1 score the right metric, and how is it calculated?

> [!note]- Answer
> When precision and recall are equally important and you cannot optimize one at the expense of the other — for example, treating patients wrongly classified as ill. F1 is their harmonic mean: 2 * precision * recall / (precision + recall).

## 5. Your regression model has MAE = 16.1 and RMSE = 19.7. What does each number mean, and why is RMSE bigger?

> [!note]- Answer
> MAE is the average absolute error; RMSE is the square root of the mean squared error and has the same units as the target. RMSE is bigger because squaring punishes large errors heavily, so a few big misses pull RMSE up more than MAE.

## 6. What do R2 values of 1, 0, and -0.2 each tell you about a regression model?

> [!note]- Answer
> R2 = 1: perfect predictions, explained variance equals total variance. R2 = 0: the model explains no variance, no better than always predicting the mean. R2 = -0.2: worse than predicting the mean — unexplained variance exceeds total variance.

## 7. A linear model fits a log-normal target poorly. What did the video do to fix it, and what happened to the metrics?

> [!note]- Answer
> It transformed the target — Box-Cox and log versions — so the data concentrated more around the best-fit line. R2 increased significantly and MAE, MSE, and RMSE all improved substantially, matching the visual improvement.

## 8. K-means on blobs gives silhouette 0.84 and Davies-Bouldin 0.22 in one case, and silhouette 0.58 with Davies-Bouldin 0.6 in another. Which clustering is better and what do the metrics mean?

> [!note]- Answer
> The first: silhouette (cohesion vs separation, -1 to 1) is higher and Davies-Bouldin (compactness vs separation from the nearest cluster, lower is better) is lower, so clusters are dense and well separated. In the second, clusters are more dispersed, and a few negative silhouette coefficients suggest possible misassignments.

## 9. Name the three external clustering metrics from the video and the range or meaning of each.

> [!note]- Answer
> Adjusted Rand index: -1 to 1, where 1 is perfect alignment with true labels, 0 is random, negative is worse than random. Normalized mutual information: 0 to 1, shared information between clusters and labels. Fowlkes-Mallows index: geometric mean of pairwise precision and recall, higher is better. All three need ground truth labels.

## 10. How do you evaluate a PCA reduction, and what did the iris example show?

> [!note]- Answer
> With the explained variance ratio per component and the cumulative curve (how many components you need), reconstruction error (lower is better), and neighborhood preservation for manifold methods. On iris, PC1 nearly separates the three species and the first two components hold most of the variance, so two dimensions are enough to visualize the classes.

## 11. What is data snooping, and how does the three-way split prevent it?

> [!note]- Answer
> Data snooping is checking performance on the test data while still optimizing hyperparameters — you effectively fit the model to the test set and it overfits. The three-way split decouples tuning from final evaluation: tune on training/validation data, and touch the held-back test set once at the end.

## 12. Describe K-fold cross-validation and two benefits over a single validation set. When do you use the stratified variant?

> [!note]- Answer
> Split the data into K equal folds (typically 5 to 10); for each fold, train on the other K-1 folds, validate on the held fold, and aggregate the scores to pick hyperparameters. Benefits: every point is used for both training and validation (better data utilization), and varying the validation fold reduces overfitting to one subset, giving a more robust generalization estimate. Use stratified CV for imbalanced classification so each fold preserves the class distribution.

## 13. Ridge versus lasso: penalty, effect on coefficients, and which won the video's simulations?

> [!note]- Answer
> Ridge uses an L2 penalty (lambda times the sum of squared coefficients) and shrinks coefficients toward zero. Lasso uses an L1 penalty (lambda times the sum of absolute values) and can shrink coefficients to exactly zero, acting as a feature selector. Lasso performed best in all the video's scenarios, especially with sparse coefficients and low SNR; in the test comparison its MSE was about 30 times smaller than ridge and plain linear regression.

## 14. A house-price model uses a feature equal to the average price of all homes in the dataset and scores great on the test set. What went wrong, and how do you build the pipeline to avoid this class of problem?

> [!note]- Answer
> Data leakage: the feature contains information from the whole dataset, including the test homes and the future, which will not be available in production — and the contaminated test set cannot detect it. Avoid global statistics from the entire dataset, keep train/validation/test separated, and put preprocessing inside a Pipeline passed to GridSearchCV so it is fit separately on each training fold and only applied to the validation fold. For temporal data, use a time-series split so training always precedes testing.
