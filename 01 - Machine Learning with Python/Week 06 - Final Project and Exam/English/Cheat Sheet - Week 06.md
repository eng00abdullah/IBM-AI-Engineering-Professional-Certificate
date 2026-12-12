# Cheat Sheet - Week 06: Whole-Course Revision (Final Exam)

## First decision: what kind of problem is it?

Start from the problem and the data, not from a favorite algorithm:

![](../Charts/chart-model-selection.png)

- Labels + continuous target = regression. Labels + categorical target = classification. No labels = clustering or dimension reduction.
- Choosing a technique depends on the problem, the data type, available resources, and the desired outcome.

## Week 1 - Introduction to Machine Learning

- ML is a subset of AI: algorithms learn patterns from data and improve with experience.
- Supervised: labeled data (regression, classification). Unsupervised: no labels (clustering, dimension reduction). Also semi-supervised and reinforcement learning.
- Train-test split from day one: never judge a model on data it trained on.
- scikit-learn workflow: `fit` on train, `predict` on new data, `score` to evaluate.

## Week 2 - Linear and Logistic Regression

- Simple linear regression: $\hat{y} = \theta_0 + \theta_1 x$. Multiple: more features. Polynomial: powers of x bend the line.
- Cost = MSE; gradient descent updates parameters downhill; learning rate too big diverges, too small crawls.
- Feature scaling (z-score) makes gradient descent converge fast and fairly.
- Logistic regression: sigmoid squashes output to a probability between 0 and 1; decision boundary at 0.5. It is a classifier despite the name.
- Log loss punishes confident wrong predictions heavily; accuracy alone is not the training objective.

## Week 3 - Supervised models toolbox

| Algorithm | Type | When to reach for it | Watch out |
|---|---|---|---|
| Logistic regression | Classification | Fast baseline, probabilities, linear boundary | Struggles with nonlinear patterns |
| KNN | Both | Simple, no training phase, local patterns | Needs scaling; slow prediction; choose K by validation |
| SVM | Both | Clear margin, medium data, nonlinear via kernels | Needs scaling; sensitive to C and gamma |
| Decision tree | Both | Interpretable rules, mixed feature types | Overfits easily; limit depth |
| Random forest | Both | Strong default, handles interactions | Less interpretable, bigger model |
| XGBoost | Both | Top tabular performance | More hyperparameters to tune |

- Bias-variance: high bias = underfitting (too simple), high variance = overfitting (memorizes noise). Ensembles (bagging, boosting) cut variance/error.
- Regression tree: splits to maximize information gain, leaves predict averages. Classification tree leaves assign classes.

## Week 4 - Unsupervised models

| Algorithm | Job | Key parameter | Notes |
|---|---|---|---|
| K-means | Clustering | K (elbow method) | Spherical clusters; sensitive to initialization and scale |
| DBSCAN / HDBSCAN | Clustering | eps, min_samples | Finds odd shapes, labels noise; no K needed |
| Hierarchical | Clustering | Number of clusters / distance | Dendrogram shows merge structure |
| PCA | Dimension reduction | n_components | Linear; explained variance ratio tells you what you kept |
| t-SNE / UMAP | Visualization | Perplexity / neighbors | Great plots, distances not literal; not for feeding models blindly |

- Clustering + dimension reduction + feature engineering complement each other: reduce to visualize, cluster to segment, engineer to improve.

## Week 5 - Evaluation and validation

- Classification: confusion matrix first. Precision = TP/(TP+FP) when false alarms are expensive; recall = TP/(TP+FN) when misses are expensive; F1 = harmonic mean when both matter. Accuracy lies on imbalanced data.
- Regression: MAE (even treatment), MSE (punishes big errors), RMSE (target units), R2 (1 perfect, 0 = predicting the mean, negative = worse than the mean).
- Unsupervised: silhouette (-1 to 1, higher better), Davies-Bouldin (lower better), explained variance for PCA.
- Validation: tune hyperparameters with cross-validation (K-fold, K = 5-10; stratified for imbalanced classes). Test set touched once, at the end.
- Regularization: Ridge = L2 (shrinks), Lasso = L1 (zeroes coefficients = feature selection). In sklearn the strength is `alpha`, chosen by CV.
- Data leakage / snooping: any information from the future or the test set in training (global statistics, scaling before splitting, checking test scores while tuning) inflates scores and fails in production. Pipelines fit preprocessing per training fold.

## Week 6 - Putting it together

- Full pipeline: data -> preprocess -> split -> train -> validate/tune -> test once -> deploy, then iterate from validation errors.
- The recap code (`week06_code.py`) compares logistic regression, KNN, SVM, and random forest by 5-fold CV (SVM won: 0.9622), tunes the winner with GridSearchCV, and reports one honest test score (0.9667).

## Exam traps to remember

- Logistic regression is classification, not regression.
- Regression vs classification is decided by the target type, not the algorithm name (KNN, SVM, trees do both).
- Scaling matters for KNN, SVM, gradient descent, and regularization; trees do not need it.
- High training score + low test score = overfitting (high variance). Both low = underfitting (high bias).
- Picking hyperparameters by test score is data snooping, even if you never trained on the test set.
- Inertia always drops as K grows, so it cannot pick K alone; use the elbow or silhouette.

## Links

- [[01 - Course Wrap-up]]
- [[Practice Questions - Week 06]]
