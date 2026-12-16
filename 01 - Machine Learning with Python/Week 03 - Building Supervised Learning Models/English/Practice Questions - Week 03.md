# Practice Questions - Week 03

Answer each question first, then open the folded answer to check yourself.

## 1. What does classification predict, a number or a category?

> [!note]- Answer
> A category (a class label). Predicting a number is regression.

## 2. With K = 3, the nearest neighbors of a new point are: diabetes, no diabetes, diabetes. What is the KNN prediction?

> [!note]- Answer
> Diabetes, by majority vote: 2 out of 3 neighbors have diabetes.

## 3. In a decision tree, what does an internal node test, and what does a leaf hold?

> [!note]- Answer
> An internal node tests a feature, and each branch is the outcome of that test. A leaf holds the prediction: a class label for classification, or a number for regression.

## 4. In the tennis tree, what is the prediction when outlook is rainy and wind is strong?

> [!note]- Answer
> No. Rainy leads to the wind test, and strong wind predicts "No".

## 5. What is the first split in the drug dataset tree, and what are the five predicted drugs?

> [!note]- Answer
> The first split tests whether the sodium-to-potassium ratio (Na/K) is less than or equal to 15.28. The leaves predict Drug Y, Drug A, Drug B, Drug C, or Drug X.

## 6. What is the difference between pre-pruning and post-pruning?

> [!note]- Answer
> Pre-pruning stops the tree from growing too deep in the first place (limits like max_depth or min_samples_leaf). Post-pruning grows the full tree first, then removes branches that do not improve validation performance.

## 7. A regression tree leaf contains houses priced at $200,000, $220,000, $210,000, $230,000, and $240,000. What does the tree predict for a new house in this leaf, and why?

> [!note]- Answer
> $220,000, the average of the five prices. A regression tree leaf predicts the mean of its target values.

## 8. Why does a regression tree use MSE as its split criterion instead of Gini impurity?

> [!note]- Answer
> Gini impurity measures how mixed class labels are, which only makes sense for categories. Regression predicts numbers, so it splits on variance reduction, measured by MSE.

## 9. What are support vectors, and what happens if you move one of them?

> [!note]- Answer
> Support vectors are the data points closest to the hyperplane. They define its position, so moving one shifts the hyperplane. Moving a non-support-vector point does nothing, as long as it does not become a support vector and the optimal solution stays the same.

## 10. Data is arranged in concentric circles, one class inside and one outside. Why can a straight line not separate them, and what fixes it?

> [!note]- Answer
> No straight line can cut the inner circle away from the outer ring. The kernel trick maps the data to a higher-dimensional space where it becomes linearly separable, then projects the boundary back — for example with an RBF kernel.

## 11. What do the C and gamma hyperparameters control in an SVM?

> [!note]- Answer
> C controls the trade-off between margin size and classification errors: small C allows a wider margin with more errors, large C is stricter and can overfit. Gamma (with the RBF kernel) controls how far one example's influence reaches: small gamma gives smoother boundaries, large gamma gives more complex ones.

## 12. A small K makes KNN sensitive to noise. What does a large K do, and how do you pick K in practice?

> [!note]- Answer
> A large K smooths the decision boundary, lowering variance but raising bias, and it can underfit. Pick K with cross-validation, or use the rule of thumb K as the square root of the number of training samples.

## 13. Bias is systematic error from wrong simplifying assumptions, and variance is how much the model changes with different training data. A model's predictions are tightly clustered but always 5 units below the true value. Is that high bias or high variance?

> [!note]- Answer
> High bias. The predictions are consistent (low variance) but systematically off-target.

## 14. How do bagging and boosting differ in what they fix and how they train their base learners?

> [!note]- Answer
> Bagging fights overfitting by training high-variance, low-bias base learners in parallel on bootstrapped samples and averaging them, which reduces variance. Boosting fights underfitting by training low-variance, high-bias weak learners one after another, each correcting the previous one's errors, which reduces bias.
