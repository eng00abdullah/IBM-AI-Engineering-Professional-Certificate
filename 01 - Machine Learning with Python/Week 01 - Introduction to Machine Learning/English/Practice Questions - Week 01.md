# Practice Questions - Week 01

Answer each question first, then open the folded answer to check yourself.

## 1. What is the difference between AI, machine learning, and deep learning?

> [!note]- Answer
> AI is the broad field of machines mimicking human intelligence. ML is a subset of AI that learns from data. Deep learning is a subset of ML that uses multi-layer neural networks.

## 2. List the five steps of the machine learning process in order.

> [!note]- Answer
> Data collection, data preprocessing, model training, model evaluation, model deployment.

## 3. What is supervised learning, and what are its two main types?

> [!note]- Answer
> Training on labeled data where the correct output is known. Its two types are classification (predict a category) and regression (predict a continuous value).

## 4. What is unsupervised learning? Name its two main branches.

> [!note]- Answer
> Training on unlabeled data where the output is unknown. Its branches are clustering (group similar points) and dimensionality reduction (fewer features, e.g. PCA, t-SNE).

## 5. How does reinforcement learning work?

> [!note]- Answer
> An agent makes decisions by interacting with an environment and receiving rewards or penalties, and learns to maximize the reward.

## 6. List the stages of the ML model lifecycle in order.

> [!note]- Answer
> Problem definition, data collection and preparation, model choice, training, evaluation and tuning, deployment, monitoring.

## 7. Why is the lifecycle iterative?

> [!note]- Answer
> Because when the model performs poorly you go back to earlier stages: collect more data, try another algorithm, or engineer new features.

## 8. What should you consider when choosing a model?

> [!note]- Answer
> Problem type (classification or regression), dataset size, interpretability needs, and available computing resources. Start simple.

## 9. What is the main difference between a data scientist and an AI engineer?

> [!note]- Answer
> A data scientist analyzes data to extract insights and inform decisions. An AI engineer designs, develops, and deploys AI systems that work in production.

## 10. A data scientist builds a churn model and an AI engineer deploys it into the CRM. What does each one focus on?

> [!note]- Answer
> The data scientist focuses on building an accurate model. The AI engineer focuses on making it scalable and reliable in production.

## 11. What is scikit-learn, and what is it built on?

> [!note]- Answer
> A free Python ML library for classification, regression, clustering, and dimensionality reduction. It is built on NumPy, SciPy, and Matplotlib.

## 12. In the sklearn workflow, what do `fit` and `predict` do?

> [!note]- Answer
> `fit` trains the model on the training data. `predict` uses the trained model to predict classes for new, unseen data.

## 13. Why do we split data into train and test sets?

> [!note]- Answer
> To train on one part and measure performance on data the model has never seen, so we know how it generalizes instead of how well it memorized the training data.

## 14. Name three Python libraries for ML and what each one is for.

> [!note]- Answer
> Any three, for example: NumPy for numerical arrays, pandas for data manipulation with DataFrames, Matplotlib for plots, scikit-learn for classical ML models, TensorFlow or PyTorch for deep learning.
