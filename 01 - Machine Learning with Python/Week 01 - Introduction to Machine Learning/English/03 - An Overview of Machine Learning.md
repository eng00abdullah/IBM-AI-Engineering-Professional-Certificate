# An Overview of Machine Learning

Course: Machine Learning with Python — Week 01: Introduction to Machine Learning
Video 3 of 8 (8 min) — Arabic version: [[03 - An Overview of Machine Learning - عربي]]

## The idea in short

Machine learning is a subset of AI: instead of being explicitly programmed, systems learn patterns from data and use them to make predictions or decisions. Example: train a model on past data to predict whether a customer will churn or a patient has a disease.

## AI, ML, and deep learning

- Artificial intelligence is the broad field: any technique that lets machines mimic human intelligence.
- Machine learning is a subset of AI that focuses on learning from data.
- Deep learning is a subset of ML that uses neural networks with many layers to learn complex patterns. It needs large amounts of data and computing power, and it shines in image recognition, NLP, and speech recognition.

```mermaid
flowchart TD
    A[Artificial Intelligence] --> B[Machine Learning]
    B --> C[Deep Learning]
```

## The machine learning process

1. Data collection: gather data from databases, APIs, sensors.
2. Data preprocessing: clean the data, handle missing values, outliers, categorical variables.
3. Model training: the algorithm learns patterns from the data.
4. Model evaluation: check performance with metrics like accuracy, precision, recall.
5. Model deployment: put the model in production to predict on new data.

```mermaid
flowchart LR
    A[Collect data] --> B[Preprocess] --> C[Train model] --> D[Evaluate] --> E[Deploy]
```

## Types of machine learning

| Type | Data | Idea | Example |
| ---- | ---- | ---- | ------- |
| Supervised | labeled (correct output known) | learn from examples | spam or not spam email |
| Unsupervised | unlabeled (output unknown) | find structure | group customers into segments |
| Semi-supervised | labeled + unlabeled mix | use both | - |
| Reinforcement | agent + environment | learn by rewards and penalties | game playing agent |

### Supervised learning

- Classification: predict a category (patient has a disease or not).
- Regression: predict a continuous value (price of a house).
- Algorithms: linear regression, logistic regression, decision trees, random forests, support vector machines.

### Unsupervised learning

- Clustering: group similar data points together.
- Dimensionality reduction: reduce the number of features while keeping important information. Used to shrink data and work faster, especially with images or text. Techniques: PCA and t-SNE.

## Applications

- Healthcare: predict diseases, personalize treatments, analyze medical images.
- Finance: fraud detection, credit scoring, algorithmic trading.
- Retail: recommendation systems, demand forecasting, customer segmentation.
- Transportation: autonomous vehicles, route optimization, predictive maintenance.
- Manufacturing: quality control, predictive maintenance, supply chain.
- Entertainment: content recommendation, playlists, game AI.
- Agriculture: crop yield prediction, pest detection, precision farming.
- Education: personalized learning, student performance prediction, automated grading.
- Environmental science: climate modeling, pollution monitoring, wildlife conservation.

## How to build a good model

Define the problem and understand the data, collect and preprocess it, choose an algorithm, train, evaluate with accuracy, precision, recall, F1 score, deploy, and monitor over time, retraining when new data comes.

## A warning

Models can be biased if the training data is biased, and they make mistakes if the data is noisy or incomplete. Use ML responsibly and ethically.

> [!tip]- Hint
> If you can answer "what is the output, a category or a number?" you already know whether the problem is classification or regression, and that decides most of the algorithm choice.

## Try it yourself

1. Is predicting the price of a house classification or regression? Why?
2. Give one example of unsupervised learning from daily life.

## Links

- Previous: [[02 - IBM AI Engineering PC Overview]]
- Next: [[04 - Machine Learning Model Lifecycle]]
