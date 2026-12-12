# Cheat Sheet - Week 01: Introduction to Machine Learning

## AI, ML, deep learning

- Artificial intelligence: any technique that lets machines mimic human intelligence.
- Machine learning: subset of AI, systems learn patterns from data.
- Deep learning: subset of ML, neural networks with many layers. Needs lots of data and compute.

## The ML process

Collect data -> preprocess -> train model -> evaluate -> deploy.

## Types of machine learning

- Supervised: labeled data, output known. Classification (category) or regression (number).
- Unsupervised: unlabeled data. Clustering (groups) or dimensionality reduction (fewer features, PCA, t-SNE).
- Semi-supervised: labeled + unlabeled mix.
- Reinforcement: agent learns by rewards and penalties in an environment.

## ML model lifecycle

Problem definition -> data collection and preparation -> model choice -> training -> evaluation and tuning -> deployment -> monitoring. It is iterative: go back when performance drops.

Choosing a model: problem type, dataset size, interpretability, computing resources. Start simple.

## Data Scientist vs AI Engineer

- Data scientist: analyzes data, extracts insights, communicates findings. Tools: Python, R, SQL, Tableau, Power BI.
- AI engineer: builds and deploys AI systems for production. Tools: TensorFlow, PyTorch, Docker, Kubernetes, cloud platforms.
- They collaborate: DS builds the model, AI engineer deploys and scales it.

## Python ML stack

- NumPy: numerical arrays. pandas: DataFrames, data cleaning. SciPy: scientific computing.
- Matplotlib: plots. Seaborn: statistical graphics.
- scikit-learn: classical ML (classification, regression, clustering, dimensionality reduction).
- TensorFlow (Google), PyTorch (Meta), Keras: deep learning.
- Jupyter Notebooks, Google Colab (free GPU/TPU), VS Code.
- Cloud: AWS SageMaker, Azure ML, GCP Vertex AI.

## The sklearn pattern

Create a model, `fit` on training data, `predict` on new data, evaluate, export (pickle).

```python
clf = SVC(gamma=0.001, C=100.)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
```

## Links

- [[01 - Course Introduction]]
- [[02 - IBM AI Engineering PC Overview]]
- [[03 - An Overview of Machine Learning]]
- [[04 - Machine Learning Model Lifecycle]]
- [[05 - A Day in the life of a Machine Learning Engineer]]
- [[06 - Data Scientist vs AI Engineer]]
- [[07 - Tools for Machine Learning]]
- [[08 - Scikit-learn Machine Learning Ecosystem]]
