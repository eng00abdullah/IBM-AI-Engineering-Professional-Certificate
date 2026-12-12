# Machine Learning Model Lifecycle

Course: Machine Learning with Python — Week 01: Introduction to Machine Learning
Video 4 of 8 (2 min) — Arabic version: [[04 - Machine Learning Model Lifecycle - عربي]]

## The idea in short

The lifecycle is the whole process of developing, deploying, and maintaining a machine learning model, from defining the problem to watching the model in production.

## The stages

```mermaid
flowchart LR
    A[Define problem] --> B[Collect and prepare data] --> C[Choose model] --> D[Train] --> E[Evaluate and tune] --> F[Deploy] --> G[Monitor]
    G -->|performance drops| B
```

1. Problem definition: define the business problem and decide whether ML is the right approach.
2. Data collection and preparation: gather data, clean it, transform it into a format for modeling.
3. Model choice: pick an algorithm based on problem type, data size, and performance needs.
4. Training: train the model on the data.
5. Evaluation and tuning: check performance and tune hyperparameters to improve accuracy.
6. Deployment: put the model in production to predict on new data.
7. Monitoring: watch performance over time and retrain when new data comes or performance drops.

## It is iterative

If the model performs poorly, you go back: collect more data, try a different algorithm, or engineer new features. You may revisit earlier stages as you learn more about the problem and the data.

## Choosing the right model

Consider: problem type (classification or regression), dataset size, interpretability needs, and available computing resources. Simple models like linear regression are interpretable and fast. Complex models like deep neural networks are powerful but need more data and computation. Start simple and add complexity only as needed.

> [!tip]- Hint
> "Start simple" is not laziness, it is strategy. A simple model that works beats a complex model that never ships, and it gives you a baseline to beat.

## Try it yourself

1. List the lifecycle stages in order.
2. Your model worked well in testing but badly in production. Which lifecycle stage would you revisit first, and why?

## Links

- Previous: [[03 - An Overview of Machine Learning]]
- Next: [[05 - A Day in the life of a Machine Learning Engineer]]
