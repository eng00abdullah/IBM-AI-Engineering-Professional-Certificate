# Introduction to Regression

Course: Machine Learning with Python — Week 02: Linear and Logistic Regression
Video 1 of 6 (4 min) — Arabic version: [[01 - Introduction to Regression - عربي]]

## The idea in short

Regression is a supervised learning model that predicts a continuous number. You give it features of something, and it predicts a value for it. Example from the video: given a car engine size, cylinders, and fuel consumption, predict its CO2 emissions.

## Key points

- The thing you predict is called the dependent variable (target). The things you use to predict it are the independent variables (features).
- Simple regression: one independent variable predicts the dependent variable.
- Multiple regression: more than one independent variable.
- Each of these can be linear (straight-line relationship) or nonlinear.
- Which type to use depends on your data and which model fits best.

## When do we use regression?

Whenever the answer we want is a continuous value:

- Sales forecasting: predict a salesperson yearly sales from customers, leads, order history.
- House prices from size, number of bedrooms, location.
- Predicting when a machine will need maintenance instead of waiting for it to break.
- Income from hours of work, education, occupation, experience.
- Rainfall from temperature, humidity, wind speed, air pressure.
- Wildfire probability and severity, spread of infectious diseases, risk of diabetes or heart disease.

## Regression algorithms

- Classical: linear regression, polynomial regression.
- Modern: random forest, XGBoost, k-nearest neighbors, support vector machines, neural networks.

## Diagram

```mermaid
flowchart LR
    A[Features: engine size, cylinders, fuel consumption] --> B[Regression model]
    B --> C[Predicted CO2 emissions]
```

> [!tip]- Hint
> If the answer is a number (price, temperature, emissions), think regression. If the answer is a category (yes/no, spam/not spam), think classification.

## Try it yourself

1. Is predicting tomorrow temperature a regression or a classification problem? Why?
2. Give one example of simple regression and one of multiple regression from daily life.

## Links

- Next: [[02 - Introduction to Simple Linear Regression]]
