# Project 01 - Predict CO2 Emissions

Week 02 application project. Use everything from this week: simple regression, multiple regression, polynomial regression, and checking for overfitting.

## Goal

Build a model that predicts the CO2 emissions of a car from its features, and show which model does it best.

## Data

Use the fuel consumption dataset from the Module 2 lab (the same dataset the videos use: engine size, cylinders, fuel consumption city, highway, combined, and CO2 emissions). If you cannot get that file, generate a similar dataset or use the code in week02_code.py as a starting point.

## Steps

1. Load the data and look at it: how many rows, what are the features, any missing values?
2. Split into training and test sets.
3. Train a simple linear regression on one feature (engine size). Record the test MSE.
4. Train a multiple linear regression on all features. Record the test MSE.
5. Train polynomial models of degree 2 and degree 3 on engine size. Record the test MSE for each.
6. Compare the models. Which one is best on the test set? Is any of them overfitting?

## Deliverable

- A Python script or notebook with the code.
- A short write-up (half a page): which model won, what the test MSE was for each model, and why you think that model won.

## What good looks like

- The multiple regression beats the simple one, because more useful features help.
- The degree 2 polynomial is close to the multiple regression, but degree 3 or higher starts overfitting: training MSE keeps going down while test MSE goes up.
