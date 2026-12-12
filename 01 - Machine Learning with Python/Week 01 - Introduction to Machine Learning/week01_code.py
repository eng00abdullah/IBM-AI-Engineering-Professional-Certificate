# Week 01 - The scikit-learn workflow from video 8
# Run: ~/venvs/ml/bin/python week01_code.py
# Needs: scikit-learn (already in ~/venvs/ml)

import pickle
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Load a dataset: X are the features, Y is the target (malignant / benign).
data = load_breast_cancer()
X, Y = data.data, data.target

# 1. Scale the data by standardizing it.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 2. Split into train and test sets. 33% of the data is reserved for testing.
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, Y, test_size=0.33, random_state=0)

# 3. Create a classifier (support vector classification), like in the video.
clf = SVC(gamma=0.001, C=100.)

# 4. Train it on the training data.
clf.fit(X_train, y_train)

# 5. Predict the classes for the test set.
y_pred = clf.predict(X_test)

# 6. Evaluate: accuracy and confusion matrix.
print("accuracy =", round(accuracy_score(y_test, y_pred), 3))
print("confusion matrix:")
print(confusion_matrix(y_test, y_pred))

# 7. Save the model as a pickle file, then load it back to check it works.
with open("model.pkl", "wb") as f:
    pickle.dump(clf, f)
with open("model.pkl", "rb") as f:
    loaded = pickle.load(f)
print("loaded model predicts the same as the original:",
      (loaded.predict(X_test) == y_pred).all())
