
# K-Fold Cross Validation Mini Project
# Language: Python
# Libraries: scikit-learn, numpy, pandas

import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ---------------------------------------------------------
# 1. Load Dataset
# ---------------------------------------------------------

data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

print("Dataset shape:", X.shape)
print("Target classes:", np.unique(y))

# ---------------------------------------------------------
# 2. Data Preprocessing
# ---------------------------------------------------------

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------------------------------------
# 3. Define Model
# ---------------------------------------------------------

model = LogisticRegression(max_iter=5000)

# ---------------------------------------------------------
# 4. K-Fold Cross Validation Setup
# ---------------------------------------------------------

k = 5
kf = KFold(n_splits=k, shuffle=True, random_state=42)

accuracies = []
precisions = []
recalls = []
f1_scores = []

fold = 1

# ---------------------------------------------------------
# 5. Training and Testing Using K-Fold
# ---------------------------------------------------------

for train_index, test_index in kf.split(X_scaled):

    print("\n-----------------------------")
    print("Fold:", fold)
    print("-----------------------------")

    X_train, X_test = X_scaled[train_index], X_scaled[test_index]
    y_train, y_test = y[train_index], y[test_index]

    # Train model
    model.fit(X_train, y_train)

    # Prediction
    y_pred = model.predict(X_test)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    pre = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    accuracies.append(acc)
    precisions.append(pre)
    recalls.append(rec)
    f1_scores.append(f1)

    print("Accuracy :", acc)
    print("Precision:", pre)
    print("Recall   :", rec)
    print("F1 Score :", f1)

    fold += 1

# ---------------------------------------------------------
# 6. Final Average Results
# ---------------------------------------------------------

print("\n=====================================")
print("K-FOLD CROSS VALIDATION FINAL RESULT")
print("=====================================")

print("Average Accuracy :", np.mean(accuracies))
print("Average Precision:", np.mean(precisions))
print("Average Recall   :", np.mean(recalls))
print("Average F1 Score :", np.mean(f1_scores))

# ---------------------------------------------------------
# 7. Result Table
# ---------------------------------------------------------

results = pd.DataFrame({
    "Accuracy": accuracies,
    "Precision": precisions,
    "Recall": recalls,
    "F1 Score": f1_scores
})

print("\nFold Results Table:")
print(results)

# ---------------------------------------------------------
# End of Mini Project
# ---------------------------------------------------------
