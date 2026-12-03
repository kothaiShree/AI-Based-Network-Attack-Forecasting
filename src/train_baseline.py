import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

print("Loading sequence data...")

X = np.load("data/X_sequences.npy").astype(np.float32)
y = np.load("data/y_sequences.npy").astype(np.int32)

print("Original X shape:", X.shape)
print("Original y shape:", y.shape)

# Flatten each 10-step sequence into one feature vector
X = X.reshape(X.shape[0], -1)

print("Flattened X shape:", X.shape)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.15,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Scale features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Logistic Regression baseline
print("\nTraining Logistic Regression...")

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n======================================")
print("     LOGISTIC REGRESSION BASELINE")
print("======================================")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Benign", "Infiltration"]
    )
)

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save baseline model
joblib.dump(model, "models/logistic_baseline.pkl")
joblib.dump(scaler, "models/logistic_scaler.pkl")

print("\nBaseline model saved successfully!")