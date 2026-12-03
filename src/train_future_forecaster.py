import numpy as np
import joblib
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout


print("Loading sequence data...")

X = np.load("data/X_sequences.npy").astype(np.float32)
y = np.load("data/y_sequences.npy").astype(np.int32)

print("Original X shape:", X.shape)
print("Original y shape:", y.shape)


# --------------------------------------------------
# FUTURE FORECAST TARGET
# --------------------------------------------------

# Each X sequence contains 10 past traffic records.
# We now ask:
# "Will infiltration appear in the NEXT 10 records?"

forecast_horizon = 10

future_targets = []

for i in range(len(y) - forecast_horizon):
    future_window = y[i + 1:i + 1 + forecast_horizon]

    # 1 = infiltration appears somewhere in future window
    # 0 = no infiltration appears
    future_targets.append(int(np.any(future_window == 1)))

future_targets = np.array(future_targets, dtype=np.int32)

# Keep X aligned with future targets
X = X[:len(future_targets)]

print("\nForecast horizon:", forecast_horizon)
print("Forecast X shape:", X.shape)
print("Forecast target shape:", future_targets.shape)

print("\nFuture target distribution:")
print("Benign future:", np.sum(future_targets == 0))
print("Infiltration future:", np.sum(future_targets == 1))


# --------------------------------------------------
# TRAIN / TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    future_targets,
    test_size=0.15,
    random_state=42,
    stratify=future_targets
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# --------------------------------------------------
# SCALING
# --------------------------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train.reshape(-1, X_train.shape[-1])
).reshape(X_train.shape)

X_test_scaled = scaler.transform(
    X_test.reshape(-1, X_test.shape[-1])
).reshape(X_test.shape)


# --------------------------------------------------
# LSTM MODEL
# --------------------------------------------------

print("\nBuilding future forecasting LSTM...")

model = Sequential([
    Input(shape=(X_train.shape[1], X_train.shape[2])),

    LSTM(64),

    Dropout(0.2),

    Dense(32, activation="relu"),

    Dense(1, activation="sigmoid")
])


model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


# --------------------------------------------------
# CLASS WEIGHTS
# --------------------------------------------------

class_weights = {
    0: 1.0,
    1: 2.0
}


# --------------------------------------------------
# TRAIN
# --------------------------------------------------

print("\nTraining future forecasting model...")

model.fit(
    X_train_scaled,
    y_train,
    validation_split=0.15,
    epochs=5,
    batch_size=64,
    class_weight=class_weights,
    verbose=1
)


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

print("\nGenerating test predictions...")

probabilities = model.predict(
    X_test_scaled,
    batch_size=256,
    verbose=1
).flatten()

y_pred = (probabilities >= 0.5).astype(int)


accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)


print("\n======================================")
print("     FUTURE ATTACK FORECASTER")
print("======================================")

print(f"Forecast horizon: {forecast_horizon} traffic records")

print(f"\nAccuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")


print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "No Future Infiltration",
            "Future Infiltration"
        ],
        zero_division=0
    )
)


print("Confusion Matrix:")

print(confusion_matrix(y_test, y_pred))


# --------------------------------------------------
# SAVE MODEL
# --------------------------------------------------

model.save(
    "models/future_lstm_forecaster.keras"
)

joblib.dump(
    scaler,
    "models/future_scaler.pkl"
)


print("\n======================================")
print("Future forecasting model saved!")
print("======================================")

print("Model:")
print("models/future_lstm_forecaster.keras")

print("\nScaler:")
print("models/future_scaler.pkl")