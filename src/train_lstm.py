import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout

print("Loading sequence data...")

X = np.load("data/X_sequences.npy").astype(np.float32)
y = np.load("data/y_sequences.npy").astype(np.float32)

print("X shape:", X.shape)
print("y shape:", y.shape)

# --------------------------------------------------
# 1. Stratified split
# --------------------------------------------------

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nTrain:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

print("\nTraining labels:")
print("Benign:", (y_train == 0).sum())
print("Infiltration:", (y_train == 1).sum())

print("\nValidation labels:")
print("Benign:", (y_val == 0).sum())
print("Infiltration:", (y_val == 1).sum())

print("\nTest labels:")
print("Benign:", (y_test == 0).sum())
print("Infiltration:", (y_test == 1).sum())

# --------------------------------------------------
# 2. Scale features
# --------------------------------------------------

print("\nScaling features...")

scaler = StandardScaler()

X_train_2d = X_train.reshape(-1, X_train.shape[-1])
scaler.fit(X_train_2d)

def scale_data(X):
    shape = X.shape
    X = X.reshape(-1, shape[-1])
    X = scaler.transform(X)
    return X.reshape(shape).astype(np.float32)

X_train = scale_data(X_train)
X_val = scale_data(X_val)
X_test = scale_data(X_test)

joblib.dump(scaler, "models/scaler.pkl")

print("Scaling completed.")
print("Scaler saved to models/scaler.pkl")

# --------------------------------------------------
# 3. Build LSTM
# --------------------------------------------------

print("\nBuilding LSTM model...")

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

model.summary()

# --------------------------------------------------
# 4. Train
# --------------------------------------------------

print("\nStarting LSTM training...")

# Give more importance to the Infiltration class
class_weights = {
    0: 1.0,   # Benign
    1: 2.0    # Infiltration
}

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=5,
    batch_size=64,
    class_weight=class_weights,
    verbose=1
)

print("\nTraining completed!")

# Save model
model.save("models/lstm_forecaster.keras")

print("Model saved to models/lstm_forecaster.keras")

# --------------------------------------------------
# 5. Evaluate
# --------------------------------------------------

print("\nEvaluating on test data...")

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("\nTest Loss:", test_loss)
print("Test Accuracy:", test_accuracy)

# Predictions
y_prob = model.predict(X_test, verbose=1)

y_pred = (y_prob >= 0.5).astype(int).flatten()

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Benign", "Infiltration"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(confusion_matrix(y_test, y_pred))