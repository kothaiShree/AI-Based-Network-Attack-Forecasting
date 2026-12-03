import numpy as np
import joblib
import tensorflow as tf

print("Loading model...")

model = tf.keras.models.load_model("models/lstm_forecaster.keras")
scaler = joblib.load("models/scaler.pkl")

# Load sequences
X = np.load("data/X_sequences.npy").astype(np.float32)
y = np.load("data/y_sequences.npy").astype(np.float32)

# Select a few samples from different parts of the dataset
sample_indices = [100, 50000, 100000, 150000, 200000, 250000, 300000]

print("\n======================================")
print("   AI NETWORK ATTACK FORECAST DEMO")
print("======================================")

for index in sample_indices:

    sample = X[index]

    # Scale features
    sample_scaled = scaler.transform(sample)
    sample_scaled = sample_scaled.reshape(1, 10, 12).astype(np.float32)

    # Predict probability
    probability = model.predict(sample_scaled, verbose=0)[0][0]

    # Risk level
    if probability >= 0.70:
        risk = "HIGH RISK"
    elif probability >= 0.40:
        risk = "MEDIUM RISK"
    else:
        risk = "LOW RISK"

    actual = "Infiltration" if y[index] == 1 else "Benign"

    print("\n--------------------------------------")
    print(f"Sample: {index}")
    print(f"Actual traffic: {actual}")
    print(f"Forecast probability: {probability * 100:.2f}%")
    print(f"Risk level: {risk}")

print("\n======================================")
print("Forecast completed.")
print("======================================")