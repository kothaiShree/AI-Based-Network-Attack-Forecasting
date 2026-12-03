import numpy as np
import joblib
import tensorflow as tf

print("Loading model...")

model = tf.keras.models.load_model("models/lstm_forecaster.keras")
scaler = joblib.load("models/scaler.pkl")

# Load test sequences
X = np.load("data/X_sequences.npy").astype(np.float32)
y = np.load("data/y_sequences.npy").astype(np.float32)

# Take one sequence for demonstration
sample = X[100]

# Scale the sequence
sample_scaled = scaler.transform(sample)
sample_scaled = sample_scaled.reshape(1, 10, 12).astype(np.float32)

# Predict probability
probability = model.predict(sample_scaled, verbose=0)[0][0]

print("\n--------------------------------")
print("NETWORK ATTACK FORECAST")
print("--------------------------------")

print(f"Infiltration probability: {probability * 100:.2f}%")

if probability >= 0.5:
    print("Forecast: HIGH RISK")
    print("Possible upcoming infiltration activity.")
else:
    print("Forecast: LOW RISK")
    print("No strong infiltration pattern detected.")

print("--------------------------------")