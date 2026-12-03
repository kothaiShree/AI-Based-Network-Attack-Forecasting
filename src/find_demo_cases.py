import numpy as np
import joblib
import tensorflow as tf

print("Loading model...")

model = tf.keras.models.load_model("models/lstm_forecaster.keras")
scaler = joblib.load("models/scaler.pkl")

X = np.load("data/X_sequences.npy").astype(np.float32)
y = np.load("data/y_sequences.npy").astype(np.float32)

print("Generating predictions...")

# Predict in batches
X_scaled = scaler.transform(
    X.reshape(-1, X.shape[-1])
).reshape(X.shape).astype(np.float32)

probabilities = model.predict(
    X_scaled,
    batch_size=256,
    verbose=1
).flatten()

# --------------------------------------------------
# Find useful demo cases
# --------------------------------------------------

benign = np.where(y == 0)[0]
infiltration = np.where(y == 1)[0]

# 1. Correct low-risk benign
low_benign = benign[np.argmin(probabilities[benign])]

# 2. Correct high-risk infiltration
high_infiltration = infiltration[np.argmax(probabilities[infiltration])]

# 3. False positive: benign predicted as high risk
false_positive_candidates = benign[probabilities[benign] >= 0.5]

# 4. False negative: infiltration predicted as low risk
false_negative_candidates = infiltration[probabilities[infiltration] < 0.5]

print("\n======================================")
print("       DEMO CASES")
print("======================================")

print("\n1. Correct LOW-RISK case")
print("--------------------------------------")
print("Sample:", low_benign)
print("Actual: Benign")
print(f"Probability: {probabilities[low_benign] * 100:.2f}%")

print("\n2. Correct HIGH-RISK case")
print("--------------------------------------")
print("Sample:", high_infiltration)
print("Actual: Infiltration")
print(f"Probability: {probabilities[high_infiltration] * 100:.2f}%")

if len(false_positive_candidates) > 0:
    fp = false_positive_candidates[
        np.argmax(probabilities[false_positive_candidates])
    ]

    print("\n3. FALSE POSITIVE")
    print("--------------------------------------")
    print("Sample:", fp)
    print("Actual: Benign")
    print(f"Probability: {probabilities[fp] * 100:.2f}%")
else:
    print("\n3. No false-positive example found.")

if len(false_negative_candidates) > 0:
    fn = false_negative_candidates[
        np.argmin(probabilities[false_negative_candidates])
    ]

    print("\n4. FALSE NEGATIVE")
    print("--------------------------------------")
    print("Sample:", fn)
    print("Actual: Infiltration")
    print(f"Probability: {probabilities[fn] * 100:.2f}%")
else:
    print("\n4. No false-negative example found.")

print("\n======================================")
print("Demo case search completed.")
print("======================================")