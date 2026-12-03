import pandas as pd
import numpy as np

# Load cleaned dataset
file_path = "data/cleaned_network_traffic.csv"

print("Loading cleaned dataset...")
df = pd.read_csv(file_path)

# Convert labels into numbers
# Benign = 0
# Infilteration = 1
df["Label"] = df["Label"].map({
    "Benign": 0,
    "Infilteration": 1
})

# Remove rows with unknown labels
df = df.dropna(subset=["Label"])

# Sort by timestamp
df["Timestamp"] = pd.to_datetime(df["Timestamp"])
df = df.sort_values("Timestamp").reset_index(drop=True)

# Select a small set of useful traffic features
features = [
    "Dst Port",
    "Protocol",
    "Flow Duration",
    "Tot Fwd Pkts",
    "Tot Bwd Pkts",
    "TotLen Fwd Pkts",
    "TotLen Bwd Pkts",
    "Flow Byts/s",
    "Flow Pkts/s",
    "SYN Flag Cnt",
    "RST Flag Cnt",
    "Pkt Len Mean"
]

X = df[features].values
y = df["Label"].values

# Replace invalid numeric values
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

# Create time sequences
sequence_length = 10

X_sequences = []
y_sequences = []

for i in range(len(X) - sequence_length):
    X_sequences.append(X[i:i + sequence_length])
    y_sequences.append(y[i + sequence_length])

X_sequences = np.array(X_sequences)
y_sequences = np.array(y_sequences)

print("Sequence shape:", X_sequences.shape)
print("Target shape:", y_sequences.shape)

# Save sequences
np.save("data/X_sequences.npy", X_sequences)
np.save("data/y_sequences.npy", y_sequences)

print("Sequences saved successfully!")