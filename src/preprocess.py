import pandas as pd

# Load dataset
file_path = "data/network_traffic.csv"

print("Loading dataset...")
df = pd.read_csv(file_path, low_memory=False)

print("Original shape:", df.shape)

# Remove repeated header rows
df = df[df["Label"] != "Label"]

# Convert timestamp
df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")

# Remove rows with invalid timestamps
df = df.dropna(subset=["Timestamp"])

# Clean label text
df["Label"] = df["Label"].astype(str).str.strip()

# Convert traffic features to numeric
feature_columns = df.columns.drop(["Timestamp", "Label"])

for column in feature_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Replace infinity values
df = df.replace([float("inf"), float("-inf")], pd.NA)

# Remove rows with missing values
df = df.dropna()

# Sort by time
df = df.sort_values("Timestamp").reset_index(drop=True)

print("Cleaned shape:", df.shape)

print("\nLabels:")
print(df["Label"].value_counts())

# Save cleaned dataset
output_path = "data/cleaned_network_traffic.csv"
df.to_csv(output_path, index=False)

print("\nCleaned dataset saved to:", output_path)