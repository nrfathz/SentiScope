
import pandas as pd

# Dataset location
file_path = "dataset/Tweets.csv"

# Load dataset
try:
    df = pd.read_csv(file_path, encoding="utf-8")
except UnicodeDecodeError:
    df = pd.read_csv(file_path, encoding="latin-1")

# Display basic information
print("========== DATASET INFORMATION ==========")

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset information:")
df.info()

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check sentiment distribution
if "airline_sentiment" in df.columns:
    print("\nSentiment distribution:")
    print(df["airline_sentiment"].value_counts())

# Check text column
if "text" in df.columns:
    print("\nSample customer reviews:")
    for review in df["text"].head(5):
        print("-", review)

print("\n========== INSPECTION COMPLETED ==========")
