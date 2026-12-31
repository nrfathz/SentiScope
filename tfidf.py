
import pandas as pd
import os
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer

from preprocessing import preprocess_text


# ==========================================
# 1. LOAD DATASET
# ==========================================

file_path = "dataset/Tweets.csv"

try:
    df = pd.read_csv(file_path, encoding="utf-8")
except UnicodeDecodeError:
    df = pd.read_csv(file_path, encoding="latin-1")


# ==========================================
# 2. SELECT REQUIRED COLUMNS
# ==========================================

df = df[["text", "airline_sentiment"]].copy()

# Remove missing values
df = df.dropna(subset=["text", "airline_sentiment"])

# Remove empty reviews
df["text"] = df["text"].astype(str).str.strip()
df = df[df["text"] != ""]

# Standardize labels
df["airline_sentiment"] = (
    df["airline_sentiment"].astype(str).str.lower().str.strip()
)

print("Dataset loaded successfully!")
print("Total reviews:", len(df))

print("\nSentiment distribution:")
print(df["airline_sentiment"].value_counts())


# ==========================================
# 3. SEPARATE INPUT AND OUTPUT
# ==========================================

X = df["text"]
y = df["airline_sentiment"]


# ==========================================
# 4. SPLIT TRAINING AND TEST DATA
# ==========================================

# ==========================================
# 4. SPLIT TRAINING AND TEST DATA
# ==========================================

# Combine input and output
data = pd.DataFrame({
    "text": X,
    "sentiment": y
})

# Perform stratified splitting manually
train_parts = []
test_parts = []

for sentiment in data["sentiment"].unique():

    sentiment_data = data[
        data["sentiment"] == sentiment
    ]

    sentiment_data = sentiment_data.sample(
        frac=1,
        random_state=42
    )

    split_index = int(len(sentiment_data) * 0.80)

    train_parts.append(
        sentiment_data.iloc[:split_index]
    )

    test_parts.append(
        sentiment_data.iloc[split_index:]
    )

# Combine all sentiment groups
train_data = pd.concat(train_parts).sample(
    frac=1,
    random_state=42
)

test_data = pd.concat(test_parts).sample(
    frac=1,
    random_state=42
)

X_train = train_data["text"]
y_train = train_data["sentiment"]

X_test = test_data["text"]
y_test = test_data["sentiment"]

print("\nTraining reviews:", len(X_train))
print("Testing reviews:", len(X_test))


# ==========================================
# 5. TF-IDF FEATURE EXTRACTION
# ==========================================

tfidf = TfidfVectorizer(
    preprocessor=preprocess_text,
    lowercase=False,
    ngram_range=(1, 2),
    min_df=2,
    max_features=20000,
    sublinear_tf=True
)

# Learn vocabulary and transform training data
X_train_tfidf = tfidf.fit_transform(X_train)

# Transform testing data using the same vocabulary
X_test_tfidf = tfidf.transform(X_test)


# ==========================================
# 6. DISPLAY TF-IDF RESULTS
# ==========================================

print("\n========== TF-IDF RESULTS ==========")

print("Training matrix shape:", X_train_tfidf.shape)
print("Testing matrix shape:", X_test_tfidf.shape)

print("\nTotal vocabulary features:")
print(len(tfidf.get_feature_names_out()))

print("\nFirst 20 vocabulary words:")
print(tfidf.get_feature_names_out()[:20])

# Display TF-IDF values for the first review
print("\nFirst review:")
print(X_train.iloc[0])

print("\nTF-IDF values for first review:")

feature_names = tfidf.get_feature_names_out()
first_vector = X_train_tfidf[0]

for index in first_vector.indices:
    print(
        feature_names[index],
        ":", round(first_vector[0, index], 4)
    )


# ==========================================
# 7. SAVE TF-IDF VECTORIZER
# ==========================================

os.makedirs("models", exist_ok=True)

joblib.dump(tfidf, "models/tfidf_vectorizer.joblib")

print("\nTF-IDF vectorizer saved successfully!")
print("File: models/tfidf_vectorizer.joblib")

print("\n========== TF-IDF COMPLETED ==========")
