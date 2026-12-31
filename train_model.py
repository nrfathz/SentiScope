
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.naive_bayes import MultinomialNB

from logistic_model import SoftmaxLogisticRegression


# ==========================================
# 1. LOAD DATASET
# ==========================================

try:
    df = pd.read_csv(
        "dataset/Tweets.csv",
        encoding="utf-8"
    )
except UnicodeDecodeError:
    df = pd.read_csv(
        "dataset/Tweets.csv",
        encoding="latin-1"
    )

df = df[["text", "airline_sentiment"]].copy()

df = df.dropna(
    subset=["text", "airline_sentiment"]
)

df["text"] = df["text"].astype(str).str.strip()

df = df[df["text"] != ""]

df["airline_sentiment"] = (
    df["airline_sentiment"]
    .astype(str)
    .str.lower()
    .str.strip()
)

print("Dataset loaded:", len(df), "reviews")


# ==========================================
# 2. REPEAT THE SAME DATASET SPLIT
# ==========================================

train_parts = []
test_parts = []

for sentiment in df["airline_sentiment"].unique():

    sentiment_data = df[
        df["airline_sentiment"] == sentiment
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

train_data = pd.concat(train_parts).sample(
    frac=1,
    random_state=42
)

test_data = pd.concat(test_parts).sample(
    frac=1,
    random_state=42
)

X_train = train_data["text"]
y_train = train_data["airline_sentiment"].to_numpy()

X_test = test_data["text"]
y_test = test_data["airline_sentiment"].to_numpy()

print("Training reviews:", len(X_train))
print("Testing reviews:", len(X_test))


# ==========================================
# 3. LOAD TF-IDF VECTORIZER
# ==========================================

tfidf = joblib.load(
    "models/tfidf_vectorizer.joblib"
)

X_train_tfidf = tfidf.transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("\nTF-IDF features loaded successfully!")


# ==========================================
# 4. EVALUATION FUNCTION
# ==========================================

def evaluate_model(model, X_test, y_test, model_name):

    predictions = model.predict(X_test)

    labels = [
        "negative",
        "neutral",
        "positive"
    ]

    accuracy = np.mean(predictions == y_test)

    print("\n================================")
    print(model_name)
    print("================================")

    print("Accuracy:", round(accuracy * 100, 2), "%")

    precision_scores = []
    recall_scores = []
    f1_scores = []

    for label in labels:

        true_positive = np.sum(
            (predictions == label) &
            (y_test == label)
        )

        false_positive = np.sum(
            (predictions == label) &
            (y_test != label)
        )

        false_negative = np.sum(
            (predictions != label) &
            (y_test == label)
        )

        precision = (
            true_positive /
            (true_positive + false_positive)
            if true_positive + false_positive > 0
            else 0
        )

        recall = (
            true_positive /
            (true_positive + false_negative)
            if true_positive + false_negative > 0
            else 0
        )

        f1 = (
            2 * precision * recall /
            (precision + recall)
            if precision + recall > 0
            else 0
        )

        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)

        print(f"\n{label.upper()}")
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1-score:", round(f1, 4))

    print("\nMACRO AVERAGE")
    print("Precision:", round(np.mean(precision_scores), 4))
    print("Recall:", round(np.mean(recall_scores), 4))
    print("F1-score:", round(np.mean(f1_scores), 4))

    return {
        "accuracy": accuracy,
        "macro_precision": np.mean(precision_scores),
        "macro_recall": np.mean(recall_scores),
        "macro_f1": np.mean(f1_scores)
    }


# ==========================================
# 5. TRAIN MULTINOMIAL NAIVE BAYES
# ==========================================

print("\nTraining Multinomial Naive Bayes...")

class_counts = pd.Series(y_train).value_counts()

class_weights = {
    label: len(y_train) / (3 * count)
    for label, count in class_counts.items()
}

sample_weights = np.array([
    class_weights[label]
    for label in y_train
])

nb_model = MultinomialNB()

nb_model.fit(
    X_train_tfidf,
    y_train,
    sample_weight=sample_weights
)

nb_results = evaluate_model(
    nb_model,
    X_test_tfidf,
    y_test,
    "MULTINOMIAL NAIVE BAYES"
)


# ==========================================
# 6. TRAIN SOFTMAX LOGISTIC REGRESSION
# ==========================================

print("\nTraining Softmax Logistic Regression...")

lr_model = SoftmaxLogisticRegression(
    learning_rate=0.5,
    epochs=300,
    regularization=0.01
)

lr_model.fit(
    X_train_tfidf,
    y_train
)

lr_results = evaluate_model(
    lr_model,
    X_test_tfidf,
    y_test,
    "SOFTMAX LOGISTIC REGRESSION"
)


# ==========================================
# 7. COMPARE BOTH MODELS
# ==========================================

print("\n================================")
print("FINAL MODEL COMPARISON")
print("================================")

print(
    "Naive Bayes Accuracy:",
    round(nb_results["accuracy"] * 100, 2), "%"
)

print(
    "Logistic Regression Accuracy:",
    round(lr_results["accuracy"] * 100, 2), "%"
)

print(
    "Naive Bayes Macro F1:",
    round(nb_results["macro_f1"], 4)
)

print(
    "Logistic Regression Macro F1:",
    round(lr_results["macro_f1"], 4)
)


# ==========================================
# 8. SELECT THE BEST MODEL
# ==========================================

if lr_results["macro_f1"] > nb_results["macro_f1"]:
    best_model = lr_model
    best_model_name = "Softmax Logistic Regression"
else:
    best_model = nb_model
    best_model_name = "Multinomial Naive Bayes"

print("\nBest model based on macro F1:", best_model_name)


# ==========================================
# 9. SAVE MODELS AND RESULTS
# ==========================================

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

joblib.dump(
    nb_model,
    "models/naive_bayes_model.joblib"
)

joblib.dump(
    lr_model,
    "models/logistic_regression_model.joblib"
)

joblib.dump(
    best_model,
    "models/best_model.joblib"
)

comparison = pd.DataFrame([
    {"Model": "Multinomial Naive Bayes", **nb_results},
    {"Model": "Softmax Logistic Regression", **lr_results}
])

comparison.to_csv(
    "results/model_comparison.csv",
    index=False
)

print("\nAll models saved successfully!")
print("Model comparison saved successfully!")

print("\n========== TRAINING COMPLETED ==========")
