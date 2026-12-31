
import joblib
import numpy as np

# Import custom model class so saved model can be loaded
from logistic_model import SoftmaxLogisticRegression

# Import preprocessing module
from preprocessing import preprocess_text


# ==========================================
# 1. LOAD SAVED MODELS
# ==========================================

tfidf = joblib.load(
    "models/tfidf_vectorizer.joblib"
)

model = joblib.load(
    "models/best_model.joblib"
)

print("SentiScope models loaded successfully!")


# ==========================================
# 2. SENTIMENT PREDICTION FUNCTION
# ==========================================

def predict_sentiment(review):

    if not isinstance(review, str) or not review.strip():
        return {
            "sentiment": "Invalid input",
            "confidence": 0,
            "probabilities": {}
        }

    # Convert review into TF-IDF features
    review_vector = tfidf.transform([review])

    # Predict sentiment
    prediction = model.predict(review_vector)[0]

    # Calculate prediction probabilities
    probabilities = model.predict_proba(review_vector)[0]

    # Get class names
    if hasattr(model, "classes_"):
        classes = model.classes_
    else:
        classes = model.classes

    probability_results = {
        str(label): round(float(probability) * 100, 2)
        for label, probability in zip(classes, probabilities)
    }

    confidence = probability_results[str(prediction)]

    return {
        "sentiment": str(prediction).capitalize(),
        "confidence": confidence,
        "probabilities": probability_results
    }


# ==========================================
# 3. TEST SENTIMENT PREDICTIONS
# ==========================================

if __name__ == "__main__":

    test_reviews = [
        "I love this airline! The staff were very friendly.",
        "The flight was terrible and the service was very bad.",
        "My flight is scheduled for 8 PM tomorrow."
    ]

    for review in test_reviews:

        result = predict_sentiment(review)

        print("\n================================")

        print("Customer Review:")
        print(review)

        print("\nPredicted Sentiment:")
        print(result["sentiment"])

        print("Confidence:")
        print(str(result["confidence"]) + "%")

        print("\nProbability Distribution:")

        for sentiment, probability in result["probabilities"].items():
            print(sentiment, ":", probability, "%")
