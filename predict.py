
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
# 2. GET MODEL CLASSES
# ==========================================

def get_model_classes():

    if hasattr(model, "classes_"):
        return model.classes_

    return model.classes


# ==========================================
# 3. EXPLAIN SENTIMENT PREDICTION
# ==========================================

def explain_prediction(review, predicted_sentiment, probabilities):

    explanation = {
        "supporting_words": [],
        "opposing_words": [],
        "compared_with": None
    }

    # This explanation method uses the learned
    # feature probabilities of Multinomial Naive Bayes.

    if not hasattr(model, "feature_log_prob_"):

        explanation["message"] = (
            "Word contribution explanation is not "
            "available for this model."
        )

        return explanation

    # Convert review into TF-IDF features
    review_vector = tfidf.transform([review])

    # Get feature names
    feature_names = tfidf.get_feature_names_out()

    # Get model classes
    classes = get_model_classes()

    # Find predicted class index
    predicted_label = predicted_sentiment.lower()

    class_labels = [
        str(label).lower() for label in classes
    ]

    if predicted_label not in class_labels:
        return explanation

    predicted_index = class_labels.index(predicted_label)

    # Find the second-highest probability class
    other_probabilities = [
        (index, probability)
        for index, probability in enumerate(
            probabilities
        )
        if index != predicted_index
    ]

    if not other_probabilities:
        return explanation

    comparison_index = max(
        other_probabilities,
        key=lambda item: item[1]
    )[0]

    explanation["compared_with"] = str(
        classes[comparison_index]
    ).capitalize()

    # Calculate word contribution scores.
    # Positive score supports the predicted class
    # compared with the second-highest class.
    #
    # Negative score provides evidence favouring
    # the comparison class instead.

    feature_values = review_vector.toarray()[0]

    log_probability_difference = (
        model.feature_log_prob_[predicted_index]
        -
        model.feature_log_prob_[comparison_index]
    )

    contributions = (
        feature_values * log_probability_difference
    )

    # Only include features present in the review
    active_indices = np.flatnonzero(feature_values)

    word_contributions = []

    for index in active_indices:

        score = float(contributions[index])

        word = str(feature_names[index])

        # Ignore invalid or empty feature names
        if not word.strip():
            continue

        word_contributions.append({
            "word": word,
            "score": score
        })

    # Sort strongest supporting evidence first
    supporting = sorted(
        [
            item for item in word_contributions
            if item["score"] > 0
        ],
        key=lambda item: item["score"],
        reverse=True
    )

    # Sort strongest opposing evidence first
    opposing = sorted(
        [
            item for item in word_contributions
            if item["score"] < 0
        ],
        key=lambda item: item["score"]
    )

    # Return top five words in each category
    explanation["supporting_words"] = [
        {
            "word": item["word"],
            "score": round(item["score"], 4)
        }
        for item in supporting[:5]
    ]

    explanation["opposing_words"] = [
        {
            "word": item["word"],
            "score": round(abs(item["score"]), 4)
        }
        for item in opposing[:5]
    ]

    return explanation


# ==========================================
# 4. SENTIMENT PREDICTION FUNCTION
# ==========================================

def predict_sentiment(review):

    if not isinstance(review, str) or not review.strip():

        return {
            "sentiment": "Invalid input",
            "confidence": 0,
            "probabilities": {},
            "explanation": {}
        }

    # Convert review into TF-IDF features
    review_vector = tfidf.transform([review])

    # Predict sentiment
    prediction = model.predict(review_vector)[0]

    # Calculate prediction probabilities
    probabilities = model.predict_proba(review_vector)[0]

    # Get class names
    classes = get_model_classes()

    probability_results = {
        str(label): round(float(probability) * 100, 2)
        for label, probability in zip(
            classes,
            probabilities
        )
    }

    confidence = probability_results[str(prediction)]

    # Generate word contribution explanation
    explanation = explain_prediction(
        review,
        prediction,
        probabilities
    )

    return {

        "sentiment": str(prediction).capitalize(),

        "confidence": confidence,

        "probabilities": probability_results,

        "explanation": explanation

    }


# ==========================================
# 5. TEST SENTIMENT PREDICTIONS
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

        print("\nWHY THIS PREDICTION?")

        explanation = result["explanation"]

        print("\nSupporting words:")

        for item in explanation.get("supporting_words", []):

            print(
                item["word"],
                "Score:",
                item["score"]
            )

        print("\nOpposing words:")

        for item in explanation.get("opposing_words", []):

            print(
                item["word"],
                "Score:",
                item["score"]
            )

        print(
            "\nCompared with:",
            explanation.get("compared_with")
        )
