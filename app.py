
from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    send_file
)

import pandas as pd
import io
import os

from predict import predict_sentiment, tfidf, model


# =====================================================
# 1. INITIALIZE FLASK
# =====================================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024


# =====================================================
# 2. HOME PAGE
# =====================================================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/analysis")
def analysis():
    return render_template("analysis.html")


@app.route("/batch")
def batch():
    return render_template("batch.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/chatbot")
def chatbot_page():
    return render_template("chatbot.html")


# =====================================================
# 3. SINGLE REVIEW SENTIMENT ANALYSIS
# =====================================================

@app.route("/api/analyze", methods=["POST"])
def analyze_review():

    try:

        data = request.get_json(silent=True) or {}

        review = data.get("review", "")

        # Ensure input is text
        if not isinstance(review, str):
            return jsonify({
                "success": False,
                "message": "Invalid input. Please enter a text review."
            }), 400

        review = review.strip()

        # ---------------------------------------------
        # VALIDATION 1: Empty input
        # ---------------------------------------------

        if not review:

            return jsonify({
                "success": False,
                "message": "Please enter a customer review before analysing."
            }), 400

        # ---------------------------------------------
        # VALIDATION 2: Input length
        # ---------------------------------------------

        if len(review) > 10000:

            return jsonify({
                "success": False,
                "message": "Your review is too long. Maximum 10,000 characters allowed."
            }), 400

        # ---------------------------------------------
        # VALIDATION 3: Letters must be present
        # ---------------------------------------------

        if not any(char.isalpha() for char in review):

            return jsonify({
                "success": False,
                "message": "Invalid input. Please enter a review containing words, not only numbers or symbols."
            }), 400

        # ---------------------------------------------
        # VALIDATION 4: Recognisable vocabulary
        # ---------------------------------------------

        features = tfidf.transform([review])

        if features.nnz == 0:

            return jsonify({
                "success": False,
                "message": (
                    "We couldn't recognise meaningful words in your review. "
                    "Please enter a proper customer review."
                )
            }), 400

        # ---------------------------------------------
        # VALIDATION 5: Minimum meaningful word check
        # ---------------------------------------------

        words = review.split()

        if len(words) < 2:

            return jsonify({
                "success": False,
                "message": "Please enter a complete review with at least two words."
            }), 400

        # ---------------------------------------------
        # SENTIMENT PREDICTION
        # ---------------------------------------------

        prediction_result = predict_sentiment(review)

        sentiment = prediction_result["sentiment"]

        confidence = prediction_result["confidence"]

        probabilities = prediction_result["probabilities"]

        explanation = prediction_result["explanation"]

        formatted_probabilities = {
            str(key).capitalize(): float(value)
            for key, value in probabilities.items()
        }

        return jsonify({

            "success": True,

            "review": review,

            "sentiment": str(sentiment).capitalize(),

            "confidence": float(confidence),

            "probabilities": formatted_probabilities,

            "explanation": explanation

        })

    except Exception as error:

        print("Prediction error:", error)

        return jsonify({

            "success": False,

            "message": "Something went wrong during analysis. Please try again."

        }), 500


# =====================================================
# 4. BATCH SENTIMENT ANALYSIS
# =====================================================

@app.route("/api/analyze-csv", methods=["POST"])
def analyze_csv():

    try:

        if "file" not in request.files:

            return jsonify({
                "success": False,
                "message": "Please upload a CSV file."
            }), 400

        file = request.files["file"]

        if file.filename == "":

            return jsonify({
                "success": False,
                "message": "No file selected."
            }), 400

        if not file.filename.lower().endswith(".csv"):

            return jsonify({
                "success": False,
                "message": "Only CSV files are supported."
            }), 400

        try:
            df = pd.read_csv(file, encoding="utf-8-sig")

        except UnicodeDecodeError:

            file.stream.seek(0)

            df = pd.read_csv(file, encoding="latin-1")

        possible_columns = [
            "text",
            "review",
            "tweet",
            "content",
            "customer_review",
            "message"
        ]

        column_lookup = {
            str(column).strip().lower(): column
            for column in df.columns
        }

        review_column = None

        for column in possible_columns:

            if column in column_lookup:

                review_column = column_lookup[column]

                break

        if review_column is None:

            return jsonify({
                "success": False,
                "message": (
                    "No suitable review column found. "
                    "Use text, review, tweet, content, "
                    "customer_review or message."
                )
            }), 400

        df = df.dropna(subset=[review_column]).copy()

        df[review_column] = (
            df[review_column].astype(str).str.strip()
        )

        df = df[df[review_column] != ""]

        if df.empty:

            return jsonify({
                "success": False,
                "message": "The CSV file contains no valid reviews."
            }), 400

        reviews = df[review_column].tolist()

        features = tfidf.transform(reviews)

        predictions = model.predict(features)

        probabilities = model.predict_proba(features)

        classes = getattr(model, "classes_", None)

        if classes is None:
            classes = model.classes

        results = []

        positive_count = 0
        negative_count = 0
        neutral_count = 0

        for i, review in enumerate(reviews):

            sentiment = str(predictions[i]).capitalize()

            probability_dict = {

                str(classes[j]).lower():
                float(probabilities[i][j]) * 100

                for j in range(len(classes))

            }

            prediction_probability = max(probabilities[i]) * 100

            if sentiment == "Positive":
                positive_count += 1

            elif sentiment == "Negative":
                negative_count += 1

            elif sentiment == "Neutral":
                neutral_count += 1

            results.append({

                "Customer Review": review,

                "Predicted Sentiment": sentiment,

                "Prediction Probability (%)": round(
                    prediction_probability, 2
                ),

                "Negative (%)": round(
                    probability_dict.get("negative", 0), 2
                ),

                "Neutral (%)": round(
                    probability_dict.get("neutral", 0), 2
                ),

                "Positive (%)": round(
                    probability_dict.get("positive", 0), 2
                )

            })

        total = len(results)

        summary = {

            "total": total,

            "positive": positive_count,

            "negative": negative_count,

            "neutral": neutral_count,

            "positive_percentage": round(
                positive_count / total * 100, 2
            ),

            "negative_percentage": round(
                negative_count / total * 100, 2
            ),

            "neutral_percentage": round(
                neutral_count / total * 100, 2
            )

        }

        return jsonify({

            "success": True,

            "results": results,

            "summary": summary

        })

    except Exception as error:

        print("Batch analysis error:", error)

        return jsonify({

            "success": False,

            "message": "Unable to analyse the CSV file. Please check your file and try again."

        }), 500


# =====================================================
# 5. DOWNLOAD BATCH ANALYSIS RESULTS
# =====================================================

@app.route("/api/download-results", methods=["POST"])
def download_results():

    try:

        data = request.get_json(silent=True) or {}

        results = data.get("results")

        if not results:

            return jsonify({
                "success": False,
                "message": "No analysis results available."
            }), 400

        result_df = pd.DataFrame(results)

        output = io.BytesIO()

        result_df.to_csv(
            output,
            index=False,
            encoding="utf-8-sig"
        )

        output.seek(0)

        return send_file(

            output,

            mimetype="text/csv",

            as_attachment=True,

            download_name="SentiScope_Analysis_Results.csv"

        )

    except Exception as error:

        print("Download error:", error)

        return jsonify({

            "success": False,

            "message": "Unable to download the results."

        }), 500


# =====================================================
# 6. SENTIBOT CHATBOT KNOWLEDGE BASE
# =====================================================

chatbot_knowledge = {

    "sentiscope": (
        "SentiScope is an AI-powered sentiment analysis system. "
        "It analyses customer reviews and classifies their sentiment "
        "as Positive, Negative or Neutral. "
        "Visit the About section to learn more."
    ),

    "sentiment_analysis": (
        "Sentiment analysis is a Natural Language Processing (NLP) "
        "technique used to identify opinions and emotions expressed "
        "in text."
    ),

    "dataset": (
        "SentiScope uses the Twitter US Airline Sentiment dataset "
        "from Kaggle. It contains 14,640 airline-related tweets."
    ),

    "tfidf": (
        "TF-IDF stands for Term Frequency-Inverse Document Frequency. "
        "It converts text into numerical features so machine learning "
        "models can process the text. SentiScope uses unigram and "
        "bigram features."
    ),

    "preprocessing": (
        "SentiScope applies lowercase conversion, URL removal, "
        "username and special character cleaning, tokenisation "
        "and stopword removal. Important negation words such as "
        "not and never are preserved."
    ),

    "algorithms": (
        "SentiScope implements Multinomial Naive Bayes and "
        "Softmax Logistic Regression. Both models are evaluated "
        "using accuracy, precision, recall and F1-score. "
        "Multinomial Naive Bayes was selected based on macro F1-score."
    ),

    "prediction": (
        "SentiScope first preprocesses the review. TF-IDF then "
        "converts the text into numerical features. The trained "
        "machine learning model predicts the sentiment category."
    ),

    "sentiment_categories": (
        "Positive means the review expresses satisfaction. "
        "Negative means dissatisfaction. Neutral means the review "
        "does not express a clearly positive or negative opinion."
    ),

    "single_review": (
        "To analyse one review, open the Single Review Analysis "
        "section, enter your customer review and click Analyse Sentiment."
    ),

    "batch_analysis": (
        "To analyse multiple reviews, open Batch Sentiment Analysis, "
        "upload a CSV file containing a review column and start the analysis."
    ),

    "download": (
        "After batch analysis, use the Download Results option "
        "to export the predictions as a CSV file."
    )

}


# =====================================================
# 7. SENTIBOT RESPONSE FUNCTION
# =====================================================

def chatbot_response(message):

    if not message or not message.strip():

        return {
            "success": False,
            "answer": "Please enter a question."
        }

    question = message.lower().strip()

    if any(word in question for word in [
        "what is sentiscope",
        "about sentiscope",
        "tell me about sentiscope"
    ]):

        answer = chatbot_knowledge["sentiscope"]
        section = "About"

    elif "sentiment analysis" in question:

        answer = chatbot_knowledge["sentiment_analysis"]
        section = "About"

    elif any(word in question for word in [
        "dataset", "data set", "kaggle"
    ]):

        answer = chatbot_knowledge["dataset"]
        section = "About"

    elif "tf-idf" in question or "tf idf" in question:

        answer = chatbot_knowledge["tfidf"]
        section = "About"

    elif any(word in question for word in [
        "preprocessing", "clean text", "cleaning"
    ]):

        answer = chatbot_knowledge["preprocessing"]
        section = "About"

    elif any(word in question for word in [
        "algorithm", "algorithms", "machine learning model"
    ]):

        answer = chatbot_knowledge["algorithms"]
        section = "About"

    elif any(word in question for word in [
        "how does", "how do you predict", "prediction process"
    ]):

        answer = chatbot_knowledge["prediction"]
        section = "About"

    elif any(word in question for word in [
        "positive", "negative", "neutral", "meaning"
    ]):

        answer = chatbot_knowledge["sentiment_categories"]
        section = "Analysis"

    elif any(word in question for word in [
        "single review",
        "one review",
        "analyse a review",
        "analyze a review"
    ]):

        answer = chatbot_knowledge["single_review"]
        section = "Analysis"

    elif any(word in question for word in [
        "csv", "upload", "multiple reviews", "batch"
    ]):

        answer = chatbot_knowledge["batch_analysis"]
        section = "Batch Analysis"

    elif any(word in question for word in [
        "download", "export", "save results"
    ]):

        answer = chatbot_knowledge["download"]
        section = "Batch Analysis"

    else:

        answer = (
            "Sorry, I could not find an answer to that question.\n\n"
            "You can ask me about:\n"
            "1. What is SentiScope?\n"
            "2. What is sentiment analysis?\n"
            "3. What dataset does SentiScope use?\n"
            "4. What is TF-IDF?\n"
            "5. What preprocessing techniques are used?\n"
            "6. Which machine learning algorithms are used?\n"
            "7. How does SentiScope predict sentiment?\n"
            "8. What do Positive, Negative and Neutral mean?\n"
            "9. How do I analyse a single review?\n"
            "10. How do I upload a CSV file?\n"
            "11. How can I download results?"
        )

        section = None

    return {

        "success": True,

        "answer": answer,

        "section": section

    }


# =====================================================
# 8. SENTIBOT API
# =====================================================

@app.route("/api/chat", methods=["POST"])
def chatbot():

    try:

        data = request.get_json(silent=True) or {}

        message = data.get("message", "")

        response = chatbot_response(message)

        return jsonify(response)

    except Exception as error:

        print("Chatbot error:", error)

        return jsonify({

            "success": False,

            "answer": "Sorry, something went wrong. Please try again."

        }), 500


# =====================================================
# 9. ERROR HANDLING
# =====================================================

@app.errorhandler(404)
def page_not_found(error):

    return render_template("index.html"), 404


@app.errorhandler(413)
def file_too_large(error):

    return jsonify({

        "success": False,

        "message": "File is too large. Maximum size is 16 MB."

    }), 413


# =====================================================
# 10. RUN APPLICATION
# =====================================================

if __name__ == "__main__":

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )
