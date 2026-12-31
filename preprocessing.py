
import re
from nltk.tokenize import TreebankWordTokenizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Initialize tokenizer
tokenizer = TreebankWordTokenizer()

# Stopwords list
stop_words = set(ENGLISH_STOP_WORDS)

# Preserve negation words because they affect sentiment
negation_words = {
    "not", "no", "nor", "never", "none",
    "neither", "cannot"
}

stop_words = stop_words - negation_words


# 1. Convert text into lowercase
def convert_lowercase(text):
    return text.lower()


# 2. Remove unnecessary symbols and punctuation
def clean_text(text):
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z\s']", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# 3. Tokenization
def tokenize_text(text):
    return tokenizer.tokenize(text)


# 4. Remove stopwords
def remove_stopwords(tokens):
    return [
        word for word in tokens
        if word not in stop_words
    ]


# Complete preprocessing pipeline
def preprocess_text(text):

    if not isinstance(text, str):
        return ""

    text = convert_lowercase(text)
    text = clean_text(text)

    tokens = tokenize_text(text)
    tokens = remove_stopwords(tokens)

    return " ".join(tokens)


# Test the preprocessing function
if __name__ == "__main__":

    sample_text = (
        "The AIRLINE service was REALLY good!!! "
        "I loved it. The staff were friendly."
    )

    print("ORIGINAL TEXT:")
    print(sample_text)

    print("\nPREPROCESSED TEXT:")
    print(preprocess_text(sample_text))
