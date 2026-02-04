# youtube_sentiment_dashboard/utils/ml_model.py

import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'stacking_model.pkl')
VECTORIZER_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'tfidf_vectorizer.pkl')

def load_model():
    """
    Loads the trained stacking model and the TF-IDF vectorizer.
    """
    try:
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        return model, vectorizer
    except FileNotFoundError:
        return None, None

def predict_sentiment_ml(text, model, vectorizer):
    """
    Predicts sentiment using the loaded machine learning model.
    """
    if model is None or vectorizer is None:
        return "neutral"  # Fallback if model is not loaded

    # The input to the vectorizer should be an iterable
    text_vectorized = vectorizer.transform([text])
    prediction = model.predict(text_vectorized)
    return prediction[0]
