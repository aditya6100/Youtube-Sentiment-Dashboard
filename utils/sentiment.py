# youtube_sentiment_dashboard/utils/sentiment.py

import nltk
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Download VADER lexicon if not already present
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon')

analyzer = SentimentIntensityAnalyzer()


def analyze_sentiment_vader(text):
    """
    Analyzes the sentiment of a text using VADER and returns the sentiment label.
    """
    if not isinstance(text, str):
        return "neutral"  # Return neutral for non-string inputs

    sentiment_dict = analyzer.polarity_scores(text)
    compound_score = sentiment_dict['compound']

    if compound_score >= 0.05:
        return "positive"
    elif compound_score <= -0.05:
        return "negative"
    else:
        return "neutral"
