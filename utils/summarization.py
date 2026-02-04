# youtube_sentiment_dashboard/utils/summarization.py

from transformers import pipeline

def load_summarization_model():
    """
    Loads the summarization model from Hugging Face.
    """
    try:
        summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
        return summarizer
    except Exception as e:
        print(f"Error loading summarization model: {e}")
        return None

def summarize_comments(comments, summarizer):
    """
    Summarizes a list of comments using a pre-trained model.
    """
    if not summarizer or not comments:
        return "N/A"
    
    text_to_summarize = ". ".join(comments)
    if len(text_to_summarize) < 100: # Don't summarize very short texts
        return "Not enough text to summarize."
        
    try:
        summary = summarizer(text_to_summarize, max_length=150, min_length=30, do_sample=False)
        return summary[0]['summary_text']
    except Exception as e:
        print(f"Error summarizing comments: {e}")
        return "N/A"
