# youtube_sentiment_dashboard/app.py

import streamlit as st
import pandas as pd
import time
from datetime import datetime
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from langdetect import detect, LangDetectException
import base64

# Import utility functions
from utils.youtube_api import get_live_chat_id, get_live_chat_messages, get_video_comments
from utils.preprocessing import preprocess
from utils.sentiment import analyze_sentiment_vader
from utils.ml_model import load_model, predict_sentiment_ml

# --- Page Configuration ---
st.set_page_config(
    page_title="Real-Time YouTube Sentiment Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Hide Streamlit Style ---
hide_streamlit_style = """
    <style>
    footer {visibility: hidden;}
    </style>
"""
st.markdown(hide_streamlit_style, unsafe_allow_html=True)

# --- State Management ---
if 'is_running' not in st.session_state:
    st.session_state.is_running = False
if 'video_id' not in st.session_state:
    st.session_state.video_id = ""
if 'live_chat_id' not in st.session_state:
    st.session_state.live_chat_id = None
if 'next_page_token' not in st.session_state:
    st.session_state.next_page_token = None
if 'comments_df' not in st.session_state:
    st.session_state.comments_df = pd.DataFrame(columns=['Timestamp', 'Author', 'Comment', 'Processed', 'VADER Sentiment', 'ML Sentiment', 'Language'])
if 'polling_interval' not in st.session_state:
    st.session_state.polling_interval = 5

# --- Load Models ---
@st.cache_resource
def load_models():
    ml_model, tfidf_vectorizer = load_model()
    return ml_model, tfidf_vectorizer

ml_model, tfidf_vectorizer = load_models()
if ml_model is None or tfidf_vectorizer is None:
    st.sidebar.warning("ML model not found. Please run `train_model.py` first. Falling back to VADER only.")

# --- UI Components ---
st.title("📊 YouTube Sentiment Analysis Dashboard")

st.sidebar.header("Controls")
analysis_type = st.sidebar.radio("Select Analysis Type", ("Live Stream", "Past Video"))

video_url = st.sidebar.text_input("Enter YouTube Video URL", "https://www.youtube.com/watch?v=...")

# Extract video ID from URL
if "watch?v=" in video_url:
    st.session_state.video_id = video_url.split("watch?v=")[1].split("&")[0]
elif "youtu.be/" in video_url:
    st.session_state.video_id = video_url.split("youtu.be/")[1].split("?")[0]
else:
    st.session_state.video_id = ""

start_button = st.sidebar.button("Start Analysis")
stop_button = st.sidebar.button("Stop Analysis")

# --- Dashboard Display ---
placeholder = st.empty()

def get_df_download_link(df):
    """Generates a link allowing the data in a given panda dataframe to be downloaded"""
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    return f'<a href="data:file/csv;base64,{b64}" download="analyzed_comments.csv">Download Analyzed Comments as CSV</a>'

def process_and_display_comments(comments, is_live=False):
    new_comments = []
    for item in comments:
        timestamp = datetime.fromisoformat(item["snippet"]["publishedAt"].replace("Z", "+00:00"))
        author = item["authorDetails"]["displayName"]
        comment_text = item["snippet"]["displayMessage"]

        # Preprocess and Analyze
        processed_text = preprocess(comment_text)
        vader_sentiment = analyze_sentiment_vader(comment_text) # VADER works best on raw text

        # ML Prediction if model is loaded
        ml_sentiment = "N/A"
        if ml_model and tfidf_vectorizer:
            ml_sentiment = predict_sentiment_ml(processed_text, ml_model, tfidf_vectorizer)

        # Language Detection
        try:
            lang = detect(comment_text)
        except LangDetectException:
            lang = "unknown"
        
        new_comments.append({
            'Timestamp': timestamp,
            'Author': author,
            'Comment': comment_text,
            'Processed': processed_text,
            'VADER Sentiment': vader_sentiment,
            'ML Sentiment': ml_sentiment,
            'Language': lang
        })

    if new_comments:
        new_df = pd.DataFrame(new_comments)
        st.session_state.comments_df = pd.concat([st.session_state.comments_df, new_df], ignore_index=True)

    with placeholder.container():
        df_to_display = st.session_state.comments_df.copy()

        if not df_to_display.empty:
            
            # --- Metrics ---
            total_comments = len(df_to_display)

            # Use VADER for primary metrics as it's more general
            sentiment_counts = df_to_display['VADER Sentiment'].value_counts().reindex(['positive', 'neutral', 'negative'], fill_value=0)

            positive_perc = (sentiment_counts.get('positive', 0) / total_comments * 100) if total_comments > 0 else 0
            neutral_perc = (sentiment_counts.get('neutral', 0) / total_comments * 100) if total_comments > 0 else 0
            negative_perc = (sentiment_counts.get('negative', 0) / total_comments * 100) if total_comments > 0 else 0

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Comments", f"{total_comments}")
            col2.metric("Positive", f"{positive_perc:.2f}%", delta_color="normal")
            col3.metric("Neutral", f"{neutral_perc:.2f}%", delta_color="off")
            col4.metric("Negative", f"{negative_perc:.2f}%", delta_color="inverse")

            # --- Charts ---
            col_chart1, col_chart2 = st.columns(2)

            with col_chart1:
                st.subheader("Sentiment Distribution")
                fig_pie = px.pie(
                    names=sentiment_counts.index,
                    values=sentiment_counts.values,
                    title="Sentiment Pie Chart",
                    color=sentiment_counts.index,
                    color_discrete_map={'positive':'green', 'neutral':'grey', 'negative':'red'}
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            with col_chart2:
                st.subheader("Sentiment Over Time")
                df_to_display['Time'] = pd.to_datetime(df_to_display['Timestamp']).dt.floor('s') # Changed 'S' to 's'
                sentiment_over_time = df_to_display.groupby(['Time', 'VADER Sentiment']).size().reset_index(name='count')

                fig_timeline = px.line(
                    sentiment_over_time,
                    x="Time",
                    y="count",
                    color='VADER Sentiment',
                    title="Sentiment Trend",
                    color_discrete_map={'positive':'green', 'neutral':'grey', 'negative':'red'}
                )
                st.plotly_chart(fig_timeline, use_container_width=True)

            # --- Bonus Features ---
            st.subheader("Bonus Insights")
            col_bonus1, col_bonus2 = st.columns(2)

            with col_bonus1:
                st.markdown("#### Word Cloud")
                all_words = ' '.join(df_to_display['Processed'])
                if all_words:
                    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(all_words)
                    fig, ax = plt.subplots()
                    ax.imshow(wordcloud, interpolation='bilinear')
                    ax.axis('off')
                    st.pyplot(fig)

            with col_bonus2:
                st.markdown("#### Language Distribution")
                lang_counts = df_to_display['Language'].value_counts()
                st.dataframe(lang_counts.head(10))
            
            # --- Live Comment Table ---
            st.subheader("All Comments")
            st.dataframe(df_to_display.sort_values(by='Timestamp', ascending=False), use_container_width=True)

            # --- Download Button ---
            st.markdown(get_df_download_link(df_to_display), unsafe_allow_html=True)

        else:
            st.info("Waiting for comments...")
    
    if is_live:
        # Wait for the polling interval before the next fetch
        time.sleep(st.session_state.polling_interval)

if start_button:
    if st.session_state.video_id:
        # Reset dataframe for new analysis
        st.session_state.comments_df = pd.DataFrame(columns=['Timestamp', 'Author', 'Comment', 'Processed', 'VADER Sentiment', 'ML Sentiment', 'Language'])
        if analysis_type == "Live Stream":
            with st.spinner("Fetching Live Chat ID..."):
                live_chat_id, error_message = get_live_chat_id(st.session_state.video_id)
                if live_chat_id:
                    st.session_state.is_running = True
                    st.session_state.live_chat_id = live_chat_id
                    st.session_state.next_page_token = None # Reset token
                    st.sidebar.success(f"Live analysis started for Video ID: {st.session_state.video_id}")
                else:
                    st.sidebar.error(f"Error: {error_message}")
        else: # Past Video
            with st.spinner("Fetching comments from video..."):
                comments, error_message = get_video_comments(st.session_state.video_id)
                if error_message:
                    st.sidebar.error(f"Error: {error_message}")
                else:
                    st.session_state.is_running = False # This is a one-time analysis
                    process_and_display_comments(comments)
                    st.sidebar.success("Analysis complete!")

    else:
        st.sidebar.warning("Please enter a valid YouTube video URL.")

if stop_button:
    st.session_state.is_running = False
    st.sidebar.info("Live analysis stopped.")
