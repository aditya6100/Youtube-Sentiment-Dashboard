# youtube_sentiment_dashboard/train_model.py

import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder
from utils.preprocessing import preprocess

# Define paths
DATA_PATH = os.path.join(os.path.dirname(__file__), 'data', 'sample_training_data.csv')
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'stacking_model.pkl')
VECTORIZER_PATH = os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl')

def train_and_save_model():
    """
    Trains the stacking ensemble model and saves it along with the TF-IDF vectorizer.
    """
    print("Starting model training process...")

    # Create models directory if it doesn't exist
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
        print(f"Created directory: {MODEL_DIR}")

    # Load data
    try:
        print(f"Loading data from {DATA_PATH}...")
        df = pd.read_csv(DATA_PATH)
        print("Data loaded successfully.")
    except FileNotFoundError:
        print(f"Error: Training data file not found at {DATA_PATH}")
        return

    # Preprocess text
    print("Preprocessing text data...")
    df['processed_text'] = df['text'].apply(preprocess)
    print("Text preprocessing complete.")

    # Encode labels
    le = LabelEncoder()
    df['sentiment_encoded'] = le.fit_transform(df['sentiment'])
    
    # Check if we have enough data for all classes
    if len(df['sentiment_encoded'].unique()) < 2:
        print("Error: Not enough class variety in the training data. Need at least 2.")
        return

    # Split data
    print("Splitting data into training and testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        df['processed_text'], df['sentiment_encoded'], test_size=0.2, random_state=42, stratify=df['sentiment_encoded']
    )
    print("Data splitting complete.")

    # TF-IDF Vectorization
    print("Initializing TF-IDF Vectorizer...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    print("TF-IDF vectorization complete.")
    
    # Define base models
    print("Defining base models for stacking...")
    estimators = [
        ('lr', LogisticRegression(random_state=42)),
        ('rf', RandomForestClassifier(n_estimators=10, random_state=42)),
        ('svm', make_pipeline(SVC(probability=True, random_state=42)))
    ]

    # Define meta-learner
    meta_learner = LogisticRegression(random_state=42)

    # Create stacking classifier
    print("Creating Stacking Classifier...")
    stacking_model = StackingClassifier(
        estimators=estimators, 
        final_estimator=meta_learner,
        cv=3  # Use a smaller CV for smaller datasets
    )

    # Train the model
    print("Training the Stacking Classifier...")
    stacking_model.fit(X_train_tfidf, y_train)
    print("Model training complete.")

    # Evaluate the model
    accuracy = stacking_model.score(X_test_tfidf, y_test)
    print(f"Model Accuracy: {accuracy:.4f}")

    # Save the model and vectorizer
    print(f"Saving model to {MODEL_PATH}")
    joblib.dump(stacking_model, MODEL_PATH)
    
    print(f"Saving TF-IDF vectorizer to {VECTORIZER_PATH}")
    joblib.dump(vectorizer, VECTORIZER_PATH)
    
    print("Model and vectorizer saved successfully.")
    print("Training process finished!")
    print(f"You can now run the Streamlit app. Your model '{os.path.basename(MODEL_PATH)}' is ready.")

if __name__ == "__main__":
    train_and_save_model()
