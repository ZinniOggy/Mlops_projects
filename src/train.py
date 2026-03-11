import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import os
import re
import string

# 1. Setup MLflow Experiment
mlflow.set_experiment("Fake_News_Improved")

def clean_text(text):
    """
    Standardizes text to help the model find patterns easily.
    """
    text = str(text).lower()
    text = re.sub(r'\[.*?\]', '', text) # Remove text in brackets
    text = re.sub(r"\\W"," ",text) # Remove special characters
    text = re.sub(r'https?://\S+|www\.\S+', '', text) # Remove URLs
    text = re.sub(r'<.*?>+', '', text) # Remove HTML tags
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text) # Remove punctuation
    text = re.sub(r'\n', '', text) # Remove newlines
    text = re.sub(r'\w*\d\w*', '', text) # Remove words containing numbers
    return text

def train():
    # 2. Check for dataset
    data_path = "data/train.csv"
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found!")
        return

    # 3. Load Data
    print("Loading data...")
    df = pd.read_csv(data_path)
    
    # Drop missing values
    df = df.dropna(subset=['text', 'label'])
    
    # Apply cleaning
    print("Cleaning text data...")
    df['text'] = df['text'].apply(clean_text)
    
    X = df['text']
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. Start MLflow Tracking
    with mlflow.start_run():
        # Enhanced Pipeline: 
        # ngram_range=(1,2) allows the model to see "surveillance drones" as a single unit
        pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(stop_words='english', max_df=0.7, ngram_range=(1, 2))),
            ('lr', LogisticRegression(max_iter=1000))
        ])

        print("Training model... this might take a minute.")
        pipeline.fit(X_train, y_train)
        
        # 5. Log Params and Metrics to MLflow
        acc = pipeline.score(X_test, y_test)
        
        mlflow.log_param("ngram_range", (1, 2))
        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_metric("accuracy", acc)
        
        print(f"Model Accuracy: {acc}")

        # 6. Save the Model
        os.makedirs("models", exist_ok=True)
        
        # Local save for FastAPI
        joblib.dump(pipeline, "models/model.pkl")
        
        # MLflow save for version control
        mlflow.sklearn.log_model(pipeline, "model")
        print("Model saved successfully to models/model.pkl")

if __name__ == "__main__":
    train()