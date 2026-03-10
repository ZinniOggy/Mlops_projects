import pandas as pd
import pickle
import mlflow
import mlflow.sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def train_recommender():
    # Start MLflow experiment
    mlflow.set_experiment("Movie_Recommendation_V1")
    
    with mlflow.start_run():
        # 1. Load Data
        df = pd.read_csv('data/movies.csv')
        
        # 2. Preprocessing
        df['genres'] = df['genres'].str.replace('|', ' ')
        mlflow.log_param("dataset", "MovieLens-Small")
        
        # 3. TF-IDF Vectorization
        tfidf = TfidfVectorizer(stop_words='english')
        tfidf_matrix = tfidf.fit_transform(df['genres'])
        mlflow.log_param("vectorizer", "TF-IDF")
        
        # 4. Calculate Similarity
        cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
        
        # 5. Save Artifacts (The "Saved Brain")
        # We save the dataframe and similarity matrix so the API can use them
        with open('models/model_data.pkl', 'wb') as f:
            pickle.dump({'df': df, 'cosine_sim': cosine_sim}, f)
        
        # Log the model to MLflow
        mlflow.log_artifact('models/model_data.pkl')
        print("Model trained and tracked in MLflow!")

if __name__ == "__main__":
    train_recommender()