from fastapi import FastAPI, HTTPException
import pickle
import os

app = FastAPI(title="Movie Recommendation API")

MODEL_PATH = "models/model_data.pkl"

@app.get("/")
def home():
    return {"status": "Online", "message": "Go to /docs for testing"}

@app.get("/recommend")
def recommend(movie_title: str):
    # 1. Try to load the model RIGHT NOW
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(status_code=500, detail="Model file missing on disk. Run model.py first!")
    
    with open(MODEL_PATH, 'rb') as f:
        data = pickle.load(f)
    
    # 2. Extract data
    df = data['df']
    cosine_sim = data['cosine_sim']
    
    try:
        # 3. Find the movie index
        # We use .iloc[0] to get the first match
        matches = df[df['title'].str.contains(movie_title, case=False)]
        
        if matches.empty:
            raise HTTPException(status_code=404, detail=f"Movie '{movie_title}' not found.")
            
        idx = matches.index[0]
        
        # 4. Find similar movies
        sim_scores = list(enumerate(cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:6]
        
        recommendations = [df.iloc[i[0]]['title'] for i in sim_scores]
        return {"input_movie": movie_title, "recommendations": recommendations}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))