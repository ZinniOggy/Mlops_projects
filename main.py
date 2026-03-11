from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import os
import re
import string
import logging
import uvicorn

# 1. Setup Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 2. Initialize App
app = FastAPI(title="Fake News Detection API")

MODEL_PATH = "models/model.pkl"
model = None

# 3. Model Loading Logic (Runs once on startup)
@app.on_event("startup")
def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            logger.info("✅ Model loaded successfully from models/model.pkl")
        except Exception as e:
            logger.error(f"❌ Failed to load model: {e}")
    else:
        logger.error(f"⚠️ Model file NOT FOUND at {MODEL_PATH}")

# 4. Text Cleaning (Matches src/train.py)
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r"\W", " ", text) 
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    return text

# 5. Schema
class NewsInput(BaseModel):
    text: str

# 6. Endpoints
@app.get("/")
def home():
    return {"message": "Fake News Detection API is online", "model_loaded": model is not None}

@app.post("/predict")
def predict(data: NewsInput):
    global model
    
    if model is None:
        return {"status": "error", "message": "Model not loaded on server."}
    
    try:
        # Preprocess
        cleaned_input = clean_text(data.text)
        
        # Inference
        raw_prediction = model.predict([cleaned_input])[0]
        
        # Flexible Label Mapping (Handles '1', 1, 'fake', 'real', etc.)
        pred_str = str(raw_prediction).lower().strip()
        
        if pred_str in ['1', 'fake', '1.0']:
            result = "Fake"
        else:
            result = "Real"
        
        return {
            "status": "success",
            "prediction": result,
            "detected_label": pred_str,
            "input_snippet": data.text[:100] + "..."
        }
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return {"status": "error", "message": str(e)}

# 7. Entry point for Docker/Local run
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)