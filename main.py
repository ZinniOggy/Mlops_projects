from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

# 1. Initialize FastAPI
app = FastAPI(
    title="Sentiment Analysis Service",
    description="A simple API to detect POSITIVE or NEGATIVE sentiment using Transformers."
)

# 2. Load the Sentiment Pipeline
# This uses the 'distilbert-base-uncased-finetuned-sst-2-english' model by default
print("Loading sentiment model...")
classifier = pipeline("sentiment-analysis")
print("Model ready!")

# 3. Define Input Schema
class SentimentRequest(BaseModel):
    text: str

# 4. Endpoints
@app.get("/")
def health_check():
    return {"status": "online", "service": "sentiment-analysis"}

@app.post("/predict")
def get_sentiment(request: SentimentRequest):
    # Perform inference
    results = classifier(request.text)
    
    # results is a list: [{'label': 'POSITIVE', 'score': 0.99}]
    prediction = results[0]
    
    return {
        "text": request.text,
        "sentiment": prediction['label'],
        "confidence": round(prediction['score'], 4)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)