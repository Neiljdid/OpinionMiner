from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import os
import sys

# Ensure src module is accessible when run directly
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.preprocessing import preprocess_text
from src.logger import get_logger

logger = get_logger(__name__)

app = FastAPI(title="Sentiment Analysis API", version="1.0")

class TextRequest(BaseModel):
    text: str

class SentimentResponse(BaseModel):
    sentiment: str
    confidence: float = None

# Paths to saved model files
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'best_model.pkl')
VEC_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'tfidf_vectorizer.pkl')

model = None
vectorizer = None

@app.on_event("startup")
def load_assets():
    global model, vectorizer
    if os.path.exists(MODEL_PATH) and os.path.exists(VEC_PATH):
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VEC_PATH)
        logger.info("Model and vectorizer loaded successfully.")
    else:
        logger.warning("Model and vectorizer files not found. Train the model first.")

@app.post("/predict", response_model=SentimentResponse)
def predict_sentiment(req: TextRequest):
    if not model or not vectorizer:
        raise HTTPException(status_code=503, detail="Model is not loaded. Please train first.")
    
    try:
        clean_text = preprocess_text(req.text)
        features = vectorizer.transform([clean_text])
        prediction = model.predict(features)[0]
        
        confidence = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(features)[0]
            confidence = float(max(probs))
            
        return SentimentResponse(sentiment=str(prediction), confidence=confidence)
    
    except Exception as e:
        logger.error(f"Error during prediction: {e}")
        raise HTTPException(status_code=500, detail="Internal server error during prediction.")
