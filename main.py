"""
FastAPI application for Online Gambling (Judi Online) Detection
Uses Random Forest model with TF-IDF vectorizer
"""

import pickle
import os
import re
import unicodedata
from contextlib import asynccontextmanager
from typing import Optional

import nltk
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Download NLTK data if needed
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

# ============================================================================
# GLOBAL VARIABLES (loaded on startup)
# ============================================================================
model = None
vectorizer = None
indonesian_stopwords = set()

# ============================================================================
# PREPROCESSING FUNCTIONS
# ============================================================================

def unicode_normalize(text: str) -> str:
    """Normalize unicode characters"""
    text = unicodedata.normalize("NFC", text)
    text = unicodedata.normalize("NFKC", text)
    return text


def enhanced_preprocessing(text: str) -> str:
    """
    Preprocess text using the same pipeline as the training model
    """
    if not isinstance(text, str):
        text = str(text) if text is not None else ""

    # Normalize unicode
    text = unicode_normalize(text)

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)

    # Remove mentions & hashtags
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)

    # Remove emails
    text = re.sub(r"\S+@\S+", "", text)

    # Remove special characters (keep only alphanumeric and spaces)
    text = re.sub(r"[^\w\s]", " ", text)

    # Remove double spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Tokenization
    try:
        tokens = word_tokenize(text)
    except:
        tokens = text.split()

    # Remove stopwords and numbers
    tokens = [
        w for w in tokens
        if w not in indonesian_stopwords and not w.isdigit()
    ]

    return " ".join(tokens)


def predict_gambling(text: str) -> dict:
    """
    Predict whether the text contains online gambling content

    Returns:
        dict: Prediction result with label, confidence, and probabilities
    """
    # Preprocess the text
    processed_text = enhanced_preprocessing(text)

    # Transform using TF-IDF vectorizer
    text_tfidf = vectorizer.transform([processed_text])

    # Predict
    prediction = model.predict(text_tfidf)[0]

    # Get probability scores
    probabilities = model.predict_proba(text_tfidf)[0]

    # Calculate confidence
    confidence = probabilities[prediction] * 100

    return {
        "prediction": int(prediction),
        "label": "JUDI ONLINE" if prediction == 1 else "NON-JUDI",
        "confidence": round(confidence, 2),
        "probabilities": {
            "non_judi": round(probabilities[0], 4),
            "judi_online": round(probabilities[1], 4)
        },
        "processed_text": processed_text
    }


# ============================================================================
# PYDANTIC MODELS
# ============================================================================

class TextCheckRequest(BaseModel):
    """Request model for text checking"""
    text: str = Field(..., min_length=1, description="Text to check for gambling content")


class TextCheckResponse(BaseModel):
    """Response model for text checking"""
    prediction: int
    label: str
    confidence: float
    probabilities: dict
    processed_text: Optional[str] = None
    original_text: str


class BatchTextCheckRequest(BaseModel):
    """Request model for batch text checking"""
    texts: list[str] = Field(..., min_length=1, max_length=100, description="List of texts to check")


class BatchTextCheckResponse(BaseModel):
    """Response model for batch text checking"""
    results: list[dict]
    total_checked: int
    gambling_count: int
    non_gambling_count: int


# ============================================================================
# LIFESPAN CONTEXT MANAGER
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup"""
    global model, vectorizer, indonesian_stopwords

    # Get the directory where this file is located
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # Load Indonesian stopwords
    try:
        indonesian_stopwords = set(stopwords.words("indonesian"))
        print(f"Loaded {len(indonesian_stopwords)} Indonesian stopwords")
    except Exception as e:
        print(f"Warning: Could not load stopwords: {e}")
        indonesian_stopwords = set()

    # Load model
    model_path = os.path.join(base_dir, "random_forest_spam_detector.pkl")
    print(f"Loading model from: {model_path}")
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    print("Model loaded successfully!")

    # Load vectorizer
    vectorizer_path = os.path.join(base_dir, "tfidf_vectorizer.pkl")
    print(f"Loading vectorizer from: {vectorizer_path}")
    with open(vectorizer_path, 'rb') as f:
        vectorizer = pickle.load(f)
    print("Vectorizer loaded successfully!")

    print("\n" + "="*60)
    print("🎰 Judi Online Detection API is ready!")
    print("="*60)

    yield

    # Cleanup on shutdown
    print("\nShutting down...")


# ============================================================================
# FASTAPI APPLICATION
# ============================================================================

app = FastAPI(
    title="Judi Online Detection API",
    description="API for detecting online gambling (judi online) content in text using Machine Learning",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "🎰 Judi Online Detection API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "vectorizer_loaded": vectorizer is not None
    }


@app.post("/check", response_model=TextCheckResponse)
async def check_text(request: TextCheckRequest):
    """
    Check if a text contains online gambling content

    - **text**: The text to check (required)

    Returns prediction with confidence level
    """
    if model is None or vectorizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    try:
        result = predict_gambling(request.text)
        return TextCheckResponse(
            prediction=result["prediction"],
            label=result["label"],
            confidence=result["confidence"],
            probabilities=result["probabilities"],
            processed_text=result["processed_text"],
            original_text=request.text
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/check/batch", response_model=BatchTextCheckResponse)
async def check_text_batch(request: BatchTextCheckRequest):
    """
    Check multiple texts for online gambling content

    - **texts**: List of texts to check (max 100 items)

    Returns predictions for all texts with summary
    """
    if model is None or vectorizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    try:
        results = []
        gambling_count = 0

        for text in request.texts:
            result = predict_gambling(text)
            results.append({
                "original_text": text,
                "prediction": result["prediction"],
                "label": result["label"],
                "confidence": result["confidence"]
            })
            if result["prediction"] == 1:
                gambling_count += 1

        return BatchTextCheckResponse(
            results=results,
            total_checked=len(results),
            gambling_count=gambling_count,
            non_gambling_count=len(results) - gambling_count
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")


@app.get("/info")
async def get_model_info():
    """Get information about the loaded model"""
    if model is None or vectorizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    return {
        "model_type": type(model).__name__,
        "vectorizer_type": type(vectorizer).__name__,
        "max_features": vectorizer.max_features,
        "ngram_range": list(vectorizer.ngram_range),
        "vocabulary_size": len(vectorizer.vocabulary_) if hasattr(vectorizer, 'vocabulary_') else "N/A",
        "stopwords_count": len(indonesian_stopwords)
    }


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )