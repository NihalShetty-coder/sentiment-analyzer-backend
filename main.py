import os
from typing import List

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from supabase import Client, create_client
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY")

if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
    raise RuntimeError(
        "Missing SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY in environment variables."
    )

supabase: Client = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)

allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000")
allowed_origins = [origin.strip() for origin in allowed_origins_env.split(",") if origin.strip()]

app = FastAPI(title="AI Sentiment Analyzer API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"]
)

analyzer = SentimentIntensityAnalyzer()


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)


class AnalyzeResponse(BaseModel):
    input_text: str
    sentiment: str
    compound_score: float


class HistoryItem(BaseModel):
    id: str
    input_text: str
    sentiment: str
    compound_score: float
    created_at: str


@app.get("/")
def root():
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze_sentiment(payload: AnalyzeRequest):
    scores = analyzer.polarity_scores(payload.text)
    compound = scores.get("compound", 0.0)

    if compound >= 0.05:
        sentiment = "Positive"
    elif compound <= -0.05:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    insert_payload = {
        "input_text": payload.text,
        "sentiment": sentiment,
        "compound_score": compound,
    }

    try:
        supabase.table("sentiment_results").insert(insert_payload).execute()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save result to database: {str(e)}")

    return AnalyzeResponse(
        input_text=payload.text,
        sentiment=sentiment,
        compound_score=compound,
    )


@app.get("/history", response_model=List[HistoryItem])
def get_history(limit: int = Query(10, ge=1, le=50)):
    try:
        response = (
            supabase.table("sentiment_results")
            .select("id, input_text, sentiment, compound_score, created_at")
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        return response.data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch history: {str(e)}")
