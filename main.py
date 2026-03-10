from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from analyzer import SentimentAnalyzer
import csv
import io

app = FastAPI(title="Sentiment Dashboard API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

analyzer = SentimentAnalyzer()


class TextItem(BaseModel):
    id: Optional[str] = None
    text: str


class BatchRequest(BaseModel):
    texts: List[TextItem]
    use_batch: bool = False  # True = OpenAI Batch API (async, cheaper), False = real-time


class SingleRequest(BaseModel):
    text: str


@app.get("/")
def root():
    return {"status": "ok", "message": "Sentiment Dashboard API is running"}


@app.post("/analyze")
async def analyze_single(request: SingleRequest):
    """Analyze sentiment of a single text in real-time."""
    try:
        result = await analyzer.analyze_single(request.text)
        return {"result": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze/batch")
async def analyze_batch(request: BatchRequest):
    """
    Analyze multiple texts.
    - use_batch=False: Real-time via Chat Completions (instant results)
    - use_batch=True:  OpenAI Batch API (async, 50% cheaper, up to 24hr)
    """
    try:
        if not request.texts:
            raise HTTPException(status_code=400, detail="No texts provided")

        if len(request.texts) > 100:
            raise HTTPException(status_code=400, detail="Maximum 100 texts per request")

        if request.use_batch:
            result = await analyzer.analyze_batch_api(request.texts)
        else:
            result = await analyzer.analyze_realtime_batch(request.texts)

        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze/csv")
async def analyze_csv(file: UploadFile = File(...)):
    """Upload a CSV file with a 'text' column and analyze all rows."""
    try:
        if not file.filename.endswith(".csv"):
            raise HTTPException(status_code=400, detail="Only CSV files are supported")

        content = await file.read()
        decoded = content.decode("utf-8")
        reader = csv.DictReader(io.StringIO(decoded))

        if "text" not in reader.fieldnames:
            raise HTTPException(status_code=400, detail="CSV must have a 'text' column")

        texts = []
        for i, row in enumerate(reader):
            if row.get("text", "").strip():
                texts.append(TextItem(id=str(i + 1), text=row["text"].strip()))

        if not texts:
            raise HTTPException(status_code=400, detail="No valid text rows found in CSV")

        if len(texts) > 100:
            texts = texts[:100]

        result = await analyzer.analyze_realtime_batch(texts)
        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/batch/status/{batch_id}")
async def get_batch_status(batch_id: str):
    """Check status of an OpenAI Batch API job."""
    try:
        status = await analyzer.get_batch_status(batch_id)
        return status
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sample-texts")
def get_sample_texts():
    return {
        "samples": [
            {"label": "Product Reviews", "texts": [
                "Absolutely love this product! Works perfectly and arrived on time.",
                "Terrible quality. Broke after one week. Very disappointed.",
                "It's okay, nothing special. Does what it's supposed to do.",
                "Amazing customer service! They resolved my issue within minutes.",
                "The packaging was damaged but the product itself seems fine.",
                "Not worth the price. There are better options available.",
                "Exceeded my expectations! Will definitely buy again.",
                "Average product. Works but has some minor issues.",
            ]},
            {"label": "App Store Reviews", "texts": [
                "Best app I've ever used. Completely changed how I work!",
                "Crashes constantly. Developers need to fix this ASAP.",
                "Pretty good app but needs more features to be truly useful.",
                "Updated and now everything is broken. Please revert.",
                "Simple and intuitive. Exactly what I needed.",
            ]},
            {"label": "Customer Support Tickets", "texts": [
                "I have been waiting 3 weeks for my refund. This is unacceptable.",
                "Thank you so much for the quick resolution! Great support team.",
                "My order hasn't arrived yet. Can you check the status?",
                "The agent was rude and unhelpful. Very bad experience.",
                "Issue resolved quickly, happy with the outcome.",
            ]},
        ]
    }
