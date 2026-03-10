# 📊 AI Sentiment Dashboard

An intelligent sentiment analysis dashboard powered by OpenAI GPT-4o mini. Analyze single texts, bulk inputs, CSV uploads, or submit async batch jobs — all with rich Plotly visualizations.

---

## Features

- **4 Analysis Modes**: Single text, bulk text, CSV upload, OpenAI Batch API
- **Rich Visualizations**: Pie chart, score histogram, bar chart, sentiment gauge
- **Detailed Output**: Sentiment, score (-1 to +1), confidence %, emotions, key phrase, summary
- **Batch API**: Submit large jobs asynchronously at 50% lower cost
- **CSV Export**: Download all results as a CSV file
- **Sample Data**: Built-in product reviews, app reviews, and support ticket examples

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| AI Model | OpenAI GPT-4o mini via Chat Completions API |
| Batch Processing | OpenAI Batch API (`/v1/batches`) |
| Backend | Python, FastAPI, Uvicorn |
| Frontend | Streamlit + Plotly |

---

## Project Structure

```
sentiment-dashboard/
├── main.py          # FastAPI — POST /analyze, POST /analyze/batch, POST /analyze/csv
├── analyzer.py      # OpenAI Chat Completions + Batch API integration
├── app.py           # Streamlit frontend with Plotly charts
├── .env             # API key (not committed)
├── .env.example     # Example env file
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Clone the repo
```bash
git clone https://github.com/abdullahaghaMAF/openai-api-sentiment-dashboard.git
cd openai-api-sentiment-dashboard
```

### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment
```bash
copy .env.example .env    # Windows
cp .env.example .env      # Mac/Linux
```
Add your OpenAI API key to `.env`.

### 5. Run FastAPI backend
```bash
uvicorn main:app --reload --port 8000
```

### 6. Run Streamlit frontend (new terminal)
```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501)

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Health check |
| `POST` | `/analyze` | Single text — real-time |
| `POST` | `/analyze/batch` | Bulk texts — real-time or Batch API |
| `POST` | `/analyze/csv` | CSV file upload |
| `GET` | `/batch/status/{batch_id}` | Poll Batch API job status |
| `GET` | `/sample-texts` | Sample text groups |

### POST /analyze/batch — Request
```json
{
  "texts": [
    {"id": "1", "text": "Amazing product, highly recommend!"},
    {"id": "2", "text": "Terrible experience, never again."}
  ],
  "use_batch": false
}
```
Set `use_batch: true` to use the OpenAI Batch API instead.

### Response
```json
{
  "mode": "realtime",
  "total": 2,
  "processed": 2,
  "elapsed_seconds": 1.4,
  "results": [
    {
      "id": "1",
      "sentiment": "Positive",
      "score": 0.85,
      "confidence": 96,
      "emotions": ["happy", "satisfied"],
      "key_phrase": "highly recommend",
      "summary": "Very positive review expressing strong satisfaction"
    }
  ],
  "summary": {
    "overall_sentiment": "Positive",
    "average_score": 0.35,
    "breakdown": {
      "positive": 1, "neutral": 0, "negative": 1,
      "positive_pct": 50.0, "neutral_pct": 0.0, "negative_pct": 50.0
    }
  }
}
```

---

## OpenAI Batch API

The Batch API allows async processing at **50% lower cost**:

1. Submit texts with `use_batch: true` → get a `batch_id`
2. Poll `GET /batch/status/{batch_id}` until status is `completed`
3. Results are returned automatically when ready

---

## Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | Your OpenAI API key from platform.openai.com |

---

## License

MIT License
