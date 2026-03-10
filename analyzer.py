import os
import json
import asyncio
import time
from typing import List
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SYSTEM_PROMPT = """You are a sentiment analysis engine. Analyze the sentiment of the given text and respond ONLY with a JSON object. No explanation, no markdown, no extra text.

Return exactly this structure:
{
  "sentiment": "Positive" | "Neutral" | "Negative",
  "score": <float between -1.0 (very negative) and 1.0 (very positive)>,
  "confidence": <integer 0-100>,
  "emotions": [<up to 3 emotions detected, e.g. "happy", "frustrated", "satisfied">],
  "key_phrase": "<the most sentiment-driving phrase from the text>",
  "summary": "<one sentence summary of the sentiment>"
}"""


class SentimentAnalyzer:

    async def analyze_single(self, text: str) -> dict:
        """Analyze a single text using Chat Completions API."""
        response = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Analyze this text:\n\n{text}"}
            ],
            temperature=0.1,
            max_tokens=300
        )
        raw = response.choices[0].message.content.strip()
        result = json.loads(raw)
        result["text"] = text
        result["tokens_used"] = response.usage.total_tokens
        return result

    async def analyze_realtime_batch(self, texts: List) -> dict:
        """
        Analyze multiple texts in parallel using Chat Completions API.
        Real-time results — all requests sent concurrently.
        """
        start_time = time.time()

        tasks = [self.analyze_single(item.text) for item in texts]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        processed = []
        errors = []
        total_tokens = 0

        for i, (item, result) in enumerate(zip(texts, results)):
            if isinstance(result, Exception):
                errors.append({"id": item.id or str(i + 1), "text": item.text, "error": str(result)})
            else:
                result["id"] = item.id or str(i + 1)
                processed.append(result)
                total_tokens += result.get("tokens_used", 0)

        elapsed = round(time.time() - start_time, 2)

        return {
            "mode": "realtime",
            "total": len(texts),
            "processed": len(processed),
            "errors": len(errors),
            "elapsed_seconds": elapsed,
            "total_tokens": total_tokens,
            "results": processed,
            "error_details": errors,
            "summary": self._compute_summary(processed)
        }

    async def analyze_batch_api(self, texts: List) -> dict:
        """
        Submit texts to OpenAI Batch API.
        Async processing — cheaper (50% off), results ready within 24 hours.
        Returns a batch_id to poll for results.
        """
        import tempfile

        # Build JSONL batch file
        requests_data = []
        for i, item in enumerate(texts):
            requests_data.append({
                "custom_id": item.id or f"req-{i+1}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "gpt-4o-mini",
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"Analyze this text:\n\n{item.text}"}
                    ],
                    "temperature": 0.1,
                    "max_tokens": 300
                }
            })

        # Write to temp JSONL file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            for req in requests_data:
                f.write(json.dumps(req) + '\n')
            temp_path = f.name

        # Upload file to OpenAI
        with open(temp_path, 'rb') as f:
            batch_file = await client.files.create(file=f, purpose="batch")

        # Create batch job
        batch = await client.batches.create(
            input_file_id=batch_file.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
            metadata={"description": "Sentiment analysis batch"}
        )

        return {
            "mode": "batch_api",
            "batch_id": batch.id,
            "status": batch.status,
            "total_requests": len(texts),
            "message": "Batch submitted successfully. Use GET /batch/status/{batch_id} to check progress.",
            "estimated_completion": "Within 24 hours (usually much faster)",
            "cost_saving": "50% cheaper than real-time API"
        }

    async def get_batch_status(self, batch_id: str) -> dict:
        """Poll OpenAI Batch API for job status and retrieve results if complete."""
        batch = await client.batches.retrieve(batch_id)

        response = {
            "batch_id": batch_id,
            "status": batch.status,
            "request_counts": {
                "total": batch.request_counts.total,
                "completed": batch.request_counts.completed,
                "failed": batch.request_counts.failed,
            }
        }

        if batch.status == "completed" and batch.output_file_id:
            file_content = await client.files.content(batch.output_file_id)
            lines = file_content.text.strip().split('\n')

            results = []
            for line in lines:
                item = json.loads(line)
                if item.get("response", {}).get("status_code") == 200:
                    content = item["response"]["body"]["choices"][0]["message"]["content"]
                    result = json.loads(content)
                    result["id"] = item["custom_id"]
                    results.append(result)

            response["results"] = results
            response["summary"] = self._compute_summary(results)

        return response

    def _compute_summary(self, results: List[dict]) -> dict:
        """Compute aggregate statistics from results."""
        if not results:
            return {}

        counts = {"Positive": 0, "Neutral": 0, "Negative": 0}
        scores = []
        all_emotions = []

        for r in results:
            sentiment = r.get("sentiment", "Neutral")
            counts[sentiment] = counts.get(sentiment, 0) + 1
            scores.append(r.get("score", 0))
            all_emotions.extend(r.get("emotions", []))

        total = len(results)
        avg_score = round(sum(scores) / total, 3) if scores else 0

        # Top emotions
        emotion_counts = {}
        for e in all_emotions:
            emotion_counts[e] = emotion_counts.get(e, 0) + 1
        top_emotions = sorted(emotion_counts.items(), key=lambda x: x[1], reverse=True)[:5]

        # Overall sentiment label
        if avg_score >= 0.2:
            overall = "Positive"
        elif avg_score <= -0.2:
            overall = "Negative"
        else:
            overall = "Neutral"

        return {
            "overall_sentiment": overall,
            "average_score": avg_score,
            "total_analyzed": total,
            "breakdown": {
                "positive": counts["Positive"],
                "neutral": counts["Neutral"],
                "negative": counts["Negative"],
                "positive_pct": round(counts["Positive"] / total * 100, 1),
                "neutral_pct": round(counts["Neutral"] / total * 100, 1),
                "negative_pct": round(counts["Negative"] / total * 100, 1),
            },
            "top_emotions": [e[0] for e in top_emotions]
        }
