"""FastAPI service that serves the trained sentiment model.

Run:  python src/app.py                                   (dev, http://localhost:8000)
      uvicorn app:app --app-dir src --host 0.0.0.0 --port 8000 --workers 2   (production)
Docs: http://localhost:8000/docs  (interactive Swagger UI)
"""
import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from preprocess import preprocess

MODEL_PATH = Path(os.environ.get(
    "MODEL_PATH", Path(__file__).resolve().parent.parent / "models" / "sentiment_model.joblib"))
MAX_BATCH = 200
MAX_CHARS = 1000

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at startup (in a thread so startup doesn't block the loop).
    state["model"] = await asyncio.to_thread(joblib.load, MODEL_PATH)
    state["classes"] = list(state["model"].classes_)
    yield
    state.clear()


app = FastAPI(title="Tweet Sentiment API", version="1.0.0", lifespan=lifespan)


# ---------- schemas ----------
class PredictRequest(BaseModel):
    text: Optional[str] = Field(None, description="A single tweet")
    texts: Optional[list[str]] = Field(None, description=f"Up to {MAX_BATCH} tweets")

    @field_validator("text")
    @classmethod
    def _check_text(cls, v):
        if v is not None and (not v.strip() or len(v) > MAX_CHARS):
            raise ValueError(f"text must be non-empty and <= {MAX_CHARS} characters")
        return v

    @field_validator("texts")
    @classmethod
    def _check_texts(cls, v):
        if v is None:
            return v
        if not 1 <= len(v) <= MAX_BATCH:
            raise ValueError(f"texts must contain 1-{MAX_BATCH} items")
        if any(not t.strip() or len(t) > MAX_CHARS for t in v):
            raise ValueError(f"each text must be non-empty and <= {MAX_CHARS} characters")
        return v

    @model_validator(mode="after")
    def _exactly_one(self):
        if (self.text is None) == (self.texts is None):
            raise ValueError("Provide exactly one of 'text' or 'texts'")
        return self


class Prediction(BaseModel):
    text: str
    sentiment: str
    confidence: float
    scores: dict[str, float]


class BatchPrediction(BaseModel):
    results: list[Prediction]


# ---------- inference ----------
def _predict_sync(texts: list[str]) -> list[dict]:
    model, classes = state["model"], state["classes"]
    scores = model.decision_function([preprocess(t) for t in texts])
    # Softmax over SVM margins -> relative confidence (not a calibrated probability).
    e = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs = e / e.sum(axis=1, keepdims=True)
    out = []
    for text, p in zip(texts, probs):
        i = int(p.argmax())
        out.append({"text": text, "sentiment": classes[i], "confidence": round(float(p[i]), 4),
                    "scores": {c: round(float(v), 4) for c, v in zip(classes, p)}})
    return out


async def predict_texts(texts: list[str]) -> list[dict]:
    # CPU-bound work runs in a worker thread so the event loop stays responsive.
    return await asyncio.to_thread(_predict_sync, texts)


# ---------- routes ----------
PAGE = """<!doctype html><title>Tweet Sentiment</title>
<style>body{font-family:system-ui;max-width:640px;margin:3rem auto;padding:0 1rem}
textarea{width:100%;height:6rem;font:inherit;padding:.5rem}button{padding:.5rem 1rem;margin-top:.5rem}
#out{margin-top:1rem;font-size:1.2rem}</style>
<h1>Tweet sentiment</h1>
<textarea id=t placeholder="Type or paste a tweet..."></textarea><br>
<button onclick="go()">Analyze</button><div id=out></div>
<p><a href="/docs">API docs</a></p>
<script>
async function go(){
  const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({text:document.getElementById('t').value})});
  const j=await r.json();
  document.getElementById('out').textContent=r.ok
    ? j.sentiment+' ('+(j.confidence*100).toFixed(0)+'% confidence)'
    : (j.detail && j.detail[0] ? j.detail[0].msg : 'Invalid input');
}
</script>"""


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index():
    return PAGE


@app.get("/health")
async def health():
    return {"status": "ok", "classes": state["classes"]}


@app.post("/predict", response_model=Prediction | BatchPrediction)
async def predict(req: PredictRequest):
    """Body: `{"text": "..."}` or `{"texts": ["...", "..."]}`."""
    if req.text is not None:
        return (await predict_texts([req.text]))[0]
    return {"results": await predict_texts(req.texts)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))