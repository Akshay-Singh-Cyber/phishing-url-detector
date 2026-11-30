"""REST API for phishing URL detection.

Run (from the project root):
    uvicorn app.main:app --reload
Then open http://127.0.0.1:8000/docs for the interactive Swagger UI.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from phishdetect import __version__
from phishdetect.predictor import PhishingDetector

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at startup, not on every request
    try:
        state["detector"] = PhishingDetector()
    except FileNotFoundError as exc:
        state["load_error"] = str(exc)
    yield
    state.clear()


app = FastAPI(
    title="Phishing URL Detector",
    description="Classifies a URL as phishing or legitimate using lexical URL features.",
    version=__version__,
    lifespan=lifespan,
)


class URLRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048,
                     examples=["http://secure-paypal.com.verify-account.xyz/login"])


class BatchRequest(BaseModel):
    urls: list[str] = Field(..., min_length=1, max_length=100)


class Prediction(BaseModel):
    url: str
    prediction: str
    phishing_probability: float
    red_flags: list[str]


def get_detector() -> PhishingDetector:
    detector = state.get("detector")
    if detector is None:
        raise HTTPException(status_code=503, detail=state.get("load_error", "Model not loaded"))
    return detector


@app.get("/health")
def health():
    detector = state.get("detector")
    return {
        "status": "ok" if detector else "model_not_loaded",
        "model": detector.model_name if detector else None,
        "test_metrics": detector.metrics if detector else None,
    }


@app.post("/predict", response_model=Prediction)
def predict(req: URLRequest):
    url = req.url.strip()
    if not url:
        raise HTTPException(status_code=422, detail="URL is empty")
    return get_detector().predict(url)


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(req: BatchRequest):
    urls = [u.strip() for u in req.urls if u and u.strip()]
    if not urls:
        raise HTTPException(status_code=422, detail="No non-empty URLs given")
    if any(len(u) > 2048 for u in urls):
        raise HTTPException(status_code=422, detail="Each URL must be at most 2048 characters")
    return get_detector().predict_many(urls)
