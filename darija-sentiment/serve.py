"""HTTP API around the trained baseline.

    uvicorn serve:app --port 8000
    curl -s localhost:8000/predict -H 'content-type: application/json' -d '{"texts": ["الخدمة زوينة بزاف"]}'
"""
from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

from sentiment.normalize import normalize

MODEL = joblib.load(Path(__file__).parent / "results" / "model.joblib")
app = FastAPI(title="Moroccan tweet sentiment")


class Batch(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=256)


@app.get("/health")
def health():
    return {"status": "ok", "labels": list(MODEL.classes_)}


@app.post("/predict")
def predict(batch: Batch):
    clean = [normalize(t) for t in batch.texts]
    proba = MODEL.predict_proba(clean)
    out = []
    for text, p in zip(batch.texts, proba):
        best = int(p.argmax())
        out.append({"text": text, "label": MODEL.classes_[best], "confidence": round(float(p[best]), 3),
                    "scores": {c: round(float(x), 3) for c, x in zip(MODEL.classes_, p)}})
    return {"predictions": out}
