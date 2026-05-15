"""
KCD RAG Pipeline — Embeddings Service
Generates sentence embeddings using sentence-transformers.
Runs as a dedicated Kubernetes pod for horizontal scaling.
"""

import os
import time
import logging
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
PORT = int(os.getenv("PORT", "8001"))

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s — %(message)s",
)
logger = logging.getLogger("embeddings")

# ---------------------------------------------------------------------------
# Prometheus Metrics
# ---------------------------------------------------------------------------
EMBED_COUNTER = Counter("embeddings_requests_total", "Total embedding requests", ["type"])
EMBED_LATENCY = Histogram(
    "embeddings_latency_seconds", "Embedding generation latency",
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)
MODEL_LOADED = Gauge("embeddings_model_loaded", "Whether model is loaded (1=yes)")

# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------
logger.info("Loading embedding model: %s", MODEL_NAME)
t0 = time.perf_counter()
model = SentenceTransformer(MODEL_NAME)
load_time = time.perf_counter() - t0
MODEL_LOADED.set(1)
logger.info("Model loaded in %.1fs — dimension=%d", load_time, model.get_sentence_embedding_dimension())

# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="KCD Embeddings Service",
    description=f"Sentence embedding generation using {MODEL_NAME}",
    version="1.0.0",
)


class EmbedRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000, description="Text to embed")


class EmbedResponse(BaseModel):
    embedding: list[float]
    dimension: int
    model: str
    latency_ms: float


class BatchEmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=100, description="Batch of texts")


class BatchEmbedResponse(BaseModel):
    embeddings: list[list[float]]
    count: int
    dimension: int
    model: str
    latency_ms: float


@app.post("/embed", response_model=EmbedResponse, tags=["Embeddings"])
async def embed_text(req: EmbedRequest):
    """Generate embedding for a single text."""
    t0 = time.perf_counter()
    try:
        embedding = model.encode(req.text, normalize_embeddings=True).tolist()
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        EMBED_COUNTER.labels(type="single").inc()
        EMBED_LATENCY.observe(time.perf_counter() - t0)
        return EmbedResponse(
            embedding=embedding,
            dimension=len(embedding),
            model=MODEL_NAME,
            latency_ms=latency_ms,
        )
    except Exception as exc:
        logger.error("Embedding error: %s", exc)
        raise HTTPException(500, f"Embedding generation failed: {exc}")


@app.post("/embed/batch", response_model=BatchEmbedResponse, tags=["Embeddings"])
async def embed_batch(req: BatchEmbedRequest):
    """Generate embeddings for a batch of texts."""
    t0 = time.perf_counter()
    try:
        embeddings = model.encode(
            req.texts,
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
        ).tolist()
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        EMBED_COUNTER.labels(type="batch").inc()
        EMBED_LATENCY.observe(time.perf_counter() - t0)
        return BatchEmbedResponse(
            embeddings=embeddings,
            count=len(embeddings),
            dimension=len(embeddings[0]) if embeddings else 0,
            model=MODEL_NAME,
            latency_ms=latency_ms,
        )
    except Exception as exc:
        logger.error("Batch embedding error: %s", exc)
        raise HTTPException(500, f"Batch embedding failed: {exc}")


@app.get("/health", tags=["Health"])
async def health():
    return {
        "status": "healthy",
        "model": MODEL_NAME,
        "dimension": model.get_sentence_embedding_dimension(),
    }


@app.get("/metrics", tags=["Health"])
async def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/", tags=["Health"])
async def root():
    return {
        "service": "KCD Embeddings",
        "model": MODEL_NAME,
        "dimension": model.get_sentence_embedding_dimension(),
    }
