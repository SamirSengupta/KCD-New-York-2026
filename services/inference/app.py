"""
KCD RAG Pipeline — Inference Service (Cerebras)
Wraps the Cerebras API for LLM generation.
Runs as a dedicated Kubernetes pod for horizontal scaling.
"""

import os
import time
import logging
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response
from cerebras.cloud.sdk import Cerebras

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CEREBRAS_API_KEY = os.getenv("CEREBRAS_API_KEY", "")
CEREBRAS_MODEL = os.getenv("CEREBRAS_MODEL", "llama3.1-8b")
MAX_TOKENS = int(os.getenv("CEREBRAS_MAX_TOKENS", "1024"))
TEMPERATURE = float(os.getenv("CEREBRAS_TEMPERATURE", "0.7"))

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s — %(message)s",
)
logger = logging.getLogger("inference")

# ---------------------------------------------------------------------------
# Prometheus Metrics
# ---------------------------------------------------------------------------
INFERENCE_COUNTER = Counter("inference_requests_total", "Total inference requests", ["status"])
INFERENCE_LATENCY = Histogram(
    "inference_latency_seconds", "Inference generation latency",
    buckets=[0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30],
)
TOKENS_GENERATED = Counter("inference_tokens_generated_total", "Total tokens generated")

# ---------------------------------------------------------------------------
# Cerebras Client
# ---------------------------------------------------------------------------
client = Cerebras(api_key=CEREBRAS_API_KEY) if CEREBRAS_API_KEY else None

if client:
    logger.info("Cerebras client initialized — model=%s", CEREBRAS_MODEL)
else:
    logger.warning("CEREBRAS_API_KEY not set! Running in mock mode.")

# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="KCD Inference Service",
    description=f"Cerebras-powered LLM inference ({CEREBRAS_MODEL})",
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# Default System Prompt
# ---------------------------------------------------------------------------
DEFAULT_SYSTEM_PROMPT = """You are a helpful AI assistant powered by the KCD RAG Pipeline.
Answer the user's question using ONLY the provided context. If the context does not
contain enough information, say so clearly. Cite relevant source numbers [1], [2], etc.
Be concise, accurate, and professional."""


class GenerateRequest(BaseModel):
    query: str = Field(..., description="User query")
    context: str = Field(default="", description="Retrieved context from vector search")
    system_prompt: Optional[str] = Field(default=None, description="Custom system prompt")
    max_tokens: int = Field(default=None, description="Max tokens override")
    temperature: float = Field(default=None, description="Temperature override")


class GenerateResponse(BaseModel):
    answer: str
    model: str
    tokens_used: int
    latency_ms: float
    finish_reason: str


@app.post("/generate", response_model=GenerateResponse, tags=["Inference"])
async def generate(req: GenerateRequest):
    """Generate answer using Cerebras API with RAG context."""
    t0 = time.perf_counter()

    system_prompt = req.system_prompt or DEFAULT_SYSTEM_PROMPT
    max_tok = req.max_tokens or MAX_TOKENS
    temp = req.temperature if req.temperature is not None else TEMPERATURE

    # Build the user message with context
    if req.context:
        user_message = f"""Context:
{req.context}

Question: {req.query}

Answer the question using the context above. Cite sources using [1], [2], etc."""
    else:
        user_message = req.query

    try:
        if client:
            # --- Real Cerebras API call ---
            response = client.chat.completions.create(
                model=CEREBRAS_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                max_tokens=max_tok,
                temperature=temp,
            )
            answer = response.choices[0].message.content
            tokens_used = response.usage.total_tokens if response.usage else 0
            finish_reason = response.choices[0].finish_reason or "stop"
        else:
            # --- Mock mode for testing without API key ---
            answer = (
                f"[MOCK] This is a simulated response for: '{req.query[:80]}'. "
                f"In production, this would use {CEREBRAS_MODEL} via Cerebras API. "
                f"Context length: {len(req.context)} chars."
            )
            tokens_used = len(answer.split())
            finish_reason = "mock"

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        INFERENCE_COUNTER.labels(status="success").inc()
        INFERENCE_LATENCY.observe(time.perf_counter() - t0)
        TOKENS_GENERATED.inc(tokens_used)

        logger.info("Generated %d tokens in %.0fms (model=%s)",
                     tokens_used, latency_ms, CEREBRAS_MODEL)

        return GenerateResponse(
            answer=answer,
            model=CEREBRAS_MODEL,
            tokens_used=tokens_used,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
        )

    except Exception as exc:
        INFERENCE_COUNTER.labels(status="error").inc()
        logger.error("Cerebras inference error: %s", exc)
        raise HTTPException(502, f"Inference failed: {exc}")


@app.get("/health", tags=["Health"])
async def health():
    return {
        "status": "healthy",
        "model": CEREBRAS_MODEL,
        "api_configured": bool(CEREBRAS_API_KEY),
        "mode": "live" if client else "mock",
    }


@app.get("/metrics", tags=["Health"])
async def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/", tags=["Health"])
async def root():
    return {
        "service": "KCD Inference (Cerebras)",
        "model": CEREBRAS_MODEL,
        "mode": "live" if client else "mock",
    }
