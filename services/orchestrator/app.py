"""
KCD RAG Pipeline — Orchestrator Service (LangChain)
Central pod that receives queries, orchestrates the RAG pipeline across
microservices: Embeddings → Vector Search → Inference (Cerebras).
Uses Redis for caching and as a KEDA-monitored queue.
"""

import json
import time
import uuid
import hashlib
import logging
import asyncio
from contextlib import asynccontextmanager
from typing import Optional

import httpx
import redis.asyncio as aioredis
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from prometheus_client import (
    Counter, Histogram, Gauge,
    generate_latest, CONTENT_TYPE_LATEST,
)
from starlette.responses import Response

from config import settings

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s — %(message)s",
)
logger = logging.getLogger("orchestrator")

# ---------------------------------------------------------------------------
# Prometheus Metrics
# ---------------------------------------------------------------------------
QUERY_COUNTER = Counter(
    "orchestrator_queries_total",
    "Total queries received",
    ["status"],
)
QUERY_LATENCY = Histogram(
    "orchestrator_query_latency_seconds",
    "End-to-end query latency",
    buckets=[0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30],
)
CACHE_HITS = Counter("orchestrator_cache_hits_total", "Cache hit count")
CACHE_MISSES = Counter("orchestrator_cache_misses_total", "Cache miss count")
QUEUE_DEPTH = Gauge("orchestrator_queue_depth", "Current Redis queue depth")
ACTIVE_REQUESTS = Gauge("orchestrator_active_requests", "In-flight requests")
EMBEDDING_LATENCY = Histogram(
    "orchestrator_embedding_latency_seconds", "Embedding call latency"
)
SEARCH_LATENCY = Histogram(
    "orchestrator_search_latency_seconds", "Vector search call latency"
)
INFERENCE_LATENCY = Histogram(
    "orchestrator_inference_latency_seconds", "Inference call latency"
)

# ---------------------------------------------------------------------------
# Redis + HTTP clients (initialized on startup)
# ---------------------------------------------------------------------------
redis_client: Optional[aioredis.Redis] = None
http_client: Optional[httpx.AsyncClient] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle."""
    global redis_client, http_client

    # --- Startup ---
    logger.info("Connecting to Redis at %s:%s", settings.redis_host, settings.redis_port)
    redis_client = aioredis.Redis(
        host=settings.redis_host,
        port=settings.redis_port,
        password=settings.redis_password or None,
        decode_responses=True,
    )
    http_client = httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0))
    logger.info("Orchestrator ready — endpoints: embed=%s  vdb=%s  infer=%s",
                settings.embeddings_url, settings.vectordb_url, settings.inference_url)
    yield

    # --- Shutdown ---
    await http_client.aclose()
    await redis_client.aclose()
    logger.info("Orchestrator shut down cleanly.")


app = FastAPI(
    title="KCD RAG Orchestrator",
    description="LangChain-powered RAG pipeline orchestrator with Cerebras inference",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="User query")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of retrieved chunks")
    use_cache: bool = Field(default=True, description="Check Redis cache first")
    session_id: Optional[str] = Field(default=None, description="Session ID for context")
    system_prompt: Optional[str] = Field(default=None, description="Custom system prompt")


class QueryResponse(BaseModel):
    query_id: str
    query: str
    answer: str
    sources: list[dict]
    cached: bool = False
    timings: dict = {}
    model: str = ""
    tokens_used: int = 0


class IngestRequest(BaseModel):
    documents: list[dict] = Field(..., description="List of {text, metadata} objects")
    collection: str = Field(default="default", description="Vector DB collection")


class IngestResponse(BaseModel):
    ingested: int
    collection: str
    duration_ms: float


class QueuedQuery(BaseModel):
    query: str
    top_k: int = 5
    callback_url: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    services: dict
    queue_depth: int
    uptime_seconds: float


START_TIME = time.time()


# ---------------------------------------------------------------------------
# Helper — Cache Key
# ---------------------------------------------------------------------------
def _cache_key(query: str, top_k: int) -> str:
    h = hashlib.sha256(f"{query.strip().lower()}:{top_k}".encode()).hexdigest()[:16]
    return f"rag:cache:{h}"


# ---------------------------------------------------------------------------
# Helper — Call Microservices
# ---------------------------------------------------------------------------
async def call_embeddings(text: str) -> list[float]:
    """Call the Embeddings pod."""
    t0 = time.perf_counter()
    try:
        resp = await http_client.post(
            f"{settings.embeddings_url}/embed",
            json={"text": text},
        )
        resp.raise_for_status()
        result = resp.json()
        EMBEDDING_LATENCY.observe(time.perf_counter() - t0)
        return result["embedding"]
    except Exception as exc:
        logger.error("Embedding service error: %s", exc)
        raise HTTPException(502, f"Embedding service unavailable: {exc}")


async def call_vector_search(embedding: list[float], top_k: int, collection: str = "default") -> list[dict]:
    """Call the Vector DB pod."""
    t0 = time.perf_counter()
    try:
        resp = await http_client.post(
            f"{settings.vectordb_url}/search",
            json={"embedding": embedding, "top_k": top_k, "collection": collection},
        )
        resp.raise_for_status()
        result = resp.json()
        SEARCH_LATENCY.observe(time.perf_counter() - t0)
        return result["results"]
    except Exception as exc:
        logger.error("Vector DB service error: %s", exc)
        raise HTTPException(502, f"Vector DB service unavailable: {exc}")


async def call_inference(query: str, context: str, system_prompt: Optional[str] = None) -> dict:
    """Call the Inference pod (Cerebras)."""
    t0 = time.perf_counter()
    try:
        resp = await http_client.post(
            f"{settings.inference_url}/generate",
            json={
                "query": query,
                "context": context,
                "system_prompt": system_prompt,
            },
        )
        resp.raise_for_status()
        result = resp.json()
        INFERENCE_LATENCY.observe(time.perf_counter() - t0)
        return result
    except Exception as exc:
        logger.error("Inference service error: %s", exc)
        raise HTTPException(502, f"Inference service unavailable: {exc}")


# ---------------------------------------------------------------------------
# RAG Pipeline — Synchronous Endpoint
# ---------------------------------------------------------------------------
@app.post("/query", response_model=QueryResponse, tags=["RAG Pipeline"])
async def handle_query(req: QueryRequest):
    """
    Full RAG pipeline:
      1. Check Redis cache
      2. Generate query embedding  →  Embeddings Pod
      3. Retrieve top-K chunks     →  Vector DB Pod
      4. Assemble context & generate answer  →  Inference Pod (Cerebras)
      5. Cache result in Redis
    """
    query_id = str(uuid.uuid4())[:8]
    timings: dict = {}
    ACTIVE_REQUESTS.inc()
    t_start = time.perf_counter()

    try:
        QUERY_COUNTER.labels(status="received").inc()

        # --- Step 1: Cache check ---
        cache_key = _cache_key(req.query, req.top_k)
        if req.use_cache and settings.cache_enabled:
            cached = await redis_client.get(cache_key)
            if cached:
                CACHE_HITS.inc()
                data = json.loads(cached)
                data["cached"] = True
                data["query_id"] = query_id
                logger.info("[%s] Cache HIT", query_id)
                QUERY_COUNTER.labels(status="cache_hit").inc()
                return QueryResponse(**data)
            CACHE_MISSES.inc()

        # --- Step 2: Embed the query ---
        logger.info("[%s] Embedding query: %.60s...", query_id, req.query)
        t0 = time.perf_counter()
        embedding = await call_embeddings(req.query)
        timings["embedding_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        # --- Step 3: Vector search ---
        logger.info("[%s] Searching top-%d chunks", query_id, req.top_k)
        t0 = time.perf_counter()
        search_results = await call_vector_search(embedding, req.top_k)
        timings["search_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        # --- Step 4: Build context & generate ---
        context_parts = []
        sources = []
        for i, hit in enumerate(search_results):
            context_parts.append(f"[{i+1}] {hit.get('text', '')}")
            sources.append({
                "id": hit.get("id", ""),
                "score": hit.get("score", 0),
                "metadata": hit.get("metadata", {}),
            })
        context_str = "\n\n".join(context_parts)

        logger.info("[%s] Generating answer via Cerebras", query_id)
        t0 = time.perf_counter()
        inference_result = await call_inference(req.query, context_str, req.system_prompt)
        timings["inference_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        total_ms = round((time.perf_counter() - t_start) * 1000, 1)
        timings["total_ms"] = total_ms

        response_data = {
            "query_id": query_id,
            "query": req.query,
            "answer": inference_result.get("answer", ""),
            "sources": sources,
            "cached": False,
            "timings": timings,
            "model": inference_result.get("model", settings.cerebras_model),
            "tokens_used": inference_result.get("tokens_used", 0),
        }

        # --- Step 5: Cache the result ---
        if settings.cache_enabled:
            await redis_client.setex(
                cache_key,
                settings.cache_ttl,
                json.dumps(response_data),
            )

        QUERY_COUNTER.labels(status="success").inc()
        QUERY_LATENCY.observe(time.perf_counter() - t_start)
        logger.info("[%s] Completed in %.0fms", query_id, total_ms)
        return QueryResponse(**response_data)

    except HTTPException:
        QUERY_COUNTER.labels(status="error").inc()
        raise
    except Exception as exc:
        QUERY_COUNTER.labels(status="error").inc()
        logger.exception("[%s] Pipeline error: %s", query_id, exc)
        raise HTTPException(500, f"Pipeline error: {exc}")
    finally:
        ACTIVE_REQUESTS.dec()


# ---------------------------------------------------------------------------
# RAG Pipeline — Async Queue Endpoint (KEDA-monitored)
# ---------------------------------------------------------------------------
@app.post("/query/async", tags=["RAG Pipeline"])
async def enqueue_query(req: QueuedQuery, background_tasks: BackgroundTasks):
    """
    Push query to Redis queue for async processing.
    KEDA monitors this queue length to scale orchestrator pods.
    Returns a ticket_id for polling results.
    """
    ticket_id = str(uuid.uuid4())[:12]
    payload = {
        "ticket_id": ticket_id,
        "query": req.query,
        "top_k": req.top_k,
        "callback_url": req.callback_url,
        "enqueued_at": time.time(),
    }
    await redis_client.lpush(settings.query_queue_name, json.dumps(payload))
    depth = await redis_client.llen(settings.query_queue_name)
    QUEUE_DEPTH.set(depth)

    # Start background worker for this query
    background_tasks.add_task(_process_queued_query, payload)

    logger.info("Queued query [%s], queue depth=%d", ticket_id, depth)
    return {"ticket_id": ticket_id, "queue_depth": depth, "status": "queued"}


@app.get("/query/async/{ticket_id}", tags=["RAG Pipeline"])
async def poll_result(ticket_id: str):
    """Poll for async query result."""
    result_key = f"{settings.result_queue_prefix}{ticket_id}"
    result = await redis_client.get(result_key)
    if result:
        return {"status": "completed", "result": json.loads(result)}
    return {"status": "processing", "ticket_id": ticket_id}


async def _process_queued_query(payload: dict):
    """Background task that processes a queued query."""
    ticket_id = payload["ticket_id"]
    try:
        req = QueryRequest(query=payload["query"], top_k=payload["top_k"])
        result = await handle_query(req)
        result_key = f"{settings.result_queue_prefix}{ticket_id}"
        await redis_client.setex(result_key, 3600, result.model_dump_json())

        # Pop from queue
        await redis_client.lrem(settings.query_queue_name, 1, json.dumps(payload))
        depth = await redis_client.llen(settings.query_queue_name)
        QUEUE_DEPTH.set(depth)

        logger.info("Processed queued query [%s]", ticket_id)
    except Exception as exc:
        logger.error("Failed to process queued query [%s]: %s", ticket_id, exc)
        result_key = f"{settings.result_queue_prefix}{ticket_id}"
        await redis_client.setex(
            result_key, 3600,
            json.dumps({"error": str(exc), "ticket_id": ticket_id}),
        )


# ---------------------------------------------------------------------------
# Document Ingestion
# ---------------------------------------------------------------------------
@app.post("/ingest", response_model=IngestResponse, tags=["Data Ingestion"])
async def ingest_documents(req: IngestRequest):
    """
    Ingest documents: embed them via Embeddings pod, store in Vector DB pod.
    """
    t0 = time.perf_counter()
    embedded_docs = []

    for doc in req.documents:
        text = doc.get("text", "")
        metadata = doc.get("metadata", {})
        embedding = await call_embeddings(text)
        embedded_docs.append({
            "text": text,
            "embedding": embedding,
            "metadata": metadata,
        })

    # Batch upsert to vector DB
    resp = await http_client.post(
        f"{settings.vectordb_url}/upsert",
        json={"documents": embedded_docs, "collection": req.collection},
    )
    resp.raise_for_status()

    duration_ms = round((time.perf_counter() - t0) * 1000, 1)
    logger.info("Ingested %d documents into '%s' in %.0fms",
                len(req.documents), req.collection, duration_ms)
    return IngestResponse(
        ingested=len(req.documents),
        collection=req.collection,
        duration_ms=duration_ms,
    )


# ---------------------------------------------------------------------------
# Health & Observability
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check health of all downstream services."""
    services = {}
    for name, url in [
        ("embeddings", settings.embeddings_url),
        ("vectordb", settings.vectordb_url),
        ("inference", settings.inference_url),
    ]:
        try:
            resp = await http_client.get(f"{url}/health", timeout=5.0)
            services[name] = "healthy" if resp.status_code == 200 else f"degraded ({resp.status_code})"
        except Exception:
            services[name] = "unreachable"

    # Redis
    try:
        await redis_client.ping()
        services["redis"] = "healthy"
    except Exception:
        services["redis"] = "unreachable"

    queue_depth = 0
    try:
        queue_depth = await redis_client.llen(settings.query_queue_name)
        QUEUE_DEPTH.set(queue_depth)
    except Exception:
        pass

    overall = "healthy" if all(v == "healthy" for v in services.values()) else "degraded"
    return HealthResponse(
        status=overall,
        services=services,
        queue_depth=queue_depth,
        uptime_seconds=round(time.time() - START_TIME, 1),
    )


@app.get("/metrics", tags=["Health"])
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/", tags=["Health"])
async def root():
    return {
        "service": "KCD RAG Orchestrator",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }
