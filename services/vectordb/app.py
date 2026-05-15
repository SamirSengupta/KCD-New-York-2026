"""
KCD RAG Pipeline — Vector Database Service (Qdrant-compatible in-process)
Uses FAISS for vector storage with a REST API wrapper.
Runs as a dedicated Kubernetes pod with persistent volume.
"""

import os
import json
import time
import uuid
import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import faiss
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_DIR = Path(os.getenv("VECTORDB_DATA_DIR", "/data/vectordb"))
DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "384"))
NPROBE = int(os.getenv("VECTORDB_NPROBE", "10"))

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s — %(message)s",
)
logger = logging.getLogger("vectordb")

# ---------------------------------------------------------------------------
# Prometheus Metrics
# ---------------------------------------------------------------------------
SEARCH_COUNTER = Counter("vectordb_searches_total", "Total search requests")
UPSERT_COUNTER = Counter("vectordb_upserts_total", "Total upsert requests")
SEARCH_LATENCY = Histogram(
    "vectordb_search_latency_seconds", "Search latency",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25],
)
TOTAL_VECTORS = Gauge("vectordb_total_vectors", "Total vectors stored", ["collection"])


# ---------------------------------------------------------------------------
# In-memory FAISS Collection Manager
# ---------------------------------------------------------------------------
class FAISSCollection:
    """Manages a FAISS index + metadata for a single collection."""

    def __init__(self, name: str, dimension: int, data_dir: Path):
        self.name = name
        self.dimension = dimension
        self.data_dir = data_dir / name
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.index_path = self.data_dir / "index.faiss"
        self.meta_path = self.data_dir / "metadata.pkl"

        # document metadata: list of dicts parallel to FAISS index
        self.documents: list[dict] = []

        if self.index_path.exists() and self.meta_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            with open(self.meta_path, "rb") as f:
                self.documents = pickle.load(f)
            logger.info("Loaded collection '%s': %d vectors", name, self.index.ntotal)
        else:
            self.index = faiss.IndexFlatIP(dimension)  # Inner product (cosine sim for normalized vecs)
            logger.info("Created new collection '%s' (dim=%d)", name, dimension)

    def upsert(self, embeddings: list[list[float]], texts: list[str], metadatas: list[dict]):
        """Add vectors + metadata."""
        vectors = np.array(embeddings, dtype=np.float32)
        # Normalize for cosine similarity
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1
        vectors = vectors / norms

        self.index.add(vectors)
        for text, meta in zip(texts, metadatas):
            doc_id = str(uuid.uuid4())[:8]
            self.documents.append({
                "id": doc_id,
                "text": text,
                "metadata": meta,
            })
        self._save()
        logger.info("Upserted %d vectors into '%s' (total=%d)", len(texts), self.name, self.index.ntotal)

    def search(self, embedding: list[float], top_k: int = 5) -> list[dict]:
        """Search for nearest neighbors."""
        if self.index.ntotal == 0:
            return []

        query = np.array([embedding], dtype=np.float32)
        norm = np.linalg.norm(query)
        if norm > 0:
            query = query / norm

        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.documents):
                continue
            doc = self.documents[idx]
            results.append({
                "id": doc["id"],
                "text": doc["text"],
                "score": float(score),
                "metadata": doc["metadata"],
            })
        return results

    def _save(self):
        """Persist index and metadata to disk."""
        faiss.write_index(self.index, str(self.index_path))
        with open(self.meta_path, "wb") as f:
            pickle.dump(self.documents, f)

    @property
    def count(self) -> int:
        return self.index.ntotal


# ---------------------------------------------------------------------------
# Collection Manager
# ---------------------------------------------------------------------------
collections: dict[str, FAISSCollection] = {}


def get_collection(name: str = "default") -> FAISSCollection:
    if name not in collections:
        collections[name] = FAISSCollection(name, DIMENSION, DATA_DIR)
    return collections[name]


# Initialize default collection
DATA_DIR.mkdir(parents=True, exist_ok=True)
get_collection("default")

# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="KCD Vector Database Service",
    description="FAISS-based vector storage with REST API",
    version="1.0.0",
)


class SearchRequest(BaseModel):
    embedding: list[float] = Field(..., description="Query embedding vector")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of results")
    collection: str = Field(default="default", description="Collection name")


class SearchResponse(BaseModel):
    results: list[dict]
    count: int
    collection: str
    latency_ms: float


class UpsertRequest(BaseModel):
    documents: list[dict] = Field(..., description="List of {text, embedding, metadata}")
    collection: str = Field(default="default", description="Collection name")


class UpsertResponse(BaseModel):
    upserted: int
    total: int
    collection: str


@app.post("/search", response_model=SearchResponse, tags=["Vector DB"])
async def search(req: SearchRequest):
    """Search for nearest neighbor vectors."""
    t0 = time.perf_counter()
    try:
        coll = get_collection(req.collection)
        results = coll.search(req.embedding, req.top_k)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        SEARCH_COUNTER.inc()
        SEARCH_LATENCY.observe(time.perf_counter() - t0)
        return SearchResponse(
            results=results,
            count=len(results),
            collection=req.collection,
            latency_ms=latency_ms,
        )
    except Exception as exc:
        logger.error("Search error: %s", exc)
        raise HTTPException(500, f"Search failed: {exc}")


@app.post("/upsert", response_model=UpsertResponse, tags=["Vector DB"])
async def upsert(req: UpsertRequest):
    """Upsert documents with embeddings."""
    try:
        coll = get_collection(req.collection)
        texts = [d["text"] for d in req.documents]
        embeddings = [d["embedding"] for d in req.documents]
        metadatas = [d.get("metadata", {}) for d in req.documents]
        coll.upsert(embeddings, texts, metadatas)
        UPSERT_COUNTER.inc()
        TOTAL_VECTORS.labels(collection=req.collection).set(coll.count)
        return UpsertResponse(
            upserted=len(req.documents),
            total=coll.count,
            collection=req.collection,
        )
    except Exception as exc:
        logger.error("Upsert error: %s", exc)
        raise HTTPException(500, f"Upsert failed: {exc}")


@app.get("/collections", tags=["Vector DB"])
async def list_collections():
    """List all collections and their sizes."""
    return {
        name: {"count": coll.count, "dimension": coll.dimension}
        for name, coll in collections.items()
    }


@app.delete("/collections/{name}", tags=["Vector DB"])
async def delete_collection(name: str):
    """Delete a collection."""
    if name in collections:
        coll = collections.pop(name)
        import shutil
        shutil.rmtree(coll.data_dir, ignore_errors=True)
        return {"deleted": name}
    raise HTTPException(404, f"Collection '{name}' not found")


@app.get("/health", tags=["Health"])
async def health():
    total_vectors = sum(c.count for c in collections.values())
    return {
        "status": "healthy",
        "collections": len(collections),
        "total_vectors": total_vectors,
        "dimension": DIMENSION,
    }


@app.get("/metrics", tags=["Health"])
async def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/", tags=["Health"])
async def root():
    return {
        "service": "KCD Vector Database (FAISS)",
        "collections": len(collections),
        "dimension": DIMENSION,
    }
