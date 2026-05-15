"""
KCD RAG Pipeline — Centralized Configuration
Uses pydantic-settings for environment-driven config across all pods.
"""

import os
from dataclasses import dataclass, field


@dataclass
class Settings:
    """Application settings loaded from environment variables."""

    # --- Cerebras API ---
    cerebras_api_key: str = field(
        default_factory=lambda: os.getenv("CEREBRAS_API_KEY", "")
    )
    cerebras_model: str = field(
        default_factory=lambda: os.getenv("CEREBRAS_MODEL", "llama3.1-8b")
    )
    cerebras_base_url: str = field(
        default_factory=lambda: os.getenv("CEREBRAS_BASE_URL", "https://api.cerebras.ai/v1")
    )
    cerebras_max_tokens: int = field(
        default_factory=lambda: int(os.getenv("CEREBRAS_MAX_TOKENS", "1024"))
    )
    cerebras_temperature: float = field(
        default_factory=lambda: float(os.getenv("CEREBRAS_TEMPERATURE", "0.7"))
    )

    # --- Service Endpoints ---
    embeddings_url: str = field(
        default_factory=lambda: os.getenv("EMBEDDINGS_URL", "http://embeddings-service:8001")
    )
    vectordb_url: str = field(
        default_factory=lambda: os.getenv("VECTORDB_URL", "http://vectordb-service:8002")
    )
    inference_url: str = field(
        default_factory=lambda: os.getenv("INFERENCE_URL", "http://inference-service:8003")
    )
    redis_host: str = field(
        default_factory=lambda: os.getenv("REDIS_HOST", "redis-service")
    )
    redis_port: int = field(
        default_factory=lambda: int(os.getenv("REDIS_PORT", "6379"))
    )
    redis_password: str = field(
        default_factory=lambda: os.getenv("REDIS_PASSWORD", "")
    )

    # --- RAG Settings ---
    chunk_size: int = field(
        default_factory=lambda: int(os.getenv("CHUNK_SIZE", "512"))
    )
    chunk_overlap: int = field(
        default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "64"))
    )
    top_k_results: int = field(
        default_factory=lambda: int(os.getenv("TOP_K_RESULTS", "5"))
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    )
    embedding_dimension: int = field(
        default_factory=lambda: int(os.getenv("EMBEDDING_DIMENSION", "384"))
    )

    # --- Cache Settings ---
    cache_ttl: int = field(
        default_factory=lambda: int(os.getenv("CACHE_TTL", "3600"))
    )
    cache_enabled: bool = field(
        default_factory=lambda: os.getenv("CACHE_ENABLED", "true").lower() == "true"
    )

    # --- Queue Settings (KEDA trigger source) ---
    query_queue_name: str = field(
        default_factory=lambda: os.getenv("QUERY_QUEUE_NAME", "rag:query_queue")
    )
    result_queue_prefix: str = field(
        default_factory=lambda: os.getenv("RESULT_QUEUE_PREFIX", "rag:result:")
    )


settings = Settings()
