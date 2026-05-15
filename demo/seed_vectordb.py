"""
KCD RAG Pipeline — Vector DB Seeder
Seeds the vector database with sample knowledge documents for demo.
"""

import json
import time
import httpx

# ---------------------------------------------------------------------------
# Sample Knowledge Base
# ---------------------------------------------------------------------------
KNOWLEDGE_DOCS = [
    {
        "text": "Kubernetes is an open-source container orchestration platform that automates the deployment, scaling, and management of containerized applications. Originally designed by Google, it is now maintained by the Cloud Native Computing Foundation (CNCF). Key concepts include Pods, Services, Deployments, and StatefulSets.",
        "metadata": {"source": "k8s-docs", "topic": "kubernetes", "category": "infrastructure"}
    },
    {
        "text": "KEDA (Kubernetes Event-Driven Autoscaling) extends Kubernetes with event-driven autoscaling capabilities. It allows pods to scale from zero to N based on external event sources like message queues, databases, or custom metrics. KEDA supports 60+ built-in scalers including Redis, Kafka, RabbitMQ, and Prometheus.",
        "metadata": {"source": "keda-docs", "topic": "autoscaling", "category": "infrastructure"}
    },
    {
        "text": "Retrieval-Augmented Generation (RAG) is a technique that combines retrieval of relevant documents with generative AI models to produce more accurate and grounded responses. The typical RAG pipeline involves: 1) Query embedding, 2) Vector similarity search, 3) Context assembly, 4) LLM generation with retrieved context.",
        "metadata": {"source": "ai-research", "topic": "rag", "category": "ai"}
    },
    {
        "text": "Cerebras Systems has developed the world's fastest AI inference platform. The Cerebras CS-3 chip contains 4 trillion transistors and 900,000 AI-optimized cores. Their API provides access to models like Llama 3 at unprecedented speeds — up to 2,100 tokens per second, making it ideal for real-time RAG applications.",
        "metadata": {"source": "cerebras-docs", "topic": "inference", "category": "ai"}
    },
    {
        "text": "Vector databases are specialized databases designed to store and query high-dimensional vector embeddings. Popular options include Pinecone, Weaviate, Qdrant, ChromaDB, and FAISS. They use approximate nearest neighbor (ANN) algorithms like HNSW, IVF, and PQ to enable fast similarity search at scale.",
        "metadata": {"source": "vectordb-guide", "topic": "vector-databases", "category": "ai"}
    },
    {
        "text": "Redis is an in-memory data store used as a database, cache, and message broker. In cloud-native architectures, Redis serves multiple purposes: session caching, rate limiting, pub/sub messaging, and as a queue backend for KEDA-driven autoscaling. Redis Streams and Lists are commonly used as event-driven triggers.",
        "metadata": {"source": "redis-docs", "topic": "caching", "category": "infrastructure"}
    },
    {
        "text": "LangChain is a framework for developing applications powered by language models. It provides abstractions for chains, agents, and retrieval-augmented generation. Key components include document loaders, text splitters, embedding models, vector stores, and chain compositions for building complex AI workflows.",
        "metadata": {"source": "langchain-docs", "topic": "langchain", "category": "ai"}
    },
    {
        "text": "Prometheus is an open-source monitoring and alerting toolkit designed for reliability. It uses a pull-based model to scrape metrics from instrumented targets. Combined with Grafana for visualization, it forms the standard observability stack for Kubernetes workloads. Key metric types: counters, gauges, histograms, summaries.",
        "metadata": {"source": "prometheus-docs", "topic": "monitoring", "category": "observability"}
    },
    {
        "text": "Container orchestration best practices for AI workloads include: resource requests and limits tuned for GPU/CPU-intensive tasks, horizontal pod autoscaling based on custom metrics, persistent volume claims for model weights and vector indices, init containers for model pre-loading, and readiness probes with extended timeouts for ML model startup.",
        "metadata": {"source": "k8s-ai-guide", "topic": "best-practices", "category": "infrastructure"}
    },
    {
        "text": "Cost optimization strategies for cloud-native AI: use spot/preemptible instances for batch inference, right-size pod resources using VPA recommendations, implement request caching to reduce redundant API calls, scale to zero with KEDA during off-peak hours, use model distillation for cheaper inference, and batch embedding requests.",
        "metadata": {"source": "cost-guide", "topic": "cost-optimization", "category": "operations"}
    },
    {
        "text": "The sentence-transformers library provides pre-trained models for generating dense vector embeddings from text. The all-MiniLM-L6-v2 model is a popular choice balancing quality and speed (384 dimensions, ~80M parameters). For higher quality, models like all-mpnet-base-v2 (768 dimensions) offer better accuracy at the cost of increased latency.",
        "metadata": {"source": "sbert-docs", "topic": "embeddings", "category": "ai"}
    },
    {
        "text": "Microservices architecture for RAG pipelines separates concerns into independent, scalable services: an embedding service for vectorization, a vector store for retrieval, an inference service for generation, and an orchestrator for pipeline coordination. This enables independent scaling — embeddings can scale differently than inference based on load patterns.",
        "metadata": {"source": "architecture-guide", "topic": "microservices", "category": "architecture"}
    },
    {
        "text": "Observability in AI systems goes beyond traditional metrics. Key signals include: inference latency percentiles (p50, p95, p99), token throughput, cache hit ratios, embedding generation time, vector search latency, context relevance scores, and model confidence metrics. Distributed tracing with OpenTelemetry helps identify bottlenecks across the RAG pipeline.",
        "metadata": {"source": "observability-guide", "topic": "observability", "category": "operations"}
    },
    {
        "text": "Cloud-native AI deployment patterns include: sidecar containers for model serving, init containers for downloading model weights, ConfigMaps for model configuration, Secrets for API keys, PersistentVolumeClaims for vector index storage, and NetworkPolicies for securing inter-service communication in the RAG pipeline.",
        "metadata": {"source": "deployment-patterns", "topic": "deployment", "category": "infrastructure"}
    },
    {
        "text": "Kubernetes Community Days (KCD) are community-organized events that bring together adopters and technologists from open source and cloud native communities. They provide education, collaboration, and networking opportunities for Kubernetes and cloud native enthusiasts. KCD events follow CNCF guidelines and are supported by the Kubernetes community.",
        "metadata": {"source": "kcd-about", "topic": "community", "category": "general"}
    },
]


def seed_vectordb(
    orchestrator_url: str = "http://localhost:8000",
    collection: str = "default",
):
    """Seed the vector database through the orchestrator's ingest endpoint."""
    print(f"\n{'='*60}")
    print(f"  KCD RAG Pipeline — Vector DB Seeder")
    print(f"{'='*60}")
    print(f"  Target:     {orchestrator_url}")
    print(f"  Collection: {collection}")
    print(f"  Documents:  {len(KNOWLEDGE_DOCS)}")
    print(f"{'='*60}\n")

    t0 = time.time()

    try:
        with httpx.Client(timeout=120.0) as client:
            # Check health first
            print("[1/2] Checking service health...")
            resp = client.get(f"{orchestrator_url}/health")
            health = resp.json()
            print(f"  Status: {health['status']}")
            for svc, status in health.get('services', {}).items():
                print(f"    {svc}: {status}")

            # Ingest documents
            print(f"\n[2/2] Ingesting {len(KNOWLEDGE_DOCS)} documents...")
            resp = client.post(
                f"{orchestrator_url}/ingest",
                json={
                    "documents": KNOWLEDGE_DOCS,
                    "collection": collection,
                },
            )
            resp.raise_for_status()
            result = resp.json()

            elapsed = time.time() - t0
            print(f"\n  Ingested: {result['ingested']} documents")
            print(f"  Collection: {result['collection']}")
            print(f"  Duration: {result['duration_ms']:.0f}ms (API)")
            print(f"  Total time: {elapsed:.1f}s")
            print(f"\n  Vector DB seeded successfully!")

    except httpx.ConnectError:
        print(f"\n  ERROR: Cannot connect to {orchestrator_url}")
        print(f"  Make sure the pipeline is running: docker-compose up -d")
    except Exception as exc:
        print(f"\n  ERROR: {exc}")


if __name__ == "__main__":
    import sys
    url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
    collection = sys.argv[2] if len(sys.argv) > 2 else "default"
    seed_vectordb(url, collection)
