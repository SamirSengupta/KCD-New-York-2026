<div align="center">
  <img src="https://upload.wikimedia.org/wikipedia/commons/3/39/Kubernetes_logo_without_workmark.svg" alt="Kubernetes Community Days Logo" width="120" style="margin-bottom: 20px;" />
  
  <h1>KCD RAG Pipeline</h1>
  
  <p><b>Kubernetes Community Days (KCD)</b></p>
  
  <p>
    <img src="https://img.shields.io/badge/Kubernetes-%23326ce5.svg?style=for-the-badge&logo=kubernetes&logoColor=white" alt="Kubernetes" />
    <img src="https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi" alt="FastAPI" />
    <img src="https://img.shields.io/badge/redis-%23DD0031.svg?style=for-the-badge&logo=redis&logoColor=white" alt="Redis" />
    <img src="https://img.shields.io/badge/Prometheus-E6522C?style=for-the-badge&logo=Prometheus&logoColor=white" alt="Prometheus" />
    <img src="https://img.shields.io/badge/grafana-%23F46800.svg?style=for-the-badge&logo=grafana&logoColor=white" alt="Grafana" />
    <img src="https://img.shields.io/badge/Docker-%230db7ed.svg?style=for-the-badge&logo=docker&logoColor=white" alt="Docker" />
    <img src="https://img.shields.io/badge/Python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54" alt="Python" />
  </p>
</div>

<br/>

**Production-grade Retrieval-Augmented Generation on Kubernetes with Cerebras inference, Redis caching, and KEDA autoscaling.**

Built for the KCD (Kubernetes Community Days) conference talk: *"Running Production RAG Pipelines on Kubernetes."*

---

## Architecture

```
                    ┌─────────────────────────────────────────────┐
                    │              Kubernetes Cluster              │
                    │                                             │
  User Query ──────┤──► Orchestrator Pod (LangChain + FastAPI)    │
                    │       │         │           │               │
                    │       ▼         ▼           ▼               │
                    │   Embeddings  Vector DB  Inference           │
                    │     Pod         Pod        Pod               │
                    │  (sentence-   (FAISS)   (Cerebras           │
                    │  transformers)           API)               │
                    │       │         │           │               │
                    │       └────┬────┘           │               │
                    │            ▼                 │               │
                    │      Redis Pod ◄────────────┘               │
                    │    (Cache + Queue)                           │
                    │            │                                 │
                    │     KEDA Scaler                              │
                    │  (monitors queue depth,                      │
                    │   scales pods 1→10)                          │
                    │                                             │
                    │   Prometheus + Grafana (Observability)       │
                    └─────────────────────────────────────────────┘
```

## Microservices

| Service | Port | Description |
|---------|------|-------------|
| **Orchestrator** | 8000 | LangChain pipeline controller, routes queries through the RAG pipeline |
| **Embeddings** | 8001 | sentence-transformers (`all-MiniLM-L6-v2`) embedding generation |
| **Vector DB** | 8002 | FAISS-based vector storage with REST API and persistent volumes |
| **Inference** | 8003 | Cerebras API gateway (`llama3.1-8b`) |
| **Redis** | 6379 | Query caching + async queue (KEDA trigger source) |
| **Prometheus** | 9090 | Metrics collection from all services |
| **Grafana** | 3001 | Dashboards for pipeline observability |

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Orchestration | <img src="https://img.shields.io/badge/Kubernetes-%23326ce5.svg?style=flat&logo=kubernetes&logoColor=white" alt="Kubernetes" /> **KEDA** |
| Pipeline | <img src="https://img.shields.io/badge/FastAPI-005571?style=flat&logo=fastapi" alt="FastAPI" /> **LangChain** |
| Embeddings | **sentence-transformers** |
| Vector Store | **FAISS** |
| LLM Inference | **Cerebras API** |
| Caching/Queue | <img src="https://img.shields.io/badge/redis-%23DD0031.svg?style=flat&logo=redis&logoColor=white" alt="Redis" /> |
| Monitoring | <img src="https://img.shields.io/badge/Prometheus-E6522C?style=flat&logo=Prometheus&logoColor=white" alt="Prometheus" /> <img src="https://img.shields.io/badge/grafana-%23F46800.svg?style=flat&logo=grafana&logoColor=white" alt="Grafana" /> |
| Containers | <img src="https://img.shields.io/badge/Docker-%230db7ed.svg?style=flat&logo=docker&logoColor=white" alt="Docker" /> |

## Quick Start (Local with Docker Compose)

```bash
# 1. Clone and configure
cp .env.example .env
# Edit .env with your Cerebras API key

# 2. Start everything
docker-compose up -d --build

# 3. Seed the vector database
pip install httpx
python demo/seed_vectordb.py

# 4. Send a query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How does KEDA autoscale Kubernetes pods?", "top_k": 5}'

# 5. Open the dashboard
pip install streamlit
streamlit run demo/dashboard.py
```

Or use the one-click launcher: `demo\run_demo.bat`

## Kubernetes Deployment

### Prerequisites
- Kubernetes cluster (minikube, kind, EKS, GKE, AKS)
- kubectl configured
- Helm (for KEDA installation)
- Docker (for building images)

### Deploy

```bash
# 1. Install KEDA
bash scripts/setup-keda.sh

# 2. Set your Cerebras API key
kubectl create secret generic cerebras-secret \
  --from-literal=CEREBRAS_API_KEY=your-key-here \
  -n kcd-rag

# 3. Deploy everything
bash scripts/deploy.sh

# 4. Port-forward for access
kubectl port-forward svc/orchestrator-service 8000:8000 -n kcd-rag
kubectl port-forward svc/grafana-service 3001:3000 -n kcd-rag

# 5. Seed and test
python demo/seed_vectordb.py http://localhost:8000
```

### Teardown

```bash
bash scripts/teardown.sh
```

## KEDA Autoscaling

KEDA monitors the Redis queue (`rag:query_queue`) and scales pods based on queue depth:

| Service | Min Pods | Max Pods | Scale Trigger |
|---------|----------|----------|---------------|
| Orchestrator | 1 | 10 | Queue > 5 items |
| Embeddings | 1 | 5 | Queue > 10 items |
| Inference | 1 | 8 | Queue > 5 items |

### Demo the Autoscaling

```bash
# Watch pods in real-time
kubectl get pods -n kcd-rag -w

# In another terminal, flood the queue
python demo/load_test.py http://localhost:8000 100 20 --async

# Watch KEDA scale pods up, then back down after cooldown
```

## API Endpoints

### Orchestrator (`:8000`)

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/query` | Synchronous RAG query |
| `POST` | `/query/async` | Async queue-based query (KEDA trigger) |
| `GET` | `/query/async/{ticket_id}` | Poll async result |
| `POST` | `/ingest` | Ingest documents into vector DB |
| `GET` | `/health` | Health check all services |
| `GET` | `/metrics` | Prometheus metrics |
| `GET` | `/docs` | Swagger UI |

## Project Structure

```
KCD/
├── services/
│   ├── orchestrator/          # LangChain pipeline controller
│   │   ├── app.py             # FastAPI app with RAG pipeline
│   │   ├── config.py          # Environment-driven configuration
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   ├── embeddings/            # Sentence-transformers service
│   │   ├── app.py
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   ├── vectordb/              # FAISS vector storage
│   │   ├── app.py
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   └── inference/             # Cerebras API gateway
│       ├── app.py
│       ├── Dockerfile
│       └── requirements.txt
├── k8s/
│   ├── namespace.yaml
│   ├── configmap.yaml
│   ├── secrets.yaml
│   ├── redis/deployment.yaml
│   ├── orchestrator/deployment.yaml
│   ├── embeddings/deployment.yaml
│   ├── vectordb/deployment.yaml
│   ├── inference/deployment.yaml
│   ├── keda/scaled-objects.yaml
│   └── monitoring/prometheus-grafana.yaml
├── demo/
│   ├── dashboard.py           # Streamlit monitoring UI
│   ├── seed_vectordb.py       # Knowledge base seeder
│   ├── load_test.py           # Load testing / KEDA demo
│   └── run_demo.bat           # One-click launcher
├── scripts/
│   ├── deploy.sh              # K8s deployment
│   ├── setup-keda.sh          # KEDA installation
│   └── teardown.sh            # Cleanup
├── monitoring/
│   └── prometheus.yml         # Scrape config
├── docker-compose.yml         # Local development
├── .env.example               # Environment template
└── README.md
```

## Observability

Every service exposes `/metrics` (Prometheus format) and `/health` endpoints:

- **Orchestrator**: query count, latency (p50/p95/p99), cache hit ratio, queue depth
- **Embeddings**: embedding latency, batch throughput, model status
- **Vector DB**: search latency, upsert count, total vectors per collection
- **Inference**: generation latency, token throughput, error rate

## Cost Optimization

- **Redis caching** — identical queries served from cache (configurable TTL)
- **KEDA scale-to-minimum** — pods scale down during low traffic
- **Cerebras API** — fastest inference = fewer pod-seconds billed
- **Lightweight embeddings** — `all-MiniLM-L6-v2` (80M params) runs on CPU
- **FAISS** — no managed vector DB costs, runs in-process with PVC

---

*Built for KCD — Kubernetes Community Days*

Talk page with the recording: https://www.samcodeman.com/speaking/kcd-new-york-2026
