#!/bin/bash
# ============================================================================
# KCD RAG Pipeline — Kubernetes Deployment Script
# Deploys all components to a Kubernetes cluster
# ============================================================================
set -euo pipefail

NAMESPACE="kcd-rag"
REGISTRY="${REGISTRY:-kcd-rag}"  # Change to your registry

echo ""
echo "  ============================================"
echo "   KCD RAG Pipeline — K8s Deployment"
echo "  ============================================"
echo ""

# --- Step 1: Build Docker images ---
echo "[1/5] Building Docker images..."
docker build -t ${REGISTRY}/orchestrator:latest ./services/orchestrator
docker build -t ${REGISTRY}/embeddings:latest ./services/embeddings
docker build -t ${REGISTRY}/vectordb:latest ./services/vectordb
docker build -t ${REGISTRY}/inference:latest ./services/inference
echo "  Images built successfully."

# --- Step 2: Create namespace and config ---
echo ""
echo "[2/5] Creating namespace and config..."
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/configmap.yaml

# Check if secret exists
if ! kubectl get secret cerebras-secret -n ${NAMESPACE} &>/dev/null; then
    echo "  WARNING: Cerebras secret not found."
    echo "  Create it with:"
    echo "    kubectl create secret generic cerebras-secret \\"
    echo "      --from-literal=CEREBRAS_API_KEY=your-key-here \\"
    echo "      -n ${NAMESPACE}"
    echo ""
    read -p "  Continue without API key (mock mode)? [y/N] " -n 1 -r
    echo ""
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
    # Create dummy secret for mock mode
    kubectl create secret generic cerebras-secret \
        --from-literal=CEREBRAS_API_KEY="" \
        -n ${NAMESPACE} || true
fi

# --- Step 3: Deploy infrastructure ---
echo ""
echo "[3/5] Deploying infrastructure (Redis, monitoring)..."
kubectl apply -f k8s/redis/deployment.yaml
kubectl apply -f k8s/monitoring/prometheus-grafana.yaml
echo "  Waiting for Redis..."
kubectl wait --for=condition=ready pod -l app=redis -n ${NAMESPACE} --timeout=120s

# --- Step 4: Deploy application services ---
echo ""
echo "[4/5] Deploying application services..."
kubectl apply -f k8s/vectordb/deployment.yaml
kubectl apply -f k8s/embeddings/deployment.yaml
kubectl apply -f k8s/inference/deployment.yaml
kubectl apply -f k8s/orchestrator/deployment.yaml

echo "  Waiting for all pods..."
kubectl wait --for=condition=ready pod -l app.kubernetes.io/part-of=kcd-rag-pipeline \
    -n ${NAMESPACE} --timeout=300s || echo "  Some pods still starting..."

# --- Step 5: Deploy KEDA scalers ---
echo ""
echo "[5/5] Deploying KEDA autoscalers..."
if kubectl get crd scaledobjects.keda.sh &>/dev/null; then
    kubectl apply -f k8s/keda/scaled-objects.yaml
    echo "  KEDA ScaledObjects created."
else
    echo "  WARNING: KEDA CRDs not found. Install KEDA first:"
    echo "    helm repo add kedacore https://kedacore.github.io/charts"
    echo "    helm install keda kedacore/keda --namespace keda --create-namespace"
fi

# --- Summary ---
echo ""
echo "  ============================================"
echo "   Deployment Complete!"
echo "  ============================================"
echo ""
kubectl get pods -n ${NAMESPACE} -o wide
echo ""
echo "  Get orchestrator URL:"
echo "    kubectl get svc orchestrator-service -n ${NAMESPACE}"
echo ""
echo "  Port-forward for local access:"
echo "    kubectl port-forward svc/orchestrator-service 8000:8000 -n ${NAMESPACE}"
echo "    kubectl port-forward svc/grafana-service 3001:3000 -n ${NAMESPACE}"
echo ""
