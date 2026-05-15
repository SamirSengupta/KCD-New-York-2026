#!/bin/bash
# ============================================================================
# KCD RAG Pipeline — Teardown Script
# ============================================================================
set -euo pipefail

NAMESPACE="kcd-rag"

echo "Tearing down KCD RAG Pipeline..."
echo ""

# Delete KEDA objects first
kubectl delete -f k8s/keda/scaled-objects.yaml -n ${NAMESPACE} --ignore-not-found

# Delete services
kubectl delete -f k8s/orchestrator/deployment.yaml -n ${NAMESPACE} --ignore-not-found
kubectl delete -f k8s/inference/deployment.yaml -n ${NAMESPACE} --ignore-not-found
kubectl delete -f k8s/embeddings/deployment.yaml -n ${NAMESPACE} --ignore-not-found
kubectl delete -f k8s/vectordb/deployment.yaml -n ${NAMESPACE} --ignore-not-found

# Delete infra
kubectl delete -f k8s/monitoring/prometheus-grafana.yaml -n ${NAMESPACE} --ignore-not-found
kubectl delete -f k8s/redis/deployment.yaml -n ${NAMESPACE} --ignore-not-found

# Delete config
kubectl delete -f k8s/configmap.yaml -n ${NAMESPACE} --ignore-not-found
kubectl delete -f k8s/secrets.yaml -n ${NAMESPACE} --ignore-not-found

# Delete namespace
kubectl delete namespace ${NAMESPACE} --ignore-not-found

echo ""
echo "Teardown complete."
