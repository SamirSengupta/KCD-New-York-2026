#!/bin/bash
# ============================================================================
# KCD RAG Pipeline — KEDA Setup Script
# ============================================================================
set -euo pipefail

echo "Installing KEDA via Helm..."
helm repo add kedacore https://kedacore.github.io/charts 2>/dev/null || true
helm repo update

helm install keda kedacore/keda \
    --namespace keda \
    --create-namespace \
    --wait

echo ""
echo "KEDA installed. Verifying..."
kubectl get pods -n keda
echo ""
echo "Now apply ScaledObjects:"
echo "  kubectl apply -f k8s/keda/scaled-objects.yaml"
