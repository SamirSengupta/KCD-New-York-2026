@echo off
REM ============================================================================
REM KCD RAG Pipeline — Quick Demo Launcher (Windows)
REM ============================================================================
echo.
echo  ============================================
echo   KCD RAG Pipeline — Demo Launcher
echo  ============================================
echo.

REM Check Docker
docker info >nul 2>&1
if %errorlevel% neq 0 (
    echo  ERROR: Docker is not running. Please start Docker Desktop.
    pause
    exit /b 1
)

echo  [1/4] Starting all services with Docker Compose...
docker-compose up -d --build

echo.
echo  [2/4] Waiting for services to be healthy (60s)...
timeout /t 60 /nobreak >nul

echo.
echo  [3/4] Seeding vector database...
pip install httpx >nul 2>&1
python demo\seed_vectordb.py http://localhost:8000

echo.
echo  [4/4] Running sample query...
curl -s -X POST http://localhost:8000/query -H "Content-Type: application/json" -d "{\"query\": \"What is Kubernetes?\", \"top_k\": 5}" | python -m json.tool

echo.
echo  ============================================
echo   Services Running:
echo     Orchestrator:  http://localhost:8000/docs
echo     Embeddings:    http://localhost:8001/docs
echo     Vector DB:     http://localhost:8002/docs
echo     Inference:     http://localhost:8003/docs
echo     Prometheus:    http://localhost:9090
echo     Grafana:       http://localhost:3001
echo       (admin / kcdrag2026)
echo  ============================================
echo.
pause
