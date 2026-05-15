"""
KCD RAG Pipeline — Streamlit Dashboard
Live monitoring and query interface for the RAG pipeline.

Run: streamlit run demo/dashboard.py
"""

import time
import json
import streamlit as st
import httpx

# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="KCD RAG Pipeline",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .stApp { background-color: #0e1117; }
    .metric-card {
        background: linear-gradient(135deg, #1a1f2e 0%, #151922 100%);
        border: 1px solid #2d3548;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #58a6ff; }
    .metric-label { font-size: 0.85rem; color: #8b949e; margin-top: 4px; }
    .status-healthy { color: #3fb950; }
    .status-degraded { color: #d29922; }
    .status-unreachable { color: #f85149; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("KCD RAG Pipeline")
    st.caption("Cloud-Native RAG with Kubernetes + KEDA")
    st.divider()
    orchestrator_url = st.text_input("Orchestrator URL", "http://localhost:8000")
    auto_refresh = st.checkbox("Auto-refresh (5s)", value=False)
    st.divider()
    st.markdown("**Services:**")
    st.markdown("- Orchestrator: `:8000`")
    st.markdown("- Embeddings: `:8001`")
    st.markdown("- Vector DB: `:8002`")
    st.markdown("- Inference: `:8003`")
    st.markdown("- Prometheus: `:9090`")
    st.markdown("- Grafana: `:3001`")

# ---------------------------------------------------------------------------
# Main Layout
# ---------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["Query", "Health & Metrics", "Load Test"])

# --- Tab 1: Query Interface ---
with tab1:
    st.header("RAG Query Interface")
    query = st.text_area("Enter your question:", height=100,
                         placeholder="e.g., How does KEDA autoscale Kubernetes pods?")
    col1, col2 = st.columns([1, 1])
    with col1:
        top_k = st.slider("Top-K Results", 1, 20, 5)
    with col2:
        use_cache = st.checkbox("Use Cache", value=True)

    if st.button("Send Query", type="primary", use_container_width=True):
        if query.strip():
            with st.spinner("Processing RAG pipeline..."):
                try:
                    t0 = time.time()
                    with httpx.Client(timeout=120.0) as client:
                        resp = client.post(
                            f"{orchestrator_url}/query",
                            json={"query": query, "top_k": top_k, "use_cache": use_cache},
                        )
                        resp.raise_for_status()
                        result = resp.json()

                    # Display answer
                    st.success(f"Completed in {result.get('timings', {}).get('total_ms', 0):.0f}ms")
                    if result.get("cached"):
                        st.info("Served from cache")

                    st.markdown("### Answer")
                    st.markdown(result.get("answer", "No answer"))

                    # Timings
                    timings = result.get("timings", {})
                    if timings:
                        cols = st.columns(4)
                        cols[0].metric("Embedding", f"{timings.get('embedding_ms', 0):.0f}ms")
                        cols[1].metric("Search", f"{timings.get('search_ms', 0):.0f}ms")
                        cols[2].metric("Inference", f"{timings.get('inference_ms', 0):.0f}ms")
                        cols[3].metric("Total", f"{timings.get('total_ms', 0):.0f}ms")

                    # Sources
                    sources = result.get("sources", [])
                    if sources:
                        st.markdown("### Retrieved Sources")
                        for i, src in enumerate(sources):
                            with st.expander(f"Source {i+1} (score: {src.get('score', 0):.3f})"):
                                st.json(src.get("metadata", {}))

                    # Model info
                    st.caption(f"Model: {result.get('model', 'N/A')} | Tokens: {result.get('tokens_used', 0)}")

                except httpx.ConnectError:
                    st.error(f"Cannot connect to {orchestrator_url}. Is the pipeline running?")
                except Exception as e:
                    st.error(f"Error: {e}")

# --- Tab 2: Health & Metrics ---
with tab2:
    st.header("Service Health")
    if st.button("Refresh Health", use_container_width=True):
        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.get(f"{orchestrator_url}/health")
                health = resp.json()

            st.metric("Overall Status", health["status"])
            st.metric("Queue Depth", health.get("queue_depth", 0))
            st.metric("Uptime", f"{health.get('uptime_seconds', 0):.0f}s")

            st.markdown("### Service Status")
            for svc, status in health.get("services", {}).items():
                icon = "✅" if status == "healthy" else "⚠️" if "degraded" in status else "❌"
                st.markdown(f"{icon} **{svc}**: {status}")

        except Exception as e:
            st.error(f"Health check failed: {e}")

# --- Tab 3: Load Test ---
with tab3:
    st.header("Load Test (KEDA Scaling Demo)")
    st.info("Use the load test script for full results: `python demo/load_test.py`")
    num_queries = st.number_input("Number of queries", 5, 100, 10)
    if st.button("Run Quick Load Test", type="primary"):
        progress = st.progress(0)
        results_container = st.empty()
        results = []
        for i in range(num_queries):
            try:
                t0 = time.time()
                queries = [
                    "What is Kubernetes?", "How does KEDA work?",
                    "Explain RAG pipelines", "What is Cerebras?",
                    "How do vector databases work?",
                ]
                with httpx.Client(timeout=60.0) as client:
                    resp = client.post(
                        f"{orchestrator_url}/query",
                        json={"query": queries[i % len(queries)], "top_k": 3, "use_cache": False},
                    )
                ms = (time.time() - t0) * 1000
                results.append({"i": i+1, "ok": resp.status_code == 200, "ms": ms})
            except Exception as e:
                results.append({"i": i+1, "ok": False, "ms": 0})
            progress.progress((i+1) / num_queries)

        ok = [r for r in results if r["ok"]]
        st.success(f"Done: {len(ok)}/{num_queries} successful")
        if ok:
            lats = [r["ms"] for r in ok]
            cols = st.columns(3)
            cols[0].metric("Avg Latency", f"{sum(lats)/len(lats):.0f}ms")
            cols[1].metric("Min", f"{min(lats):.0f}ms")
            cols[2].metric("Max", f"{max(lats):.0f}ms")

# Auto-refresh
if auto_refresh:
    time.sleep(5)
    st.rerun()
