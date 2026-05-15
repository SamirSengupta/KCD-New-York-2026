"""
KCD RAG Pipeline — Load Test Script
Simulates concurrent users to demonstrate KEDA autoscaling.
"""

import time
import asyncio
import statistics
import httpx

TEST_QUERIES = [
    "What is Kubernetes and how does it work?",
    "How does KEDA autoscale based on Redis queue depth?",
    "Explain the RAG pipeline architecture",
    "What makes Cerebras inference so fast?",
    "How do vector databases enable semantic search?",
    "What role does Redis play in cloud-native architectures?",
    "How does LangChain help build AI applications?",
    "What metrics should I monitor for AI workloads?",
    "Best practices for running ML models on Kubernetes?",
    "How to optimize costs for cloud-native AI deployments?",
]


async def send_query(client, url, query, idx, use_async=False):
    t0 = time.perf_counter()
    try:
        endpoint = f"{url}/query/async" if use_async else f"{url}/query"
        payload = {"query": query, "top_k": 5}
        if not use_async:
            payload["use_cache"] = False
        resp = await client.post(endpoint, json=payload)
        resp.raise_for_status()
        return {"id": idx, "ok": True, "ms": round((time.perf_counter()-t0)*1000,1)}
    except Exception as e:
        return {"id": idx, "ok": False, "ms": round((time.perf_counter()-t0)*1000,1), "err": str(e)}


async def run_load_test(url="http://localhost:8000", total=50, conc=10, use_async=False):
    print(f"\n  KCD Load Test | {url} | {total} queries | concurrency={conc}\n")
    sem = asyncio.Semaphore(conc)

    async def bounded(client, i):
        async with sem:
            q = TEST_QUERIES[i % len(TEST_QUERIES)]
            r = await send_query(client, url, q, i, use_async)
            s = "OK" if r["ok"] else "FAIL"
            print(f"  [{i+1:3d}/{total}] {s} {r['ms']:7.1f}ms {q[:40]}...")
            return r

    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=120.0) as client:
        results = await asyncio.gather(*[bounded(client, i) for i in range(total)])
    elapsed = time.perf_counter() - t0

    ok = [r for r in results if r["ok"]]
    lats = [r["ms"] for r in ok]
    print(f"\n  Done in {elapsed:.1f}s | {len(ok)}/{total} success | {len(ok)/elapsed:.1f} qps")
    if lats:
        print(f"  Latency: min={min(lats):.0f} med={statistics.median(lats):.0f} p95={sorted(lats)[int(len(lats)*0.95)]:.0f} max={max(lats):.0f}ms\n")


if __name__ == "__main__":
    import sys
    url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
    asyncio.run(run_load_test(url, int(sys.argv[2]) if len(sys.argv)>2 else 50, int(sys.argv[3]) if len(sys.argv)>3 else 10))
