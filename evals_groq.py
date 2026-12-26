import asyncio
import json
import math
import os
import time
from pathlib import Path
import httpx

URL = os.getenv("VAULT_URL", "http://127.0.0.1:8000/v1/query")
API_KEY = os.getenv("VAULT_API_KEY", "key_tenant_a")
OUT = Path("artifacts/vault_bench.jsonl")


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = max(0, min(len(s) - 1, math.ceil(p * len(s)) - 1))
    return round(s[idx], 2)


async def main(total_requests: int = 40, concurrency: int = 5, use_llm: bool = False) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    errors = 0

    async def one(i: int, client: httpx.AsyncClient) -> None:
        nonlocal errors
        async with sem:
            t0 = time.perf_counter()
            try:
                r = await client.post(
                    URL,
                    headers={"Authorization": f"Bearer {API_KEY}"},
                    json={"question": f"policy retention clause {i % 5}", "top_k": 3, "use_llm": use_llm},
                )
                r.raise_for_status()
                dt = (time.perf_counter() - t0) * 1000
                latencies.append(dt)
                row = {"i": i, "ok": True, "latency_ms": round(dt, 2), "mode": "llm" if use_llm else "warm_retrieval"}
            except Exception as exc:
                errors += 1
                row = {"i": i, "ok": False, "error": str(exc), "mode": "llm" if use_llm else "warm_retrieval"}
            with OUT.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

    t_start = time.perf_counter()
    async with httpx.AsyncClient(timeout=20.0) as client:
        await asyncio.gather(*(one(i, client) for i in range(total_requests)))
    elapsed = max(0.001, time.perf_counter() - t_start)

    print(
        json.dumps(
            {
                "mode": "llm" if use_llm else "warm_retrieval",
                "requests": total_requests,
                "concurrency": concurrency,
                "rps": round(total_requests / elapsed, 2),
                "error_rate": round(errors / total_requests, 4),
                "p50_ms": percentile(latencies, 0.50),
                "p95_ms": percentile(latencies, 0.95),
                "p99_ms": percentile(latencies, 0.99),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(main(total_requests=40, concurrency=5, use_llm=False))
