"""Async load test. usage: python loadtest.py URL [N] [CONCURRENCY]"""
import asyncio, sys, time, numpy as np, httpx
url = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 500; conc = int(sys.argv[3]) if len(sys.argv) > 3 else 32
Q = ["My card has not arrived yet", "How do I top up my account?", "Why was I charged a fee?", "I lost my phone and need to freeze my card"]
async def main():
    lat, errs = [], 0; sem = asyncio.Semaphore(conc)
    async with httpx.AsyncClient(timeout=30) as c:
        async def one(i):
            nonlocal errs
            async with sem:
                t = time.perf_counter()
                try:
                    r = await c.post(url.rstrip("/") + "/classify", json={"text": Q[i % len(Q)]}); r.raise_for_status()
                    lat.append((time.perf_counter() - t) * 1000)
                except Exception: errs += 1
        t0 = time.perf_counter(); await asyncio.gather(*[one(i) for i in range(n)]); dt = time.perf_counter() - t0
    print({"requests": n, "concurrency": conc, "errors": errs, "qps": round(len(lat)/dt, 1),
           "p50_ms": round(float(np.percentile(lat, 50)), 1), "p95_ms": round(float(np.percentile(lat, 95)), 1)})
asyncio.run(main())
