"""FastAPI service for the Banking77 intent model with dynamic micro-batching.
Backends: BACKEND=hf (merged model dir in MODEL_DIR, needs GPU) | BACKEND=stub (tests, no model)."""
import asyncio, os, time
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

PROMPT = "Classify the banking customer query into one intent.\nQuery: {t}\nIntent:"

class Stub:
    def predict(self, texts):
        return ["card_arrival" if "card" in t.lower() else "unknown" for t in texts]

class HF:
    def __init__(self, path):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path); self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16).cuda().eval()
    def predict(self, texts):
        enc = self.tok([PROMPT.format(t=t) for t in texts], return_tensors="pt", padding=True).to("cuda")
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=14, do_sample=False, pad_token_id=self.tok.pad_token_id)
        return [self.tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for o in out]

class Batcher:
    def __init__(self, backend, max_batch, max_wait_ms):
        self.backend, self.max_batch, self.max_wait = backend, max_batch, max_wait_ms / 1000
        self.q = asyncio.Queue()
    async def submit(self, text):
        fut = asyncio.get_running_loop().create_future()
        await self.q.put((text, fut)); return await fut
    async def run(self):
        loop = asyncio.get_running_loop()
        while True:
            items = [await self.q.get()]; deadline = loop.time() + self.max_wait
            while len(items) < self.max_batch:
                left = deadline - loop.time()
                if left <= 0: break
                try: items.append(await asyncio.wait_for(self.q.get(), left))
                except asyncio.TimeoutError: break
            try:
                preds = await loop.run_in_executor(None, self.backend.predict, [t for t, _ in items])
                for (_, f), p in zip(items, preds): f.set_result(p)
            except Exception as e:
                for _, f in items:
                    if not f.done(): f.set_exception(e)

@asynccontextmanager
async def lifespan(app):
    kind = os.environ.get("BACKEND", "hf")
    backend = Stub() if kind == "stub" else HF(os.environ.get("MODEL_DIR", "/models/merged"))
    app.state.batcher = Batcher(backend, int(os.environ.get("MAX_BATCH", 16)), float(os.environ.get("MAX_WAIT_MS", 8)))
    task = asyncio.create_task(app.state.batcher.run()); app.state.backend = kind
    yield
    task.cancel()

app = FastAPI(title="banking77-intent", lifespan=lifespan)

class Req(BaseModel):
    text: str = Field(min_length=1, max_length=1000)

@app.get("/health")
def health(): return {"status": "ok", "backend": app.state.backend}

@app.post("/classify")
async def classify(r: Req):
    t0 = time.perf_counter()
    try: intent = await app.state.batcher.submit(r.text)
    except Exception as e: raise HTTPException(500, f"inference failed: {type(e).__name__}")
    return {"intent": intent, "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}
