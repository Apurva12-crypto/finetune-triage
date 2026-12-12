"""vLLM serving benchmark for the merged Banking77 LoRA model (runs inside its own venv so it cannot disturb the torch/transformers env).
usage: python vllm_bench.py MERGED_DIR TEST_JSON    (TEST_JSON: {"text": [...], "gold": [...]} -- first 500 seeded test queries)
Reports accuracy, batch-1 latency (150 sequential queries), and offline-batch throughput (all 500 queries submitted together,
continuous batching). Same prompt / max 14 new tokens / greedy as real/latency_bench.py."""
import sys, json, time
import numpy as np
from vllm import LLM, SamplingParams
mdir, tjson = sys.argv[1], sys.argv[2]
d = json.load(open(tjson)); X, Y = d["text"], d["gold"]
P = lambda t: f"Classify the banking customer query into one intent.\nQuery: {t}\nIntent:"
llm = LLM(mdir, dtype="half", gpu_memory_utilization=0.6, max_model_len=512)
sp = SamplingParams(temperature=0, max_tokens=14)
llm.generate([P(X[0])], sp, use_tqdm=False)  # warmup
t0 = time.perf_counter(); out = llm.generate([P(t) for t in X], sp, use_tqdm=False); batch_s = time.perf_counter() - t0
preds = [o.outputs[0].text.strip() for o in out]; acc = sum(a == b for a, b in zip(preds, Y)) / len(Y)
lat = []
for t in X[:150]:
    a = time.perf_counter(); llm.generate([P(t)], sp, use_tqdm=False); lat.append((time.perf_counter() - a) * 1000)
r = dict(variant="vllm_merged_fp16", n_test=len(Y), acc=round(acc, 4), latency_ms_p50=round(float(np.percentile(lat, 50)), 1),
         latency_ms_p95=round(float(np.percentile(lat, 95)), 1), throughput_qps_offline_batch=round(len(X) / batch_s, 1))
print("VLLM_RESULT " + json.dumps(r)); json.dump(r, open("results_real/latency_vllm.json", "w"), indent=1)
