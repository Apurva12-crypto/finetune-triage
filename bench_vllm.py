"""Serve the merged model with vLLM: accuracy (should match HF) and throughput.
  python bench_vllm.py merged results/vllm.json
"""
import sys, json, time
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from metrics import prompt, score

path, out = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(path)
rows = [json.loads(l) for l in open("data/test.jsonl")]
texts = [tok.apply_chat_template(prompt(r["text"]), tokenize=False, add_generation_prompt=True) for r in rows]
llm = LLM(path, dtype="float16", gpu_memory_utilization=0.6, max_model_len=1024)
sp = SamplingParams(temperature=0, max_tokens=64)
llm.generate(texts[:8], sp)  # warmup
t0 = time.time(); res = llm.generate(texts, sp); dt = time.time() - t0
outs = [r.outputs[0].text for r in res]
ntok = sum(len(r.outputs[0].token_ids) for r in res)
s = score(outs, [r["label"] for r in rows])
s.update({"name": "vllm_merged", "seconds": dt, "tokens_per_sec": ntok / dt, "requests_per_sec": len(rows) / dt})
json.dump(s, open(out, "w"), indent=1); print(s)
