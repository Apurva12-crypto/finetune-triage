"""Serving benchmark for the Banking77 LoRA model: accuracy, batch-1 latency, batched throughput, cost per 1k queries.
Variants: PEFT adapter unmerged (fp16), merged fp16, merged INT8, merged NF4 (bitsandbytes).
usage: python latency_bench.py ADAPTER_DIR [BASE_MODEL] [NTEST]   (env GPU_HOURLY_USD default 0.35 = assumed T4 on-demand price)"""
import sys, json, time, os, random, gc
import numpy as np, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

adir = sys.argv[1]; base = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen2.5-0.5B-Instruct"
nte = int(sys.argv[3]) if len(sys.argv) > 3 else 500
usd_hr = float(os.environ.get("GPU_HOURLY_USD", "0.35"))
ds = load_dataset("PolyAI/banking77"); names = ds["train"].features["label"].names
idx = list(range(len(ds["test"]))); random.Random(0).shuffle(idx); idx = idx[:nte]
X = [ds["test"][i]["text"] for i in idx]; Y = [names[ds["test"][i]["label"]] for i in idx]
P = lambda t: f"Classify the banking customer query into one intent.\nQuery: {t}\nIntent:"
tok = AutoTokenizer.from_pretrained(adir); tok.padding_side = "left"
os.makedirs("results_real", exist_ok=True)

def gen(model, texts):
    enc = tok([P(t) for t in texts], return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=14, do_sample=False, pad_token_id=tok.pad_token_id)
    return [tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for o in out]

def bench(name, model):
    model.eval(); gen(model, X[:8])  # warmup
    preds = []
    for i in range(0, len(X), 50): preds += gen(model, X[i:i+50])
    acc = sum(a == b for a, b in zip(preds, Y)) / len(Y)
    lat = []
    for t in X[:150]:
        torch.cuda.synchronize(); a = time.perf_counter(); gen(model, [t]); torch.cuda.synchronize()
        lat.append((time.perf_counter() - a) * 1000)
    torch.cuda.synchronize(); a = time.perf_counter()
    for i in range(0, 256, 32): gen(model, X[i:i+32])
    torch.cuda.synchronize(); qps = 256 / (time.perf_counter() - a)
    r = dict(variant=name, base=base, n_test=len(Y), acc=round(acc, 4),
             latency_ms_p50=round(float(np.percentile(lat, 50)), 1), latency_ms_p95=round(float(np.percentile(lat, 95)), 1),
             throughput_qps_batch32=round(qps, 1), usd_per_1k_queries=round(usd_hr / 3600 * 1000 / qps, 5),
             gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), assumed_gpu_usd_per_hr=usd_hr)
    print(r, flush=True); json.dump(r, open(f"results_real/latency_{name}.json", "w"), indent=1)

def fresh(): gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

fresh(); m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16).cuda()
m = PeftModel.from_pretrained(m, adir); bench("peft_unmerged_fp16", m)
fresh(); m = m.merge_and_unload(); bench("merged_fp16", m)
mdir = "/content/ft/merged"; m.save_pretrained(mdir); tok.save_pretrained(mdir); del m
for name, cfg in [("merged_int8", BitsAndBytesConfig(load_in_8bit=True)),
                  ("merged_nf4", BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16))]:
    fresh(); m = AutoModelForCausalLM.from_pretrained(mdir, quantization_config=cfg, device_map={"": 0}); bench(name, m); del m
