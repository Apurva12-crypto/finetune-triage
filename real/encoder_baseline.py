"""Strong small-model baseline on Banking77: fine-tune a BERT-class encoder (default roberta-base).
Same data splits as bank77.py (seed-controlled train shuffle, seed-0 test shuffle) so numbers are comparable.
usage: python encoder_baseline.py SEED [NTRAIN] [NTEST] [MODEL] [EPOCHS]"""
import sys, json, time, random, os
import numpy as np, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

seed = int(sys.argv[1]); ntr = int(sys.argv[2]) if len(sys.argv) > 2 else 10003
nte = int(sys.argv[3]) if len(sys.argv) > 3 else 3080
mid = sys.argv[4] if len(sys.argv) > 4 else "roberta-base"
ep = int(sys.argv[5]) if len(sys.argv) > 5 else 5
tag = mid.split("/")[-1]
ds = load_dataset("PolyAI/banking77"); names = ds["train"].features["label"].names
os.makedirs("results_real", exist_ok=True); os.makedirs("preds", exist_ok=True)

def sub(split, n, sd):
    idx = list(range(len(ds[split]))); random.Random(sd).shuffle(idx); idx = idx[:n]
    return [ds[split][i]["text"] for i in idx], [ds[split][i]["label"] for i in idx]
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n; c = p + z*z/(2*n); h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return [round((c-h)/d, 4), round((c+h)/d, 4)]

torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
Xtr, ytr = sub("train", ntr, seed); Xte, yte = sub("test", nte, 0)
tok = AutoTokenizer.from_pretrained(mid)
model = AutoModelForSequenceClassification.from_pretrained(mid, num_labels=len(names)).cuda()
bs, lr = 32, 5e-5
steps = ep * (len(Xtr) // bs)
opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
scaler = torch.cuda.amp.GradScaler(); s = 0; t0 = time.time(); model.train()
for e in range(ep):
    order = list(range(len(Xtr))); random.Random(seed*10+e).shuffle(order)
    for b in range(len(Xtr)//bs):
        idx = order[b*bs:(b+1)*bs]
        enc = tok([Xtr[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=64).to("cuda")
        y = torch.tensor([ytr[i] for i in idx]).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(**enc, labels=y).loss
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step(); s += 1
        if s % 100 == 0: print(f"step {s}/{steps} loss {loss.item():.3f} {time.time()-t0:.0f}s", flush=True)
train_s = time.time() - t0; model.eval(); preds = []
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    for i in range(0, len(Xte), 128):
        enc = tok(Xte[i:i+128], return_tensors="pt", padding=True, truncation=True, max_length=64).to("cuda")
        preds += model(**enc).logits.argmax(-1).tolist()
k = sum(a == b for a, b in zip(preds, yte))
# batch-1 latency (the realistic online-serving case)
lat = []
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    for t in Xte[:230]:
        enc = tok(t, return_tensors="pt", truncation=True, max_length=64).to("cuda")
        torch.cuda.synchronize(); a = time.perf_counter(); model(**enc); torch.cuda.synchronize()
        lat.append((time.perf_counter() - a) * 1000)
lat = lat[30:]  # drop warmup
r = dict(name=f"encoder_{tag}_n{ntr}_seed{seed}", model=mid, seed=seed, n_train=ntr, n_test=len(yte), epochs=ep,
         acc=round(k/len(yte), 4), ci95=wilson(k, len(yte)), train_seconds=round(train_s),
         latency_ms_p50=round(float(np.percentile(lat, 50)), 1), latency_ms_p95=round(float(np.percentile(lat, 95)), 1),
         params_m=round(sum(p.numel() for p in model.parameters())/1e6, 1),
         peak_gpu_gb=round(torch.cuda.max_memory_allocated()/1e9, 2))
print(r); json.dump(r, open(f"results_real/{r['name']}.json", "w"), indent=1)
json.dump(dict(text=Xte, gold=[names[y] for y in yte], pred=[names[p] for p in preds]), open(f"preds/{r['name']}.json", "w"))
