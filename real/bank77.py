"""Banking77 (real, public) intent classification: LoRA fine-tune of Qwen2.5-0.5B vs TF-IDF+LR baseline.
usage: python bank77.py baseline | python bank77.py lora SEED [NTRAIN] [NTEST] [MODEL]"""
import sys, json, time, random, os
import numpy as np
from datasets import load_dataset
mode = sys.argv[1]
ds = load_dataset("PolyAI/banking77"); names = ds["train"].features["label"].names
os.makedirs("results_real", exist_ok=True)
def sub(split, n, seed):
    idx = list(range(len(ds[split]))); random.Random(seed).shuffle(idx); idx = idx[:n]
    return [ds[split][i]["text"] for i in idx], [names[ds[split][i]["label"]] for i in idx]
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n; c = p + z*z/(2*n); h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return [round((c-h)/d, 4), round((c+h)/d, 4)]
if mode == "baseline":
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    for n in (4000, 10003):
        Xtr, ytr = sub("train", n, 0); Xte, yte = sub("test", 3080, 0)
        v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True); m = LogisticRegression(max_iter=2000, C=20)
        m.fit(v.fit_transform(Xtr), ytr); pr = m.predict(v.transform(Xte))
        k = sum(a == b for a, b in zip(pr, yte))
        r = dict(name=f"tfidf_lr_{n}", n_train=n, n_test=len(yte), acc=round(k/len(yte), 4), ci95=wilson(k, len(yte)))
        print(r); json.dump(r, open(f"results_real/tfidf_lr_{n}.json", "w"))
    sys.exit()
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
seed = int(sys.argv[2]); ntr = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
nte = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
mid = sys.argv[5] if len(sys.argv) > 5 else "Qwen/Qwen2.5-0.5B-Instruct"
tag = mid.split("/")[-1].replace("Qwen2.5-", "").replace("-Instruct", "")
torch.manual_seed(seed); random.seed(seed)
tok = AutoTokenizer.from_pretrained(mid); tok.padding_side = "left"
P = lambda t: f"Classify the banking customer query into one intent.\nQuery: {t}\nIntent:"
Xtr, ytr = sub("train", ntr, seed); Xte, yte = sub("test", nte, 0)
model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=(torch.float32 if "0.5B" in mid else torch.float16)).cuda()
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
scaler = torch.cuda.amp.GradScaler(); bs, ep = 16, 2
steps = ep * (len(Xtr) // bs); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s+1)/25) * max(0.0, 1 - s/steps))
t0 = time.time(); s = 0; model.train()
for e in range(ep):
    order = list(range(len(Xtr))); random.Random(seed*10+e).shuffle(order)
    for b in range(len(Xtr)//bs):
        ids, lab = [], []
        for i in order[b*bs:(b+1)*bs]:
            p = tok(P(Xtr[i]))["input_ids"]; t = tok(" " + ytr[i])["input_ids"] + [tok.eos_token_id]
            ids.append(p + t); lab.append([-100]*len(p) + t)
        L = max(map(len, ids))
        x = torch.tensor([a + [tok.pad_token_id]*(L-len(a)) for a in ids]).cuda()
        y = torch.tensor([a + [-100]*(L-len(a)) for a in lab]).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(input_ids=x, attention_mask=(x != tok.pad_token_id) | (y != -100), labels=y).loss
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step(); s += 1
        if s % 50 == 0: print(f"step {s}/{steps} loss {loss.item():.3f} {time.time()-t0:.0f}s", flush=True)
train_s = time.time() - t0; model.eval(); preds = []
for i in range(0, len(Xte), 64):
    enc = tok([P(t) for t in Xte[i:i+64]], return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        out = model.generate(**enc, max_new_tokens=14, do_sample=False, pad_token_id=tok.pad_token_id)
    preds += [tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for o in out]
k = sum(a == b for a, b in zip(preds, yte)); valid = sum(a in names for a in preds)
errs = [dict(text=t, gold=g, pred=p) for t, g, p in zip(Xte, yte, preds) if g != p][:40]
suffix = os.environ.get("RUN_SUFFIX", "")
os.makedirs("preds", exist_ok=True)
json.dump(dict(text=Xte, gold=yte, pred=preds), open(f"preds/lora_{tag}_n{ntr}_seed{seed}{suffix}.json", "w"))
if os.environ.get("SAVE_ADAPTER"):
    model.save_pretrained(os.environ["SAVE_ADAPTER"]); tok.save_pretrained(os.environ["SAVE_ADAPTER"])
r = dict(name=f"lora_{tag}_n{ntr}_seed{seed}{suffix}", model=mid, seed=seed, n_train=ntr, n_test=len(yte), acc=round(k/len(yte), 4),
         ci95=wilson(k, len(yte)), valid_label_rate=round(valid/len(yte), 4), train_seconds=round(train_s),
         peak_gpu_gb=round(torch.cuda.max_memory_allocated()/1e9, 2), errors=errs)
print({a: b for a, b in r.items() if a != "errors"}); json.dump(r, open(f"results_real/{r['name']}.json", "w"), indent=1)
