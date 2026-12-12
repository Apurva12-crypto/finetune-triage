"""Out-of-scope + calibration + abstention study on Banking77 with RoBERTa-base.
Holds out 7 of the 77 intents (seeded) as 'never seen' OOS queries. Train on the other 70 intents, use a 10% in-scope validation
split to fit temperature scaling and to set an abstention threshold (accept 95% of validation queries), then report on the test set:
in-scope accuracy, ECE before/after temperature scaling, OOS-vs-in-scope AUROC, abstention behaviour, accuracy at coverage.
usage: python oos_calibration.py SEED [MODEL] [EPOCHS]"""
import sys, json, time, random, os
import numpy as np, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calib import *

seed = int(sys.argv[1]); mid = sys.argv[2] if len(sys.argv) > 2 else "roberta-base"; ep = int(sys.argv[3]) if len(sys.argv) > 3 else 5
ds = load_dataset("PolyAI/banking77"); names = ds["train"].features["label"].names
rng = random.Random(1000 + seed); oos_ids = set(rng.sample(range(len(names)), 7))
in_ids = [i for i in range(len(names)) if i not in oos_ids]; remap = {o: n for n, o in enumerate(in_ids)}
tr = [(r["text"], r["label"]) for r in ds["train"] if r["label"] not in oos_ids]; random.Random(seed).shuffle(tr)
nval = len(tr) // 10; val, tr = tr[:nval], tr[nval:]
te_in = [(r["text"], remap[r["label"]]) for r in ds["test"] if r["label"] not in oos_ids]
te_oos = [r["text"] for r in ds["test"] if r["label"] in oos_ids]
torch.manual_seed(seed); random.seed(seed)
tok = AutoTokenizer.from_pretrained(mid)
model = AutoModelForSequenceClassification.from_pretrained(mid, num_labels=len(in_ids)).cuda()
bs = 32; steps = ep * (len(tr) // bs)
opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01); sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
scaler = torch.cuda.amp.GradScaler(); model.train(); t0 = time.time()
for e in range(ep):
    order = list(range(len(tr))); random.Random(seed * 10 + e).shuffle(order)
    for b in range(len(tr) // bs):
        idx = order[b*bs:(b+1)*bs]
        enc = tok([tr[i][0] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=64).to("cuda")
        y = torch.tensor([remap[tr[i][1]] for i in idx]).cuda()
        with torch.autocast("cuda", dtype=torch.float16): loss = model(**enc, labels=y).loss
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
model.eval()
def logits_of(texts):
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(texts), 128):
            enc = tok(texts[i:i+128], return_tensors="pt", padding=True, truncation=True, max_length=64).to("cuda")
            out.append(model(**enc).logits.float().cpu().numpy())
    return np.concatenate(out)
Lv = logits_of([t for t, _ in val]); yv = np.array([remap[l] for _, l in val])
Li = logits_of([t for t, _ in te_in]); yi = np.array([l for _, l in te_in]); Lo = logits_of(te_oos)
T = fit_temperature(Lv, yv)
Pi1, Pi = softmax(Li), softmax(Li, T); Po = softmax(Lo, T); Pv = softmax(Lv, T)
conf_i, conf_o, conf_v = Pi.max(1), Po.max(1), Pv.max(1); correct = (Pi.argmax(1) == yi).astype(float)
thr = threshold_for_acceptance(conf_v, 0.95)
r = dict(name=f"oos_{mid}_seed{seed}", model=mid, seed=seed, epochs=ep, n_train=len(tr), n_val=len(val), n_test_in_scope=len(yi), n_test_oos=len(te_oos),
         held_out_intents=sorted(names[i] for i in oos_ids), train_seconds=round(time.time() - t0),
         in_scope_acc=round(float(correct.mean()), 4), temperature=round(T, 3),
         ece_before=round(ece(Pi1, yi), 4), ece_after=round(ece(Pi, yi), 4),
         auroc_in_vs_oos=round(auroc(conf_i, conf_o), 4), abstention=selective_report(conf_i, correct, conf_o, thr),
         acc_at_coverage=accuracy_at_coverage(conf_i, correct))
print(json.dumps(r)); os.makedirs("results_real", exist_ok=True); json.dump(r, open(f"results_real/{r['name']}.json", "w"), indent=1)
