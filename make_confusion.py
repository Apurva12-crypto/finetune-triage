"""Confusion analysis from a preds/*.json file (keys: text, gold, pred).
usage: python make_confusion.py preds/<run>.json [OUT_PREFIX]  -> <prefix>.md (top confused pairs, weakest classes) + <prefix>.png"""
import sys, json, collections
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = json.load(open(sys.argv[1])); out = sys.argv[2] if len(sys.argv) > 2 else sys.argv[1].replace(".json", "_confusion")
g, p = d["gold"], d["pred"]; n = len(g); acc = sum(a == b for a, b in zip(g, p)) / n
pairs = collections.Counter((a, b) for a, b in zip(g, p) if a != b)
tot = collections.Counter(g); wrong = collections.Counter(a for a, b in zip(g, p) if a != b)
weak = sorted(tot, key=lambda c: -(wrong[c] / tot[c]))[:10]
md = [f"# Confusion analysis: {sys.argv[1]}", f"accuracy {acc:.4f} on {n} queries, {sum(pairs.values())} errors", "",
      "## Top 15 confused pairs (gold -> predicted)", "| gold | predicted | count |", "|---|---|---|"]
md += [f"| {a} | {b} | {c} |" for (a, b), c in pairs.most_common(15)]
md += ["", "## 10 weakest classes", "| class | error rate | errors/total |", "|---|---|---|"]
md += [f"| {c} | {wrong[c]/tot[c]:.2f} | {wrong[c]}/{tot[c]} |" for c in weak]
open(out + ".md", "w").write("\n".join(md) + "\n")
top = [c for c, _ in collections.Counter({c: wrong[c] + sum(v for (a, b), v in pairs.items() if b == c) for c in tot}).most_common(20)]
ix = {c: i for i, c in enumerate(top)}; M = np.zeros((len(top), len(top)), int)
for a, b in zip(g, p):
    if a in ix and b in ix: M[ix[a], ix[b]] += 1
fig, ax = plt.subplots(figsize=(10, 9)); ax.imshow(np.log1p(M), cmap="Blues")
ax.set_xticks(range(len(top))); ax.set_yticks(range(len(top))); ax.set_xticklabels(top, rotation=90, fontsize=7); ax.set_yticklabels(top, fontsize=7)
for i in range(len(top)):
    for j in range(len(top)):
        if M[i, j]: ax.text(j, i, M[i, j], ha="center", va="center", fontsize=6, color="white" if M[i, j] > M.max()/2 else "black")
ax.set_xlabel("predicted"); ax.set_ylabel("gold"); ax.set_title("20 most-confused intents (log colour scale)"); plt.tight_layout(); plt.savefig(out + ".png", dpi=130)
print("wrote", out + ".md", out + ".png")
