"""Pure-numpy calibration / selective-prediction helpers (unit-tested in tests/test_calib.py)."""
import numpy as np

def softmax(logits, T=1.0):
    z = np.asarray(logits, float) / T; z = z - z.max(axis=1, keepdims=True); e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def nll(logits, labels, T=1.0):
    p = softmax(logits, T); return float(-np.log(p[np.arange(len(labels)), labels] + 1e-12).mean())

def fit_temperature(logits, labels, grid=np.linspace(0.3, 6.0, 115)):
    """Temperature scaling: pick T minimising NLL on a held-out in-scope validation set."""
    return float(min(grid, key=lambda t: nll(logits, labels, t)))

def ece(probs, labels, bins=15):
    """Expected calibration error on top-1 confidence."""
    conf = probs.max(1); pred = probs.argmax(1); acc = (pred == labels).astype(float)
    edges = np.linspace(0, 1, bins + 1); out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): out += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(out)

def auroc(pos, neg):
    """P(score_pos > score_neg) with ties counted half (Mann-Whitney U)."""
    pos = np.asarray(pos, float); neg = np.asarray(neg, float); v = np.concatenate([pos, neg]); n = len(v)
    order = np.argsort(v, kind="mergesort"); s = v[order]; ranks = np.empty(n); i = 0
    while i < n:
        j = i
        while j + 1 < n and s[j + 1] == s[i]: j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))

def threshold_for_acceptance(val_conf, keep=0.95):
    """Confidence threshold that accepts `keep` of in-scope validation queries."""
    return float(np.quantile(np.asarray(val_conf), 1 - keep))

def selective_report(conf_in, correct_in, conf_oos, thr):
    acc_mask = conf_in >= thr
    return dict(threshold=round(thr, 4), in_scope_accept_rate=round(float(acc_mask.mean()), 4),
                acc_on_accepted=round(float(correct_in[acc_mask].mean()), 4) if acc_mask.any() else None,
                oos_reject_rate=round(float((conf_oos < thr).mean()), 4),
                oos_false_accept_rate=round(float((conf_oos >= thr).mean()), 4))

def accuracy_at_coverage(conf_in, correct_in, coverages=(1.0, 0.9, 0.8, 0.7)):
    order = np.argsort(-conf_in); c = correct_in[order]
    return {str(cv): round(float(c[:max(1, int(round(cv * len(c))))].mean()), 4) for cv in coverages}
