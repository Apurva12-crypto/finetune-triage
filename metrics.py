import json

FIELDS = ["category", "priority", "product", "needs_human"]
SYSTEM = ("You are a support triage assistant. Read the ticket and reply with ONLY a JSON object "
          "with keys category, priority, product, needs_human.")


def prompt(text):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]


def target(label):
    return json.dumps({k: label[k] for k in FIELDS}, separators=(",", ":"))


def parse(s):
    s = s.strip()
    try:
        obj = json.loads(s)
    except Exception:
        a, b = s.find("{"), s.rfind("}")
        if a < 0 or b <= a:
            return None
        try:
            obj = json.loads(s[a:b + 1])
        except Exception:
            return None
    return obj if isinstance(obj, dict) else None


def score(preds, labels):
    """preds: list of raw model strings; labels: list of label dicts."""
    n = len(labels)
    valid = exact = 0
    field_ok = {k: 0 for k in FIELDS}
    for p, l in zip(preds, labels):
        o = parse(p)
        if o is None:
            continue
        if all(k in o for k in FIELDS):
            valid += 1
        ok = 0
        for k in FIELDS:
            if o.get(k) == l[k]:
                field_ok[k] += 1
                ok += 1
        exact += ok == len(FIELDS)
    return {"n": n, "json_valid": valid / n, "exact_match": exact / n,
            **{f"acc_{k}": field_ok[k] / n for k in FIELDS}}


def wilson(p, n, z=1.96):
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return c - h, c + h
