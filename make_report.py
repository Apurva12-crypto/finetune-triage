import json, glob
rows = [json.load(open(p)) for p in sorted(glob.glob("results/*.json"))]
print("| run | exact match (95% CI) | JSON valid | tok/s | peak GPU GB |\n|---|---|---|---|---|")
for r in rows:
    ci = r.get("exact_match_ci95")
    ci_s = f" ({ci[0]:.3f}-{ci[1]:.3f})" if ci else ""
    print(f"| {r['name']} | {r['exact_match']:.3f}{ci_s} | {r['json_valid']:.3f} | "
          f"{r.get('tokens_per_sec', float('nan')):.0f} | {r.get('peak_gpu_gb', float('nan')):.2f} |")
