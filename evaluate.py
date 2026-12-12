"""Evaluate base or adapter models on the held-out test set. Examples:
  python evaluate.py --name base
  python evaluate.py --name qlora --adapter runs/qlora
  python evaluate.py --name qlora_8bit --adapter runs/qlora --quant 8bit
"""
import argparse, json, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from metrics import prompt, score, wilson

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
ap.add_argument("--adapter")
ap.add_argument("--quant", choices=["none", "8bit", "4bit"], default="none")
ap.add_argument("--test", default="data/test.jsonl")
ap.add_argument("--name", required=True)
ap.add_argument("--bs", type=int, default=32)
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
kw = {"torch_dtype": dt}
if a.quant == "8bit":
    kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
elif a.quant == "4bit":
    kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_compute_dtype=dt)
model = AutoModelForCausalLM.from_pretrained(a.model, device_map={"": 0}, **kw)
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter)
model.eval()
rows = [json.loads(l) for l in open(a.test)]
texts = [tok.apply_chat_template(prompt(r["text"]), tokenize=False, add_generation_prompt=True) for r in rows]
torch.cuda.reset_peak_memory_stats()
outs, gen_tokens, t0 = [], 0, time.time()
for i in range(0, len(texts), a.bs):
    enc = tok(texts[i:i + a.bs], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
    g = g[:, enc["input_ids"].shape[1]:]
    gen_tokens += int((g != tok.pad_token_id).sum())
    outs += tok.batch_decode(g, skip_special_tokens=True)
dt_s = time.time() - t0
s = score(outs, [r["label"] for r in rows])
lo, hi = wilson(s["exact_match"], s["n"])
s.update({"name": a.name, "exact_match_ci95": [lo, hi], "seconds": dt_s,
          "tokens_per_sec": gen_tokens / dt_s, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
          "quant": a.quant, "adapter": a.adapter, "sample_outputs": outs[:5]})
json.dump(s, open(f"results/{a.name}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in s.items() if k != "sample_outputs"}, indent=1))
