"""LoRA / QLoRA fine-tune. Examples:
  python train_qlora.py --mode qlora --out runs/qlora
  python train_qlora.py --mode lora  --out runs/lora
"""
import argparse, json, torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          Trainer, TrainingArguments)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from metrics import prompt, target

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
ap.add_argument("--mode", choices=["lora", "qlora"], default="qlora")
ap.add_argument("--train", default="data/train.jsonl")
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--r", type=int, default=16)
ap.add_argument("--max_rows", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
tok.padding_side = "right"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
dtype = torch.bfloat16 if use_bf16 else torch.float16

kw = {"torch_dtype": dtype}
if a.mode == "qlora":
    kw["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype)
model = AutoModelForCausalLM.from_pretrained(a.model, device_map={"": 0}, **kw)
if a.mode == "qlora":
    model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, LoraConfig(
    r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()


def encode(row):
    msgs = prompt(row["text"])
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    t = target(row["label"]) + tok.eos_token
    pi = tok(p, add_special_tokens=False)["input_ids"]
    ti = tok(t, add_special_tokens=False)["input_ids"]
    return {"input_ids": pi + ti, "labels": [-100] * len(pi) + ti}


rows = [json.loads(l) for l in open(a.train)]
if a.max_rows:
    rows = rows[:a.max_rows]
ds = [encode(r) for r in rows]


def collate(b):
    m = max(len(x["input_ids"]) for x in b)
    ids = torch.full((len(b), m), tok.pad_token_id)
    lab = torch.full((len(b), m), -100)
    att = torch.zeros((len(b), m), dtype=torch.long)
    for i, x in enumerate(b):
        n = len(x["input_ids"])
        ids[i, :n] = torch.tensor(x["input_ids"]); lab[i, :n] = torch.tensor(x["labels"]); att[i, :n] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


args = TrainingArguments(
    output_dir=a.out, per_device_train_batch_size=16, gradient_accumulation_steps=1,
    num_train_epochs=a.epochs, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=0.05,
    logging_steps=10, save_strategy="no", report_to=[], seed=a.seed,
    bf16=use_bf16, fp16=not use_bf16, gradient_checkpointing=False, remove_unused_columns=False,
    optim="paged_adamw_8bit" if a.mode == "qlora" else "adamw_torch")
tr = Trainer(model=model, args=args, train_dataset=ds, data_collator=collate)
res = tr.train()
model.save_pretrained(a.out)
tok.save_pretrained(a.out)
json.dump({"mode": a.mode, "base": a.model, "epochs": a.epochs, "lr": a.lr, "r": a.r,
           "train_loss": res.training_loss, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
           "train_seconds": res.metrics.get("train_runtime")}, open(f"{a.out}/train_info.json", "w"), indent=1)
print("saved", a.out)
