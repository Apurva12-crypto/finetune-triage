# Model card: Banking77 intent classifiers (benchmark artefacts, not a released model)

This repo compares three ways to map a customer banking query to one of 77 intents. No weights are published; the scripts reproduce every number.

## Models compared
| Model | Method | Params | Where |
|---|---|---|---|
| RoBERTa-base | full fine-tune, 5 epochs, lr 5e-5 | 125M | `real/encoder_baseline.py` |
| Qwen2.5-0.5B / 1.5B-Instruct | LoRA r=16, all linear layers, 2 epochs; the model generates the intent name | 0.5B / 1.5B (+ adapter) | `real/bank77.py` |
| TF-IDF + logistic regression | 1-2 grams, C=20 | n/a | `real/bank77.py baseline` |

## Data
`PolyAI/banking77` (public): 10,003 train / 3,080 test queries, 77 intents, 40 test queries per intent. English only, single bank domain, short messages. Train subsets and test shuffles are seeded so models see identical splits.

## Intended use
A reference for choosing between an encoder and a LoRA-tuned LLM for closed-set intent classification, and for reproducing the evaluation / serving-measurement method. Not intended for production use as-is.

## Results (full test set, mean of 3 seeds)
RoBERTa-base 93.95%, LoRA Qwen2.5-1.5B 92.9%, LoRA Qwen2.5-0.5B 92.4%, TF-IDF 89.4%. Per-seed values, intervals and latency/cost tables are in the README and `results_real/`.

## Known limitations
- One dataset, one language, one domain; results may not transfer to other intent sets, languages or noisy (e.g. speech-transcribed) text.
- Hyperparameters were fixed, not tuned, for every model, so the ranking carries that caveat; confidence intervals of the top models overlap slightly.
- Out-of-scope handling is weak: with max-softmax confidence at a threshold keeping 95% of in-scope traffic, about 56% of unseen-intent queries were still accepted (hard test: held-out intents are near neighbours). Do not rely on confidence alone to reject unknown requests.
- Some Banking77 labels are near-duplicates or arguably mislabeled, so the achievable ceiling is below 100%; most errors are between adjacent intents (see `results_real/confusion_lora_0.5B.md`).
- Latency/cost numbers come from one Kaggle T4, plain HuggingFace generate (and vLLM where stated), with an assumed GPU price; they are comparisons, not guarantees.
- The Docker image and the FastAPI service have not been load-tested against the real model.

## Ethical / privacy notes
Banking77 contains synthetic-style customer queries and no personal data to my knowledge; real deployments would need PII handling, human handoff for unknown intents, and monitoring for drift.
