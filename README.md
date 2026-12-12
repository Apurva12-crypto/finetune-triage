# Fine-tuning vs simpler baselines for intent classification (Banking77)

A measured comparison on real, public data (`PolyAI/banking77`, 77 intents): LoRA-tuned Qwen2.5 (0.5B and 1.5B), TF-IDF + logistic regression, and a fine-tuned RoBERTa-base, each over multiple seeds on the full 3,080-query test set, plus serving latency / cost measurements and a small FastAPI service.

**Headline (full training set, mean over 3 seeds):** RoBERTa-base 93.95% > LoRA Qwen2.5-1.5B 92.9% > LoRA Qwen2.5-0.5B 92.4% > TF-IDF 89.4%. A 125M-parameter encoder beat the LoRA-tuned LLMs on accuracy and was far faster per query, so for a closed set of intents the encoder is the better engineering choice. Details, caveats and all numbers below.

**Not done (stated plainly):** TensorRT-LLM / Triton serving, the Docker image has not been built, and the API has only been tested with a stub model.

## Repo map
- `real/bank77.py` LoRA fine-tuning + evaluation; `real/encoder_baseline.py` RoBERTa baseline; `real/latency_bench.py` serving benchmark
- `serve/` FastAPI service, Dockerfile, load test; `tests/` pytest suite; `make_confusion.py` confusion analysis
- `results_real/` raw per-run metrics and summaries (the numbers in this README come from these files)
- Older synthetic LoRA/QLoRA study: `train_qlora.py`, `evaluate.py`, `merge_lora.py`, `data/` (see the last section)

## Main result: Banking77 (real, public data)
Task: map a real customer banking query to one of 77 intents (`PolyAI/banking77`). The model generates the intent name; accuracy is exact match. Setup: LoRA r=16 on all linear layers, 2 epochs, fp16 autocast, free Kaggle T4. Script: `real/bank77.py`; per-run metrics: `results_real/*.json` and `summary.json`. Every LoRA configuration was run for multiple seeds, and the whole queue was executed twice in separate sessions with matching results.

| Model | Train queries | Test queries | Accuracy per seed | Mean |
|---|---|---|---|---|
| TF-IDF + logistic regression | 4,000 | 3,080 | 84.5% (CI 83.1-85.7) | 84.5% |
| TF-IDF + logistic regression | 10,003 (all) | 3,080 | 89.4% (CI 88.3-90.5) | 89.4% |
| LoRA Qwen2.5-0.5B | 4,000 | 1,000 | 87.3 / 89.0 / 89.1% | 88.5% |
| LoRA Qwen2.5-1.5B | 4,000 | 1,000 | 89.3 / 89.4 / 90.0% | 89.6% |
| **LoRA Qwen2.5-0.5B** | **10,003 (all)** | **3,080** | **92.8 / 92.3 / 92.1%** | **92.4%** |
| **LoRA Qwen2.5-1.5B** | **10,003 (all)** | **3,080** | **93.0 / 92.8 / 92.9%** | **92.9%** |
| **RoBERTa-base (125M, full fine-tune)** | **10,003 (all)** | **3,080** | **93.9 / 94.1 / 93.9%** | **93.95%** |

Reading it honestly:
- **A small fine-tuned encoder beats the LoRA-tuned LLMs on this task.** RoBERTa-base (3 seeds, all 93.9-94.1%, script `real/encoder_baseline.py`) scores about 1 point above LoRA 1.5B and 1.5 points above LoRA 0.5B on the same 3,080 test queries, trains in under 3 minutes, and answers a single query in about 9 ms versus 143 ms for the merged 0.5B LLM (see Serving). Confidence intervals overlap a little (each is about +/-0.9 points), so call it a clear practical edge rather than a proven gap. For closed-set intent classification, an encoder is the better engineering choice; the LLM route only makes sense if the same model must also handle open-ended generation.
- On the identical full test set, fine-tuned 0.5B (92.4% mean over 3 seeds, all seeds 92.1-92.8%) beats the strongest classical baseline (89.4%), with a seed spread of under 1 point. The 1.5B model scores 92.9% (3 seeds, 92.8-93.0%).
- 1.5B is only about 0.5 points above 0.5B on full data (92.9% vs 92.4%) and about 1 point at 4,000 queries; the confidence intervals overlap heavily, so a bigger model is at best slightly better here for roughly 2x the training time. More training data helped much more (88.5% to 92.4% for 0.5B).
- At 4,000 training queries the LoRA models (88.5-89.6%) are above TF-IDF at the same size (84.5%), but those LoRA runs use a 1,000-query subset of the test set, so treat that comparison as suggestive.
- Outputs were a valid intent name 99.3-99.9% of the time. A 0.5B run on the full data takes about 6 minutes of training on a T4; 1.5B about 12 minutes.

Failure analysis (`results_real/failure_examples.md`): errors concentrate on near-synonymous intents, for example `get_disposable_virtual_card` vs `getting_virtual_card`, `pending_transfer` vs `balance_not_updated_after_bank_transfer`, and `visa_or_mastercard` vs `supported_cards_and_currencies`. Several queries are ambiguous or arguably mislabeled, so the ceiling on this dataset is below 100%.

Full confusion analysis for LoRA 0.5B (221 errors on 3,080): `results_real/confusion_lora_0.5B.md`. The top confusions are all semantically adjacent intents (`transfer_timing` -> `balance_not_updated_after_bank_transfer`, `top_up_failed` -> `pending_top_up`, `card_payment_not_recognised` -> `compromised_card`). The heatmap PNG was generated on Kaggle but not copied back; `make_confusion.py` regenerates it from `preds/`.

## Out-of-scope, calibration and abstention (`real/oos_calibration.py`, `real/calib.py`)
Banking77 has no out-of-scope (OOS) class, so I held out 7 of the 77 intents (a different random 7 per seed) as "never seen" queries: train on the other 70 intents, test on 2,800 in-scope and 280 OOS queries. RoBERTa-base, 3 seeds. A 10% in-scope validation split fits temperature scaling and sets an abstention threshold that accepts 95% of validation queries; abstain below it.

| Metric (mean of 3 seeds) | Value |
|---|---|
| In-scope accuracy (70 intents) | 94.2% |
| ECE before / after temperature scaling | 0.019 / 0.018 |
| AUROC, in-scope vs OOS (max-softmax confidence) | 0.85 |
| In-scope queries accepted at the threshold | 95.4% |
| Accuracy on accepted in-scope queries | 96.5% |
| OOS queries correctly rejected | 43.8% |
| OOS queries wrongly accepted | 56.2% |
| In-scope accuracy at 90% / 80% / 70% coverage | 97.8% / 98.7% / 99.1% |

What it shows: (1) the encoder is already well calibrated (ECE about 0.02; the fitted temperature is 1.0-1.05, so scaling barely helps). (2) Confidence-based abstention works for ordinary errors: accuracy rises from 94.2% to 97.8% when the 10% least-confident in-scope queries are deferred, and to 99.1% at 70% coverage. (3) It does **not** work well for unseen intents: at a threshold that keeps 95% of in-scope traffic, more than half (about 56%) of OOS queries are still accepted. These held-out intents are close neighbours of the trained ones (for example, other card or transfer topics), which makes this a hard test, but it means max-softmax confidence alone is not enough to reject unknown requests in production; a dedicated OOS method or a human-handoff path would be needed. Per-seed numbers: `results_real/oos_summary.json`.

## Serving: latency, throughput, cost (`real/latency_bench.py`)
Merged/quantized variants of the LoRA 0.5B model on one Kaggle T4, plain HF `generate` (max 14 new tokens), accuracy on a 500-query subset, latency over 150 single queries, throughput at batch 32. Cost assumes a T4 at $0.35/hr (my assumption, not a measured bill).

| Variant | Acc (500) | p50 / p95 latency | Throughput (b=32) | USD per 1k queries | GPU mem |
|---|---|---|---|---|---|
| PEFT adapter, unmerged fp16 | 92.8% | 270 / 565 ms | 44 qps | 0.0022 | 1.34 GB |
| **Merged fp16** | **92.8%** | **143 / 293 ms** | **84 qps** | **0.0012** | 1.20 GB |
| Merged INT8 (bitsandbytes) | 92.8% | 562 / 1179 ms | 24 qps | 0.0041 | 0.87 GB |
| Merged NF4 4-bit | 91.2% | 184 / 394 ms | 75 qps | 0.0013 | 0.67 GB |

Takeaways: merging the adapter roughly halves latency; on this small model quantization saves memory but not time (bitsandbytes INT8 is slower than fp16, and NF4 costs 1.6 accuracy points). The comparison point is RoBERTa-base at about 9 ms p50 for one query (measured on seeds 0 and 1). No batch throughput was measured for RoBERTa, so no cost-per-query is claimed for it. **vLLM (measured, same T4, same merged fp16 0.5B model, 500-query subset, greedy, 14 max new tokens):** p50 41.6 ms / p95 66.8 ms for a single query and 603 queries/s in offline batch, versus 143.4 ms and 84.2 qps with HF generate: about 3.4x lower latency and 7x higher throughput. Caveat: vLLM scored 94.2% on its 500 queries versus 92.8% for the HF runs on what should be the same subset. I have not explained the 1.4-point gap (possible causes: different test-subset construction in the two scripts, or numerical differences), so treat the vLLM accuracy as unverified and the full-test-set figure (92.4% mean) as the reported one. Latency/throughput are unaffected by this. TensorRT-LLM was not run.

## API (`serve/`)
`serve/app.py` is a FastAPI service (`/classify`, `/health`) with dynamic micro-batching (max batch 16, 8 ms wait), `serve/Dockerfile`, and `serve/loadtest.py`. Tested with a stub backend (`tests/test_api.py`, 3 tests, 8 tests in the repo pass). The Docker image has not been built and the service has not been load-tested against the real model.

Limits: the OOS study uses held-out in-domain intents rather than genuinely off-topic text; fixed hyperparameters with no tuning for any model or the baseline; one dataset; encoder baseline not tuned either; latency measured with unoptimised HF generate on a single GPU type.

## Secondary: controlled synthetic benchmark

### Design (synthetic study)
- **Synthetic data, template-held-out split.** Test tickets use templates and priority cue phrases never seen in
  training (2 of 10 templates per category, 2 of 5 cues per level), so the score measures generalisation to new
  wording. Labels are deterministic functions of the visible text. Synthetic only: this says nothing about real tickets.
- **Metrics:** JSON validity, exact match on all four fields, per-field accuracy, Wilson 95% CI, tokens/sec, peak GPU memory.
- **Tests:** `pytest tests` checks no train/test template or cue overlap, label rules, metric correctness.

### Run (synthetic study)
Open `run_colab.ipynb` on a free T4, or: `python data/make_data.py data`, then `train_qlora.py`, `evaluate.py`,
`merge_lora.py`, `bench_vllm.py`, `make_report.py`.


A templated support-ticket task used to study LoRA vs QLoRA and quantization under a strict held-out-template split. Synthetic data, so use it for method comparison only, not as evidence of real-world accuracy.

### Synthetic results
Held-out test set: 500 tickets whose templates and priority cue phrases never appear in training. Qwen2.5-0.5B-Instruct, r=16, one run (single seed), free Kaggle T4. Raw output for every run is in `results/*.json`.

| Run | Exact match (95% Wilson CI) | JSON valid | tok/s | Peak GPU GB |
|---|---|---|---|---|
| 1. Base, no fine-tuning | 0.000 (0.000-0.008) | 0.998 | 428 | 1.13 |
| 2. QLoRA (NF4) | 0.578 (0.534-0.621) | 1.000 | 253 | 1.20 |
| 3. LoRA (fp16) | **0.676 (0.634-0.716)** | 1.000 | 260 | 1.20 |
| 4. QLoRA adapter on 8-bit base | 0.574 (0.530-0.617) | 0.994 | 137 | 0.84 |
| 5. QLoRA adapter on 4-bit base | 0.570 (0.526-0.613) | 1.000 | 210 | 0.69 |

Per-field accuracy: QLoRA category 0.912 / priority 0.690 / product 0.998 / needs_human 0.846; LoRA category 0.912 / priority 0.760 / product 1.000 / needs_human 0.892.

What the numbers say:
- Fine-tuning takes exact match from 0 to 0.58-0.68; the base model already writes valid JSON but gets the labels wrong.
- Plain LoRA scored higher than QLoRA here (CIs barely separate). One seed only, so treat the gap as indicative, not established.
- Running the QLoRA adapter on an 8-bit or 4-bit base cost about 1 point of exact match (inside the CI) and cut peak GPU memory from 1.20 to 0.69 GB at 4-bit.

## Limits
- Priority is the weak field (0.69-0.76): test tickets use cue phrases never seen in training, so the model must generalise wording rather than recall it.
- Single seed unless stated; 0.5B model; synthetic tickets with templated language, so results do not transfer to real support data.
- TensorRT-LLM / Triton were not benchmarked; vLLM was (see Serving), with an unexplained 1.4-point accuracy gap on its 500-query subset versus the HF runs.
- 8-bit/4-bit rows measure the QLoRA adapter applied to a quantized base, not a post-training quantization of the merged model.
