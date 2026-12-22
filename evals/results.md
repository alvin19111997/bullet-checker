# Results

Two frozen test sets, never used for training or model selection:

- **test** (n=126): bullets on JobFit's template resumes. Easy: one resume format.
- **hard** (n=96, 12 hand-written resumes in varied formats): bullets that reword or compute facts, or quietly change their meaning. This is the headline set.

"Backed" is the positive class; precision of backed comes first (a wrong "backed" puts an untrue claim on a resume).

## Hard set (headline)

| Checker | Accuracy | Precision (backed) | Recall (backed) | F1 | GPU ms / bullet | CPU ms / bullet |
|---|---|---|---|---|---|---|
| Rules (no model) | 68.8% | 64.4% | 80.9% | 71.7% | – | ~0 |
| Qwen3-0.6B zero-shot | 49.0% | 49.0% | 100% | 65.7% | 153 | – |
| Qwen3-0.6B + LoRA (run 1) | 86.5% | 92.5% | 78.7% | 85.1% | 119 | – |
| **Qwen3-0.6B + LoRA (run 2, saved)** | **85.4%** | **94.6%** | 74.5% | 83.3% | 117 | 1,055 (2 threads) |
| Qwen3-1.7B zero-shot | 82.3% | 77.8% | 89.4% | 83.2% | 220 | – |
| **Qwen3-1.7B + LoRA** | **91.7%** | **95.3%** | **87.2%** | **91.1%** | 114 | 3,180 (2 threads) |
| Groq gpt-oss-20b (90 of 96 scored) | 98.9% | 97.8% | 100% | 98.9% | ~6,600 (API, median) | – |

Accuracy per error type, hard set:

| Checker | backed (none) | skills_list_only | unmentioned_tool | inflated_scope | invented_number | other |
|---|---|---|---|---|---|---|
| Rules | 81% | 6% | 89% | 88% | 92% | 0% |
| 0.6B + LoRA (run 2) | 74% | 100% | 100% | 88% | 92% | 100% |
| 1.7B + LoRA | 87% | 100% | 100% | 100% | 85% | 100% |
| Groq gpt-oss-20b (90 of 96) | 100% | 100% | 100% | 100% | 92% | 100% |

## Template test set

| Checker | Accuracy | Precision (backed) | Recall (backed) |
|---|---|---|---|
| Rules | 95.2% | 90.9% | 95.2% |
| Qwen3-0.6B zero-shot | 33.3% | 33.3% | 100% |
| Qwen3-0.6B + LoRA | 100% | 100% | 100% |
| Qwen3-1.7B zero-shot | 42.1% | 36.5% | 100% |
| Qwen3-1.7B + LoRA | 100% | 100% | 100% |

## Notes

- **Groq gpt-oss-20b is the most accurate checker** (98.9% on the 90 hard bullets scored so far; its only miss was "8%" written for an 8-percentage-point rise). The fine-tuned 1.7B is 7 points behind on accuracy and 2.5 behind on precision. What the local model offers instead: no API cost, no rate limit (the free tier stopped this evaluation twice at 100 requests a day), the resume never leaves the machine, and ~114 ms per bullet on a GPU vs ~6.6 s through the API.

- Zero-shot 0.6B answered "backed" for every bullet (raw answers logged), so its scores equal the share of backed bullets.
- The two 0.6B LoRA runs used the same seed, but GPU kernels aren't fully deterministic: accuracy 86.5% vs 85.4%, precision 92.5% vs 94.6%. Treat differences of ±2 points as noise (n=96).
- Validation accuracy (generated data) was 99.9% while hard was ~86%: generated data is easier than hand-written text.
- Zero-shot 1.7B is far better than 0.6B on the hard set (82.3% vs 49.0%) but poor on the template set (42.1%): it calls most template bullets backed. Fine-tuning fixes both.
- 1.7B vs 0.6B after LoRA: +6 points accuracy and +13 points recall on the hard set at the same precision, but about 3x slower on CPU (3.2 s vs 1.1 s per bullet) and 2x longer to train (31 vs 16 minutes).
- Training: 5,911 pairs, 2 epochs, LoRA rank 16, 10.1M trainable parameters (1.7%), 16 minutes on one Kaggle T4.
- CPU latency was measured on Kaggle's 2-thread CPU, fp32, one bullet at a time.
