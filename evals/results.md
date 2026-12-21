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
| Qwen3-1.7B + LoRA | running | | | | | |
| Groq gpt-oss-20b | pending (free tier: 100 requests/day) | | | | | |

Accuracy per error type, hard set:

| Checker | backed (none) | skills_list_only | unmentioned_tool | inflated_scope | invented_number | other |
|---|---|---|---|---|---|---|
| Rules | 81% | 6% | 89% | 88% | 92% | 0% |
| 0.6B + LoRA (run 2) | 74% | 100% | 100% | 88% | 92% | 100% |

## Template test set

| Checker | Accuracy | Precision (backed) | Recall (backed) |
|---|---|---|---|
| Rules | 95.2% | 90.9% | 95.2% |
| Qwen3-0.6B zero-shot | 33.3% | 33.3% | 100% |
| Qwen3-0.6B + LoRA | 100% | 100% | 100% |

## Notes

- Zero-shot 0.6B answered "backed" for every bullet (raw answers logged), so its scores equal the share of backed bullets.
- The two 0.6B LoRA runs used the same seed, but GPU kernels aren't fully deterministic: accuracy 86.5% vs 85.4%, precision 92.5% vs 94.6%. Treat differences of ±2 points as noise (n=96).
- Validation accuracy (generated data) was 99.9% while hard was ~86%: generated data is easier than hand-written text.
- Training: 5,911 pairs, 2 epochs, LoRA rank 16, 10.1M trainable parameters (1.7%), 16 minutes on one Kaggle T4.
- CPU latency was measured on Kaggle's 2-thread CPU, fp32, one bullet at a time.
