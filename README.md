# Bullet Checker: a LoRA fine-tuned claim checker

A small open LLM (Qwen3-1.7B, also 0.6B), fine-tuned with LoRA, that decides whether a resume bullet is **backed** by the resume text it cites. Built to replace the Groq claim checker in [JobFit AI](https://github.com/alvin19111997/jobfit-ai), and evaluated against it on accuracy, speed and cost.

> Status: done. Trained, evaluated against rules, zero-shot and Groq, and running inside JobFit behind `CLAIM_CHECKER=local`.

**Honest headline:** fine-tuning lifts a 1.7B open model from 82% to 92% accuracy (precision 78% → 95%), but Groq's 20B model is still more accurate (99%). The local model's case is cost, privacy and no rate limits, not accuracy.

## The task

| Input | Output |
|---|---|
| A resume bullet + the resume text it cites | `backed` or `not_backed` |

A wrong `backed` is the costly mistake (users copy those bullets), so precision of `backed` is the headline metric.

## Results

On a hand-written **hard** test set (12 resumes, 96 bullets) that string rules can't solve:

| Checker | Accuracy | Precision (backed) | Recall (backed) | CPU ms / bullet | Cost / 1k bullets |
|---|---|---|---|---|---|
| Rules only | 68.8% | 64.4% | 80.9% | ~0 | free |
| Qwen3-0.6B zero-shot | 49.0% | 49.0% | 100% | – | free |
| Qwen3-0.6B + LoRA | 85.4% | 94.6% | 74.5% | 1,055 | free |
| Qwen3-1.7B zero-shot | 82.3% | 77.8% | 89.4% | – | free |
| **Qwen3-1.7B + LoRA** | **91.7%** | **95.3%** | **87.2%** | 3,180 | free |
| Groq gpt-oss-20b (JobFit today, 90/96 scored) | 98.9% | 97.8% | 100% | API, ~6.6 s | ~$0.06 |

Full tables, per-error-type accuracy and notes: [evals/results.md](evals/results.md).

## Project layout

```
data/        test/ (hand-labelled, frozen), train/ + val/ (generated), raw/ (not in git)
notebooks/   Kaggle training and evaluation notebooks
scripts/     data generation, splitting, evaluation
src/bullet_checker/   shared code (the Pair schema, prompts, metrics)
tests/       pytest
docs/        LEARNING_LOG.md
```

## Plan

| Step | What |
|---|---|
| P0 | Repo, schema, notebook shell |
| P1 | Test set: ~150 real pairs, labelled by hand |
| P2 | Training data: ~1,700 generated pairs, 100 spot-checked |
| P3 | Baselines: rules, Groq, zero-shot |
| P4 | LoRA training (0.6B, 1.7B; classification head vs label generation) |
| P5 | Plug into JobFit behind a config switch |
| P6 | Results, write-up |
