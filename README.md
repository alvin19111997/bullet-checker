# Bullet Checker: a LoRA fine-tuned claim checker

A small open LLM (Qwen3-1.7B), fine-tuned with LoRA, that decides whether a resume bullet is **backed** by the resume text it cites. Built to replace the Groq claim checker in [JobFit AI](https://github.com/alvin19111997/jobfit-ai), and evaluated against it on accuracy, speed and cost.

> Status: in progress (step P0, setup).

## The task

| Input | Output |
|---|---|
| A resume bullet + the resume text it cites | `backed` or `not_backed` |

A wrong `backed` is the costly mistake (users copy those bullets), so precision of `backed` is the headline metric.

## Results

To be filled in after evaluation (P3 to P4).

| Checker | Precision (backed) | Recall (backed) | F1 | CPU latency / bullet | Cost / 1k bullets |
|---|---|---|---|---|---|
| Rules only | | | | | free |
| Groq gpt-oss-20b (JobFit today) | | | | | |
| Qwen3-1.7B zero-shot | | | | | free |
| Qwen3-0.6B + LoRA | | | | | free |
| **Qwen3-1.7B + LoRA** | | | | | free |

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
