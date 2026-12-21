# Learning log: Bullet Checker

## P0: setup (21 Dec 2026)

**What I built:** the repo layout, the `Pair` schema every step shares, JSONL read/write, 3 tests, and the Kaggle notebook shell.

**Why:**
- **One schema for every step.** The labelling sheet, the generator, training and evaluation all read and write the same `Pair`, so a field can't mean one thing in one step and another in the next.
- **`cv_id` on every pair.** It lets the split guarantee that no CV appears in both training and test, the same leakage rule as JobFit's matcher.
- **`error_type` on every pair.** It lets the evaluation report accuracy per kind of mistake, not just one number.
- **Training libraries only on Kaggle.** `requirements.txt` stays small for the laptop; `requirements-train.txt` adds PyTorch and PEFT for the GPU.

**Interview questions:**
1. Q: Why JSON Lines? A: One record per line: easy to append, stream and diff in git, and a broken line doesn't break the whole file.
2. Q: Why freeze the test set before training? A: If I look at test results while building the model, I start tuning to the test set, and the final number stops meaning anything.

**My notes:**

---

## P1: the hand-labelled test set

**What we built:** a script that drafts candidate bullets from real resume evidence, a labelling sheet, and a script that turns your labels into `data/test/test.jsonl`.

**Why this way:**
- Writing 150 bullets by hand is slow. An LLM drafts them, but a **human decides the label**. The LLM's intended label is hidden while you label, and only compared afterwards.
- Evidence comes from JobFit's **test split** only, so nothing in this test set was seen when JobFit's matcher was trained.
- Error types rotate (skills_list_only → inflated_scope → invented_number → unmentioned_tool), so each type appears about equally often and per-type accuracy means something.
- The evidence is wrapped in `<evidence>` tags and a closing tag inside it is removed, the same prompt-injection rule as JobFit.
- `llm.py`: JSON mode, Pydantic validation, one corrective retry. The client can be swapped for a fake, so tests never call Groq.

**Data flow:** resume text → `draft_candidates()` → `Candidate` (Pair + intended label) → `to_label.csv` → you label → `apply_labels()` → `test.jsonl`.

**Interview questions:**
1. Q: Why not trust the LLM's planted labels? A: Sometimes the "faithful" bullet adds a small unsupported detail, or the "error" turns out to be in the evidence. A test set is only as good as its labels, so a human checks each one.
2. Q: Why hide the intended label while labelling? A: Anchoring. If you see "backed" you tend to agree. Hiding it keeps the labels independent, and the agreement rate becomes a measure of how noisy the generated labels are.
3. Q: How do you stop leakage between test and train? A: Split by CV, not by bullet. A cv_id in the test set never appears in training data.

**My notes:**
