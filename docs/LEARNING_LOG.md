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

---

## P1 (finished) and P2: test set frozen, training data generated

**What we built:**
- `data/test/test.jsonl`: 126 frozen test pairs (42 backed, 84 not backed). Labelled by Claude, with a reason per row in `labelled_by_claude.csv`.
- `src/bullet_checker/generate.py` + `scripts/make_train_data.py`: a rule-based generator that writes 1,483 train and 289 val pairs from JobFit's train and val resumes, plus `data/DATA_REPORT.md`.

**Why a rule-based generator (not an LLM):**
- The label is known *by construction*: a backed bullet only uses a duty from the resume; a skills_list_only bullet adds a tool that is only in the skills list; and so on. No labelling noise, free, and reproducible from one seed.
- skills_list_only and unmentioned_tool use the **same template** ("... using X"). The only difference is whether X is in the skills list or nowhere in the resume, so the model has to read the evidence instead of learning that "using" means not backed.
- An extra "other" error (right duty, wrong company) teaches the model to check names too.

**Leakage check:** the script refuses to write files if any cv_id appears in two splits. Train and val come from JobFit's train and val resumes; the test set comes from JobFit's test resumes.

**Known limitation (say this in interviews):** train bullets are template-written, while test bullets are written more naturally. That gap is on purpose: it checks whether the model learned the *task* rather than the templates. If the fine-tuned model does well on val but poorly on test, that gap is the reason, and the fix is more varied training bullets (LLM paraphrases).

**Data flow:** resume text → `parse_resume()` (role, years, companies, duties, skills) → `pairs_for()` → `Pair` with label and error type → `train.jsonl` / `val.jsonl`.

**Interview questions:**
1. Q: Why generate training data with rules? A: Labels are correct by construction, it's free, and it's reproducible. The trade-off is less variety, which the natural-language test set measures.
2. Q: How did you stop the model learning shortcuts? A: Same template for backed-looking and not-backed tool claims, so only the evidence tells them apart; a wrong-company error; and both backed and invented "years of experience" bullets.
3. Q: How did you split the data? A: By CV, not by bullet, using JobFit's existing train/val/test split, with a script check that fails on any overlap.

**Bugs hit:** "a Investment Analyst" → added a/an; random tools like "ML models using Figma" were too easy → domain tool lists per role; ruff E501 on the duty table → stored as (base, past) tuples so the formatter can wrap them.

---

## P3 (part 1): baselines

**What we built:** `checkers.py` (a rules checker with no model, and a Groq LLM checker like JobFit's), `metrics.py` (precision/recall/F1 of "backed", accuracy, per-error-type accuracy, latency, cost), and `scripts/run_baselines.py`.

**Rules checker:** flags (1) numbers not in the evidence, (2) a company after "at" that isn't in the evidence, (3) leadership words (led, head, company-wide...) not in the work history, (4) tool names that are only in the skills list or nowhere at all.

**Finding (important, and honest):** the rules checker scores **95% accuracy and 91% precision on the test set** (96% on val). The JobFit resumes all follow one template ("Previously at X and Y, where I helped to... Core skills include..."), so simple string checks almost solve the task. Its few misses are telling: "Led full-cycle recruiting" (true, the duty starts with "lead") was flagged as inflated, and "Built email marketing automation flows" (no tool name, but invented work) passed.

**What this means:** on template resumes a fine-tuned model can't show much over rules. The project needs a **hard test set**: natural, varied resumes, with bullets that reword facts (where rules wrongly fail) or invent work without naming a tool (where rules wrongly pass). That is the next step.

**Interview questions:**
1. Q: Why build a no-model baseline first? A: To know whether a model is needed at all. Here rules got 95% on the easy set, which showed the easy set was too easy.
2. Q: Why is precision of "backed" the main metric? A: A false "backed" puts an untrue claim on someone's resume. A false "not backed" only costs them a bullet.
3. Q: What did the rules baseline miss? A: Paraphrase and meaning: true rewordings that share a leadership word, and invented work with no named tool or number.

**Bug hit (P3):** Groq's free tier allows only **100 requests per day** for gpt-oss-20b. The first run hit the limit after ~100 bullets and the 26 failures were counted as "not backed", which made Groq look worse than it is (87.3%, not a real number). Fix: answers are cached in `results/cache_*.json`, the run stops at the first 429, failed pairs are left out of the score (marked "incomplete"), and re-running the same command only calls Groq for the missing pairs.

---

## P3 (part 2): the hard test set

**What we built:** `data/hard/hard_set.py`, 12 hand-written resumes in different formats (bullets with •, -, », *; "Skills:", "Tools I know:"; dates, numbers, contract roles), and 96 bullets (47 backed, 49 not), turned into `data/hard/test_hard.jsonl` by `scripts/build_hard_set.py`. `run_baselines.py --split hard` scores it.

**What makes it hard:**
- Backed bullets that **reword** or **compute** facts: "cut forecast error by a third" (MAPE 8.1% → 5.4%), "+162%" (8,000 → 21,000), "8 percentage points" (58% → 66%).
- Not-backed bullets that **change meaning** without new names: "revenue" instead of "basket size", "deployed to production" when it was only a prototype, "8%" when it was 8 points.
- Real leadership that *is* in the evidence ("Led incident reviews"), next to invented leadership.

**Result:** the rules checker falls from **95% to 69% accuracy** and from **91% to 64% precision**. It gets 6% on skills_list_only (it can't tell a "Skills:" line from "Tools I know:") and 0% on "other" (meaning changes).

**What this means:** the hard set is now the main test. The template training data probably won't be enough to learn this, so the next step is more varied training data.

**Interview question:** Q: How did you know your first test set was too easy? A: A no-model rules baseline got 95% on it. I built a second set designed to break string matching, and the same rules dropped to 69%. That gap is the room the model has to earn.

---

## P2b: varied training data

**What we built:** `src/bullet_checker/varied.py`, a second generator. It writes 400 train resumes (4,428 pairs) and 60 val resumes (661 pairs) with varied layouts, bullet marks and skills headers ("Skills:", "Tools I know:", "Tech stack:", ...). Bullets restate facts truthfully (paraphrases, a computed % change, percentage points), or break them: a changed number, "8%" written for "8 percentage points", the wrong metric ("data-transfer spend" for "cloud spend"), the wrong stage ("now gating every release" for "still in pilot"), inflated roles over "Supported the team that...", a skills-list tool, or a tool that's nowhere in the resume.

**A leakage bug I caught myself:** the first version of the varied scenarios copied the hard test set's situations (course player, email list, checkout flow...), because I wrote them right after the hard set. Training on them would have inflated the hard-set score. I rewrote all 21 scenarios with different situations, and `make_train_data.py` now refuses to run if any training bullet copies a hard-set bullet.

**Check:** rules score 70% on val_varied and 69% on the hard set, so val_varied is a fair stand-in for the hard set when choosing the best epoch, and the hard set stays untouched until the end.

**Interview question:** Q: How did you guard against test leakage with synthetic data? A: Split by resume id, keep the hard set's scenarios out of the generator, fail the build if any training bullet copies a test bullet, and pick checkpoints on validation only.
