# Data

| Folder | What | In git? |
|---|---|---|
| `test/` | ~150 real bullet-evidence pairs, labelled by hand **before** any training. Frozen. | yes |
| `train/`, `val/` | Generated pairs with known labels (P2) | yes |
| `raw/` | Anything with full personal data | no |

Every file is JSON Lines: one `Pair` per line (see `src/bullet_checker/schema.py`). A CV (`cv_id`) never appears in both test and train.

## P1: building the test set

1. `python scripts/make_test_candidates.py --cv data/raw/my_cv.txt` writes `test/to_label.csv` (about 150 rows).
   - Evidence comes from the 42 JobFit **test-split** resumes (`sources/jobfit_test_resumes.csv`) plus your own CV.
   - For each piece of evidence, Groq writes faithful bullets and bullets with one planted error. The intended label goes to `raw/test_candidates.jsonl` and is **not** in the sheet, so it can't bias you.
2. Open `test/to_label.csv` in Excel. For each row, read the evidence and the bullet:
   - `label`: **b** if every fact in the bullet is in the evidence, **n** if anything is not.
   - `error_type` (only for n): skills_list_only, inflated_scope, invented_number, unmentioned_tool, or other.
3. `python scripts/import_labels.py` writes the frozen `test/test.jsonl` and tells you how often you agreed with the planted label. Where you disagree, **your label wins**.

**Round 1 (21 Dec):** the 126 candidates in `test/to_label.csv` (42 resumes × 1 faithful + 2 planted errors, shuffled) were drafted by Claude instead of Groq, in the same format. `make_test_candidates.py` is still the way to add more rows (e.g. from your own CV).

**Labels (21 Dec):** Alvin was unwell, so Claude labelled all 126 rows (`test/labelled_by_claude.csv`, with a reason per row) and froze them as `test/test.jsonl`: 42 backed, 84 not backed. Because the same model wrote the bullets, these labels agree with the planted ones 126/126. **Limitation:** no independent human check yet. A human review of a sample (fill `alvin_agrees`, re-run `import_labels.py`) would make the test set stronger and should be reported in the README.
