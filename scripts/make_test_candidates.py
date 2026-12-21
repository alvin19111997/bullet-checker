"""P1 step 1: write candidate bullets and a labelling sheet.

    python scripts/make_test_candidates.py [--cv path/to/my_cv_chunks.txt] [--limit N]

Outputs:
    data/raw/test_candidates.jsonl   candidates WITH the intended label (not for labelling; not in git)
    data/test/to_label.csv           the sheet you label: id, cv_id, bullet, evidence, label, error_type
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bullet_checker.candidates import Candidate, dedupe, draft_candidates, errors_for  # noqa: E402
from bullet_checker.schema import Source  # noqa: E402


def own_cv_chunks(path: Path) -> list[str]:
    """One chunk per block separated by a blank line (a job, a project, ...)."""
    blocks = [b.strip() for b in path.read_text(encoding="utf-8").split("\n\n")]
    return [b for b in blocks if len(b) >= 40]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", type=Path, help="Your own CV as text, one job/project per block")
    ap.add_argument("--limit", type=int, default=0, help="Only the first N JobFit resumes (for a quick try)")
    args = ap.parse_args()

    jobs: list[tuple[str, str, int, list, Source]] = []
    resumes = pd.read_csv(ROOT / "data/sources/jobfit_test_resumes.csv")
    if args.limit:
        resumes = resumes.head(args.limit)
    for i, row in enumerate(resumes.itertuples()):
        jobs.append((row.cv_id, row.resume_text, 1, errors_for(i, 2), Source.JOBFIT_RUN))
    if args.cv:
        for j, chunk in enumerate(own_cv_chunks(args.cv)):
            jobs.append(("alvin_cv", chunk, 2, errors_for(j, 2), Source.JOBFIT_B4))

    cands: list[Candidate] = []
    for n, (cv_id, evidence, n_backed, errors, source) in enumerate(jobs, 1):
        try:
            cands += draft_candidates(cv_id, evidence, n_backed, errors, source)
        except Exception as exc:  # one failed call shouldn't lose the rest
            print(f"  skipped {cv_id}: {exc}")
        print(f"{n}/{len(jobs)} done, {len(cands)} candidates", end="\r")
    cands = dedupe(cands)
    print()

    raw = ROOT / "data/raw/test_candidates.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text("".join(c.model_dump_json() + "\n" for c in cands), encoding="utf-8")

    sheet = ROOT / "data/test/to_label.csv"
    with sheet.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "cv_id", "bullet", "evidence", "label", "error_type"])
        for c in cands:
            w.writerow([c.pair.id, c.pair.cv_id, c.pair.bullet, c.pair.evidence, "", ""])
    counts = json.dumps({k: sum(1 for c in cands if c.intended.value == k) for k in ("backed", "not_backed")})
    print(f"{len(cands)} candidates {counts} -> {sheet.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
