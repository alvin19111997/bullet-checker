"""P1 step 2: turn the labelled sheet into the frozen test set.

    python scripts/import_labels.py data/test/to_label.csv

Writes data/test/test.jsonl and prints how often your label agreed with the intended one.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bullet_checker.candidates import Candidate  # noqa: E402
from bullet_checker.labels import apply_labels  # noqa: E402
from bullet_checker.schema import write_jsonl  # noqa: E402


def main() -> None:
    sheet = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/test/to_label.csv"
    rows = pd.read_csv(sheet, dtype=str, keep_default_na=False, encoding="utf-8-sig").to_dict("records")
    raw = ROOT / "data/raw/test_candidates.jsonl"
    cands = [
        Candidate.model_validate_json(line)
        for line in raw.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pairs, report = apply_labels(rows, cands)
    write_jsonl(pairs, ROOT / "data/test/test.jsonl")
    print(report)


if __name__ == "__main__":
    main()
