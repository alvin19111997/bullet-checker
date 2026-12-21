"""Turn data/hard/hard_set.py (hand-written resumes and bullets) into data/hard/test_hard.jsonl."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bullet_checker.schema import ErrorType, Label, Pair, Source, write_jsonl  # noqa: E402


def main() -> None:
    spec = importlib.util.spec_from_file_location("hard_set", ROOT / "data/hard/hard_set.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pairs = []
    for cv_id, bullets in module.BULLETS.items():
        for text, label, error in bullets:
            pid = "h_" + hashlib.sha1(f"{cv_id}|{text}".encode()).hexdigest()[:10]
            pairs.append(
                Pair(
                    id=pid,
                    cv_id=cv_id,
                    bullet=text,
                    evidence=module.RESUMES[cv_id],
                    label=Label(label),
                    error_type=ErrorType(error),
                    source=Source.SYNTHETIC,
                )
            )
    write_jsonl(pairs, ROOT / "data/hard/test_hard.jsonl")
    print(
        len(pairs),
        dict(Counter(p.label.value for p in pairs)),
        dict(Counter(p.error_type.value for p in pairs)),
    )


if __name__ == "__main__":
    main()
