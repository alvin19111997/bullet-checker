"""P3: score baseline checkers on a split and write results/<split>_<checker>.json + evals/results.md.

python scripts/run_baselines.py --checkers rules groq --split test
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bullet_checker import llm  # noqa: E402
from bullet_checker.checkers import GroqChecker, RulesChecker, Verdict  # noqa: E402
from bullet_checker.metrics import percentile, score  # noqa: E402
from bullet_checker.schema import Label, read_jsonl  # noqa: E402

PRICE_IN = float(os.getenv("GROQ_PRICE_IN_PER_M", "0.075"))  # USD per 1M input tokens, gpt-oss-20b on Groq
PRICE_OUT = float(os.getenv("GROQ_PRICE_OUT_PER_M", "0.30"))


def run(checker, pairs) -> dict:
    llm.reset_usage()
    preds, lat, failed = [], [], 0
    for i, p in enumerate(pairs, 1):
        t0 = time.perf_counter()
        try:
            v = checker.check(p.bullet, p.evidence)
        except Exception as exc:  # count as "not backed": a checker that fails must not approve a bullet
            failed += 1
            print(f"  {p.id} failed: {exc}")
            v = Verdict(label=Label.NOT_BACKED)
        lat.append((time.perf_counter() - t0) * 1000)
        preds.append(v.label)
        print(f"{checker.name}: {i}/{len(pairs)}", end="\r")
    print()
    result = score(pairs, preds)
    tokens_in, tokens_out = llm.last_usage["prompt_tokens"], llm.last_usage["completion_tokens"]
    cost = (tokens_in * PRICE_IN + tokens_out * PRICE_OUT) / 1e6
    result.update(
        {
            "checker": checker.name,
            "latency_ms_mean": sum(lat) / len(lat),
            "latency_ms_p95": percentile(lat, 0.95),
            "cost_per_1k_usd": cost / len(pairs) * 1000,
            "failed_calls": failed,
            "predictions": {p.id: y.value for p, y in zip(pairs, preds, strict=True)},
        }
    )
    return result


def table(results: list[dict], split: str) -> str:
    rows = [
        f"### Baselines on {split} (n={results[0]['n']})",
        "",
        "| Checker | Precision (backed) | Recall (backed) | F1 | Accuracy | Mean ms | Cost / 1k bullets |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        rows.append(
            f"| {r['checker']} | {r['precision_backed']:.1%} | {r['recall_backed']:.1%} | "
            f"{r['f1_backed']:.1%} | {r['accuracy']:.1%} | {r['latency_ms_mean']:.0f} | "
            f"${r['cost_per_1k_usd']:.3f} |"
        )
    types = sorted({k for r in results for k in r["per_error_type"]})
    rows += [
        "",
        "Accuracy per error type:",
        "",
        "| Checker | " + " | ".join(types) + " |",
        "|---|" + "---|" * len(types),
    ]
    for r in results:
        rows.append(
            f"| {r['checker']} | " + " | ".join(f"{r['per_error_type'].get(t, 0):.0%}" for t in types) + " |"
        )
    return "\n".join(rows) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkers", nargs="+", default=["rules", "groq"], choices=["rules", "groq"])
    ap.add_argument("--split", default="test", choices=["test", "val"])
    args = ap.parse_args()

    path = ROOT / ("data/test/test.jsonl" if args.split == "test" else "data/train/val.jsonl")
    pairs = read_jsonl(path)
    makers = {"rules": RulesChecker, "groq": GroqChecker}
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)

    results = []
    for name in args.checkers:
        r = run(makers[name](), pairs)
        (out_dir / f"{args.split}_{name}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
        results.append(r)

    md = table(results, args.split)
    (ROOT / "evals").mkdir(exist_ok=True)
    (ROOT / f"evals/baselines_{args.split}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
