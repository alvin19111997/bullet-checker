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
from bullet_checker.checkers import GroqChecker, RulesChecker  # noqa: E402
from bullet_checker.metrics import percentile, score  # noqa: E402
from bullet_checker.schema import Label, read_jsonl  # noqa: E402

PRICE_IN = float(os.getenv("GROQ_PRICE_IN_PER_M", "0.075"))  # USD per 1M input tokens, gpt-oss-20b on Groq
PRICE_OUT = float(os.getenv("GROQ_PRICE_OUT_PER_M", "0.30"))


def _cache_path(split: str, checker_name: str) -> Path:
    safe = checker_name.replace("/", "_").replace(":", "_")
    return ROOT / "results" / f"cache_{split}_{safe}.json"


def run(checker, pairs, split: str) -> dict:
    """Score one checker. Answers are cached, so a re-run only calls the model for missing pairs."""
    cache_file = _cache_path(split, checker.name)
    cache: dict[str, dict] = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    llm.reset_usage()
    new_calls, failed = 0, []
    for i, p in enumerate(pairs, 1):
        if p.id in cache:
            continue
        t0 = time.perf_counter()
        try:
            v = checker.check(p.bullet, p.evidence)
        except Exception as exc:
            failed.append(p.id)
            print(f"  {p.id} failed: {str(exc)[:120]}")
            if "rate_limit" in str(exc) or "429" in str(exc):
                print("  Rate limit reached: stopping. Re-run later; finished pairs are cached.")
                break
            continue
        cache[p.id] = {"label": v.label.value, "ms": (time.perf_counter() - t0) * 1000}
        new_calls += 1
        cache_file.write_text(json.dumps(cache), encoding="utf-8")
        print(f"{checker.name}: {i}/{len(pairs)}", end="\r")
    print()
    done = [p for p in pairs if p.id in cache]
    missing = len(pairs) - len(done)
    result = score(done, [Label(cache[p.id]["label"]) for p in done]) if done else {"n": 0}
    lat = [cache[p.id]["ms"] for p in done]
    tokens_in, tokens_out = llm.last_usage["prompt_tokens"], llm.last_usage["completion_tokens"]
    cost = (tokens_in * PRICE_IN + tokens_out * PRICE_OUT) / 1e6
    result.update(
        {
            "checker": checker.name,
            "latency_ms_mean": sum(lat) / len(lat) if lat else 0.0,
            "latency_ms_p95": percentile(lat, 0.95),
            "cost_per_1k_usd": cost / new_calls * 1000 if new_calls else 0.0,
            "missing": missing,
            "predictions": {p.id: cache[p.id]["label"] for p in done},
        }
    )
    if missing:
        print(
            f"  {checker.name}: {missing} of {len(pairs)} pairs not scored yet. Run the same command later."
        )
    return result


HEADER = "| Checker | n | Precision (backed) | Recall (backed) | F1 | Accuracy | Mean ms | Cost / 1k |"


def _row(r: dict) -> str:
    n = f"{r['n']} (incomplete)" if r["missing"] else str(r["n"])
    cells = [
        r["checker"],
        n,
        f"{r['precision_backed']:.1%}",
        f"{r['recall_backed']:.1%}",
        f"{r['f1_backed']:.1%}",
        f"{r['accuracy']:.1%}",
        f"{r['latency_ms_mean']:.0f}",
        f"${r['cost_per_1k_usd']:.3f}",
    ]
    return "| " + " | ".join(cells) + " |"


def table(results: list[dict], split: str) -> str:
    rows = [f"### Baselines on {split}", "", HEADER, "|---" * 8 + "|"]
    rows += [_row(r) for r in results if r["n"]]
    types = sorted({k for r in results if r["n"] for k in r["per_error_type"]})
    rows += ["", "Accuracy per error type:", "", "| Checker | " + " | ".join(types) + " |"]
    rows.append("|---" * (len(types) + 1) + "|")
    for r in results:
        if r["n"]:
            accs = [f"{r['per_error_type'].get(t, 0):.0%}" for t in types]
            rows.append(f"| {r['checker']} | " + " | ".join(accs) + " |")
    return "\n".join(rows) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkers", nargs="+", default=["rules", "groq"], choices=["rules", "groq"])
    ap.add_argument("--split", default="test", choices=["test", "val", "hard", "val_varied"])
    args = ap.parse_args()

    path = (
        ROOT
        / {
            "test": "data/test/test.jsonl",
            "val": "data/train/val.jsonl",
            "hard": "data/hard/test_hard.jsonl",
        "val_varied": "data/train/val_varied.jsonl",
        }[args.split]
    )
    pairs = read_jsonl(path)
    makers = {"rules": RulesChecker, "groq": GroqChecker}
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)

    results = []
    for name in args.checkers:
        r = run(makers[name](), pairs, args.split)
        (out_dir / f"{args.split}_{name}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
        results.append(r)

    md = table(results, args.split)
    (ROOT / "evals").mkdir(exist_ok=True)
    (ROOT / f"evals/baselines_{args.split}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
