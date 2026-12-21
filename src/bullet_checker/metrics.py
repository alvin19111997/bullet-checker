"""Scores for a checker on labelled pairs.

'Positive' means backed: the costly mistake is calling a bad bullet backed, so precision
of backed comes first.
"""

from __future__ import annotations

from collections import defaultdict

from bullet_checker.schema import ErrorType, Label, Pair


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = min(len(s) - 1, max(0, round(q * (len(s) - 1))))
    return s[k]


def score(pairs: list[Pair], predicted: list[Label]) -> dict[str, float | dict[str, float]]:
    if len(pairs) != len(predicted):
        raise ValueError("pairs and predictions differ in length")
    tp = sum(p.label is Label.BACKED and y is Label.BACKED for p, y in zip(pairs, predicted, strict=True))
    fp = sum(p.label is Label.NOT_BACKED and y is Label.BACKED for p, y in zip(pairs, predicted, strict=True))
    fn = sum(p.label is Label.BACKED and y is Label.NOT_BACKED for p, y in zip(pairs, predicted, strict=True))
    correct = sum(p.label is y for p, y in zip(pairs, predicted, strict=True))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    per_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for p, y in zip(pairs, predicted, strict=True):
        key = (p.error_type or ErrorType.NONE).value
        per_type[key][0] += int(p.label is y)
        per_type[key][1] += 1
    return {
        "n": len(pairs),
        "precision_backed": precision,
        "recall_backed": recall,
        "f1_backed": f1,
        "accuracy": correct / len(pairs) if pairs else 0.0,
        "per_error_type": {k: c / n for k, (c, n) in sorted(per_type.items())},
    }
