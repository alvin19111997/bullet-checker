"""Reading the human labels back from the sheet."""

from __future__ import annotations

from bullet_checker.candidates import Candidate
from bullet_checker.schema import ErrorType, Label, Pair

LABEL_WORDS = {"b": Label.BACKED, "backed": Label.BACKED, "y": Label.BACKED, "yes": Label.BACKED,
               "n": Label.NOT_BACKED, "not_backed": Label.NOT_BACKED, "not backed": Label.NOT_BACKED,
               "no": Label.NOT_BACKED}


def parse_label(value: str) -> Label | None:
    return LABEL_WORDS.get(value.strip().lower())


def parse_error(value: str, label: Label) -> ErrorType:
    if label is Label.BACKED:
        return ErrorType.NONE
    value = value.strip().lower().replace(" ", "_")
    try:
        return ErrorType(value) if value else ErrorType.OTHER
    except ValueError:
        return ErrorType.OTHER


def apply_labels(rows: list[dict], cands: list[Candidate]) -> tuple[list[Pair], str]:
    """Labelled rows -> Pairs. Unlabelled rows are skipped. Returns the pairs and a short report."""
    by_id = {c.pair.id: c for c in cands}
    pairs, agree, skipped, unknown = [], 0, 0, 0
    for row in rows:
        cand = by_id.get(str(row.get("id", "")))
        if cand is None:
            unknown += 1
            continue
        label = parse_label(str(row.get("label", "")))
        if label is None:
            skipped += 1
            continue
        pairs.append(cand.pair.model_copy(update={
            "label": label, "error_type": parse_error(str(row.get("error_type", "")), label)}))
        agree += label is cand.intended
    n = len(pairs)
    backed = sum(1 for p in pairs if p.label is Label.BACKED)
    report = (f"{n} labelled ({backed} backed, {n - backed} not backed), {skipped} left blank, "
              f"{unknown} unknown ids. Your label matched the intended one {agree}/{n} times"
              + (f" ({agree / n:.0%})." if n else "."))
    return pairs, report
