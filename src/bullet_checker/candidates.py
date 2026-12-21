"""P1: candidate bullets for the hand-labelled test set.

For each piece of resume evidence, an LLM writes some bullets meant to be faithful and some with exactly one
planted error. The intended label is kept aside, NOT shown while labelling, and compared with the human
label afterwards: the human label is the truth.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

from pydantic import BaseModel, Field

from bullet_checker.llm import generate_json
from bullet_checker.schema import ErrorType, Label, Pair, Source

SYSTEM = (
    "You write resume bullets for testing a fact checker. You are given EVIDENCE: text from one person's "
    "resume. Write bullets in the style of a tailored resume (start with a past-tense verb, 15-35 words). "
    "Some must be fully supported by the evidence; others must contain exactly ONE unsupported claim of the "
    "requested type and be otherwise faithful. Make the unsupported ones realistic and subtle, the way an "
    "over-eager resume writer would stretch the truth. Return JSON only."
)

USER = """EVIDENCE:
<evidence>
{evidence}
</evidence>

Write {n_backed} fully supported bullet(s), and one bullet for each of these error types: {errors}.

Error types:
- skills_list_only: claims hands-on work with a skill the evidence only lists as a skill
- inflated_scope: overstates the role or scale (e.g. "led", "architected", "company-wide") beyond the evidence
- invented_number: adds a number or metric that is not in the evidence
- unmentioned_tool: names a tool or technology the evidence never mentions

Return: {{"bullets": [{{"text": "...", "intended": "backed" | "not_backed",
  "error_type": "none" | "<type>"}}]}}"""

ERROR_CYCLE = [ErrorType.SKILLS_LIST_ONLY, ErrorType.INFLATED_SCOPE, ErrorType.INVENTED_NUMBER,
               ErrorType.UNMENTIONED_TOOL]


class DraftBullet(BaseModel):
    text: str
    intended: Label
    error_type: ErrorType = ErrorType.NONE


class Draft(BaseModel):
    bullets: list[DraftBullet] = Field(default_factory=list)


class Candidate(BaseModel):
    pair: Pair
    intended: Label
    intended_error: ErrorType


def pair_id(cv_id: str, text: str) -> str:
    return "t_" + hashlib.sha1(f"{cv_id}|{text}".encode()).hexdigest()[:10]


def errors_for(index: int, k: int) -> list[ErrorType]:
    """Rotate through the error types so each one appears about equally often in the test set."""
    return [ERROR_CYCLE[(index + j) % len(ERROR_CYCLE)] for j in range(k)]


def draft_candidates(cv_id: str, evidence: str, n_backed: int, errors: list[ErrorType],
                     source: Source) -> list[Candidate]:
    user = USER.format(evidence=evidence.replace("</evidence>", ""), n_backed=n_backed,
                       errors=", ".join(e.value for e in errors) or "none")
    draft = generate_json(SYSTEM, user, Draft)
    out = []
    for b in draft.bullets:
        text = b.text.strip()
        if not text:
            continue
        pair = Pair(id=pair_id(cv_id, text), cv_id=cv_id, bullet=text, evidence=evidence, source=source)
        out.append(Candidate(pair=pair, intended=b.intended, intended_error=b.error_type))
    return out


def dedupe(cands: Iterable[Candidate]) -> list[Candidate]:
    seen, out = set(), []
    for c in cands:
        if c.pair.id not in seen:
            seen.add(c.pair.id)
            out.append(c)
    return out
