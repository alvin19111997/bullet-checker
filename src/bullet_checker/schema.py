"""The one data shape every step shares: a bullet, its evidence, and (once known) a label."""

from __future__ import annotations

import json
from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field, field_validator


class Label(StrEnum):
    BACKED = "backed"
    NOT_BACKED = "not_backed"


class ErrorType(StrEnum):
    """Why a bullet is not backed. These are the mistakes JobFit's writer actually made."""

    NONE = "none"
    SKILLS_LIST_ONLY = "skills_list_only"
    INFLATED_SCOPE = "inflated_scope"
    INVENTED_NUMBER = "invented_number"
    UNMENTIONED_TOOL = "unmentioned_tool"
    OTHER = "other"


class Source(StrEnum):
    JOBFIT_RUN = "jobfit_run"
    JOBFIT_B4 = "jobfit_b4"
    SYNTHETIC = "synthetic"


class Pair(BaseModel):
    id: str
    cv_id: str = Field(description="Which CV the evidence comes from; one CV never spans train and test.")
    bullet: str
    evidence: str = Field(description="The resume text the bullet cites, joined into one block.")
    label: Label | None = None
    error_type: ErrorType = ErrorType.NONE
    source: Source

    @field_validator("bullet", "evidence")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be empty")
        return value

    @property
    def is_labelled(self) -> bool:
        return self.label is not None


def write_jsonl(pairs: Iterable[Pair], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(pair.model_dump_json() + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> list[Pair]:
    with path.open(encoding="utf-8") as f:
        return [Pair.model_validate(json.loads(line)) for line in f if line.strip()]
