import pytest
from pydantic import ValidationError

from bullet_checker.schema import ErrorType, Label, Pair, Source, read_jsonl, write_jsonl


def make(**kw):
    base = {"id": "p1", "cv_id": "cv_a", "bullet": "Built X with Python", "evidence": "Project X: Python",
            "source": Source.SYNTHETIC}
    return Pair(**{**base, **kw})


def test_unlabelled_by_default():
    p = make()
    assert p.label is None and not p.is_labelled and p.error_type is ErrorType.NONE


def test_blank_text_is_rejected():
    with pytest.raises(ValidationError):
        make(bullet="   ")


def test_jsonl_round_trip(tmp_path):
    pairs = [make(), make(id="p2", label=Label.NOT_BACKED, error_type=ErrorType.INVENTED_NUMBER)]
    path = tmp_path / "pairs.jsonl"
    assert write_jsonl(pairs, path) == 2
    back = read_jsonl(path)
    assert back == pairs and back[1].label is Label.NOT_BACKED
