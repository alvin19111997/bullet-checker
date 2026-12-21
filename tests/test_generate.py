import random

import pytest

from bullet_checker.generate import (
    DUTIES,
    _mentions,
    backed,
    inflated_scope,
    invented_number,
    pairs_for,
    parse_resume,
    skills_list_only,
    unmentioned_tool,
    wrong_company,
)
from bullet_checker.schema import ErrorType, Label

CV = (
    "Data Analyst with 5 years of experience based in Berlin. B.Eng. in Software Engineering. "
    "Previously at Ridgeline and Nimbus, where I helped to automate recurring reporting workflows, "
    "build dashboards and reports for business stakeholders, and identify trends and translate them "
    "into recommendations. Core skills include statistics, dashboards, Tableau, Excel, Python, and SQL. "
    "Proven track record of delivering results."
)


@pytest.fixture
def r():
    return parse_resume("cv_x", CV)


def test_parse_resume(r):
    assert r.role == "Data Analyst" and r.years == 5 and r.companies == ("Ridgeline", "Nimbus")
    assert len(r.duties) == 3 and "Tableau" in r.skills and "SQL" in r.skills


def test_parse_keeps_duties_with_commas():
    text = CV.replace(
        "automate recurring reporting workflows", "clean, transform, and analyze large datasets"
    )
    assert "clean, transform, and analyze large datasets" in parse_resume("cv_y", text).duties


def test_parse_rejects_other_formats():
    with pytest.raises(ValueError):
        parse_resume("cv_z", "Just some text.")


def test_backed_bullets_only_use_facts_from_the_resume(r):
    rng = random.Random(0)
    for _ in range(50):
        b = backed(r, rng)
        assert any(DUTIES[d].lower()[:20] in b.lower() for d in r.duties)
        assert "using" not in b and "%" not in b


def test_skills_list_only_uses_a_listed_skill(r):
    b = skills_list_only(r, random.Random(1))
    tool = b.rsplit("using ", 1)[1].rstrip(".")
    assert tool in r.skills


def test_unmentioned_tool_is_not_in_resume(r):
    rng = random.Random(2)
    for _ in range(30):
        tool = unmentioned_tool(r, rng).rsplit("using ", 1)[1].rstrip(".")
        assert not _mentions(CV, tool)


def test_invented_number_and_wrong_company(r):
    rng = random.Random(3)
    for _ in range(30):
        assert any(ch.isdigit() for ch in invented_number(r, rng))
        assert not any(c in wrong_company(r, rng) for c in r.companies)
    assert any(w in inflated_scope(r, rng).lower() for w in ("led", "head", "entire", "company-wide", "team"))


def test_pairs_for_labels_and_ids(r):
    pairs = pairs_for(r, 3, random.Random(4))
    assert sum(p.label is Label.BACKED for p in pairs) >= 2
    assert {p.error_type for p in pairs if p.label is Label.NOT_BACKED} >= {
        ErrorType.SKILLS_LIST_ONLY,
        ErrorType.UNMENTIONED_TOOL,
        ErrorType.INFLATED_SCOPE,
        ErrorType.INVENTED_NUMBER,
        ErrorType.OTHER,
    }
    assert len({p.id for p in pairs}) == len(pairs) and all(p.cv_id == "cv_x" for p in pairs)


def test_mentions_is_whole_word():
    assert _mentions("skills: R, SQL", "R") and not _mentions("Ridgeline", "R")
