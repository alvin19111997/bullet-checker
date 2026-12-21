import random

from bullet_checker.schema import ErrorType, Label
from bullet_checker.varied import ACH, _pp_as_percent, _values, bullets_for, generate, make_resume


def test_generate_is_reproducible_and_split_by_cv():
    a, b = generate(20, 3, "x"), generate(20, 3, "x")
    assert [p.id for p in a] == [p.id for p in b]
    assert len({p.cv_id for p in a}) == 20
    assert {p.label for p in a} == {Label.BACKED, Label.NOT_BACKED}


def test_backed_bullets_keep_the_tool_and_numbers_of_the_resume():
    rng = random.Random(0)
    for _ in range(40):
        text, facts, skills_only, orgs = make_resume(rng, rng.choice(["ml", "data", "hr", "frontend"]))
        for bullet, label, _ in bullets_for(text, facts, skills_only, orgs, "ml", rng):
            if label is Label.BACKED:
                assert any(f.tool in bullet for f in facts)


def test_skills_list_tools_are_not_in_work_lines():
    rng = random.Random(1)
    text, facts, skills_only, orgs = make_resume(rng, "devops")
    work = "\n".join(f.text for f in facts)
    assert skills_only and all(t not in work for t in skills_only)
    assert all(t in text for t in skills_only)


def test_percentage_points_misread_as_percent():
    ach = next(a for a in ACH if "trial-to-paid" in a.line)
    from bullet_checker.varied import Fact

    f = Fact(ach, "Heap", 10, 15)
    f.values = _values(f)
    assert f.values["pp"] == 5 and f.values["rel"] == 50
    assert _pp_as_percent(f).endswith("by 5%.")


def test_every_error_type_appears():
    types = {p.error_type for p in generate(60, 2, "y")}
    assert types >= {
        ErrorType.NONE,
        ErrorType.SKILLS_LIST_ONLY,
        ErrorType.UNMENTIONED_TOOL,
        ErrorType.INFLATED_SCOPE,
        ErrorType.INVENTED_NUMBER,
        ErrorType.OTHER,
    }
