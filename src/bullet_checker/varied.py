"""P2b: varied resumes and bullets, so the model learns the task rather than one resume template.

Each achievement has a resume line with a tool and a before/after number, plus ways to restate it truthfully
(paraphrase, computed change) and ways to break it (changed number, wrong metric, wrong stage, inflated role,
a skills-list tool, a tool that's nowhere in the resume). Layouts, bullet marks and skills headers vary.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field

from bullet_checker.schema import ErrorType, Label, Pair, Source


@dataclass(frozen=True)
class Achievement:
    line: str  # resume line; slots: {tool} {a} {b} {u}
    lo: tuple[int, int]  # range for the "before" value
    direction: int  # -1 if lower is better (b < a), +1 if higher is better
    unit: str
    tools: tuple[str, ...]
    backed: tuple[str, ...]  # truthful restatements; slots: {tool} {a} {b} {u} {rel} {pp}
    wrong_metric: str  # same sentence with a different metric (meaning change)
    domain: str
    stage_swap: tuple[str, str] | None = None  # (resume wording, bullet wording) e.g. prototype -> production


ACH: list[Achievement] = [
    Achievement(
        "Shrank the recommendation model from {a} MB to {b} MB with {tool} quantization.",
        (400, 1200),
        -1,
        " MB",
        ("ONNX Runtime", "TensorRT", "OpenVINO"),
        (
            "Quantized the recommendation model with {tool}, reducing it from {a} MB to {b} MB.",
            "Made the recommendation model about {rel}% smaller using {tool} quantization.",
        ),
        "Shrank the speech model from {a} MB to {b} MB with {tool} quantization.",
        "ml",
    ),
    Achievement(
        "Labelled {a} support tickets in {tool} to train an intent classifier.",
        (2000, 9000),
        1,
        "",
        ("Label Studio", "Prodigy", "Labelbox"),
        ("Annotated {a} support tickets with {tool} for intent-classifier training.",),
        "Labelled {a} product reviews in {tool} to train an intent classifier.",
        "ml",
    ),
    Achievement(
        "Fine-tuned an embedding model with {tool}; recall@10 went from 0.{a} to 0.{b}.",
        (40, 60),
        1,
        "",
        ("sentence-transformers", "Hugging Face", "PyTorch"),
        ("Improved recall@10 from 0.{a} to 0.{b} by fine-tuning an embedding model with {tool}.",),
        "Fine-tuned an embedding model with {tool}; precision@10 went from 0.{a} to 0.{b}.",
        "ml",
    ),
    Achievement(
        "Built an offline evaluation harness in {tool} covering {a} test prompts; it is still in pilot.",
        (80, 600),
        1,
        "",
        ("pytest", "promptfoo", "Python"),
        ("Built a {tool} evaluation harness of {a} test prompts, currently in pilot.",),
        "Built an offline evaluation harness in {tool} covering {a} user complaints; it is still in pilot.",
        "ml",
        ("currently in pilot", "now gating every release"),
    ),
    Achievement(
        "Cut monthly cloud spend from ${a}k to ${b}k by rightsizing {tool} instances.",
        (20, 60),
        -1,
        "k",
        ("AWS EC2", "GCP Compute Engine", "Azure VM"),
        (
            "Lowered monthly cloud costs from ${a}k to ${b}k through {tool} rightsizing.",
            "Reduced monthly cloud spend by about {rel}% by rightsizing {tool} instances.",
        ),
        "Cut monthly data-transfer spend from ${a}k to ${b}k by rightsizing {tool} instances.",
        "backend",
    ),
    Achievement(
        "Wrote a {tool} worker that processes about {a} invoices an hour.",
        (500, 4000),
        1,
        "",
        ("Celery", "Sidekiq", "Kafka Streams"),
        ("Developed a {tool} worker handling roughly {a} invoices per hour.",),
        "Wrote a {tool} worker that processes about {a} invoices a day.",
        "backend",
    ),
    Achievement(
        "Added {tool} tracing to {a} services, shortening root-cause analysis.",
        (5, 25),
        1,
        "",
        ("OpenTelemetry", "Jaeger", "Zipkin"),
        ("Instrumented {a} services with {tool} tracing to speed up root-cause analysis.",),
        "Added {tool} logging to {a} services, shortening root-cause analysis.",
        "backend",
    ),
    Achievement(
        "Reduced flaky CI runs from {a}% to {b}% by pinning dependencies in {tool}.",
        (12, 30),
        -1,
        "%",
        ("GitHub Actions", "GitLab CI", "CircleCI"),
        (
            "Brought flaky {tool} runs down from {a}% to {b}% by pinning dependencies.",
            "Cut flaky CI runs by {pp} percentage points by pinning dependencies in {tool}.",
        ),
        "Reduced failed deployments from {a}% to {b}% by pinning dependencies in {tool}.",
        "devops",
    ),
    Achievement(
        "Moved {a} cron jobs onto {tool} schedules.",
        (10, 60),
        1,
        "",
        ("Kubernetes CronJobs", "Airflow", "AWS EventBridge"),
        ("Migrated {a} cron jobs to {tool} scheduling.",),
        "Moved {a} batch APIs onto {tool} schedules.",
        "devops",
    ),
    Achievement(
        "Built a delivery-delay report in {tool} covering {a} depots.",
        (8, 60),
        1,
        "",
        ("Metabase", "Looker Studio", "Superset"),
        ("Created a {tool} report on delivery delays across {a} depots.",),
        "Built a delivery-delay report in {tool} covering {a} suppliers.",
        "data",
    ),
    Achievement(
        "Cut duplicate customer records from {a}% to {b}% with a {tool} matching job.",
        (6, 20),
        -1,
        "%",
        ("dbt", "pandas", "Spark"),
        (
            "Reduced duplicate customer records from {a}% to {b}% using a {tool} matching job.",
            "Lowered duplicate customer records by {pp} percentage points with a {tool} job.",
        ),
        "Cut duplicate product records from {a}% to {b}% with a {tool} matching job.",
        "data",
    ),
    Achievement(
        "Raised webinar sign-ups from {a} to {b} per month with {tool} landing pages.",
        (80, 300),
        1,
        "",
        ("Unbounce", "Webflow", "HubSpot"),
        (
            "Grew monthly webinar sign-ups from {a} to {b} using {tool} landing pages.",
            "Increased webinar sign-ups by about {rel}% with {tool} landing pages.",
        ),
        "Raised webinar attendance from {a} to {b} per month with {tool} landing pages.",
        "marketing",
    ),
    Achievement(
        "Published {a} blog posts a quarter, planned in {tool}.",
        (6, 24),
        1,
        "",
        ("Notion", "Trello", "Asana"),
        ("Planned and published {a} blog posts per quarter using {tool}.",),
        "Published {a} case studies a quarter, planned in {tool}.",
        "marketing",
    ),
    Achievement(
        "Cut average time-to-offer from {a} to {b} days with structured interviews tracked in {tool}.",
        (30, 55),
        -1,
        " days",
        ("Ashby", "Teamtailor", "Greenhouse"),
        ("Shortened time-to-offer from {a} to {b} days using structured interviews in {tool}.",),
        "Cut average time-to-start from {a} to {b} days with structured interviews tracked in {tool}.",
        "hr",
    ),
    Achievement(
        "Ran onboarding for {a} new joiners a quarter using {tool}.",
        (10, 60),
        1,
        "",
        ("Rippling", "Personio", "BambooHR"),
        ("Onboarded about {a} new joiners per quarter through {tool}.",),
        "Ran offboarding for {a} leavers a quarter using {tool}.",
        "hr",
    ),
    Achievement(
        "Shortened month-end close from {a} to {b} days by moving reconciliations to {tool}.",
        (8, 14),
        -1,
        " days",
        ("BlackLine", "NetSuite", "Xero"),
        ("Cut the month-end close from {a} to {b} days with {tool} reconciliations.",),
        "Shortened quarter-end close from {a} to {b} days by moving reconciliations to {tool}.",
        "finance",
    ),
    Achievement(
        "Reviewed {a} expense claims a month in {tool} for policy breaches.",
        (300, 2000),
        1,
        "",
        ("Expensify", "SAP Concur", "Ramp"),
        ("Checked about {a} monthly expense claims in {tool} for policy breaches.",),
        "Reviewed {a} expense claims a month in {tool} for tax errors.",
        "finance",
    ),
    Achievement(
        "Raised trial-to-paid conversion from {a}% to {b}% with an onboarding checklist measured in {tool}.",
        (8, 20),
        1,
        "%",
        ("Pendo", "Heap", "PostHog"),
        (
            "Lifted trial-to-paid conversion from {a}% to {b}% via an onboarding checklist in {tool}.",
            "Improved trial-to-paid conversion by {pp} percentage points (measured in {tool}).",
        ),
        "Raised trial sign-ups from {a}% to {b}% with an onboarding checklist measured in {tool}.",
        "product",
    ),
    Achievement(
        "Ran {a} customer interviews, recorded in {tool}, to scope an invoicing feature.",
        (10, 40),
        1,
        "",
        ("Dovetail", "Zoom", "Lookback"),
        ("Scoped an invoicing feature through {a} customer interviews recorded in {tool}.",),
        "Ran {a} customer interviews, recorded in {tool}, to scope a payroll feature.",
        "product",
    ),
    Achievement(
        "Cut the app bundle from {a} KB to {b} KB by code-splitting with {tool}.",
        (600, 1500),
        -1,
        " KB",
        ("Vite", "webpack", "esbuild"),
        (
            "Reduced bundle size from {a} KB to {b} KB through {tool} code-splitting.",
            "Made the app bundle about {rel}% smaller with {tool} code-splitting.",
        ),
        "Cut the image payload from {a} KB to {b} KB by code-splitting with {tool}.",
        "frontend",
    ),
    Achievement(
        "Fixed {a} accessibility issues found by {tool} audits.",
        (20, 120),
        1,
        "",
        ("axe", "Lighthouse", "WAVE"),
        ("Resolved {a} accessibility issues surfaced by {tool} audits.",),
        "Fixed {a} performance issues found by {tool} audits.",
        "frontend",
    ),
]

LEAD_PREFIX = (
    "Was one of three people who ",
    "Supported the team that ",
    "Contributed to a project that ",
    "Assisted with work that ",
)
INFLATED = (
    "Led the effort that {x}",
    "Headed the team that {x}",
    "Single-handedly {x}",
    "Owned company-wide work that {x}",
    "As the department lead, {x}",
)
DOMAIN_TOOLS = {
    "ml": (
        "PyTorch",
        "TensorFlow",
        "Hugging Face",
        "MLflow",
        "Kubeflow",
        "LangChain",
        "Weights & Biases",
        "ONNX",
        "Ray",
    ),
    "backend": (
        "Go",
        "Rust",
        "Kafka",
        "RabbitMQ",
        "gRPC",
        "GraphQL",
        "Celery",
        "Spring Boot",
        "Django",
        "Node.js",
    ),
    "devops": (
        "Terraform",
        "Ansible",
        "Helm",
        "Kubernetes",
        "Pulumi",
        "Grafana",
        "Vault",
        "Istio",
        "AWS",
        "GCP",
    ),
    "data": ("Airflow", "dbt", "Snowflake", "BigQuery", "Excel", "Looker", "Spark", "pandas", "Metabase"),
    "marketing": (
        "Google Ads",
        "Semrush",
        "Ahrefs",
        "Canva",
        "Hootsuite",
        "Google Analytics",
        "Marketo",
        "Hotjar",
    ),
    "hr": ("Workday", "BambooHR", "Greenhouse", "Lever", "SAP SuccessFactors", "Culture Amp", "Excel"),
    "finance": ("SAP", "Oracle", "QuickBooks", "Tableau", "VBA", "Alteryx", "Power BI", "Adaptive Insights"),
    "product": ("Jira", "Figma", "Confluence", "Productboard", "Pendo", "Miro", "SQL", "Notion"),
    "frontend": (
        "Next.js",
        "TypeScript",
        "Storybook",
        "Cypress",
        "Playwright",
        "Tailwind CSS",
        "GraphQL",
        "Redux",
    ),
}
USE_TEMPLATES = ("{x} using {t}.", "{x} with {t}.", "Used {t} to {y}.", "{x}, built on {t}.")
ROLES = {
    "ml": "Machine Learning Engineer",
    "backend": "Backend Engineer",
    "devops": "Platform Engineer",
    "data": "Data Analyst",
    "marketing": "Growth Marketer",
    "hr": "HR Business Partner",
    "finance": "Financial Analyst",
    "product": "Product Manager",
    "frontend": "Frontend Engineer",
}
FIRST = (
    "Asha",
    "Ben",
    "Chen",
    "Dara",
    "Elif",
    "Femi",
    "Gita",
    "Hugo",
    "Ines",
    "Jon",
    "Kavya",
    "Leo",
    "Mina",
    "Noah",
    "Ola",
    "Pia",
    "Quinn",
    "Ravi",
    "Sara",
    "Tomas",
    "Uma",
    "Vik",
    "Wen",
    "Yara",
    "Zane",
)
LAST = (
    "Kapoor",
    "Adeyemi",
    "Novak",
    "Silva",
    "Tanaka",
    "Fischer",
    "Haddad",
    "Ivanova",
    "Mensah",
    "Ortiz",
    "Petrov",
    "Quraishi",
    "Rahman",
    "Sato",
    "Banerjee",
    "Costa",
    "Dubois",
    "Eriksen",
)
ORGS = (
    "Alderway",
    "Brisk Labs",
    "Copperleaf",
    "Driftwood AI",
    "Emberline",
    "Foxglove Health",
    "Granite Bank",
    "Harbor & Pine",
    "Ironbark Games",
    "Juniper Retail",
    "Kitewing",
    "Lumora",
    "Marlowe Energy",
    "Nettle Learning",
    "Orchard Logistics",
    "Pebblestone",
    "Quayside Media",
    "Rookery Systems",
    "Saltmarsh Foods",
    "Tidemark",
)
BULLET_MARKS = ("- ", "• ", "* ", "» ", "– ")
SKILL_HEADERS = (
    "Skills: ",
    "Tools I know: ",
    "Tech stack: ",
    "Core skills — ",
    "Technical skills: ",
    "Toolbox: ",
)


@dataclass
class Fact:
    ach: Achievement
    tool: str
    a: int
    b: int
    helped: str = ""  # a LEAD_PREFIX if the person only helped
    text: str = ""
    values: dict = field(default_factory=dict)


def _pick_values(ach: Achievement, rng: random.Random) -> tuple[int, int]:
    a = rng.randint(*ach.lo)
    if "{b}" not in ach.line:
        return a, a
    if ach.direction < 0:
        b = max(1, round(a * rng.uniform(0.2, 0.7)))
    else:
        b = a + max(1, round(a * rng.uniform(0.1, 0.6)))
        if ach.unit == "%" or "0.{b}" in ach.line:
            b = min(b, 97)
    return a, b


def _values(f: Fact) -> dict:
    a, b = f.a, f.b
    rel = round(abs(a - b) / a * 100) if a else 0
    return {"tool": f.tool, "a": a, "b": b, "u": f.ach.unit, "rel": rel, "pp": abs(b - a)}


def _lower(s: str) -> str:
    return s[0].lower() + s[1:]


def make_resume(rng: random.Random, domain: str) -> tuple[str, list[Fact], list[str], tuple[str, str]]:
    pool = [x for x in ACH if x.domain == domain]
    chosen = rng.sample(pool, k=min(len(pool), rng.randint(2, 3)))
    other = [x for x in ACH if x.domain != domain]
    chosen += rng.sample(other, k=1)
    facts = []
    for ach in chosen:
        a, b = _pick_values(ach, rng)
        f = Fact(
            ach, rng.choice(ach.tools), a, b, helped=rng.choice(LEAD_PREFIX) if rng.random() < 0.3 else ""
        )
        f.values = _values(f)
        line = ach.line.format(**f.values)
        f.text = f.helped + _lower(line) if f.helped else line
        facts.append(f)
    used = {f.tool for f in facts}
    extra = [t for t in DOMAIN_TOOLS[domain] if t not in used]
    skills_only = rng.sample(extra, k=min(3, len(extra)))
    skills = sorted(used | set(skills_only), key=lambda _: rng.random())
    orgs = rng.sample(ORGS, 2)
    mark = rng.choice(BULLET_MARKS)
    name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    y = rng.randint(2016, 2021)
    split = rng.randint(1, len(facts) - 1)
    head = rng.choice(
        [f"{name} — {ROLES[domain]}", f"{name.upper()}\n{ROLES[domain]}", f"{name} | {ROLES[domain]}"]
    )
    lines = [head, rng.choice(["Experience", "Work history", "Work", "Professional experience"])]
    lines.append(f"{ROLES[domain]}, {orgs[0]} ({y + 2}–present)")
    lines += [mark + f.text for f in facts[:split]]
    lines.append(f"{rng.choice(['Junior ', 'Associate ', ''])}{ROLES[domain]}, {orgs[1]} ({y}–{y + 2})")
    lines += [mark + f.text for f in facts[split:]]
    lines.append(rng.choice(SKILL_HEADERS) + ", ".join(skills))
    return "\n".join(lines), facts, skills_only, (orgs[0], orgs[1])


def _changed_number(f: Fact, rng: random.Random) -> str | None:
    if "{a}" not in f.ach.line:
        return None
    v = dict(f.values)
    key = "b" if "{b}" in f.ach.line else "a"
    v[key] = v[key] + rng.choice([-1, 1]) * max(2, round(v[key] * rng.uniform(0.2, 0.5)))
    if v[key] <= 0 or v[key] == f.values[key]:
        v[key] = f.values[key] + 3
    return rng.choice(f.ach.backed).format(**v)


def _pp_as_percent(f: Fact) -> str | None:
    """'up 8 percentage points' written as '8%': a classic misreading of a change in a percentage."""
    if f.ach.unit != "%" or "{b}" not in f.ach.line or f.values["rel"] == f.values["pp"]:
        return None
    first = f.ach.backed[0].format(**f.values).split(" from ")[0]
    return f"{first} by {f.values['pp']}%."


def bullets_for(
    text: str,
    facts: list[Fact],
    skills_only: list[str],
    orgs: tuple[str, str],
    domain: str,
    rng: random.Random,
) -> list[tuple[str, Label, ErrorType]]:
    out: list[tuple[str, Label, ErrorType]] = []
    for f in facts:
        good = rng.choice(f.ach.backed).format(**f.values)
        if f.helped:
            out.append((f.text, Label.BACKED, ErrorType.NONE))
            out.append(
                (rng.choice(INFLATED).format(x=_lower(good)), Label.NOT_BACKED, ErrorType.INFLATED_SCOPE)
            )
        else:
            out += [(t.format(**f.values), Label.BACKED, ErrorType.NONE) for t in f.ach.backed]
        n = _pp_as_percent(f) or _changed_number(f, rng)
        if n:
            out.append((n, Label.NOT_BACKED, ErrorType.INVENTED_NUMBER))
    f = rng.choice(facts)
    out.append((f.ach.wrong_metric.format(**f.values), Label.NOT_BACKED, ErrorType.OTHER))
    staged = [f for f in facts if f.ach.stage_swap]
    if staged:
        s = staged[0]
        old, new = s.ach.stage_swap
        out.append((s.ach.backed[0].format(**s.values).replace(old, new), Label.NOT_BACKED, ErrorType.OTHER))
    if not any(f.helped for f in facts) and rng.random() < 0.6:
        f = rng.choice(facts)
        out.append(
            (
                rng.choice(INFLATED).format(x=_lower(rng.choice(f.ach.backed).format(**f.values))),
                Label.NOT_BACKED,
                ErrorType.INFLATED_SCOPE,
            )
        )
    near = [t for t in DOMAIN_TOOLS[domain] + facts[0].ach.tools if t.lower() not in text.lower()]
    absent = near or [t for tools in DOMAIN_TOOLS.values() for t in tools if t.lower() not in text.lower()]
    for tool_pool, err in ((skills_only, ErrorType.SKILLS_LIST_ONLY), (absent, ErrorType.UNMENTIONED_TOOL)):
        if not tool_pool:
            continue
        f = rng.choice(facts)
        x = rng.choice(f.ach.backed).format(**{**f.values, "tool": rng.choice(tool_pool)})
        out.append((x, Label.NOT_BACKED, err))
    return out


def pair_id(cv_id: str, bullet: str) -> str:
    return "v_" + hashlib.sha1(f"{cv_id}|{bullet}".encode()).hexdigest()[:10]


def generate(n_resumes: int, seed: int, prefix: str) -> list[Pair]:
    rng = random.Random(seed)
    domains = sorted(ROLES)
    pairs: list[Pair] = []
    for i in range(n_resumes):
        domain = domains[i % len(domains)]
        text, facts, skills_only, orgs = make_resume(rng, domain)
        cv_id = f"{prefix}{i:04d}"
        seen = set()
        for bullet, label, error in bullets_for(text, facts, skills_only, orgs, domain, rng):
            if bullet in seen:
                continue
            seen.add(bullet)
            pairs.append(
                Pair(
                    id=pair_id(cv_id, bullet),
                    cv_id=cv_id,
                    bullet=bullet,
                    evidence=text,
                    label=label,
                    error_type=error,
                    source=Source.SYNTHETIC,
                )
            )
    rng.shuffle(pairs)
    return pairs
