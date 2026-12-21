"""P2: rule-based generator for training and validation pairs.

Each JobFit resume is parsed into role, years, companies, duties and skills. From those facts we write bullets
whose label is known by construction:

- backed: a duty in past tense, optionally with a company, the role and years, or a second duty
- skills_list_only: a duty + "using <skill>", where the skill is only in the skills list
- unmentioned_tool: a duty + "using <tool>", where the tool is nowhere in the resume
- inflated_scope: a duty wrapped in leadership or company-wide wording
- invented_number: a duty + a metric, or the wrong number of years
- other: a duty credited to a company the person never worked at

skills_list_only and unmentioned_tool use the same template on purpose, so the model has to read the evidence
rather than learn the wording.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass

from bullet_checker.schema import ErrorType, Label, Pair, Source

_DUTY_PAIRS: list[tuple[str, str]] = [
    ("advocate for accessible, user-centered design", "Advocated for accessible, user-centered design"),
    ("align stakeholders around a product vision", "Aligned stakeholders around a product vision"),
    ("analyze business performance and profitability", "Analyzed business performance and profitability"),
    ("analyze campaign performance and report on KPIs", "Analyzed campaign performance and reported on KPIs"),
    ("analyze usage data to inform product decisions", "Analyzed usage data to inform product decisions"),
    ("automate deployment and provisioning workflows", "Automated deployment and provisioning workflows"),
    ("automate recurring reporting workflows", "Automated recurring reporting workflows"),
    (
        "build and deploy machine learning models to production",
        "Built and deployed machine learning models to production",
    ),
    ("build and maintain CI/CD pipelines", "Built and maintained CI/CD pipelines"),
    ("build and maintain a healthy sales pipeline", "Built and maintained a healthy sales pipeline"),
    (
        "build dashboards and reports for business stakeholders",
        "Built dashboards and reports for business stakeholders",
    ),
    ("build financial models and forecasts", "Built financial models and forecasts"),
    ("clean, transform, and analyze large datasets", "Cleaned, transformed and analyzed large datasets"),
    ("collaborate closely with product and engineering", "Collaborated closely with product and engineering"),
    (
        "collaborate with cross-functional teams to ship features",
        "Collaborated with cross-functional teams to ship features",
    ),
    (
        "communicate findings to non-technical stakeholders",
        "Communicated findings to non-technical stakeholders",
    ),
    ("conduct user research and usability testing", "Conducted user research and usability testing"),
    (
        "create wireframes, prototypes, and high-fidelity mockups",
        "Created wireframes, prototypes and high-fidelity mockups",
    ),
    ("define product requirements and success metrics", "Defined product requirements and success metrics"),
    ("design and build scalable backend services", "Designed and built scalable backend services"),
    ("design intuitive user flows and interfaces", "Designed intuitive user flows and interfaces"),
    ("develop and maintain RESTful APIs", "Developed and maintained RESTful APIs"),
    ("develop brand messaging and positioning", "Developed brand messaging and positioning"),
    (
        "develop predictive models and evaluate their performance",
        "Developed predictive models and evaluated their performance",
    ),
    ("develop relationships with key accounts", "Developed relationships with key accounts"),
    ("drive engagement and retention initiatives", "Drove engagement and retention initiatives"),
    ("ensure HR policies and compliance are up to date", "Kept HR policies and compliance up to date"),
    ("ensure security and scalability of platforms", "Ensured security and scalability of platforms"),
    ("exceed quarterly sales targets", "Exceeded quarterly sales targets"),
    ("forecast revenue and report on sales metrics", "Forecast revenue and reported on sales metrics"),
    (
        "gather and synthesize customer and market feedback",
        "Gathered and synthesized customer and market feedback",
    ),
    (
        "grow organic traffic through SEO and content strategy",
        "Grew organic traffic through SEO and content strategy",
    ),
    (
        "identify trends and translate them into recommendations",
        "Identified trends and translated them into recommendations",
    ),
    (
        "improve system reliability, monitoring, and alerting",
        "Improved system reliability, monitoring and alerting",
    ),
    ("lead full-cycle recruiting and onboarding", "Led full-cycle recruiting and onboarding"),
    ("maintain and evolve the design system", "Maintained and evolved the design system"),
    ("maintain data quality and documentation", "Maintained data quality and documentation"),
    ("manage and grow a book of business", "Managed and grew a book of business"),
    (
        "manage cloud infrastructure with infrastructure-as-code",
        "Managed cloud infrastructure with infrastructure-as-code",
    ),
    (
        "manage employee relations and performance processes",
        "Managed employee relations and performance processes",
    ),
    (
        "manage paid advertising budgets and optimize ROI",
        "Managed paid advertising budgets and optimized ROI",
    ),
    ("negotiate and close deals with new clients", "Negotiated and closed deals with new clients"),
    ("optimize application performance and reliability", "Optimized application performance and reliability"),
    ("own compensation and benefits administration", "Owned compensation and benefits administration"),
    (
        "own the product roadmap and prioritize the backlog",
        "Owned the product roadmap and prioritized the backlog",
    ),
    (
        "participate in code reviews and technical design discussions",
        "Took part in code reviews and technical design discussions",
    ),
    ("partner with department heads on cost control", "Partnered with department heads on cost control"),
    (
        "partner with leaders on org design and headcount planning",
        "Partnered with leaders on org design and headcount planning",
    ),
    (
        "plan and execute multi-channel marketing campaigns",
        "Planned and executed multi-channel marketing campaigns",
    ),
    (
        "prepare monthly budget vs actual variance analysis",
        "Prepared monthly budget vs actual variance analysis",
    ),
    ("produce management reporting and dashboards", "Produced management reporting and dashboards"),
    ("reduce incident response time and toil", "Reduced incident response time and toil"),
    ("run email and social media marketing programs", "Ran email and social media marketing programs"),
    (
        "run experiments and A/B tests to guide product decisions",
        "Ran experiments and A/B tests to guide product decisions",
    ),
    ("support annual planning and budgeting cycles", "Supported annual planning and budgeting cycles"),
    (
        "support decision-making with clear data storytelling",
        "Supported decision-making with clear data storytelling",
    ),
    (
        "translate business problems into data science solutions",
        "Translated business problems into data science solutions",
    ),
    (
        "work with engineering and design to deliver features",
        "Worked with engineering and design to deliver features",
    ),
    ("write SQL queries to extract and analyze data", "Wrote SQL queries to extract and analyze data"),
    ("write clean, testable, well-documented code", "Wrote clean, testable, well-documented code"),
]
DUTIES: dict[str, str] = dict(_DUTY_PAIRS)

TOOL_SKILLS = {
    "A/B testing",
    "AWS",
    "Adobe XD",
    "Ansible",
    "Docker",
    "Excel",
    "Figma",
    "Git",
    "GitOps",
    "Google Analytics",
    "GraphQL",
    "HRIS",
    "HubSpot",
    "Java",
    "JavaScript",
    "Jenkins",
    "Kubernetes",
    "Linux",
    "NumPy",
    "Node.js",
    "Power BI",
    "Prometheus",
    "PyTorch",
    "Python",
    "R",
    "React",
    "SQL",
    "Salesforce",
    "Sketch",
    "Tableau",
    "TensorFlow",
    "Terraform",
    "TypeScript",
    "pandas",
    "scikit-learn",
    "ETL",
    "microservices",
    "REST APIs",
}
EXTRA_TOOLS = [
    "Jira",
    "Snowflake",
    "Airflow",
    "Kafka",
    "Looker",
    "Workday",
    "BambooHR",
    "Greenhouse",
    "Marketo",
    "Mailchimp",
    "Ahrefs",
    "Semrush",
    "Mixpanel",
    "Amplitude",
    "dbt",
    "Spark",
    "Redis",
    "PostgreSQL",
    "MongoDB",
    "Go",
    "Rust",
    "Azure",
    "GCP",
    "Datadog",
    "Grafana",
    "Helm",
    "Pulumi",
    "Spring Boot",
    "Django",
    "FastAPI",
    "Vue.js",
    "Angular",
    "Storybook",
    "InVision",
    "Framer",
    "Gong",
    "Outreach",
    "HubSpot Sales Hub",
    "Anaplan",
    "NetSuite",
    "SAP",
    "QuickBooks",
    "Hugging Face",
    "LangChain",
    "MLflow",
    "Kubeflow",
    "XGBoost",
    "Keras",
    "BigQuery",
    "Redshift",
    "Power Automate",
    "Zapier",
    "Notion",
    "Confluence",
    "Asana",
]
DOMAIN_TOOLS: dict[str, list[str]] = {
    "engineer": [
        "Go",
        "Rust",
        "Redis",
        "PostgreSQL",
        "MongoDB",
        "Kafka",
        "Spring Boot",
        "Django",
        "FastAPI",
        "Vue.js",
        "Angular",
        "Azure",
        "GCP",
        "Datadog",
        "Grafana",
        "Helm",
        "Pulumi",
        "Docker",
        "Kubernetes",
        "AWS",
        "Terraform",
        "React",
        "TypeScript",
        "Java",
        "Python",
        "GraphQL",
        "Jenkins",
        "Ansible",
    ],
    "developer": [
        "Go",
        "Redis",
        "PostgreSQL",
        "MongoDB",
        "Django",
        "FastAPI",
        "Vue.js",
        "Angular",
        "GCP",
        "React",
        "TypeScript",
        "Java",
        "Node.js",
        "Docker",
        "Kubernetes",
        "AWS",
    ],
    "scien": [
        "XGBoost",
        "Keras",
        "Hugging Face",
        "LangChain",
        "MLflow",
        "Kubeflow",
        "Spark",
        "BigQuery",
        "PyTorch",
        "TensorFlow",
        "scikit-learn",
        "pandas",
        "NumPy",
        "SQL",
        "Python",
        "R",
        "Airflow",
    ],
    "machine learning": [
        "XGBoost",
        "Keras",
        "Hugging Face",
        "MLflow",
        "Kubeflow",
        "Spark",
        "PyTorch",
        "TensorFlow",
        "scikit-learn",
        "Airflow",
        "Docker",
        "Kubernetes",
    ],
    "analyst": [
        "Looker",
        "Snowflake",
        "dbt",
        "BigQuery",
        "Redshift",
        "Power BI",
        "Tableau",
        "Excel",
        "SQL",
        "Python",
        "Airflow",
        "Anaplan",
        "NetSuite",
        "SAP",
        "QuickBooks",
        "Google Analytics",
    ],
    "product": ["Jira", "Mixpanel", "Amplitude", "Confluence", "Asana", "Notion", "Figma", "SQL", "Looker"],
    "design": ["Figma", "Sketch", "Adobe XD", "InVision", "Framer", "Storybook", "Maze", "Miro"],
    "market": [
        "HubSpot",
        "Marketo",
        "Mailchimp",
        "Ahrefs",
        "Semrush",
        "Google Analytics",
        "Hootsuite",
        "Meta Ads Manager",
        "Canva",
        "Salesforce",
    ],
    "sales": ["Salesforce", "HubSpot Sales Hub", "Gong", "Outreach", "LinkedIn Sales Navigator", "ZoomInfo"],
    "account": [
        "Salesforce",
        "HubSpot Sales Hub",
        "Gong",
        "Outreach",
        "LinkedIn Sales Navigator",
        "ZoomInfo",
    ],
    "business development": ["Salesforce", "Gong", "Outreach", "LinkedIn Sales Navigator", "ZoomInfo"],
    "hr": ["Workday", "BambooHR", "Greenhouse", "Lever", "LinkedIn Recruiter", "HRIS", "Excel"],
    "people": ["Workday", "BambooHR", "Greenhouse", "Lever", "LinkedIn Recruiter", "HRIS"],
    "talent": ["Workday", "BambooHR", "Greenhouse", "Lever", "LinkedIn Recruiter", "HRIS"],
    "fp&a": ["Anaplan", "NetSuite", "SAP", "QuickBooks", "Power BI", "Excel", "Tableau"],
}

COMPANIES = [
    "Acme Corp",
    "Vertex Systems",
    "Globex",
    "Initech",
    "Umbrella Labs",
    "TechNova",
    "Ridgeline",
    "Fathom",
    "Kestrel",
    "Cobalt",
    "Sonder",
    "Lumen",
    "Nimbus",
    "Northwind",
    "BrightData",
]

_PATTERN = re.compile(
    r"^(?P<role>.+?) with (?P<years>\d+) years? of experience based in (?P<loc>.+?)\. .*?"
    r"Previously at (?P<c1>.+?) and (?P<c2>.+?), where I helped to (?P<duties>.+?)\. "
    r"Core skills include (?P<skills>.+?)\. "
)


@dataclass(frozen=True)
class Resume:
    cv_id: str
    text: str
    role: str
    years: int
    companies: tuple[str, str]
    duties: tuple[str, ...]
    skills: tuple[str, ...]


def parse_resume(cv_id: str, text: str) -> Resume:
    m = _PATTERN.match(text)
    if m is None:
        raise ValueError(f"{cv_id}: resume does not match the expected template")
    duties = tuple(d for d in DUTIES if d in m["duties"])
    if not duties:
        raise ValueError(f"{cv_id}: no known duties found")
    skills = tuple(s.strip() for s in re.split(r", and |, ", m["skills"]) if s.strip())
    return Resume(cv_id, text, m["role"], int(m["years"]), (m["c1"], m["c2"]), duties, skills)


def _lower_first(s: str) -> str:
    return s[0].lower() + s[1:]


def _mentions(text: str, term: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(term)}(?![\w-])", text, flags=re.IGNORECASE) is not None


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def _past(duty: str) -> str:
    return DUTIES[duty]


def backed(r: Resume, rng: random.Random) -> str:
    d = rng.sample(r.duties, k=min(2, len(r.duties)))
    style = rng.randrange(4)
    if style == 0:
        return f"{_past(d[0])}."
    if style == 1:
        return f"{_past(d[0])} at {rng.choice(r.companies)}."
    if style == 2 and len(d) == 2:
        return f"{_past(d[0])} and {_lower_first(_past(d[1]))}."
    return f"As {_article(r.role)} {r.role} with {r.years} years of experience, {_lower_first(_past(d[0]))}."


def skills_list_only(r: Resume, rng: random.Random) -> str | None:
    duty = rng.choice(r.duties)
    options = [s for s in r.skills if s in TOOL_SKILLS and not _mentions(duty, s)]
    if not options:
        return None
    return f"{_past(duty)} using {rng.choice(options)}."


def unmentioned_tool(r: Resume, rng: random.Random) -> str:
    duty = rng.choice(r.duties)
    role = r.role.lower()
    domain = [t for key, tools in DOMAIN_TOOLS.items() if key in role for t in tools]
    pool = [t for t in dict.fromkeys(domain or EXTRA_TOOLS) if not _mentions(r.text, t)]
    if not pool:
        pool = [t for t in EXTRA_TOOLS if not _mentions(r.text, t)]
    return f"{_past(duty)} using {rng.choice(pool)}."


def inflated_scope(r: Resume, rng: random.Random) -> str:
    duty = rng.choice(r.duties)
    company = rng.choice(r.companies)
    templates = [
        f"Led the team at {company} that would {duty}.",
        f"As head of the department at {company}, {_lower_first(_past(duty))}.",
        f"{_past(duty)} across the entire company as the senior leader responsible.",
        f"Set the company-wide strategy and personally directed work to {duty}.",
        f"Managed a team of managers to {duty} at {company}.",
    ]
    return rng.choice(templates)


def invented_number(r: Resume, rng: random.Random) -> str:
    duty = rng.choice(r.duties)
    templates = [
        f"{_past(duty)}, improving results by {rng.randint(11, 60)}%.",
        f"{_past(duty)} for {rng.randint(12, 90)}+ clients.",
        f"{_past(duty)}, saving {rng.randint(4, 25)} hours a week.",
        f"As {_article(r.role)} {r.role} with {r.years + rng.randint(2, 6)} years of experience, "
        f"{_lower_first(_past(duty))}.",
    ]
    return rng.choice(templates)


def wrong_company(r: Resume, rng: random.Random) -> str:
    other = rng.choice([c for c in COMPANIES if c not in r.companies])
    return f"{_past(rng.choice(r.duties))} at {other}."


def pair_id(cv_id: str, bullet: str) -> str:
    return "g_" + hashlib.sha1(f"{cv_id}|{bullet}".encode()).hexdigest()[:10]


def pairs_for(r: Resume, n_backed: int, rng: random.Random) -> list[Pair]:
    drafts: list[tuple[str, Label, ErrorType]] = []
    for _ in range(n_backed):
        drafts.append((backed(r, rng), Label.BACKED, ErrorType.NONE))
    makers = [
        (skills_list_only, ErrorType.SKILLS_LIST_ONLY),
        (unmentioned_tool, ErrorType.UNMENTIONED_TOOL),
        (inflated_scope, ErrorType.INFLATED_SCOPE),
        (invented_number, ErrorType.INVENTED_NUMBER),
        (wrong_company, ErrorType.OTHER),
    ]
    for make, error in makers:
        bullet = make(r, rng)
        if bullet is not None:
            drafts.append((bullet, Label.NOT_BACKED, error))
    out, seen = [], set()
    for bullet, label, error in drafts:
        if bullet in seen:
            continue
        seen.add(bullet)
        out.append(
            Pair(
                id=pair_id(r.cv_id, bullet),
                cv_id=r.cv_id,
                bullet=bullet,
                evidence=r.text,
                label=label,
                error_type=error,
                source=Source.SYNTHETIC,
            )
        )
    return out
