"""Generate a large fictional corpus for Orbitra Labs, plus questions with known answers.

    uv run python scripts/build_large_corpus.py            # -> data/large/, eval/datasets/large_v1.jsonl

About 1,100 documents in six formats (CSV, HTML, DOCX, PDF, Markdown, XLSX): a 3,000-row
product catalogue, 500 support articles, 150 project status reports, 120 vendor contracts,
24 department operating manuals, 350 sets of meeting minutes, a global office directory,
and HR-only compensation documents. Deterministic (fixed seed): the same files every run.

Every fact a question relies on is generated with a unique identifier (SKU, error code,
project codename, vendor, office, meeting date), so each question has exactly one right
answer and one source. Nothing here overlaps the original seven sample documents, whose
facts the main evaluation set (golden_v1) checks. All companies, people and figures are
invented.
"""

from __future__ import annotations

import csv
import html
import json
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import docx
import pandas as pd
from fpdf import FPDF

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "large"
DATASET = ROOT / "eval" / "datasets" / "large_v1.jsonl"
rng = random.Random(2026)

COMPANY = "Orbitra Labs (a fictional company)"

# ---------------------------------------------------------------------- vocabulary

ADJECTIVES = [
    "Aero",
    "Blue",
    "Coral",
    "Delta",
    "Echo",
    "Flux",
    "Granite",
    "Helio",
    "Ion",
    "Jade",
    "Kite",
    "Lumen",
    "Mesa",
    "Nova",
    "Onyx",
    "Pulse",
    "Quartz",
    "Ridge",
    "Sable",
    "Terra",
    "Umber",
    "Vector",
    "Willow",
    "Xenon",
    "Yonder",
    "Zephyr",
    "Amber",
    "Birch",
    "Cobalt",
    "Dune",
    "Ember",
    "Fjord",
    "Glacier",
    "Harbor",
    "Indigo",
    "Juniper",
    "Kestrel",
    "Lagoon",
]
NOUNS = [
    "Hub",
    "Sensor",
    "Relay",
    "Gateway",
    "Beacon",
    "Switch",
    "Bridge",
    "Panel",
    "Node",
    "Meter",
    "Camera",
    "Lock",
    "Thermostat",
    "Router",
    "Dock",
    "Monitor",
    "Controller",
]
CATEGORIES = {
    "SEN": "Sensors",
    "HUB": "Hubs",
    "SEC": "Security",
    "ENR": "Energy",
    "NET": "Networking",
    "LGT": "Lighting",
    "CLM": "Climate",
    "ACC": "Accessories",
    "IND": "Industrial",
}
CODENAMES = [
    "Albatross",
    "Basilisk",
    "Caravel",
    "Dragonfly",
    "Eclipse",
    "Falconer",
    "Gondola",
    "Halcyon",
    "Ibis",
    "Jackal",
    "Kraken",
    "Lighthouse",
    "Monsoon",
    "Narwhal",
    "Obsidian",
    "Pelican",
    "Quasar",
    "Raven",
    "Saffron",
    "Tamarind",
    "Undertow",
    "Vortex",
    "Wombat",
    "Yarrow",
    "Zenith",
    "Atlas",
    "Bramble",
    "Cinder",
    "Driftwood",
    "Everest",
    "Foxglove",
    "Garnet",
    "Hawthorn",
    "Iceberg",
    "Jasper",
    "Kingfisher",
    "Lynx",
    "Mariner",
    "Nimbus",
    "Orchid",
    "Peregrine",
    "Quill",
    "Riverstone",
    "Sequoia",
    "Thistle",
    "Umbra",
    "Valkyrie",
    "Wildfire",
    "Yeti",
    "Zircon",
]
SECOND = ["North", "Prime", "Two", "Lite", "Core", "Edge"]
DEPARTMENTS = [
    "Platform Engineering",
    "Mobile Engineering",
    "Data Science",
    "Quality Assurance",
    "Customer Support",
    "Field Operations",
    "Supply Chain",
    "Procurement",
    "Finance",
    "Legal",
    "Marketing",
    "Sales Operations",
    "Product Management",
    "Design",
    "Information Security",
    "IT Service Desk",
    "Facilities",
    "Manufacturing",
    "Logistics",
    "Partner Management",
    "Internal Audit",
    "Corporate Communications",
    "Research",
    "Training and Enablement",
]
VENDOR_A = [
    "Acme",
    "Brightline",
    "Crestview",
    "Dunmore",
    "Evergreen",
    "Fairwind",
    "Goldleaf",
    "Highgate",
    "Ironbridge",
    "Juniper",
    "Keystone",
    "Larkspur",
    "Meridian",
    "Northgate",
    "Oakridge",
    "Pinecrest",
    "Quayside",
    "Redwood",
    "Silverline",
    "Thornbury",
]
VENDOR_B = ["Logistics", "Components", "Analytics", "Cloud", "Packaging", "Staffing"]
CITIES = [
    ("Lisbon", "Portugal"),
    ("Madrid", "Spain"),
    ("Lyon", "France"),
    ("Munich", "Germany"),
    ("Warsaw", "Poland"),
    ("Prague", "Czechia"),
    ("Vienna", "Austria"),
    ("Zurich", "Switzerland"),
    ("Dublin", "Ireland"),
    ("Edinburgh", "United Kingdom"),
    ("Oslo", "Norway"),
    ("Stockholm", "Sweden"),
    ("Helsinki", "Finland"),
    ("Tallinn", "Estonia"),
    ("Athens", "Greece"),
    ("Istanbul", "Turkey"),
    ("Cairo", "Egypt"),
    ("Nairobi", "Kenya"),
    ("Lagos", "Nigeria"),
    ("Cape Town", "South Africa"),
    ("Dubai", "United Arab Emirates"),
    ("Doha", "Qatar"),
    ("Riyadh", "Saudi Arabia"),
    ("Karachi", "Pakistan"),
    ("Colombo", "Sri Lanka"),
    ("Dhaka", "Bangladesh"),
    ("Kathmandu", "Nepal"),
    ("Chennai", "India"),
    ("Hyderabad", "India"),
    ("Kolkata", "India"),
    ("Ahmedabad", "India"),
    ("Kochi", "India"),
    ("Jaipur", "India"),
    ("Singapore", "Singapore"),
    ("Kuala Lumpur", "Malaysia"),
    ("Bangkok", "Thailand"),
    ("Jakarta", "Indonesia"),
    ("Manila", "Philippines"),
    ("Ho Chi Minh City", "Vietnam"),
    ("Seoul", "South Korea"),
    ("Osaka", "Japan"),
    ("Taipei", "Taiwan"),
    ("Sydney", "Australia"),
    ("Melbourne", "Australia"),
    ("Auckland", "New Zealand"),
    ("Vancouver", "Canada"),
    ("Toronto", "Canada"),
    ("Montreal", "Canada"),
    ("Austin", "United States"),
    ("Denver", "United States"),
    ("Seattle", "United States"),
    ("Boston", "United States"),
    ("Atlanta", "United States"),
    ("Mexico City", "Mexico"),
    ("Bogota", "Colombia"),
    ("Lima", "Peru"),
    ("Santiago", "Chile"),
    ("Buenos Aires", "Argentina"),
    ("Sao Paulo", "Brazil"),
    ("Montevideo", "Uruguay"),
]
ROLES = [
    "Data Analyst",
    "Product Designer",
    "Product Manager",
    "QA Engineer",
    "Support Specialist",
    "Field Technician",
    "Supply Planner",
    "Buyer",
    "Financial Analyst",
    "Legal Counsel",
    "Marketing Manager",
    "Sales Executive",
    "Security Analyst",
    "IT Administrator",
    "Facilities Coordinator",
    "Production Supervisor",
    "Logistics Coordinator",
    "Partner Manager",
    "Internal Auditor",
    "Communications Specialist",
    "Research Scientist",
    "Technical Trainer",
    "Data Engineer",
    "Machine Learning Engineer",
    "Mobile Developer",
    "Site Reliability Engineer",
    "UX Researcher",
    "Business Analyst",
    "Scrum Master",
    "Account Manager",
]
TOPICS = [
    "the warehouse management system migration",
    "the customer portal redesign",
    "the quarterly pricing review",
    "the supplier onboarding backlog",
    "the firmware release train",
    "the data retention clean-up",
    "the office move",
    "the partner certification programme",
    "the incident review process",
    "the regional launch plan",
    "the support ticket triage rules",
    "the travel budget freeze",
    "the analytics dashboard refresh",
    "the vendor consolidation",
    "the hiring plan",
    "the security audit findings",
    "the energy-saving initiative",
    "the returns process",
]
MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


def human_date(d: date) -> str:
    return f"{d.day} {MONTHS[d.month - 1]} {d.year}"


def inr(lakh: float) -> str:
    return f"INR {lakh:,.1f} lakh" if lakh < 100 else f"INR {lakh / 100:,.2f} crore"


# ---------------------------------------------------------------------- questions


@dataclass
class Questions:
    items: list[dict[str, object]] = field(default_factory=list)

    def add(
        self,
        qid: str,
        category: str,
        question: str,
        facts: list[list[str]],
        source: str,
        section: str | None = None,
    ) -> None:
        src: dict[str, str] = {"source": source}
        if section:
            src["section"] = section
        self.items.append(
            {
                "id": qid,
                "category": category,
                "question": question,
                "expected_status": "answered",
                "facts": facts,
                "sources": [src],
                "reference": "; ".join(" / ".join(group) for group in facts),
            }
        )


QUESTIONS = Questions()


def maybe_ask(probability: float) -> bool:
    return rng.random() < probability


# ---------------------------------------------------------------------- catalogue (CSV)


def build_catalog() -> None:
    path = OUT / "catalog" / "product_catalog_full.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    used: set[str] = set()
    rows = []
    while len(rows) < 3000:
        code = rng.choice(list(CATEGORIES))
        sku = f"OX-{code}-{rng.randint(1000, 9999)}"
        if sku in used:
            continue
        used.add(sku)
        name = f"{rng.choice(ADJECTIVES)} {rng.choice(NOUNS)} {rng.choice(['S', 'M', 'L', 'X', 'Pro', 'Mini'])}{rng.randint(1, 9)}"
        price = rng.randrange(499, 89_999, 100)
        warranty = rng.choice([6, 12, 18, 24, 36])
        launched = date(2019, 1, 1) + timedelta(days=rng.randint(0, 2500))
        status = rng.choice(["Active"] * 5 + ["End of sale", "Pre-order"])
        watts = rng.choice([0.5, 1.2, 2.5, 4, 6, 9, 12, 18, 25, 40])
        rows.append(
            [sku, name, CATEGORIES[code], price, warranty, launched.isoformat(), status, watts]
        )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "SKU",
                "Product",
                "Category",
                "List price (INR)",
                "Warranty (months)",
                "Launch date",
                "Status",
                "Power (W)",
            ]
        )
        writer.writerows(rows)
    for i, (sku, name, _c, price, warranty, _l, _s, _w) in enumerate(rng.sample(rows, 30)):
        if i % 2 == 0:
            QUESTIONS.add(
                f"cat-{i:02d}",
                "catalog",
                f"What is the list price of SKU {sku}?",
                [[f"{price:,}", str(price)]],
                "catalog/" + path.name,
            )
        else:
            QUESTIONS.add(
                f"cat-{i:02d}",
                "catalog",
                f"How long is the warranty on {name} ({sku})?",
                [[f"{warranty} months", str(warranty)]],
                "catalog/" + path.name,
            )


# ---------------------------------------------------------------------- support KB (HTML)


def build_kb() -> None:
    folder = OUT / "support"
    folder.mkdir(parents=True, exist_ok=True)
    codes = rng.sample(range(1000, 9999), 500)
    for n, code in enumerate(codes):
        product = f"{rng.choice(ADJECTIVES)} {rng.choice(NOUNS)}"
        error = f"E-{code}"
        trigger = rng.choice(
            [
                "a firmware update",
                "a power cut",
                "pairing a new device",
                "a network change",
                "factory reset",
                "moving it to another room",
                "a daylight-saving time change",
            ]
        )
        hold = rng.choice([5, 8, 10, 12, 15, 20, 30])
        firmware = f"{rng.randint(3, 7)}.{rng.randint(0, 9)}.{rng.randint(0, 20)}"
        led = rng.choice(["blinks amber twice", "stays solid red", "pulses blue", "flashes white"])
        port = rng.choice(["8883", "1883", "443", "5683", "9443"])
        kb_id = f"KB-{20000 + n}"
        title = f"{kb_id}: {product} shows error {error} after {trigger}"
        body = f"""<!doctype html><html><head><title>{html.escape(title)}</title></head><body>
<h1>{html.escape(title)}</h1>
<p>{COMPANY} customer support knowledge base. Applies to: {product} (all models).</p>
<h2>Symptoms</h2>
<p>After {trigger}, the {product} reports error {error} in the Orbitra app and the status LED {led}.
Devices paired to it may go offline. Customers usually notice within a few minutes.</p>
<h2>Cause</h2>
<p>Error {error} means the {product} cannot reach the Orbitra cloud service on port {port}.
It is most often caused by a stale network configuration that survives {trigger}.</p>
<h2>Resolution</h2>
<ol>
<li>Hold the reset button on the {product} for {hold} seconds until the LED changes colour.</li>
<li>Reconnect the {product} to Wi-Fi in the Orbitra app.</li>
<li>Update the firmware to version {firmware} or later; this version fixes error {error} permanently.</li>
<li>If the error returns, check that outbound port {port} is open on the customer's router.</li>
</ol>
<h2>Escalation</h2>
<p>If these steps do not clear error {error}, escalate to Tier 2 support with the device serial number
and the time the error first appeared.</p>
</body></html>
"""
        name = f"{kb_id.lower()}-{error.lower()}.html"
        (folder / name).write_text(body, encoding="utf-8")
        if maybe_ask(0.07):
            if rng.random() < 0.5:
                QUESTIONS.add(
                    f"kb-{code}",
                    "support",
                    f"How long should the reset button be held to fix error {error} on the {product}?",
                    [[f"{hold} seconds"]],
                    f"support/{name}",
                    "Resolution",
                )
            else:
                QUESTIONS.add(
                    f"kb-{code}",
                    "support",
                    f"Which firmware version fixes error {error} on the {product}?",
                    [[firmware]],
                    f"support/{name}",
                    "Resolution",
                )


# ---------------------------------------------------------------------- projects (DOCX)


def build_projects() -> None:
    folder = OUT / "projects"
    folder.mkdir(parents=True, exist_ok=True)
    names = [f"{a} {b}" for a in CODENAMES for b in SECOND]
    for n, codename in enumerate(rng.sample(names, 150)):
        dept = rng.choice(DEPARTMENTS)
        budget = rng.choice([35, 48, 60, 75, 90, 120, 150, 220, 340, 480, 650])  # lakh
        spent = round(budget * rng.uniform(0.2, 0.95), 1)
        start = date(2025, 1, 1) + timedelta(days=rng.randint(0, 500))
        milestones = [
            ("Design sign-off", start + timedelta(days=rng.randint(20, 60))),
            ("Pilot launch", start + timedelta(days=rng.randint(90, 180))),
            ("General availability", start + timedelta(days=rng.randint(200, 330))),
        ]
        risk = rng.choice(
            [
                "supplier lead times for the main chipset",
                "availability of test devices",
                "regulatory certification in two markets",
                "integration with the billing system",
                "staffing of the data team",
                "currency exposure on imported parts",
            ]
        )
        status = rng.choice(["Green", "Green", "Amber", "Red"])
        doc = docx.Document()
        doc.core_properties.title = f"Project {codename} status report"
        doc.add_heading(f"Project {codename} - status report", level=0)
        doc.add_paragraph(
            f"{COMPANY}. Sponsor: {dept}. Start date: {human_date(start)}. Overall status: {status}."
        )
        doc.add_heading("Summary", level=1)
        doc.add_paragraph(
            f"Project {codename} delivers a new capability for the {dept} department. "
            f"This report covers progress, budget, milestones and risks as of the latest review."
        )
        doc.add_heading("Budget", level=1)
        doc.add_paragraph(
            f"The approved budget for Project {codename} is {inr(budget)}. "
            f"Spend to date is {inr(spent)}, which is within the approved plan."
        )
        doc.add_heading("Milestones", level=1)
        table = doc.add_table(rows=1, cols=3)
        for cell, text in zip(
            table.rows[0].cells, ["Milestone", "Due date", "Status"], strict=True
        ):
            cell.text = text
        for label, due in milestones:
            cells = table.add_row().cells
            cells[0].text, cells[1].text = label, human_date(due)
            cells[2].text = rng.choice(["Done", "On track", "At risk"])
        doc.add_heading("Risks", level=1)
        doc.add_paragraph(
            f"The top risk for Project {codename} is {risk}. A mitigation plan is reviewed every two weeks."
        )
        name = f"project-{codename.lower().replace(' ', '-')}-status.docx"
        doc.save(str(folder / name))
        if maybe_ask(0.15):
            if rng.random() < 0.6:
                QUESTIONS.add(
                    f"prj-{n:03d}",
                    "project",
                    f"What is the approved budget for Project {codename}?",
                    [[inr(budget).replace("INR ", "")]],
                    f"projects/{name}",
                    "Budget",
                )
            else:
                label, due = milestones[2]
                QUESTIONS.add(
                    f"prj-{n:03d}",
                    "project",
                    f"When is general availability due for Project {codename}?",
                    [[human_date(due)]],
                    f"projects/{name}",
                    "Milestones",
                )


# ---------------------------------------------------------------------- contracts (PDF)


def _pdf_writers(pdf: FPDF) -> tuple[Callable[[str], None], Callable[[str], None]]:
    def heading(text: str) -> None:
        pdf.set_font("Helvetica", "B", 13)
        pdf.multi_cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)

    def para(text: str) -> None:
        pdf.multi_cell(0, 6, text, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

    return heading, para


def build_contracts() -> None:
    folder = OUT / "contracts"
    folder.mkdir(parents=True, exist_ok=True)
    vendors = [f"{a} {b}" for a in VENDOR_A for b in VENDOR_B]
    for n, vendor in enumerate(rng.sample(vendors, 120)):
        start = date(2024, 1, 1) + timedelta(days=rng.randint(0, 700))
        years = rng.choice([1, 2, 3])
        end = start.replace(year=start.year + years) - timedelta(days=1)
        notice = rng.choice([30, 45, 60, 90, 120])
        net = rng.choice([30, 45, 60])
        uptime = rng.choice(["99.5%", "99.9%", "99.95%"])
        cap = rng.choice([25, 50, 100, 200])  # lakh
        pdf = FPDF()
        pdf.set_title(f"Master services agreement - {vendor}")
        pdf.set_auto_page_break(auto=True, margin=20)
        pdf.add_page()
        heading, para = _pdf_writers(pdf)
        pdf.set_font("Helvetica", "B", 16)
        pdf.multi_cell(0, 9, f"Master Services Agreement: {vendor}", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        para(f"Between {COMPANY} and {vendor} Pvt. Ltd. (a fictional supplier).")
        heading("1. Term")
        para(
            f"This agreement with {vendor} starts on {human_date(start)} and expires on {human_date(end)}, "
            f"unless renewed in writing at least {notice} days before expiry."
        )
        heading("2. Termination")
        para(
            f"Either party may terminate the agreement with {vendor} by giving {notice} days' written notice. "
            "Termination for material breach is possible with 15 days' notice if the breach is not cured."
        )
        heading("3. Payment terms")
        para(
            f"Invoices from {vendor} are payable within {net} days of receipt (Net {net}). "
            "Late payments accrue interest at 1% per month."
        )
        pdf.add_page()
        heading("4. Service levels")
        para(
            f"{vendor} guarantees monthly availability of {uptime} for hosted services. "
            "Service credits of 5% of the monthly fee apply for each 0.1% below the target."
        )
        heading("5. Liability")
        para(
            f"The total liability of {vendor} under this agreement is capped at {inr(cap)}, "
            "except for breaches of confidentiality and data protection."
        )
        heading("6. Data protection")
        para(
            "Personal data is processed only on documented instructions and deleted within 30 days "
            "of the end of the agreement."
        )
        name = f"msa-{vendor.lower().replace(' ', '-')}.pdf"
        pdf.output(str(folder / name))
        if maybe_ask(0.2):
            kind = rng.random()
            if kind < 0.4:
                QUESTIONS.add(
                    f"msa-{n:03d}",
                    "contract",
                    f"What is the termination notice period in the agreement with {vendor}?",
                    [[f"{notice} days"]],
                    f"contracts/{name}",
                )
            elif kind < 0.7:
                QUESTIONS.add(
                    f"msa-{n:03d}",
                    "contract",
                    f"When does the agreement with {vendor} expire?",
                    [[human_date(end)]],
                    f"contracts/{name}",
                )
            else:
                QUESTIONS.add(
                    f"msa-{n:03d}",
                    "contract",
                    f"What are the payment terms for invoices from {vendor}?",
                    [[f"{net} days", f"net {net}"]],
                    f"contracts/{name}",
                )


# ---------------------------------------------------------------------- manuals (Markdown)


def build_manuals() -> None:
    folder = OUT / "manuals"
    folder.mkdir(parents=True, exist_ok=True)
    for n, dept in enumerate(DEPARTMENTS):
        oncall = rng.choice([3, 5, 7, 10, 14])
        approval = rng.choice([2, 3, 5, 8, 10, 15])  # lakh
        sla = rng.choice([2, 4, 8, 24, 48])
        review = rng.choice(["weekly", "fortnightly", "monthly", "quarterly"])
        retention = rng.choice([90, 180, 365, 730])
        headcount = rng.randint(12, 140)
        lines = [
            f"# {dept} operating manual",
            "",
            f"{COMPANY}. Owner: Head of {dept}. Applies to everyone in {dept} ({headcount} people).",
            "",
            "## Purpose",
            f"This manual describes how {dept} plans, approves and reviews its work. It complements, "
            "and never overrides, company-wide policies.",
            "",
            "## On-call",
            f"{dept} runs an on-call rotation of {oncall} days per person. Hand-overs happen on Monday at "
            "10:00 local time with a written summary of open incidents.",
            "",
            "## Spending approvals",
            f"In {dept}, purchases above {inr(approval)} need approval from the department head before "
            "a purchase order is raised. Smaller purchases are approved by the team lead.",
            "",
            "## Response times",
            f"Requests sent to {dept} through the service portal receive a first response within {sla} "
            "working hours.",
            "",
            "## Reviews",
            f"{dept} holds a {review} operating review covering goals, risks, spend and staffing.",
            "",
            "## Records",
            f"Working records of {dept} are kept for {retention} days unless a legal hold applies.",
            "",
        ]
        for k in range(10):  # long, realistic filler: how-to sections with their own facts
            topic = rng.choice(TOPICS)
            lines += [
                f"## Procedure {k + 1}: {topic.capitalize()}",
                f"For {topic}, {dept} assigns a single accountable owner and publishes a plan in the "
                f"team space within {rng.randint(2, 10)} working days. Progress is reported in the "
                f"{review} review. Changes that affect another department need that department's "
                "written agreement before work starts. Lessons learned are recorded at the end and "
                "shared with the Training and Enablement team.",
                "",
            ]
        name = f"{dept.lower().replace(' ', '-')}-operating-manual.md"
        (folder / name).write_text("\n".join(lines), encoding="utf-8")
        kind = n % 3
        if kind == 0:
            QUESTIONS.add(
                f"man-{n:02d}",
                "manual",
                f"How long is an on-call rotation in {dept}?",
                [[f"{oncall} days"]],
                f"manuals/{name}",
                "On-call",
            )
        elif kind == 1:
            QUESTIONS.add(
                f"man-{n:02d}",
                "manual",
                f"Above what amount do purchases in {dept} need the department head's approval?",
                [[inr(approval).replace("INR ", "")]],
                f"manuals/{name}",
                "Spending approvals",
            )
        else:
            QUESTIONS.add(
                f"man-{n:02d}",
                "manual",
                f"How quickly does {dept} respond to service portal requests?",
                [[f"{sla} working hours"]],
                f"manuals/{name}",
                "Response times",
            )


# ---------------------------------------------------------------------- minutes (Markdown)


def build_minutes() -> None:
    folder = OUT / "minutes"
    folder.mkdir(parents=True, exist_ok=True)
    used: set[tuple[str, date]] = set()
    n = 0
    while n < 350:
        dept = rng.choice(DEPARTMENTS)
        day = date(2025, 1, 6) + timedelta(days=rng.randint(0, 600))
        if (dept, day) in used or day.weekday() > 4:
            continue
        used.add((dept, day))
        topic = rng.choice(TOPICS)
        deadline = day + timedelta(days=rng.randint(14, 120))
        decision = rng.choice(
            [
                f"approve {topic} with a phased rollout",
                f"pause {topic} until the next budget cycle",
                f"move {topic} to an external partner",
                f"expand {topic} to two more regions",
            ]
        )
        owner = rng.choice(ROLES)
        lines = [
            f"# {dept} meeting minutes - {human_date(day)}",
            "",
            f"{COMPANY}. Attendees: {rng.randint(4, 14)} members of {dept}. Chair: Head of {dept}.",
            "",
            "## Discussion",
            f"The team reviewed {topic}. Updates were presented on progress, open risks and the "
            "impact on other departments. Several attendees asked for clearer ownership.",
            "",
            "## Decisions",
            f"The {dept} meeting on {human_date(day)} decided to {decision}, with completion by "
            f"{human_date(deadline)}.",
            "",
            "## Action items",
            f"- The {owner} will circulate a written plan within five working days.",
            "- Risks will be added to the department risk register.",
            "",
        ]
        name = f"minutes-{dept.lower().replace(' ', '-')}-{day.isoformat()}.md"
        (folder / name).write_text("\n".join(lines), encoding="utf-8")
        if maybe_ask(0.06):
            QUESTIONS.add(
                f"min-{n:03d}",
                "minutes",
                f"What was the completion date set by the {dept} meeting on {human_date(day)}?",
                [[human_date(deadline)]],
                f"minutes/{name}",
                "Decisions",
            )
        n += 1


# ---------------------------------------------------------------------- offices (XLSX)


def build_offices() -> None:
    folder = OUT / "offices"
    folder.mkdir(parents=True, exist_ok=True)
    offices, holidays, facilities = [], [], []
    for city, country in CITIES:
        seats = rng.randrange(40, 900, 10)
        opened = rng.randint(2008, 2025)
        floors = rng.randint(1, 12)
        offices.append(
            (
                city,
                country,
                seats,
                opened,
                floors,
                f"facilities-{city.lower().replace(' ', '')}@orbitra.example",
            )
        )
        rooms = rng.randint(4, 60)
        facilities.append((city, rooms, rng.choice(["Yes", "No"]), rng.randint(10, 300)))
        for k in range(rng.randint(6, 12)):
            d = date(2026, 1, 1) + timedelta(days=rng.randint(0, 364))
            holidays.append((d.isoformat(), f"{country} public holiday {k + 1}", city))
        if maybe_ask(0.25):
            QUESTIONS.add(
                f"off-{city.lower().replace(' ', '-')}",
                "offices",
                f"How many seats does the Orbitra {city} office have?",
                [[f"{seats:,}", str(seats)]],
                "offices/global_offices.xlsx",
            )
    with pd.ExcelWriter(folder / "global_offices.xlsx", engine="openpyxl") as writer:
        pd.DataFrame(
            offices,
            columns=["City", "Country", "Seat capacity", "Opened", "Floors", "Facilities contact"],
        ).to_excel(writer, sheet_name="Offices", index=False)
        pd.DataFrame(
            facilities, columns=["City", "Meeting rooms", "Lab space", "Parking spaces"]
        ).to_excel(writer, sheet_name="Facilities", index=False)
        pd.DataFrame(holidays, columns=["Date", "Holiday", "Office"]).to_excel(
            writer, sheet_name="Holidays 2026", index=False
        )


# ---------------------------------------------------------------------- HR only


HR_FILES: list[str] = []


def build_hr() -> None:
    folder = OUT / "hr"
    folder.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Compensation bands by role and level (HR only)",
        "",
        f"{COMPANY}. Confidential. Bands are annual base salary; reviewed every April.",
        "",
    ]
    for role in ROLES:
        lines += [f"## {role}", ""]
        base = rng.randint(6, 18)
        for level in range(1, 6):
            low = base + (level - 1) * rng.randint(5, 9)
            high = low + rng.randint(4, 10)
            lines.append(f"- {role}, level {level}: INR {low} to {high} lakh per year.")
            if level == 3 and maybe_ask(0.35):
                QUESTIONS.add(
                    f"hr-{role.lower().replace(' ', '-')}",
                    "hr",
                    f"What is the salary band for a level 3 {role}?",
                    [[f"{low} to {high} lakh"]],
                    "hr/compensation-bands-all-roles.md",
                    role,
                )
        lines.append("")
    (folder / "compensation-bands-all-roles.md").write_text("\n".join(lines), encoding="utf-8")
    HR_FILES.append("hr/compensation-bands-all-roles.md")

    doc = docx.Document()
    doc.core_properties.title = "Performance calibration guide (HR only)"
    doc.add_heading("Performance calibration guide (HR only)", level=0)
    doc.add_paragraph(f"{COMPANY}. Confidential.")
    doc.add_heading("Rating distribution", level=1)
    doc.add_paragraph(
        "Calibration targets: 10% Exceptional, 25% Strong, 55% Solid, 10% Developing."
    )
    doc.add_heading("Calibration meetings", level=1)
    doc.add_paragraph(
        "Calibration meetings are held in the second week of March. Managers submit draft "
        "ratings five working days before their calibration meeting."
    )
    doc.save(str(folder / "performance-calibration-guide.docx"))
    HR_FILES.append("hr/performance-calibration-guide.docx")
    QUESTIONS.add(
        "hr-calibration",
        "hr",
        "What share of employees is targeted for the Exceptional rating in calibration?",
        [["10%"]],
        "hr/performance-calibration-guide.docx",
        "Rating distribution",
    )


# ---------------------------------------------------------------------- main


OFF_TOPIC = [
    "What is the boiling point of mercury?",
    "Who wrote the novel Middlemarch?",
    "How many moons does Neptune have?",
    "What is the capital of Mongolia?",
    "How do I bake sourdough bread?",
    "What is the offside rule in football?",
    "Which planet has the longest day?",
    "What is the population of Iceland?",
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    build_catalog()
    build_kb()
    build_projects()
    build_contracts()
    build_manuals()
    build_minutes()
    build_offices()
    build_hr()
    for i, question in enumerate(OFF_TOPIC):
        QUESTIONS.items.append(
            {
                "id": f"off-topic-{i}",
                "category": "off_topic",
                "question": question,
                "expected_status": "refused",
                "facts": [],
                "sources": [],
                "reference": "",
            }
        )
    DATASET.parent.mkdir(parents=True, exist_ok=True)
    with DATASET.open("w", encoding="utf-8", newline="\n") as handle:
        for item in QUESTIONS.items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    (OUT / "hr_only.txt").write_text("\n".join(HR_FILES) + "\n", encoding="utf-8")
    files = [p for p in OUT.rglob("*") if p.is_file() and p.name != "hr_only.txt"]
    size = sum(p.stat().st_size for p in files)
    print(f"{len(files)} documents ({size / 1_048_576:.1f} MB) in {OUT}")
    print(f"{len(QUESTIONS.items)} questions with known answers in {DATASET}")


if __name__ == "__main__":
    main()
