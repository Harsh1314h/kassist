"""Generate the binary sample documents (PDF, DOCX, XLSX) in data/samples/.

Text formats (MD, HTML, CSV) are committed as-is; binary formats are generated so
the repository stays diff-friendly and the content is reviewable here.

    uv run python scripts/build_sample_corpus.py
"""

from __future__ import annotations

from pathlib import Path

import docx
import pandas as pd
from fpdf import FPDF

OUT = Path(__file__).resolve().parent.parent / "data" / "samples"

TRAVEL_POLICY: list[tuple[str, list[str]]] = [
    (
        "Travel and Expense Policy",
        [
            "Orbitra Labs (a fictional company). Applies to all employees travelling on company "
            "business. Owner: Finance. Effective 1 January 2026.",
            "All business travel must be approved in the travel portal by the employee's manager "
            "before any booking is made.",
        ],
    ),
    (
        "1. Flights",
        [
            "Economy class is the default for all flights.",
            "Business class is allowed for flights with a scheduled duration of more than 6 hours, "
            "with prior approval from a Vice President.",
            "Flights must be booked at least 14 days in advance where possible; bookings made "
            "fewer than 7 days before departure require a written justification.",
        ],
    ),
    (
        "2. Hotels",
        [
            "Nightly hotel limits, including taxes: Tier 1 cities (Mumbai, Delhi NCR, Bengaluru) "
            "INR 9,000; Tier 2 cities INR 6,000; international travel USD 220.",
            "Employees should use hotels from the preferred-partner list in the travel portal.",
        ],
    ),
    (
        "3. Daily allowance",
        [
            "The daily allowance (per diem) for meals and local transport is INR 2,500 for "
            "domestic travel and USD 75 for international travel.",
            "The per diem is not paid for days on which meals are provided by a client or "
            "an event organiser.",
        ],
    ),
    (
        "4. Expense claims",
        [
            "Expense claims must be submitted within 30 days of the end of the trip.",
            "Itemised receipts are required for every expense above INR 500.",
            "Claims are reimbursed with the next monthly payroll after approval. Alcohol, "
            "personal entertainment and traffic fines are never reimbursed.",
        ],
    ),
]


def build_pdf() -> None:
    pdf = FPDF()
    pdf.set_title("Travel and Expense Policy")
    pdf.set_auto_page_break(auto=True, margin=20)
    for i, (heading, paragraphs) in enumerate(TRAVEL_POLICY):
        if i in (0, 3):  # put sections 3-4 on page 2 so citations show page numbers
            pdf.add_page()
        pdf.set_font("Helvetica", "B", 16 if i == 0 else 13)
        pdf.multi_cell(0, 9, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        for paragraph in paragraphs:
            pdf.multi_cell(0, 6, paragraph, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
        pdf.ln(3)
    pdf.output(str(OUT / "travel_expense_policy.pdf"))


def build_docx() -> None:
    document = docx.Document()
    document.core_properties.title = "New Joiner Onboarding Guide"
    document.add_heading("New Joiner Onboarding Guide", level=0)
    document.add_paragraph(
        "Orbitra Labs (a fictional company). This guide is for new employees and their managers."
    )

    document.add_heading("Before day one", level=1)
    document.add_paragraph("Sign the offer letter and upload ID documents in the HR portal.")
    document.add_paragraph(
        "Your laptop is shipped 3 working days before your start date.", style="List Bullet"
    )
    document.add_paragraph(
        "Your manager assigns an onboarding buddy from the same team.", style="List Bullet"
    )

    document.add_heading("Week one", level=1)
    document.add_paragraph(
        "Complete the mandatory security awareness training within your first 5 working days. "
        "Access to production systems is granted only after this training is completed."
    )
    document.add_heading("Accounts and owners", level=2)
    table = document.add_table(rows=1, cols=3)
    for cell, text in zip(table.rows[0].cells, ["System", "Owner", "Granted"], strict=True):
        cell.text = text
    for row in [
        ("Email and calendar", "IT Service Desk", "Day 1"),
        ("Source control", "Engineering Manager", "After security training"),
        ("HR portal", "People Operations", "Day 1"),
        ("Production cloud console", "Platform team", "After 30 days and manager approval"),
    ]:
        cells = table.add_row().cells
        for cell, text in zip(cells, row, strict=True):
            cell.text = text

    document.add_heading("First 90 days", level=1)
    document.add_paragraph(
        "Agree 30-60-90 day goals with your manager by the end of week two. "
        "A formal check-in happens at day 45 and a probation review at the end of month six."
    )
    document.save(str(OUT / "onboarding_guide.docx"))


def build_xlsx() -> None:
    offices = pd.DataFrame(
        [
            ("Bengaluru", "Orbitra Tower, Outer Ring Road", 650, "facilities-blr@orbitra.example"),
            ("Pune", "Hinjewadi Phase 2, Block C", 280, "facilities-pune@orbitra.example"),
            ("Gurugram", "Cyber City, Building 9", 220, "facilities-ggn@orbitra.example"),
        ],
        columns=["City", "Address", "Seat capacity", "Facilities contact"],
    )
    holidays = pd.DataFrame(
        [
            ("2026-01-26", "Republic Day", "All offices"),
            ("2026-03-04", "Holi", "Pune, Gurugram"),
            ("2026-08-15", "Independence Day", "All offices"),
            ("2026-10-02", "Gandhi Jayanti", "All offices"),
            ("2026-11-09", "Diwali", "All offices"),
            ("2026-11-01", "Karnataka Rajyotsava", "Bengaluru"),
        ],
        columns=["Date", "Holiday", "Applies to"],
    )
    with pd.ExcelWriter(OUT / "offices_and_holidays.xlsx", engine="openpyxl") as writer:
        offices.to_excel(writer, sheet_name="Offices", index=False)
        holidays.to_excel(writer, sheet_name="Holidays 2026", index=False)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    build_pdf()
    build_docx()
    build_xlsx()
    print(f"Wrote sample documents to {OUT}")
