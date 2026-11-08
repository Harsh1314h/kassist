from __future__ import annotations

import io

import docx
import pandas as pd
import pytest
from fpdf import FPDF

from kassist.ingestion.errors import (
    DocumentParseError,
    EmptyDocumentError,
    UnsupportedFileTypeError,
)
from kassist.ingestion.loaders import load_document
from kassist.ingestion.models import BlockKind, SourceType

# ------------------------------------------------------------------ markdown / text


def test_markdown_tracks_heading_path_and_title() -> None:
    md = b"# Handbook\nIntro.\n\n## Leave\n### Sick leave\n12 days.\n\n## Remote work\n3 days.\n"
    doc = load_document(md, "h.md")

    assert doc.title == "Handbook"
    assert [(b.heading_path, b.text) for b in doc.blocks] == [
        (("Handbook",), "Intro."),
        (("Handbook", "Leave", "Sick leave"), "12 days."),
        (("Handbook", "Remote work"), "3 days."),
    ]


def test_markdown_ignores_headings_inside_code_fences() -> None:
    md = b"## Setup\n```bash\n# not a heading\npip install x\n```\n"
    doc = load_document(md, "readme.md")
    assert len(doc.blocks) == 1
    assert doc.blocks[0].heading_path == ("Setup",)
    assert "# not a heading" in doc.blocks[0].text


def test_text_handles_bom_and_cp1252() -> None:
    assert load_document("﻿hello".encode(), "a.txt").blocks[0].text == "hello"
    assert load_document("café".encode("cp1252"), "b.txt").blocks[0].text == "café"


# ------------------------------------------------------------------ html


def test_html_strips_chrome_keeps_sections_and_serialises_tables() -> None:
    html = b"""<html><head><title>Policy</title><script>evil()</script></head><body>
      <nav>Home | Policies</nav>
      <h1>Security</h1><p>Intro text.</p>
      <h2>Classification</h2>
      <table><tr><th>Level</th><th>Example</th></tr><tr><td>Public</td><td>Website</td></tr></table>
      <ul><li><p>Nested paragraph item</p></li><li>Second</li></ul>
      <footer>copyright</footer></body></html>"""
    doc = load_document(html, "p.html")

    assert doc.title == "Policy"
    text = "\n".join(b.text for b in doc.blocks)
    assert "evil" not in text
    assert "Home | Policies" not in text
    assert "copyright" not in text
    table = next(b for b in doc.blocks if b.kind is BlockKind.TABLE)
    assert table.text == "Level: Public | Example: Website"
    assert table.heading_path == ("Security", "Classification")
    assert text.count("Nested paragraph item") == 1  # not duplicated by <li> and <p>
    assert "- Nested paragraph item\n- Second" in text


# ------------------------------------------------------------------ docx


def _docx_bytes() -> bytes:
    d = docx.Document()
    d.add_heading("Guide", level=0)
    d.add_paragraph("Preamble.")
    d.add_heading("Week one", level=1)
    d.add_paragraph("Do training.")
    d.add_paragraph("Bring ID", style="List Bullet")
    table = d.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "System", "Owner"
    row = table.add_row().cells
    row[0].text, row[1].text = "Email", "IT"
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def test_docx_headings_lists_and_tables_in_order() -> None:
    doc = load_document(_docx_bytes(), "guide.docx")

    assert doc.source_type is SourceType.DOCX
    assert doc.title == "Guide"
    assert [(b.kind, b.heading_path, b.text) for b in doc.blocks] == [
        (BlockKind.TEXT, (), "Preamble."),
        (BlockKind.TEXT, ("Week one",), "Do training.\n\n- Bring ID"),
        (BlockKind.TABLE, ("Week one",), "System: Email | Owner: IT"),
    ]


def test_corrupt_docx_becomes_parse_error() -> None:
    with pytest.raises(DocumentParseError, match=r"broken.docx"):
        load_document(b"not a zip file", "broken.docx")


# ------------------------------------------------------------------ pdf


def _pdf(pages: list[str], title: str | None = None) -> bytes:
    pdf = FPDF()
    if title:
        pdf.set_title(title)
    pdf.set_font("Helvetica", size=11)
    for text in pages:
        pdf.add_page()
        if text:
            pdf.multi_cell(0, 6, text, new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


def test_pdf_one_block_per_page_with_page_numbers() -> None:
    doc = load_document(_pdf(["First page text.", "Second page text."], "Travel"), "t.pdf")

    assert doc.title == "Travel"
    assert [(b.page, b.text) for b in doc.blocks] == [
        (1, "First page text."),
        (2, "Second page text."),
    ]


def test_pdf_without_text_layer_is_reported_as_empty() -> None:
    with pytest.raises(EmptyDocumentError, match="scanned"):
        load_document(_pdf([""]), "scan.pdf")


# ------------------------------------------------------------------ structured


def test_csv_rows_are_self_describing_and_numbered() -> None:
    csv = b"sku,name,price\nA-1,Mini,4999\nA-2,Pro,\n"
    doc = load_document(csv, "catalog.csv")

    assert [(b.kind, b.row, b.text) for b in doc.blocks] == [
        (BlockKind.ROW, 1, "sku: A-1 | name: Mini | price: 4999"),
        (BlockKind.ROW, 2, "sku: A-2 | name: Pro"),  # empty cells are dropped
    ]


def test_xlsx_every_sheet_becomes_a_section() -> None:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame({"City": ["Pune"]}).to_excel(writer, sheet_name="Offices", index=False)
        pd.DataFrame({"Holiday": ["Diwali"]}).to_excel(writer, sheet_name="Holidays", index=False)
    doc = load_document(buf.getvalue(), "o.xlsx")

    assert [(b.heading_path, b.text) for b in doc.blocks] == [
        (("Offices",), "City: Pune"),
        (("Holidays",), "Holiday: Diwali"),
    ]


def test_unsupported_extension() -> None:
    with pytest.raises(UnsupportedFileTypeError, match=r"\.exe"):
        load_document(b"MZ", "setup.exe")


def _pdf_lines(lines: list[str], title: str | None = None) -> bytes:
    pdf = FPDF()
    if title:
        pdf.set_title(title)
    pdf.set_font("Helvetica", size=11)
    pdf.add_page()
    for line in lines:
        if line == "<page>":
            pdf.add_page()
            continue
        pdf.multi_cell(0, 6, line, new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


def test_pdf_numbered_headings_become_sections_across_pages() -> None:
    data = _pdf_lines(
        [
            "Travel Policy",
            "Applies to everyone.",
            "1. Flights",
            "Economy is the default.",
            "1.1 Long haul",
            "Business class over 6 hours.",
            "<page>",
            "Still about long haul flights.",
            "2. Hotels",
            "1. Submit the booking form within 30 days.",  # numbered sentence, not a heading
        ],
        title="Travel Policy",
    )
    doc = load_document(data, "t.pdf")

    assert [(b.page, b.heading_path, b.text) for b in doc.blocks] == [
        (1, (), "Applies to everyone."),
        (1, ("1. Flights",), "Economy is the default."),
        (1, ("1. Flights", "1.1 Long haul"), "Business class over 6 hours."),
        (2, ("1. Flights", "1.1 Long haul"), "Still about long haul flights."),
        (2, ("2. Hotels",), "1. Submit the booking form within 30 days."),
    ]
