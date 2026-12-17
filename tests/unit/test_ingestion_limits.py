"""A file inside the upload size limit must not be able to exhaust the server.

Each test builds a small file that would expand into far more work than its size
suggests, and checks that it is rejected before the expensive step.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import AsyncIterator

import pandas as pd
import pytest
from fpdf import FPDF

from kassist.ingestion.errors import FileTooLargeError
from kassist.ingestion.limits import ParseLimits
from kassist.ingestion.loaders import load_document
from kassist.ingestion.service import IngestionService
from kassist.knowledge.registry import DocumentStatus
from tests.fakes import make_service

_MB = 1_048_576


def _zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    return buf.getvalue()


@pytest.mark.parametrize("filename", ["bomb.docx", "bomb.xlsx"])
def test_zip_bomb_is_rejected_before_unpacking(filename: str) -> None:
    bomb = _zip({"word/document.xml": b"\0" * (3 * _MB)})  # 3 MB of zeros, a few KB zipped
    assert len(bomb) < 10_000

    with pytest.raises(FileTooLargeError, match="unpacks to 3 MB"):
        load_document(bomb, filename, ParseLimits(max_uncompressed_bytes=_MB))


def test_archive_with_too_many_entries_is_rejected() -> None:
    crowded = _zip({f"part{i}.xml": b"<x/>" for i in range(6)})

    with pytest.raises(FileTooLargeError, match="6 internal files"):
        load_document(crowded, "crowded.docx", ParseLimits(max_archive_entries=5))


def test_pdf_with_too_many_pages_is_rejected() -> None:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=11)
    for _ in range(3):
        pdf.add_page()
        pdf.cell(text="page")

    with pytest.raises(FileTooLargeError, match="3 pages; the limit is 2"):
        load_document(bytes(pdf.output()), "long.pdf", ParseLimits(max_pdf_pages=2))


def test_csv_with_too_many_rows_is_rejected() -> None:
    csv = ("sku,price\n" + "".join(f"A{i},{i}\n" for i in range(50))).encode()

    with pytest.raises(FileTooLargeError, match="more than 10 rows"):
        load_document(csv, "big.csv", ParseLimits(max_table_rows=10))
    assert len(load_document(csv, "big.csv", ParseLimits(max_table_rows=50)).blocks) == 50


def test_xlsx_rows_are_counted_across_sheets() -> None:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame({"n": range(20)}).to_excel(writer, sheet_name="a", index=False)
        pd.DataFrame({"n": range(10)}).to_excel(writer, sheet_name="b", index=False)
    data = buf.getvalue()

    with pytest.raises(FileTooLargeError, match="more than 25 rows"):
        load_document(data, "two_sheets.xlsx", ParseLimits(max_table_rows=25))
    assert len(load_document(data, "two_sheets.xlsx", ParseLimits(max_table_rows=30)).blocks) == 30


def test_xlsx_parsing_uses_defusedxml() -> None:
    """openpyxl only hardens its XML parser when `defusedxml` is installed. If the
    dependency is ever dropped, this fails instead of the protection silently going."""
    from openpyxl.xml import DEFUSEDXML

    assert DEFUSEDXML is True


@pytest.fixture
async def service() -> AsyncIterator[IngestionService]:
    svc = make_service(limits=ParseLimits(max_chunks=1))
    yield svc
    await svc.store.close()
    await svc.registry.close()


async def test_document_with_too_many_chunks_fails_without_embedding(
    service: IngestionService,
) -> None:
    two_sections = b"# Handbook\n\n## Leave\n24 days of annual leave.\n\n## Remote\nUp to 3 days.\n"

    result = await service.ingest(two_sections, "handbook.md")

    assert result.status is DocumentStatus.FAILED
    assert "2 chunks; the limit is 1" in (result.error or "")
    assert service._dense.calls == 0  # type: ignore[attr-defined]
    assert await service.store.count(result.document_id) == 0
