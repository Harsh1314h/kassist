"""Hard limits on the work one uploaded file may cause.

The upload size limit alone does not bound that work: a few megabytes can expand into
gigabytes (DOCX and XLSX are zip archives — the classic "zip bomb"), a small PDF can
declare tens of thousands of pages, and 25 MB of plain text is hours of CPU embedding.
Each limit is checked as early as the format allows, before the expensive step, and a
breach is the *document's* fault: it is reported to the uploader, not logged as a crash.

Not covered here: a wall-clock timeout on parsing. A parser running in a worker thread
cannot be cancelled from outside; that needs a separate worker process (ADR-0011).
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass

from kassist.ingestion.errors import FileTooLargeError

_MB = 1_048_576


@dataclass(frozen=True, slots=True)
class ParseLimits:
    max_uncompressed_bytes: int = 100 * _MB  # total size of a zip-based file once unpacked
    max_archive_entries: int = 2_000  # files inside a DOCX/XLSX archive
    max_pdf_pages: int = 2_000
    max_table_rows: int = 100_000  # CSV rows, or XLSX rows summed over all sheets
    max_chunks: int = 5_000  # chunks to embed for one document


DEFAULT_LIMITS = ParseLimits()


def check_archive(data: bytes, limits: ParseLimits, kind: str) -> None:
    """Reject a zip-based document that would unpack beyond the limits.

    Reads only the archive's directory (no decompression). The declared sizes can be
    trusted as an upper bound: Python's zip reader never yields more than the declared
    size of an entry. A file that is not a zip at all raises `zipfile.BadZipFile`, which
    the caller reports as an unreadable document.
    """
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
    if len(entries) > limits.max_archive_entries:
        raise FileTooLargeError(
            f"{kind} contains {len(entries):,} internal files; "
            f"the limit is {limits.max_archive_entries:,}"
        )
    unpacked = sum(entry.file_size for entry in entries)
    if unpacked > limits.max_uncompressed_bytes:
        raise FileTooLargeError(
            f"{kind} unpacks to {unpacked / _MB:,.0f} MB; "
            f"the limit is {limits.max_uncompressed_bytes / _MB:,.0f} MB"
        )
