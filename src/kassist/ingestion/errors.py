"""Ingestion failures that are the *document's* fault, not the system's.

These are reported back to the uploader (HTTP 4xx / failed status with a reason).
Anything else is an internal error and is logged with a stack trace.
"""

from __future__ import annotations


class IngestionError(Exception):
    """Base class for expected, user-facing ingestion failures."""


class UnsupportedFileTypeError(IngestionError):
    pass


class FileTooLargeError(IngestionError):
    """Over the upload size limit — or within it, but more than the service will process
    once unpacked or parsed (pages, rows, chunks; see `kassist.ingestion.limits`)."""


class DocumentParseError(IngestionError):
    """The file is corrupt, encrypted or otherwise unreadable."""


class EmptyDocumentError(IngestionError):
    """Parsed fine but contains no extractable text (e.g. a scanned PDF)."""
