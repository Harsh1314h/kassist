"""File-type dispatch. Add a format = write a loader + one line in `_LOADERS`."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import PurePath

from kassist.ingestion.errors import DocumentParseError, IngestionError, UnsupportedFileTypeError
from kassist.ingestion.limits import DEFAULT_LIMITS, ParseLimits
from kassist.ingestion.loaders.docx import load_docx
from kassist.ingestion.loaders.html import load_html
from kassist.ingestion.loaders.pdf import load_pdf
from kassist.ingestion.loaders.tabular import load_csv, load_xlsx
from kassist.ingestion.loaders.text import load_markdown, load_text
from kassist.ingestion.models import ParsedDocument

Loader = Callable[[bytes, ParseLimits], ParsedDocument]


def _plain(loader: Callable[[bytes], ParsedDocument]) -> Loader:
    """Adapter for formats whose parsing work is bounded by the upload size alone."""

    def load(data: bytes, _limits: ParseLimits) -> ParsedDocument:
        return loader(data)

    return load


_LOADERS: dict[str, Loader] = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".html": _plain(load_html),
    ".htm": _plain(load_html),
    ".md": _plain(load_markdown),
    ".markdown": _plain(load_markdown),
    ".txt": _plain(load_text),
    ".csv": load_csv,
    ".xlsx": load_xlsx,
}

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(_LOADERS)


def extension_of(filename: str) -> str:
    return PurePath(filename).suffix.lower()


def is_supported(filename: str) -> bool:
    return extension_of(filename) in _LOADERS


def load_document(
    data: bytes, filename: str, limits: ParseLimits = DEFAULT_LIMITS
) -> ParsedDocument:
    """Parse `data` using the loader for `filename`'s extension.

    Library-specific exceptions (corrupt zip, bad PDF xref, encoding...) are
    normalised to `DocumentParseError` so callers handle exactly one failure type.
    A file that exceeds `limits` raises `FileTooLargeError` before the costly step.
    """
    loader = _LOADERS.get(extension_of(filename))
    if loader is None:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{extension_of(filename) or filename}'. Supported: {supported}"
        )
    try:
        return loader(data, limits)
    except IngestionError:
        raise
    except Exception as exc:
        raise DocumentParseError(f"Could not parse {filename}: {type(exc).__name__}") from exc


__all__ = ["SUPPORTED_EXTENSIONS", "extension_of", "is_supported", "load_document"]
