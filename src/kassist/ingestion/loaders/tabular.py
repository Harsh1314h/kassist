"""Structured data (CSV, XLSX): one ROW block per record.

Each row is serialised as `Column: value | Column: value` so that a chunk of rows
is self-describing — the embedding knows "Price: 499" is a price, and the LLM can
quote it. The chunker packs consecutive rows into chunks and cites row ranges.
"""

from __future__ import annotations

import io

import pandas as pd

from kassist.ingestion.errors import FileTooLargeError
from kassist.ingestion.limits import ParseLimits, check_archive
from kassist.ingestion.loaders._util import decode, serialise_row
from kassist.ingestion.models import Block, BlockKind, ParsedDocument, SourceType


def _check_rows(rows: int, limits: ParseLimits) -> None:
    if rows > limits.max_table_rows:
        raise FileTooLargeError(
            f"Table has more than {limits.max_table_rows:,} rows; split it into smaller files"
        )


def _frame_to_blocks(frame: pd.DataFrame, sheet: str | None) -> list[Block]:
    frame = frame.dropna(how="all").fillna("")
    headers = [str(c) for c in frame.columns]
    path = (sheet,) if sheet else ()
    blocks: list[Block] = []
    # Data row 1 is the first row under the header, matching what a user sees
    # in Excel (header on row 1 → data row 1 is spreadsheet row 2).
    for row_number, values in enumerate(frame.astype(str).itertuples(index=False), start=1):
        text = serialise_row(headers, list(values))
        if text:
            blocks.append(Block(text=text, kind=BlockKind.ROW, heading_path=path, row=row_number))
    return blocks


def load_csv(data: bytes, limits: ParseLimits) -> ParsedDocument:
    # Read one row past the limit: enough to know it was exceeded, never the whole file.
    frame = pd.read_csv(
        io.StringIO(decode(data)),
        dtype=str,
        keep_default_na=False,
        sep=None,
        engine="python",
        nrows=limits.max_table_rows + 1,
    )
    _check_rows(len(frame), limits)
    return ParsedDocument(source_type=SourceType.CSV, blocks=_frame_to_blocks(frame, None))


def load_xlsx(data: bytes, limits: ParseLimits) -> ParsedDocument:
    check_archive(data, limits, "XLSX")  # an .xlsx is a zip archive: bound it before unpacking
    sheets = pd.read_excel(
        io.BytesIO(data),
        sheet_name=None,
        dtype=str,
        engine="openpyxl",
        nrows=limits.max_table_rows + 1,  # per sheet
    )
    _check_rows(sum(len(frame) for frame in sheets.values()), limits)
    blocks: list[Block] = []
    for name, frame in sheets.items():
        blocks.extend(_frame_to_blocks(frame, str(name)))
    return ParsedDocument(source_type=SourceType.XLSX, blocks=blocks)
