"""/v1/documents — upload, inspect and delete documents in the knowledge base.

Uploads return **202 Accepted** with a status URL: the original is stored and the
document queued; the ingestion worker parses and embeds it, so the request is not held
open for large files and a restart loses nothing. Poll `GET /v1/documents/{id}` until
`status` is `indexed` or `failed`.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from pydantic import BaseModel

from kassist.auth.dependencies import AdminPrincipal, require_admin
from kassist.ingestion.errors import FileTooLargeError, UnsupportedFileTypeError
from kassist.ingestion.service import IngestionService, SubmitOutcome
from kassist.ingestion.worker import IngestionWorker
from kassist.knowledge.registry import DocumentRecord, DocumentStatus
from kassist.observability import metrics

# Document management is an admin function: listing would otherwise reveal the titles
# of documents a caller's groups do not grant access to.
router = APIRouter(
    prefix="/v1/documents", tags=["documents"], dependencies=[Depends(require_admin)]
)


class DocumentOut(BaseModel):
    id: str
    source_name: str
    source_type: str
    title: str | None
    status: DocumentStatus
    error: str | None
    size_bytes: int
    chunk_count: int
    acl_groups: list[str]
    content_hash: str
    attempts: int
    uploaded_by: str | None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def of(cls, r: DocumentRecord) -> DocumentOut:
        return cls(
            id=r.id,
            source_name=r.source_name,
            source_type=r.source_type,
            title=r.title,
            status=DocumentStatus(r.status),
            error=r.error,
            size_bytes=r.size_bytes,
            chunk_count=r.chunk_count,
            acl_groups=list(r.acl_groups),
            content_hash=r.content_hash,
            attempts=r.attempts or 0,
            uploaded_by=r.uploaded_by,
            created_at=r.created_at,
            updated_at=r.updated_at,
        )


class SubmissionOut(BaseModel):
    document_id: str
    outcome: SubmitOutcome
    status_url: str


class DocumentPage(BaseModel):
    items: list[DocumentOut]
    total: int
    limit: int
    offset: int


def _service(request: Request) -> IngestionService:
    service: IngestionService = request.app.state.ingestion
    return service


async def _read_limited(upload: UploadFile, max_bytes: int) -> bytes:
    """Read at most max_bytes+1 so an oversized file is never held in memory.

    `BodySizeLimitMiddleware` has already capped the request as it arrived (so the upload
    could not fill the disk either); this is the exact per-file check on top of it."""
    data = await upload.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"File exceeds the {max_bytes / 1_048_576:.0f} MB limit",
        )
    return data


async def _process_and_observe(service: IngestionService, document_id: str, data: bytes) -> None:
    result = await service.process(document_id, data)
    metrics.INGESTED_DOCUMENTS.labels(status=str(result.status)).inc()


def _dispatch(
    request: Request,
    background: BackgroundTasks,
    service: IngestionService,
    document_id: str,
    data: bytes,
) -> None:
    """Hand a queued document to whoever processes it."""
    worker: IngestionWorker | None = getattr(request.app.state, "worker", None)
    if worker is not None:
        worker.wake()  # in-process worker: start now rather than at the next poll
    elif service.blobs is None:
        # No durable store (tests, minimal setups): process right after the response.
        background.add_task(_process_and_observe, service, document_id, data)
    # else: a separate `kassist worker` process polls the queue.


@router.post(
    "",
    response_model=SubmissionOut,
    status_code=status.HTTP_202_ACCEPTED,
    responses={200: {"description": "Identical content already indexed"}},
)
async def upload_document(
    request: Request,
    response: Response,
    background: BackgroundTasks,
    principal: AdminPrincipal,
    file: Annotated[UploadFile, File(description="PDF, DOCX, HTML, MD, TXT, CSV or XLSX")],
    acl_groups: Annotated[
        str | None, Form(description="Comma-separated groups allowed to read it")
    ] = None,
) -> SubmissionOut:
    service = _service(request)
    if not file.filename:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Upload has no filename")
    data = await _read_limited(file, service.max_bytes)
    groups = [g.strip() for g in acl_groups.split(",") if g.strip()] if acl_groups else None

    try:
        submission = await service.submit(
            data, file.filename, groups, uploaded_by=principal.name[:128]
        )
    except UnsupportedFileTypeError as exc:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(exc)) from exc
    except FileTooLargeError as exc:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, str(exc)) from exc

    if submission.outcome is SubmitOutcome.QUEUED:
        _dispatch(request, background, service, submission.document_id, data)
    else:
        response.status_code = status.HTTP_200_OK
    return SubmissionOut(
        document_id=submission.document_id,
        outcome=submission.outcome,
        status_url=str(request.url_for("get_document", document_id=submission.document_id)),
    )


@router.get("", response_model=DocumentPage)
async def list_documents(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    status_filter: Annotated[DocumentStatus | None, Query(alias="status")] = None,
) -> DocumentPage:
    records, total = await _service(request).registry.list_documents(
        limit=limit, offset=offset, status=status_filter
    )
    return DocumentPage(
        items=[DocumentOut.of(r) for r in records], total=total, limit=limit, offset=offset
    )


@router.get("/{document_id}", response_model=DocumentOut)
async def get_document(request: Request, document_id: str) -> DocumentOut:
    record = await _service(request).registry.get(document_id)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    return DocumentOut.of(record)


@router.post(
    "/{document_id}/reindex", response_model=SubmissionOut, status_code=status.HTTP_202_ACCEPTED
)
async def reindex_document(
    request: Request, background: BackgroundTasks, document_id: str
) -> SubmissionOut:
    """Queue a document again from its stored original — after a parser or chunking
    upgrade, or to retry a failure that has since been fixed."""
    service = _service(request)
    if service.blobs is None or await service.registry.get(document_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    if not await service.registry.requeue(document_id):
        raise HTTPException(status.HTTP_409_CONFLICT, "Document is already queued or processing")
    worker: IngestionWorker | None = getattr(request.app.state, "worker", None)
    if worker is not None:
        worker.wake()
    return SubmissionOut(
        document_id=document_id,
        outcome=SubmitOutcome.QUEUED,
        status_url=str(request.url_for("get_document", document_id=document_id)),
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(request: Request, document_id: str) -> Response:
    if not await _service(request).delete(document_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
