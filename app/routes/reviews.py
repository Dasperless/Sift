"""Human-in-the-loop review queue and JSONL export endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

router = APIRouter(prefix="/api", tags=["reviews"])


class LabelRequest(BaseModel):
    label: str = Field(min_length=1)

    @field_validator("label")
    @classmethod
    def _must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("label must not be empty or whitespace")
        return stripped


@router.get("/reviews")
async def list_reviews(
    request: Request,
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    items = await request.app.state.db.list_reviews(limit=limit, offset=offset)
    return {"items": items, "count": len(items)}


@router.get("/reviews/export.jsonl")
async def export_reviews_jsonl(request: Request) -> StreamingResponse:
    return StreamingResponse(
        request.app.state.db.iter_export_jsonl(),
        media_type="application/x-ndjson",
        headers={
            "Content-Disposition": 'attachment; filename="sift-reviews.jsonl"',
        },
    )


@router.post("/reviews/{job_id}/label")
async def label_review(
    job_id: str,
    payload: LabelRequest,
    request: Request,
) -> dict[str, Any]:
    updated = await request.app.state.db.label_review(job_id, payload.label)
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Review job '{job_id}' not found",
        )
    return updated
