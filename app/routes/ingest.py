"""Ingest, job status, and simulation endpoints."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field, field_validator

from app.config import RoutingConfig
from app.kev_client import KevClient, KevResult
from app.worker import GateDecision, evaluate_gate

router = APIRouter(prefix="/api", tags=["ingest"])

_WORD_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "also",
        "been",
        "before",
        "being",
        "between",
        "both",
        "could",
        "does",
        "from",
        "have",
        "into",
        "issues",
        "item",
        "more",
        "most",
        "need",
        "only",
        "other",
        "over",
        "related",
        "requests",
        "should",
        "some",
        "such",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "ticket",
        "tickets",
        "user",
        "users",
        "very",
        "what",
        "when",
        "where",
        "which",
        "while",
        "with",
        "would",
        "your",
    }
)

_BUILTIN_HINTS: dict[str, set[str]] = {
    "billing": {
        "billing",
        "billed",
        "charge",
        "charged",
        "charges",
        "credit",
        "card",
        "invoice",
        "invoices",
        "payment",
        "payments",
        "plan",
        "price",
        "pricing",
        "receipt",
        "refund",
        "renewal",
        "subscription",
        "double",
        "overcharged",
    },
    "technical_bug": {
        "bug",
        "broken",
        "crash",
        "crashed",
        "crashing",
        "error",
        "errors",
        "exception",
        "fail",
        "failed",
        "failing",
        "failure",
        "freeze",
        "frozen",
        "glitch",
        "outage",
        "500",
        "502",
        "503",
        "stack",
        "timeout",
        "traceback",
    },
    "account_access": {
        "access",
        "account",
        "auth",
        "authentication",
        "locked",
        "login",
        "logout",
        "mfa",
        "otp",
        "password",
        "permission",
        "permissions",
        "reset",
        "signin",
        "sso",
        "token",
        "2fa",
        "unlock",
        "verify",
    },
    "feature_request": {
        "add",
        "dark",
        "enhancement",
        "export",
        "feature",
        "idea",
        "integrate",
        "integration",
        "mode",
        "request",
        "roadmap",
        "suggest",
        "suggestion",
        "support",
        "wishlist",
        "would",
    },
}

_URGENCY_KEYWORDS = frozenset(
    {
        "asap",
        "blocked",
        "breach",
        "critical",
        "down",
        "emergency",
        "immediately",
        "incident",
        "outage",
        "p0",
        "prod",
        "production",
        "security",
        "sev0",
        "sev1",
        "urgent",
        "urgently",
    }
)


class IngestRequest(BaseModel):
    text: str = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def _must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty or whitespace")
        return value


class IngestResponse(BaseModel):
    job_id: str
    status: str = "pending"


class SimulateRequest(BaseModel):
    text: str = Field(min_length=1)
    mock: bool = False

    @field_validator("text")
    @classmethod
    def _must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty or whitespace")
        return value


def _stable_unit_float(seed: str) -> float:
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / 0xFFFFFFFF


def _mock_kev_result(text: str, config: RoutingConfig) -> KevResult:
    """Generate deterministic mock probabilities and urgency for offline testing."""
    tokens = set(_WORD_RE.findall(text.lower()))

    logits: dict[str, float] = {}
    for cat in config.categories:
        key_words = {w for w in _WORD_RE.findall(cat.key.lower()) if len(w) >= 2}
        desc_words = {
            w
            for w in _WORD_RE.findall(cat.description.lower())
            if len(w) >= 4 and w not in _STOPWORDS
        }
        hint_words = _BUILTIN_HINTS.get(cat.key.lower(), set())
        keywords = key_words | desc_words | hint_words

        matches = len(tokens & keywords)
        # Deterministic micro-jitter in [0.0, 0.25) so ties break consistently
        jitter = _stable_unit_float(f"{text}\x00{cat.key}") * 0.25
        # Strong signal when keywords match; flat distribution when ambiguous/unmatched
        logits[cat.key] = matches * 2.1 + jitter

    max_logit = max(logits.values())
    exps = {k: math.exp(v - max_logit) for k, v in logits.items()}
    total = sum(exps.values()) or 1.0
    probabilities = {k: round(v / total, 6) for k, v in exps.items()}

    # Normalize rounding drift onto the top category so probabilities sum to 1.0
    if probabilities:
        top_key = max(probabilities, key=probabilities.__getitem__)
        drift = round(1.0 - sum(probabilities.values()), 6)
        probabilities[top_key] = round(probabilities[top_key] + drift, 6)

    urgency_score: float | None = None
    if config.urgency.enabled:
        urgent_hits = len(tokens & _URGENCY_KEYWORDS)
        jitter = _stable_unit_float(f"urgency\x00{text}")
        if urgent_hits >= 2:
            urgency_score = round(min(0.98, 0.85 + jitter * 0.12), 4)
        elif urgent_hits == 1:
            urgency_score = round(0.74 + jitter * 0.16, 4)
        else:
            urgency_score = round(0.08 + jitter * 0.22, 4)

    return KevResult(
        probabilities=probabilities,
        urgency_score=urgency_score,
        raw={"mock": True},
    )


@router.post(
    "/ingest",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=IngestResponse,
)
async def ingest_message(payload: IngestRequest, request: Request) -> IngestResponse:
    job_id = await request.app.state.db.enqueue_job(payload.text)
    return IngestResponse(job_id=job_id, status="pending")


@router.get("/jobs/{job_id}")
async def get_job(job_id: str, request: Request) -> dict[str, Any]:
    job = await request.app.state.db.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found",
        )
    return job


@router.post("/simulate", response_model=GateDecision)
async def simulate_routing(payload: SimulateRequest, request: Request) -> GateDecision:
    config: RoutingConfig = request.app.state.config

    if payload.mock:
        kev_result = _mock_kev_result(payload.text, config)
    else:
        factory = getattr(request.app.state, "kev_client_factory", None)
        client = (
            factory(config)
            if factory is not None
            else KevClient(
                base_url=config.kev.base_url,
                api_key=config.kev.api_key,
                timeout_seconds=config.kev.timeout_seconds,
            )
        )
        try:
            if hasattr(client, "__aenter__"):
                async with client:
                    kev_result = await client.score(payload.text, config)
            else:
                kev_result = await client.score(payload.text, config)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Kev server unreachable or returned an error ({config.kev.base_url}): {exc}",
            ) from exc

    return evaluate_gate(kev_result, config)
