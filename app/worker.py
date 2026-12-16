"""Confidence gating, action dispatch, and async background worker for Sift."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

import httpx
from pydantic import BaseModel

from app.config import RoutingConfig
from app.db import Database, JobStatus
from app.kev_client import KevClient, KevResult

logger = logging.getLogger(__name__)


class GateDecision(BaseModel):
    """Result of evaluating Kev probabilities against confidence and margin gates."""

    status: JobStatus
    category: str | None
    confidence: float
    margin: float
    required_confidence: float
    min_margin: float
    is_urgent: bool | None
    action: str
    reason: str
    probabilities: dict[str, float]


def evaluate_gate(kev_result: KevResult, config: RoutingConfig) -> GateDecision:
    """Evaluate Kev scores against routing thresholds to decide ROUTED vs NEEDS_REVIEW."""
    is_urgent: bool | None = (
        kev_result.urgency_score >= config.urgency.threshold
        if (config.urgency.enabled and kev_result.urgency_score is not None)
        else None
    )

    ranked = sorted(
        kev_result.probabilities.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    if not ranked:
        return GateDecision(
            status=JobStatus.NEEDS_REVIEW,
            category=None,
            confidence=0.0,
            margin=0.0,
            required_confidence=config.gating.min_confidence,
            min_margin=config.gating.min_margin,
            is_urgent=is_urgent,
            action=config.gating.fallback_action,
            reason="Empty probabilities returned by Kev model",
            probabilities={},
        )

    top_label, top_prob = ranked[0]
    second_prob = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = top_prob - second_prob

    cat = config.get_category(top_label)
    required_conf = (
        cat.min_confidence
        if (cat is not None and cat.min_confidence is not None)
        else config.gating.min_confidence
    )
    min_margin = config.gating.min_margin
    probs_copy = dict(kev_result.probabilities)

    if cat is None:
        return GateDecision(
            status=JobStatus.NEEDS_REVIEW,
            category=top_label,
            confidence=top_prob,
            margin=margin,
            required_confidence=required_conf,
            min_margin=min_margin,
            is_urgent=is_urgent,
            action=config.gating.fallback_action,
            reason=f"Top category '{top_label}' is not configured in routing.yaml",
            probabilities=probs_copy,
        )

    conf_failed = top_prob < required_conf
    margin_failed = margin < min_margin

    if conf_failed or margin_failed:
        reasons: list[str] = []
        if conf_failed:
            reasons.append(
                f"confidence {top_prob:.3f} < required {required_conf:.3f}"
            )
        if margin_failed:
            reasons.append(f"margin {margin:.3f} < minimum {min_margin:.3f}")
        return GateDecision(
            status=JobStatus.NEEDS_REVIEW,
            category=top_label,
            confidence=top_prob,
            margin=margin,
            required_confidence=required_conf,
            min_margin=min_margin,
            is_urgent=is_urgent,
            action=config.gating.fallback_action,
            reason=f"Gated for human review: {'; '.join(reasons)}",
            probabilities=probs_copy,
        )

    return GateDecision(
        status=JobStatus.ROUTED,
        category=top_label,
        confidence=top_prob,
        margin=margin,
        required_confidence=required_conf,
        min_margin=min_margin,
        is_urgent=is_urgent,
        action=cat.action,
        reason=(
            f"Routed to '{top_label}' "
            f"(confidence={top_prob:.3f} >= {required_conf:.3f}, "
            f"margin={margin:.3f} >= {min_margin:.3f})"
        ),
        probabilities=probs_copy,
    )


async def dispatch_action(
    action: str,
    payload: dict[str, Any],
    client: httpx.AsyncClient | None = None,
    max_retries: int = 3,
    base_delay: float = 0.5,
) -> bool:
    """Dispatch a routing action via HTTP webhook POST or structured logging."""
    if not action.startswith(("http://", "https://")):
        logger.info(
            "Dispatching action %s for job %s (status=%s, category=%s)",
            action,
            payload.get("job_id"),
            payload.get("status"),
            payload.get("category"),
        )
        return True

    owns_client = client is None
    active_client = client if client is not None else httpx.AsyncClient(timeout=10.0)
    attempts = max(1, max_retries)

    try:
        for attempt in range(attempts):
            try:
                response = await active_client.post(action, json=payload)
                if 200 <= response.status_code < 300:
                    return True
                if response.status_code >= 500:
                    logger.warning(
                        "Webhook POST to %s returned %d (attempt %d/%d)",
                        action,
                        response.status_code,
                        attempt + 1,
                        attempts,
                    )
                else:
                    logger.warning(
                        "Webhook POST to %s returned non-retryable HTTP %d",
                        action,
                        response.status_code,
                    )
                    return False
            except httpx.HTTPError as exc:
                logger.warning(
                    "Webhook POST to %s failed with network error: %s (attempt %d/%d)",
                    action,
                    exc,
                    attempt + 1,
                    attempts,
                )

            if attempt < attempts - 1:
                await asyncio.sleep(base_delay * (2**attempt))

        logger.warning(
            "Webhook POST to %s failed after %d attempts", action, attempts
        )
        return False
    finally:
        if owns_client:
            await active_client.aclose()


class SiftWorker:
    """Async background worker that claims pending jobs, scores via Kev, and dispatches."""

    def __init__(
        self,
        db: Database,
        get_config: Callable[[], RoutingConfig],
        kev_client_factory: Callable[[RoutingConfig], KevClient] | None = None,
        webhook_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.db = db
        self.get_config = get_config
        self.kev_client_factory = kev_client_factory or self._default_kev_client
        self.webhook_client = webhook_client
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    @staticmethod
    def _default_kev_client(config: RoutingConfig) -> KevClient:
        return KevClient(
            base_url=config.kev.base_url,
            api_key=config.kev.api_key,
            timeout_seconds=config.kev.timeout_seconds,
        )

    async def process_job(self, job: dict[str, Any]) -> GateDecision | None:
        """Score a single job, evaluate gating thresholds, persist decision, and dispatch."""
        job_id = str(job["id"])
        text = str(job["text"])

        try:
            config = self.get_config()
            kev_client = self.kev_client_factory(config)
            if hasattr(kev_client, "__aenter__"):
                async with kev_client:
                    kev_result = await kev_client.score(text, config)
            else:
                kev_result = await kev_client.score(text, config)

            decision = evaluate_gate(kev_result, config)

            await self.db.update_job_decision(
                job_id,
                status=decision.status,
                category=decision.category,
                confidence=decision.confidence,
                margin=decision.margin,
                is_urgent=decision.is_urgent,
                action=decision.action,
                reason=decision.reason,
                probabilities=decision.probabilities,
            )

            dispatch_payload: dict[str, Any] = {
                "job_id": job_id,
                "text": text,
                "status": decision.status.value,
                "category": decision.category,
                "confidence": decision.confidence,
                "margin": decision.margin,
                "is_urgent": decision.is_urgent,
                "action": decision.action,
                "reason": decision.reason,
                "probabilities": decision.probabilities,
            }
            await dispatch_action(
                decision.action,
                dispatch_payload,
                client=self.webhook_client,
            )
            return decision
        except Exception as exc:
            logger.exception("Failed to process job %s: %s", job_id, exc)
            try:
                await self.db.update_job_decision(
                    job_id,
                    status=JobStatus.FAILED,
                    reason=str(exc),
                )
            except Exception:
                logger.exception(
                    "Failed to record FAILED status for job %s", job_id
                )
            return None

    async def run_once(self) -> int:
        """Claim a batch of pending jobs and process them with bounded concurrency."""
        config = self.get_config()
        jobs = await self.db.claim_pending_jobs(limit=config.worker.batch_size)
        if not jobs:
            return 0

        semaphore = asyncio.Semaphore(config.worker.max_concurrency)

        async def _bounded_process(job: dict[str, Any]) -> None:
            async with semaphore:
                await self.process_job(job)

        await asyncio.gather(*(_bounded_process(job) for job in jobs))
        return len(jobs)

    async def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Unhandled error during worker poll iteration")

            try:
                interval = self.get_config().worker.poll_interval_seconds
            except Exception:
                interval = 1.0

            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=interval)
            except asyncio.TimeoutError:
                pass

    async def start(self) -> None:
        """Start the background polling loop task."""
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._poll_loop(), name="sift-worker")

    async def stop(self) -> None:
        """Signal the polling loop to stop and await clean shutdown."""
        self._stop_event.set()
        if self._task is not None:
            await self._task
            self._task = None
