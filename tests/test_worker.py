import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.config import (
    CategoryConfig,
    GatingConfig,
    KevConfig,
    RoutingConfig,
    UrgencyConfig,
    WorkerConfig,
)
from app.db import Database, JobStatus
from app.kev_client import KevClient, KevResult
from app.worker import SiftWorker, dispatch_action, evaluate_gate


def _make_config(*, urgency_enabled: bool = True) -> RoutingConfig:
    return RoutingConfig(
        kev=KevConfig(base_url="http://kev.test:8080", api_key=None, timeout_seconds=10.0),
        gating=GatingConfig(
            min_confidence=0.75,
            min_margin=0.15,
            fallback_action="queue:needs_review",
        ),
        instructions="Classify the support ticket.",
        categories=[
            CategoryConfig(
                key="billing",
                description="Billing and invoice questions.",
                action="webhook:billing-team",
                min_confidence=0.85,
            ),
            CategoryConfig(
                key="technical_bug",
                description="Software bugs and errors.",
                action="webhook:engineering-team",
                min_confidence=None,
            ),
            CategoryConfig(
                key="feature_request",
                description="New product feature ideas.",
                action="webhook:product-team",
                min_confidence=0.60,
            ),
        ],
        urgency=UrgencyConfig(
            enabled=urgency_enabled,
            instructions="Is this ticket urgent?",
            threshold=0.70,
        ),
        worker=WorkerConfig(batch_size=8, poll_interval_seconds=0.1, max_concurrency=4),
    )


def test_kev_client_build_payload_urgency_enabled_and_disabled() -> None:
    client = KevClient(base_url="http://kev.test:8080")

    cfg_enabled = _make_config(urgency_enabled=True)
    payload_with_urgency = client.build_payload("Production DB is down!", cfg_enabled)
    assert payload_with_urgency["state"] == "Production DB is down!"
    assert payload_with_urgency["questions"]["category"] == {
        "type": "choice",
        "instructions": cfg_enabled.instructions,
        "criteria": {
            "billing": "Billing and invoice questions.",
            "technical_bug": "Software bugs and errors.",
            "feature_request": "New product feature ideas.",
        },
    }
    assert payload_with_urgency["questions"]["urgent"] == {
        "type": "noul",
        "instructions": cfg_enabled.urgency.instructions,
    }

    cfg_disabled = _make_config(urgency_enabled=False)
    payload_without_urgency = client.build_payload("Add dark mode please", cfg_disabled)
    assert "category" in payload_without_urgency["questions"]
    assert "urgent" not in payload_without_urgency["questions"]


async def test_kev_client_score_parses_response_and_sends_bearer_token() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": {
                    "category": {
                        "probabilities": {
                            "billing": 0.91,
                            "technical_bug": 0.06,
                            "feature_request": 0.03,
                        }
                    }
                },
                "nouls": {
                    "urgent": {
                        "noul": 0.82,
                    }
                },
            },
        )

    transport = httpx.MockTransport(handler)
    cfg = _make_config(urgency_enabled=True)

    async with KevClient(
        base_url="http://kev.test:8080/",
        api_key="super-secret",
        timeout_seconds=5.0,
        transport=transport,
    ) as client:
        result = await client.score("I was double charged!", cfg)

    assert captured["method"] == "POST"
    assert captured["url"] == "http://kev.test:8080/v1/systemone"
    assert captured["auth"] == "Bearer super-secret"
    assert captured["body"]["state"] == "I was double charged!"
    assert result.probabilities == {
        "billing": 0.91,
        "technical_bug": 0.06,
        "feature_request": 0.03,
    }
    assert result.urgency_score == pytest.approx(0.82)


async def test_kev_client_score_without_api_key_or_urgency() -> None:
    captured_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        return httpx.Response(
            200,
            json={
                "choices": {
                    "category": {
                        "probabilities": {
                            "technical_bug": 0.88,
                            "billing": 0.12,
                        }
                    }
                }
            },
        )

    cfg = _make_config(urgency_enabled=False)
    async with KevClient(
        base_url="http://kev.test:8080",
        api_key=None,
        transport=httpx.MockTransport(handler),
    ) as client:
        result = await client.score("App crashes on save", cfg)

    assert "authorization" not in {k.lower() for k in captured_headers}
    assert result.probabilities["technical_bug"] == pytest.approx(0.88)
    assert result.urgency_score is None


def test_evaluate_gate_high_confidence_and_margin_routes() -> None:
    cfg = _make_config(urgency_enabled=True)
    kev_result = KevResult(
        probabilities={"technical_bug": 0.84, "billing": 0.10, "feature_request": 0.06},
        urgency_score=0.25,
    )

    decision = evaluate_gate(kev_result, cfg)

    assert decision.status == JobStatus.ROUTED
    assert decision.category == "technical_bug"
    assert decision.confidence == pytest.approx(0.84)
    assert decision.margin == pytest.approx(0.74)
    assert decision.required_confidence == pytest.approx(0.75)
    assert decision.min_margin == pytest.approx(0.15)
    assert decision.is_urgent is False
    assert decision.action == "webhook:engineering-team"


def test_evaluate_gate_low_confidence_goes_to_needs_review() -> None:
    cfg = _make_config(urgency_enabled=True)
    kev_result = KevResult(
        probabilities={"technical_bug": 0.62, "billing": 0.25, "feature_request": 0.13},
        urgency_score=0.40,
    )

    decision = evaluate_gate(kev_result, cfg)

    assert decision.status == JobStatus.NEEDS_REVIEW
    assert decision.category == "technical_bug"
    assert decision.action == "queue:needs_review"
    assert decision.is_urgent is False


def test_evaluate_gate_high_confidence_but_low_margin_goes_to_needs_review() -> None:
    cfg = _make_config(urgency_enabled=True)
    # 0.78 >= 0.75 global min_confidence, but margin 0.78 - 0.70 = 0.08 < 0.15
    # (Using unnormalized or close scores; or 0.52 vs 0.48 with lower global min_confidence)
    cfg.gating.min_confidence = 0.50
    cfg.gating.min_margin = 0.15
    kev_result = KevResult(
        probabilities={"technical_bug": 0.55, "billing": 0.45, "feature_request": 0.0},
        urgency_score=0.80,
    )

    decision = evaluate_gate(kev_result, cfg)

    assert decision.status == JobStatus.NEEDS_REVIEW
    assert decision.category == "technical_bug"
    assert decision.confidence == pytest.approx(0.55)
    assert decision.margin == pytest.approx(0.10)
    assert decision.action == "queue:needs_review"
    assert decision.is_urgent is True


def test_evaluate_gate_respects_per_category_min_confidence_override() -> None:
    cfg = _make_config(urgency_enabled=True)

    # Higher override: billing requires 0.85 (global is 0.75); 0.80 should fail
    billing_res = KevResult(
        probabilities={"billing": 0.80, "technical_bug": 0.12, "feature_request": 0.08},
        urgency_score=0.30,
    )
    billing_decision = evaluate_gate(billing_res, cfg)
    assert billing_decision.status == JobStatus.NEEDS_REVIEW
    assert billing_decision.required_confidence == pytest.approx(0.85)
    assert billing_decision.action == "queue:needs_review"

    # Higher override passes at 0.88
    billing_high = KevResult(
        probabilities={"billing": 0.88, "technical_bug": 0.08, "feature_request": 0.04},
        urgency_score=0.90,
    )
    billing_pass = evaluate_gate(billing_high, cfg)
    assert billing_pass.status == JobStatus.ROUTED
    assert billing_pass.action == "webhook:billing-team"
    assert billing_pass.is_urgent is True

    # Lower override: feature_request requires 0.60 (global is 0.75); 0.65 with margin 0.45 should pass
    feature_res = KevResult(
        probabilities={"feature_request": 0.65, "technical_bug": 0.20, "billing": 0.15},
        urgency_score=0.10,
    )
    feature_decision = evaluate_gate(feature_res, cfg)
    assert feature_decision.status == JobStatus.ROUTED
    assert feature_decision.required_confidence == pytest.approx(0.60)
    assert feature_decision.action == "webhook:product-team"


def test_evaluate_gate_urgency_states_and_empty_probabilities() -> None:
    cfg_enabled = _make_config(urgency_enabled=True)
    cfg_disabled = _make_config(urgency_enabled=False)

    # Urgency enabled + at threshold -> True
    d_true = evaluate_gate(
        KevResult(probabilities={"technical_bug": 0.9, "billing": 0.1}, urgency_score=0.70),
        cfg_enabled,
    )
    assert d_true.is_urgent is True

    # Urgency enabled + below threshold -> False
    d_false = evaluate_gate(
        KevResult(probabilities={"technical_bug": 0.9, "billing": 0.1}, urgency_score=0.69),
        cfg_enabled,
    )
    assert d_false.is_urgent is False

    # Urgency enabled + missing urgency_score -> None
    d_missing = evaluate_gate(
        KevResult(probabilities={"technical_bug": 0.9, "billing": 0.1}, urgency_score=None),
        cfg_enabled,
    )
    assert d_missing.is_urgent is None

    # Urgency disabled even with urgency_score -> None
    d_disabled = evaluate_gate(
        KevResult(probabilities={"technical_bug": 0.9, "billing": 0.1}, urgency_score=0.95),
        cfg_disabled,
    )
    assert d_disabled.is_urgent is None

    # Empty probabilities -> NEEDS_REVIEW gracefully
    d_empty = evaluate_gate(KevResult(probabilities={}, urgency_score=None), cfg_enabled)
    assert d_empty.status == JobStatus.NEEDS_REVIEW
    assert d_empty.category is None
    assert d_empty.action == "queue:needs_review"


async def test_dispatch_action_http_retries_on_500_then_succeeds() -> None:
    attempts = 0
    received_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        received_payloads.append(json.loads(request.content.decode("utf-8")))
        if attempts == 1:
            return httpx.Response(500, text="Internal Server Error")
        return httpx.Response(200, json={"ok": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        ok = await dispatch_action(
            "https://hooks.example.com/billing",
            {"job_id": "job-1", "category": "billing"},
            client=client,
            max_retries=3,
            base_delay=0.01,
        )

    assert ok is True
    assert attempts == 2
    assert received_payloads[0] == {"job_id": "job-1", "category": "billing"}


async def test_dispatch_action_http_returns_false_after_retries_exhausted() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503, text="Service Unavailable")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        ok = await dispatch_action(
            "https://hooks.example.com/down",
            {"job_id": "job-2"},
            client=client,
            max_retries=2,
            base_delay=0.01,
        )

    assert ok is False
    assert attempts >= 2


async def test_dispatch_action_non_http_logs_and_returns_true(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("INFO"):
        ok_webhook = await dispatch_action("webhook:billing-team", {"job_id": "job-3"})
        ok_queue = await dispatch_action("queue:needs_review", {"job_id": "job-4"})

    assert ok_webhook is True
    assert ok_queue is True


async def test_sift_worker_run_once_claims_and_updates_jobs(tmp_path: Path) -> None:
    db = Database(tmp_path / "worker_test.db")
    await db.init()

    cfg = _make_config(urgency_enabled=True)

    def kev_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        text = body["state"].lower()
        if "invoice" in text:
            probs = {"billing": 0.93, "technical_bug": 0.05, "feature_request": 0.02}
            urgent = 0.20
        else:
            probs = {"technical_bug": 0.51, "billing": 0.44, "feature_request": 0.05}
            urgent = 0.85
        return httpx.Response(
            200,
            json={
                "choices": {"category": {"probabilities": probs}},
                "nouls": {"urgent": {"noul": urgent}},
            },
        )

    transport = httpx.MockTransport(kev_handler)
    worker = SiftWorker(
        db=db,
        get_config=lambda: cfg,
        kev_client_factory=lambda c: KevClient(
            base_url=c.kev.base_url,
            api_key=c.kev.api_key,
            timeout_seconds=c.kev.timeout_seconds,
            transport=transport,
        ),
    )

    try:
        job1_id = await db.enqueue_job("Please resend my March invoice.")
        job2_id = await db.enqueue_job("Not sure if this is a bug or a charge issue.")

        processed = await worker.run_once()
        assert processed == 2

        # Second call has no pending jobs left
        assert await worker.run_once() == 0

        job1 = await db.get_job(job1_id)
        assert job1 is not None
        assert job1["status"] == JobStatus.ROUTED.value
        assert job1["category"] == "billing"
        assert job1["action"] == "webhook:billing-team"
        assert job1["is_urgent"] is False
        assert job1["probabilities"]["billing"] == pytest.approx(0.93)

        job2 = await db.get_job(job2_id)
        assert job2 is not None
        assert job2["status"] == JobStatus.NEEDS_REVIEW.value
        assert job2["category"] == "technical_bug"
        assert job2["action"] == "queue:needs_review"
        assert job2["is_urgent"] is True
    finally:
        await db.close()
