from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import (
    CategoryConfig,
    GatingConfig,
    KevConfig,
    RoutingConfig,
    UrgencyConfig,
    WorkerConfig,
    load_config,
    save_config,
)


def _make_valid_config() -> RoutingConfig:
    return RoutingConfig(
        kev=KevConfig(
            base_url="http://localhost:8080",
            api_key="test-key-123",
            timeout_seconds=15.0,
        ),
        gating=GatingConfig(
            min_confidence=0.75,
            min_margin=0.15,
            fallback_action="queue:needs_review",
        ),
        instructions="Classify the incoming customer support message.",
        categories=[
            CategoryConfig(
                key="billing",
                description="Invoices, refunds, charges, and subscriptions.",
                action="webhook:billing-team",
                min_confidence=0.85,
            ),
            CategoryConfig(
                key="technical_bug",
                description="Crashes, errors, and unexpected behavior.",
                action="webhook:engineering-team",
                min_confidence=None,
            ),
        ],
        urgency=UrgencyConfig(
            enabled=True,
            instructions="Is this a production outage or security incident?",
            threshold=0.7,
        ),
        worker=WorkerConfig(
            batch_size=8,
            poll_interval_seconds=1.0,
            max_concurrency=4,
        ),
    )


def test_load_default_routing_yaml() -> None:
    config = load_config(Path("routing.yaml"))
    keys = [c.key for c in config.categories]
    assert keys == ["billing", "technical_bug", "account_access", "feature_request"]
    assert config.gating.min_confidence == pytest.approx(0.75)
    assert config.gating.min_margin == pytest.approx(0.15)
    assert config.gating.fallback_action == "queue:needs_review"
    assert config.urgency.enabled is True
    assert config.get_category("billing") is not None
    assert config.get_category("billing").key == "billing"
    assert config.get_category("does_not_exist") is None


def test_validation_rejects_empty_categories() -> None:
    cfg = _make_valid_config().model_dump()
    cfg["categories"] = []
    with pytest.raises(ValidationError):
        RoutingConfig.model_validate(cfg)


def test_validation_rejects_duplicate_category_keys() -> None:
    cfg = _make_valid_config().model_dump()
    cfg["categories"].append(
        {
            "key": "billing",
            "description": "Duplicate billing category.",
            "action": "webhook:dup",
            "min_confidence": None,
        }
    )
    with pytest.raises(ValidationError):
        RoutingConfig.model_validate(cfg)


@pytest.mark.parametrize("bad_value", [-0.01, 1.01, -1.0, 2.0])
def test_validation_rejects_out_of_range_gating_thresholds(bad_value: float) -> None:
    with pytest.raises(ValidationError):
        GatingConfig(min_confidence=bad_value)
    with pytest.raises(ValidationError):
        GatingConfig(min_margin=bad_value)
    with pytest.raises(ValidationError):
        CategoryConfig(
            key="billing",
            description="Billing issues",
            action="webhook:billing",
            min_confidence=bad_value,
        )
    with pytest.raises(ValidationError):
        UrgencyConfig(threshold=bad_value)


@pytest.mark.parametrize("bad_timeout", [0.0, -0.5, -30.0])
def test_validation_rejects_invalid_timeout(bad_timeout: float) -> None:
    with pytest.raises(ValidationError):
        KevConfig(timeout_seconds=bad_timeout)


def test_validation_rejects_invalid_worker_settings() -> None:
    with pytest.raises(ValidationError):
        WorkerConfig(batch_size=0)
    with pytest.raises(ValidationError):
        WorkerConfig(poll_interval_seconds=0.0)
    with pytest.raises(ValidationError):
        WorkerConfig(max_concurrency=0)


def test_save_and_load_config_round_trip(tmp_path: Path) -> None:
    config_path = tmp_path / "routing.yaml"
    original = _make_valid_config()
    original.urgency.enabled = False
    original.urgency.threshold = 0.82
    original.categories.append(
        CategoryConfig(
            key="account_access",
            description="Password resets and SSO login issues.",
            action="https://hooks.example.com/access",
            min_confidence=0.6,
        )
    )

    save_config(original, config_path)
    loaded = load_config(config_path)

    assert loaded == original
    assert loaded.kev.api_key == "test-key-123"
    assert loaded.get_category("billing").min_confidence == pytest.approx(0.85)
    assert loaded.get_category("technical_bug").min_confidence is None
    assert loaded.get_category("account_access").min_confidence == pytest.approx(0.6)
    assert loaded.urgency.enabled is False
    assert loaded.urgency.threshold == pytest.approx(0.82)

    # Second atomic save overwrites cleanly without leaving temporary files behind
    updated = loaded.model_copy(
        update={
            "gating": GatingConfig(
                min_confidence=0.9,
                min_margin=0.2,
                fallback_action="queue:escalation",
            )
        }
    )
    save_config(updated, config_path)
    reloaded = load_config(config_path)
    assert reloaded.gating.min_confidence == pytest.approx(0.9)
    assert reloaded.gating.fallback_action == "queue:escalation"
    assert list(tmp_path.iterdir()) == [config_path]
