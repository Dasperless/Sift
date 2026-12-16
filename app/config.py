"""Configuration models and YAML persistence for Sift."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator

DEFAULT_CONFIG_PATH = Path("routing.yaml")


class KevConfig(BaseModel):
    """Connection settings for the Kev inference server."""

    base_url: str = "http://localhost:8080"
    api_key: str | None = None
    timeout_seconds: float = Field(default=30.0, gt=0)


class GatingConfig(BaseModel):
    """Confidence and margin thresholds for automatic routing."""

    min_confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    min_margin: float = Field(default=0.15, ge=0.0, le=1.0)
    fallback_action: str = "queue:needs_review"


class CategoryConfig(BaseModel):
    """Definition of a single routing category."""

    key: str = Field(min_length=1)
    description: str = Field(min_length=1)
    action: str = Field(min_length=1)
    min_confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class UrgencyConfig(BaseModel):
    """Optional binary urgency classification settings."""

    enabled: bool = True
    instructions: str = "Is this message urgent?"
    threshold: float = Field(default=0.7, ge=0.0, le=1.0)


class WorkerConfig(BaseModel):
    """Background worker batching and concurrency settings."""

    batch_size: int = Field(default=8, ge=1)
    poll_interval_seconds: float = Field(default=1.0, gt=0.0)
    max_concurrency: int = Field(default=4, ge=1)


class RoutingConfig(BaseModel):
    """Top-level Sift routing configuration."""

    kev: KevConfig = Field(default_factory=KevConfig)
    gating: GatingConfig = Field(default_factory=GatingConfig)
    instructions: str = Field(min_length=1)
    categories: list[CategoryConfig]
    urgency: UrgencyConfig = Field(default_factory=UrgencyConfig)
    worker: WorkerConfig = Field(default_factory=WorkerConfig)

    @field_validator("categories")
    @classmethod
    def validate_categories(cls, value: list[CategoryConfig]) -> list[CategoryConfig]:
        if not value:
            raise ValueError("categories must contain at least one category")
        seen: set[str] = set()
        for category in value:
            if category.key in seen:
                raise ValueError(f"duplicate category key: {category.key!r}")
            seen.add(category.key)
        return value

    def get_category(self, key: str) -> CategoryConfig | None:
        """Return the category matching `key`, or None if not found."""
        for category in self.categories:
            if category.key == key:
                return category
        return None


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> RoutingConfig:
    """Load and validate a RoutingConfig from a YAML file."""
    config_path = Path(path)
    raw_text = config_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}")
    return RoutingConfig.model_validate(data)


def save_config(config: RoutingConfig, path: Path | str = DEFAULT_CONFIG_PATH) -> None:
    """Atomically write a RoutingConfig to a YAML file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False)

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = tmp_file.name
            tmp_file.write(payload)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
