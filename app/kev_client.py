"""Async client for the Kev /v1/systemone classification API."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import httpx
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from app.config import RoutingConfig


class KevClientError(RuntimeError):
    """Raised when the Kev API returns an HTTP error or unexpected response schema."""


class KevResult(BaseModel):
    """Parsed classification result returned by Kev."""

    probabilities: dict[str, float]
    urgency_score: float | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class KevClient:
    """Async HTTP client for scoring text against Kev's /v1/systemone endpoint."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        timeout_seconds: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.transport = transport
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            headers: dict[str, str] = {}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            self._client = httpx.AsyncClient(
                timeout=self.timeout_seconds,
                headers=headers,
                transport=self.transport,
            )
        return self._client

    def build_payload(self, text: str, config: RoutingConfig) -> dict[str, Any]:
        """Build the exact Kev POST /v1/systemone request payload."""
        questions: dict[str, Any] = {
            "category": {
                "type": "choice",
                "instructions": config.instructions,
                "criteria": {cat.key: cat.description for cat in config.categories},
            }
        }
        if config.urgency.enabled:
            questions["urgent"] = {
                "type": "noul",
                "instructions": config.urgency.instructions,
            }
        return {
            "state": text,
            "questions": questions,
        }

    async def score(self, text: str, config: RoutingConfig) -> KevResult:
        """Score text via POST {base_url}/v1/systemone and parse probabilities."""
        url = f"{self.base_url}/v1/systemone"
        payload = self.build_payload(text, config)
        client = self._get_client()

        try:
            response = await client.post(url, json=payload)
        except httpx.HTTPError as exc:
            raise KevClientError(f"Kev API request to {url} failed: {exc}") from exc

        if response.is_error:
            body_preview = response.text[:500]
            raise KevClientError(
                f"Kev API returned HTTP {response.status_code}: {body_preview}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise KevClientError("Kev API returned invalid JSON") from exc

        if not isinstance(data, dict):
            raise KevClientError(
                f"Kev API returned unexpected JSON root type: {type(data).__name__}"
            )

        choices = data.get("choices")
        if not isinstance(choices, dict):
            raise KevClientError("Kev API response missing 'choices' object")

        category_choice = choices.get("category")
        if not isinstance(category_choice, dict):
            raise KevClientError("Kev API response missing 'choices.category' object")

        raw_probs = category_choice.get("probabilities")
        if not isinstance(raw_probs, dict):
            raise KevClientError(
                "Kev API response missing 'choices.category.probabilities' mapping"
            )

        probabilities: dict[str, float] = {}
        for label, prob in raw_probs.items():
            try:
                probabilities[str(label)] = float(prob)
            except (TypeError, ValueError) as exc:
                raise KevClientError(
                    f"Invalid probability value for category {label!r}: {prob!r}"
                ) from exc

        urgency_score: float | None = None
        nouls = data.get("nouls")
        if isinstance(nouls, dict):
            urgent_data = nouls.get("urgent")
            if isinstance(urgent_data, dict) and urgent_data.get("noul") is not None:
                raw_noul = urgent_data["noul"]
                try:
                    urgency_score = float(raw_noul)
                except (TypeError, ValueError) as exc:
                    raise KevClientError(
                        f"Invalid urgency score in 'nouls.urgent.noul': {raw_noul!r}"
                    ) from exc

        return KevResult(
            probabilities=probabilities,
            urgency_score=urgency_score,
            raw=data,
        )

    async def aclose(self) -> None:
        """Close the underlying httpx.AsyncClient if open."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def __aenter__(self) -> KevClient:
        self._get_client()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()
