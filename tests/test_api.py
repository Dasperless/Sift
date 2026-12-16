import json
import shutil
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from app.config import RoutingConfig, load_config
from app.kev_client import KevClient
from app.main import create_app


def _make_mock_kev_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        text = body["state"].lower()
        if "invoice" in text or "refund" in text:
            probs = {
                "billing": 0.90,
                "technical_bug": 0.05,
                "account_access": 0.03,
                "feature_request": 0.02,
            }
            urgent = 0.25
        elif "crash" in text or "500" in text:
            probs = {
                "technical_bug": 0.85,
                "billing": 0.05,
                "account_access": 0.05,
                "feature_request": 0.05,
            }
            urgent = 0.88
        else:
            probs = {
                "billing": 0.48,
                "technical_bug": 0.42,
                "account_access": 0.06,
                "feature_request": 0.04,
            }
            urgent = 0.40

        return httpx.Response(
            200,
            json={
                "choices": {"category": {"probabilities": probs}},
                "nouls": {"urgent": {"noul": urgent}},
            },
        )

    return httpx.MockTransport(handler)


@pytest.fixture
async def api_env(tmp_path: Path) -> AsyncIterator[tuple[httpx.AsyncClient, object, Path]]:
    config_path = tmp_path / "routing.yaml"
    shutil.copyfile(Path("routing.yaml"), config_path)
    db_path = tmp_path / "sift.db"
    transport = _make_mock_kev_transport()

    def kev_factory(cfg: RoutingConfig) -> KevClient:
        return KevClient(
            base_url=cfg.kev.base_url,
            api_key=cfg.kev.api_key,
            timeout_seconds=cfg.kev.timeout_seconds,
            transport=transport,
        )

    app = create_app(
        config_path=config_path,
        db_path=db_path,
        kev_client_factory=kev_factory,
        start_worker=False,
    )

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            yield client, app, config_path


async def test_root_serves_sift_studio_html(api_env) -> None:
    client, _app, _config_path = api_env
    resp = await client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "Sift Studio" in resp.text


async def test_get_and_put_config_persists_and_affects_routing(api_env) -> None:
    client, _app, config_path = api_env

    # Initial config
    get_resp = await client.get("/api/config")
    assert get_resp.status_code == 200
    cfg = get_resp.json()
    assert [c["key"] for c in cfg["categories"]] == [
        "billing",
        "technical_bug",
        "account_access",
        "feature_request",
    ]

    # Before change: technical_bug with 0.85 confidence routes cleanly
    sim_before = await client.post(
        "/api/simulate",
        json={"text": "Production server returns 500 crash", "mock": False},
    )
    assert sim_before.status_code == 200
    assert sim_before.json()["status"] == "routed"
    assert sim_before.json()["category"] == "technical_bug"
    assert sim_before.json()["is_urgent"] is True

    # Raise global min_confidence to 0.95 via PUT /api/config
    cfg["gating"]["min_confidence"] = 0.95
    put_resp = await client.put("/api/config", json=cfg)
    assert put_resp.status_code == 200
    assert put_resp.json()["gating"]["min_confidence"] == pytest.approx(0.95)

    # Verify persisted to temp routing.yaml on disk
    reloaded = load_config(config_path)
    assert reloaded.gating.min_confidence == pytest.approx(0.95)

    # Subsequent simulation immediately reflects updated threshold
    sim_after = await client.post(
        "/api/simulate",
        json={"text": "Production server returns 500 crash", "mock": False},
    )
    assert sim_after.status_code == 200
    assert sim_after.json()["status"] == "needs_review"
    assert sim_after.json()["required_confidence"] == pytest.approx(0.95)

    # Invalid config returns 422
    bad_cfg = dict(cfg)
    bad_cfg["categories"] = []
    bad_resp = await client.put("/api/config", json=bad_cfg)
    assert bad_resp.status_code == 422


async def test_simulate_live_mocked_and_offline_mode_do_not_write_to_db(api_env) -> None:
    client, _app, _config_path = api_env

    # Mocked Kev transport (mock=False)
    resp_live = await client.post(
        "/api/simulate",
        json={"text": "Please refund my duplicate invoice", "mock": False},
    )
    assert resp_live.status_code == 200
    data_live = resp_live.json()
    assert data_live["status"] == "routed"
    assert data_live["category"] == "billing"
    assert data_live["confidence"] == pytest.approx(0.90)
    assert data_live["probabilities"]["billing"] == pytest.approx(0.90)

    # Offline mock mode (mock=True)
    resp_offline = await client.post(
        "/api/simulate",
        json={"text": "Something vague and ambiguous", "mock": True},
    )
    assert resp_offline.status_code == 200
    data_offline = resp_offline.json()
    assert data_offline["status"] in ("routed", "needs_review")
    assert set(data_offline["probabilities"].keys()) == {
        "billing",
        "technical_bug",
        "account_access",
        "feature_request",
    }

    # Neither simulation wrote anything to the DB review queue
    reviews = await client.get("/api/reviews")
    assert reviews.status_code == 200
    assert reviews.json()["count"] == 0


async def test_ingest_worker_review_label_and_export_jsonl_flow(api_env) -> None:
    client, app, _config_path = api_env

    # 1. Ingest a high-confidence ticket and an ambiguous ticket
    r1 = await client.post("/api/ingest", json={"text": "Need a refund for invoice #42"})
    assert r1.status_code == 202
    job1_id = r1.json()["job_id"]
    assert r1.json()["status"] == "pending"

    r2 = await client.post("/api/ingest", json={"text": "Hello I have a general question"})
    assert r2.status_code == 202
    job2_id = r2.json()["job_id"]
    assert r2.json()["status"] == "pending"

    # 2. Process both jobs via the worker
    processed = await app.state.worker.run_once()
    assert processed == 2

    # 3. Verify GET /api/jobs/{job_id}
    j1_resp = await client.get(f"/api/jobs/{job1_id}")
    assert j1_resp.status_code == 200
    j1 = j1_resp.json()
    assert j1["status"] == "routed"
    assert j1["category"] == "billing"
    assert j1["action"] == "webhook:billing-team"

    j2_resp = await client.get(f"/api/jobs/{job2_id}")
    assert j2_resp.status_code == 200
    j2 = j2_resp.json()
    assert j2["status"] == "needs_review"
    assert j2["action"] == "queue:needs_review"

    missing_resp = await client.get("/api/jobs/nonexistent-id")
    assert missing_resp.status_code == 404

    # 4. GET /api/reviews lists only the needs_review job
    reviews_resp = await client.get("/api/reviews")
    assert reviews_resp.status_code == 200
    reviews_data = reviews_resp.json()
    assert reviews_data["count"] == 1
    assert reviews_data["items"][0]["id"] == job2_id

    # 5. POST /api/reviews/{job_id}/label transitions to reviewed
    label_resp = await client.post(
        f"/api/reviews/{job2_id}/label",
        json={"label": "billing"},
    )
    assert label_resp.status_code == 200
    labeled = label_resp.json()
    assert labeled["status"] == "reviewed"
    assert labeled["human_label"] == "billing"

    # Labeling nonexistent job returns 404
    missing_label = await client.post(
        "/api/reviews/nonexistent-id/label",
        json={"label": "billing"},
    )
    assert missing_label.status_code == 404

    # Queue is now empty
    reviews_after = await client.get("/api/reviews")
    assert reviews_after.status_code == 200
    assert reviews_after.json()["count"] == 0

    # 6. GET /api/reviews/export.jsonl streams valid Kev-compatible JSONL
    export_resp = await client.get("/api/reviews/export.jsonl")
    assert export_resp.status_code == 200
    assert "application/x-ndjson" in export_resp.headers.get("content-type", "")
    lines = [line for line in export_resp.text.splitlines() if line.strip()]
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["id"] == job2_id
    assert record["state"] == "Hello I have a general question"
    assert record["label"] == "billing"
    assert record["predicted_category"] == "billing"
    assert "confidence" in record
    assert "margin" in record
    assert "probabilities" in record
